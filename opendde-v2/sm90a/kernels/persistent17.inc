constexpr int BM = 64, BN = 256, HN = BN / 2, KC = 128, NST = 4, NTHR = 384;
constexpr int STAGE = (BM + BN) * KC;                 // a pair chunk and a weight chunk, bf16: 40 KB
constexpr int OUTB = 64 * HN * 2;                         // a consumer's staged output: [2 halves][64 rows][64 hidden] bf16, 16 KB
constexpr int SMEM = NST * STAGE + 2 * OUTB + 1024 + 256; // (1024: the 128-byte swizzle's alignment; barriers after)
static_assert((2 * NST + 2) * 8 <= 256, "q90 barriers");
static_assert(SMEM <= 232448, "q90 shared memory");
template<bool TRI,int Lag,bool Vec> __global__ void __launch_bounds__(NTHR,1) fixed17(const __grid_constant__ Params p){
  constexpr int C=512; constexpr bool DOWN=!TRI;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST * STAGE + 2 * OUTB);
  uint64_t* empty = full + NST;
  uint64_t* order = empty + NST;      // [consumer]: its turn at the main loop
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(&order[0], 1); mbar_init(&order[1], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    // the producer: every tile's K chunks through the ring
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      int ph=0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
        #pragma unroll
        for(int k=0;k<4;++k){int s=k;
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect(&full[s], STAGE);
          tma3(st, &p.tm_x, &full[s], k * KC, m0);
          tma3(st + BM * KC, &p.tm_w, &full[s], k * KC, n0);
        }
        ph^=1;
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  __nv_bfloat16* outs = reinterpret_cast<__nv_bfloat16*>(smem + NST * STAGE + cw * OUTB);   // [2][64 rows][64 hidden]
  int mine=0;
  for(int tile=blockIdx.x+gridDim.x*cw;tile<p.num_tiles;tile+=gridDim.x*2){
    const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
    const int rl=w*16+l/4;
    int row=m0+rl;
    float s0=row<p.rows?p.xs[row]:0.f,s1=row+8<p.rows?p.xs[row+8]:0.f;
    float acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0.f;
    fence_regs(acc);    // zeroed before the first wgmma reads them (an accumulator defined by other instructions serialises wgmma: C7515)
    mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
    cf15::fence();
    #pragma unroll
    for(int k=0;k<4;++k){int s=k;
      mbar_wait(full+s,cw);
      const uint32_t a = su32(smem + s * STAGE), b = su32(smem + s * STAGE + BM * KC);
#pragma unroll
      for (int kk = 0; kk < KC / 32; ++kk) mma256(acc, desc(a + kk * 32), desc(b + kk * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if(k>=Lag){cf15::drain<Lag>();if(!t)mbar_arrive(empty+k-Lag);}
    }
    cf15::drain<0>();
    if(!t){
        #pragma unroll
        for(int j=4-Lag;j<4;j++)mbar_arrive(empty+j);
        mbar_arrive(&order[1-cw]);
    }
    ++mine;
    fence_regs(acc);
    if constexpr(TRI){
      #pragma unroll
      for(int j=0;j<32;j++){
        int c=n0+8*j+2*(l&3);
        float2 u=*reinterpret_cast<const float2*>(p.colsum+c);
        float2 v=*reinterpret_cast<const float2*>(p.bias+c);
        acc[4*j]=fmaf(s0*u.x,acc[4*j],v.x);acc[4*j+1]=fmaf(s0*u.y,acc[4*j+1],v.y);
        acc[4*j+2]=fmaf(s1*u.x,acc[4*j+2],v.x);acc[4*j+3]=fmaf(s1*u.y,acc[4*j+3],v.y);
      }
    if(n0<4*C) {
      const int y0=m0+rl, y1=y0+8;
      const int i0=y0/p.np,i1=y1/p.np;
      const float v0=(i0<p.n && y0-i0*p.np<p.n)?1.f:0.f;
      const float v1=(i1<p.n && y1-i1*p.np<p.n)?1.f:0.f;
      unsigned* out32=reinterpret_cast<unsigned*>(outs);
      #pragma unroll
      for(int j=0;j<16;++j){
        const int c=j*4+(l&3), base=c*64+(rl^((c&3)*8));
        // Use the same sigmoid and conversion as triInGemmK, including padded rows.
        const float* x=acc+4*j;
        out32[base]=pack_bf16(x[0]*sigm(x[64])*v0,x[1]*sigm(x[65])*v0);
        out32[c*64+((rl+8)^((c&3)*8))]=pack_bf16(x[2]*sigm(x[66])*v1,x[3]*sigm(x[67])*v1);
      }
      asm volatile("bar.sync %0, 128;" :: "r"(1+cw) : "memory");
      #pragma unroll
      for(int it=0;it<4;++it) {
        const int c=it*16+(t>>3), r=(t&7)*8;
        const unsigned* q=out32+c*64+(r^((c&3)*8));
        uint4 x=*reinterpret_cast<const uint4*>(q);
        uint4 y=*reinterpret_cast<const uint4*>(q+4);
        auto unzip=[](uint4 x,uint4 y,int code) {
          return make_uint4(__byte_perm(x.x,x.y,code),__byte_perm(x.z,x.w,code),
                            __byte_perm(y.x,y.y,code),__byte_perm(y.z,y.w,code));
        };
        const size_t at=size_t(n0/4+c)*p.rows+m0+r;
        *reinterpret_cast<uint4*>(p.a+at)=unzip(x,y,0x5410);
        *reinterpret_cast<uint4*>(p.b+at)=unzip(x,y,0x7632);
      }
      asm volatile("bar.sync %0, 128;" :: "r"(1+cw) : "memory");
    } else {
      // The remaining 512 columns hold the unactivated, row-major output gate.
      if constexpr(Vec){gateStore17(p,outs,acc,m0,n0,t);}
      else {
      half* dst=p.t2+size_t(m0+rl)*C+n0-4*C+2*(l&3);
      #pragma unroll
      for(int j=0;j<32;++j) {
        if(n0-4*C+8*j>=C)continue;
        *reinterpret_cast<half2*>(dst+j*8)=__floats2half2_rn(acc[j*4],acc[j*4+1]);
        *reinterpret_cast<half2*>(dst+8*C+j*8)=__floats2half2_rn(acc[j*4+2],acc[j*4+3]);
      }
      }
    }
    } else {
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int j = 0; j < HN / 8; ++j) {
      const int c = 8 * j + 2 * (l % 4);
      const float2 ca = *reinterpret_cast<const float2*>(p.colsum + n0 + c), cb = *reinterpret_cast<const float2*>(p.colsum + n0 + HN + c);
      const float2 ba = *reinterpret_cast<const float2*>(p.bias + n0 + c), bb = *reinterpret_cast<const float2*>(p.bias + n0 + HN + c);
      float h[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float st = e < 2 ? s0 : s1;
        const float csa = (e & 1) ? ca.y : ca.x, csb = (e & 1) ? cb.y : cb.x, bia = (e & 1) ? ba.y : ba.x, bib = (e & 1) ? bb.y : bb.x;
        const float ya = fmaf(st*csa,acc[4*j+e],bia), yb = fmaf(st*csb,acc[4*(j+16)+e],bib);
        h[e] = ya * sigm(ya) * yb;
      }
      if constexpr(DOWN){
        auto dst=reinterpret_cast<unsigned short*>(outs);
        dst[rl*64+c/2]=cf17::narrow(p.mul*h[0],p.mul*h[1]);
        dst[(rl+8)*64+c/2]=cf17::narrow(p.mul*h[2],p.mul*h[3]);
      }else{
      __nv_bfloat16* half_ = outs + (c / 64) * 64 * 64;
      *reinterpret_cast<uint32_t*>(half_ + rl * 64 + c % 64) = pack_bf16(h[0], h[1]);
      *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + c % 64) = pack_bf16(h[2], h[3]);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN, row = m0;
      tma_store3(&p.tm_o, outs, hcol, row);              // (rows past the end are clipped by the map)
      if constexpr(!DOWN)tma_store3(&p.tm_o, outs + 64 * 64, hcol + 64, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    }
  }
  if(!TRI && t==0)asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
