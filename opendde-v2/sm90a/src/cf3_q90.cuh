#include "cf3_fp8.cuh"
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include "flash_tc5.cuh"   // tc5a::map3

namespace q90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_Q90 1
#else
#define LF_Q90 0
#endif
constexpr int BM = 64, BN = 256, HN = BN / 2, KC = 128, NST = 4, NTHR = 384;
constexpr int STAGE = (BM + BN) * KC;                 // a pair chunk and a weight chunk, bf16: 40 KB
constexpr int OUTB = 64 * HN * 2;                         // a consumer's staged output: [2 halves][64 rows][64 hidden] bf16, 16 KB
constexpr int SMEM = NST * STAGE + 2 * OUTB + 1024 + 256; // (1024: the 128-byte swizzle's alignment; barriers after)
static_assert((2 * NST + 2) * 8 <= 256, "q90 barriers");
static_assert(SMEM <= 232448, "q90 shared memory");

struct Params {
  CUtensorMap tm_x;          // the pair bf16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, SW128
  CUtensorMap tm_o;          // the gated rows bf16 [rows][I]: dims {I, rows, 1}, box {64, 64, 1}, no swizzle
  CUtensorMap tm_w;          // gamma W1 bf16 [2I][C] (tiles of 128 a columns then their 128 b): dims {C, 2I, 1}, box {64, 256, 1}, SW128
  const float* xs; float mul; int n,np; __nv_bfloat16 *a,*b; half *t2;       // [rows] (mean, rstd)
  const float* colsum;       // [2I] sum_k (gamma W1)[k][n], of the bf16 values the GEMM reads
  const float* bias;         // [2I] beta W1
  __nv_bfloat16* out;        // [rows][I]
  long long rows; int I, kc, tiles_n, num_tiles;
};

#define Q90_DEVI __device__ __forceinline__
#if LF_Q90
Q90_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
Q90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su32(b)), "r"(c) : "memory"); }
Q90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su32(b)) : "memory"); }
Q90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su32(b)), "r"(bytes) : "memory");
}
Q90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su32(b)), "r"(phase) : "memory");
}
Q90_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su32(dst)), "l"(m), "r"(su32(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
Q90_DEVI uint64_t desc(uint32_t a) {   // K-major, 128-byte swizzle: rows of 128 B, 8-row groups 1024 B apart
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
Q90_DEVI void fence_regs(float (&a)[128]) {
#pragma unroll
  for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
Q90_DEVI float sigm(float g) { float t; asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * g)); return fmaf(0.5f, t, 0.5f); }
Q90_DEVI uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// D[64x256 f32] += A[64x16 bf16] B[16x256 bf16], both from shared memory descriptors
Q90_DEVI void mma256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
    "{\nwgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(da), "l"(db));
}
Q90_DEVI void tma_store3(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(su32(src)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
#endif

template<bool TRI,bool DOWN,int C> __global__ void __launch_bounds__(NTHR, 1) q90K(const __grid_constant__ Params p) {
#if LF_Q90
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
      int s = 0; uint32_t ph = 0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
        for (int k = 0; k < p.kc; ++k) {
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect(&full[s], STAGE);
          tma3(st, &p.tm_x, &full[s], k * KC, m0);
          tma3(st + BM * KC, &p.tm_w, &full[s], k * KC, n0);
          if (++s == NST) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  __nv_bfloat16* outs = reinterpret_cast<__nv_bfloat16*>(smem + NST * STAGE + cw * OUTB);   // [2][64 rows][64 hidden]
  // ping-pong: consumer c takes the CTA's tiles c, c + 2, ..., and their main loops take turns (order[]), so the ring is read in its
  // own order - a wait is never more than a phase ahead - while one consumer's epilogue runs under the other's main loop
  uint32_t tl = 0, mine = 0;
  for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x, ++tl) {
    if ((int)(tl & 1) != cw) continue;
    const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
    float acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0.f;
    fence_regs(acc);    // zeroed before the first wgmma reads them (an accumulator defined by other instructions serialises wgmma: C7515)
    mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
    int prev = -1;
    for (int k = 0; k < p.kc; ++k) {
      const uint32_t seq = tl * p.kc + k, s = seq % NST;
      mbar_wait(&full[s], (seq / NST) & 1);
      const uint32_t a = su32(smem + s * STAGE), b = su32(smem + s * STAGE + BM * KC);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < KC / 32; ++kk) mma256(acc, desc(a + kk * 32), desc(b + kk * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      // one group in flight: the previous chunk's MMAs are done, so its stage goes back to the producer
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (prev >= 0 && t == 0) mbar_arrive(&empty[prev]);
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&order[1 - cw]); }
    ++mine;
    fence_regs(acc);
    const int rl=w*16+l/4;
    int row=m0+rl;
    float s0=row<p.rows?p.xs[row]:0.f,s1=row+8<p.rows?p.xs[row+8]:0.f;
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
        out32[base]=pack_bf16(x[0]*sigmH(x[64])*v0,x[1]*sigmH(x[65])*v0);
        out32[c*64+((rl+8)^((c&3)*8))]=pack_bf16(x[2]*sigmH(x[66])*v1,x[3]*sigmH(x[67])*v1);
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
      half* dst=p.t2+size_t(m0+rl)*C+n0-4*C+2*(l&3);
      #pragma unroll
      for(int j=0;j<32;++j) {
        if(n0-4*C+8*j>=C)continue;
        *reinterpret_cast<half2*>(dst+j*8)=__floats2half2_rn(acc[j*4],acc[j*4+1]);
        *reinterpret_cast<half2*>(dst+8*C+j*8)=__floats2half2_rn(acc[j*4+2],acc[j*4+3]);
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
        dst[rl*64+c/2]=cf3::fp8x2(p.mul*h[0],p.mul*h[1]);
        dst[(rl+8)*64+c/2]=cf3::fp8x2(p.mul*h[2],p.mul*h[3]);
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
#endif
}
#include "cf3_launch.cuh"
