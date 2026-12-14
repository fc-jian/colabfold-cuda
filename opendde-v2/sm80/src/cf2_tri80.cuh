// Reuse the exact 3-stage mma.sync main loop. Fold the two interleaved channel
// planes into one 32-bit shared store and separate with prmt before vector stores.
// This specialization is valid for unmasked input and an 8-aligned padded plane only.
#pragma once
namespace tri80 {
__global__ void __launch_bounds__(128) tri80K(const half* __restrict__ x,const half* __restrict__ w,
    __nv_bfloat16* __restrict__ a,__nv_bfloat16* __restrict__ b,half* __restrict__ gate,int n,int np) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem[];
  const int t=blockIdx.x,r0=blockIdx.y*128,warp=threadIdx.x/32,lane=threadIdx.x%32;
  const int base=r0+(warp&1)*64,group=lane>>2,sub=lane&3,col=(warp>>1)*16;
  int rows=np*np;
  float acc[4][8][4]={};
  tgMain<512>(x,w+size_t(t)*512*128,r0,rows,smem,acc);
  __syncthreads();
  if(base>=rows)return; // whole warp, pp is always a multiple of 64
  if(t<16){
    unsigned* tmp=reinterpret_cast<unsigned*>(smem)+warp*1024;
    #pragma unroll
    for(int i=0;i<4;++i){
      #pragma unroll
      for(int h=0;h<2;++h){
        const int r=16*i+8*h+group;
        const unsigned q=base+r,ii=q/(unsigned)np;
        bool valid=(n==np || (ii<n && q-ii*np<n));
        #pragma unroll
        for(int j=0;j<4;++j){
          const int c=j*4+sub;
          const float* p=&acc[i][j][2*h],*g=&acc[i][j+4][2*h];
          float u=p[0]*sigmH(g[0]),v=p[1]*sigmH(g[1]);
          unsigned z;
          asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(z):"f"(v),"f"(u));
          tmp[c*64+(r^((c&3)*8))]=valid?z:0u;
        }
      }
    }
    __syncwarp();
    #pragma unroll
    for(int i=0;i<4;++i){
      int c=i*4+group/2,r=(lane&7)*8;
      const unsigned* p=tmp+c*64+(r^((c&3)*8));
      uint4 v=*reinterpret_cast<const uint4*>(p),z=*reinterpret_cast<const uint4*>(p+4);
      auto unpack=[](uint4 x,uint4 y,int code){
        return make_uint4(__byte_perm(x.x,x.y,code),__byte_perm(x.z,x.w,code),
                          __byte_perm(y.x,y.y,code),__byte_perm(y.z,y.w,code));
      };
      int offset=(t*32+col+c)*rows+base+r;
      *reinterpret_cast<uint4*>(a+offset)=unpack(v,z,0x5410);
      *reinterpret_cast<uint4*>(b+offset)=unpack(v,z,0x7632);
    }
  } else {
    // Turn eight partial 16-byte transactions per row into four contiguous 32-byte sectors.
    half2* tmp=reinterpret_cast<half2*>(smem)+warp*2048;
    #pragma unroll
    for(int i=0;i<4;++i) {
      #pragma unroll
      for(int j=0;j<8;++j) {
        const float* z=acc[i][j];
        int row=16*i+group, c=j*4+sub;
        tmp[row*32+(c^(group*4))]=__floats2half2_rn(z[0],z[1]);
        tmp[(row+8)*32+(c^(group*4))]=__floats2half2_rn(z[2],z[3]);
      }
    }
    __syncwarp();
    #pragma unroll
    for(int i=0;i<16;++i){
      int r=i*4+lane/8, c=lane%8;
      *reinterpret_cast<uint4*>(gate+(base+r)*512+(t-16)*128+col*4+c*8)=
        *reinterpret_cast<const uint4*>(tmp+r*32+(c^(r&7))*4);
    }
  }
#endif
}
} // tri80
