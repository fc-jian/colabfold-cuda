// Ampere W8A8 projection. Each CTA consumes one 128x128 output tile. K is
// contiguous in both packed operands. All reductions below are signed INT32.
#pragma once
namespace cf7 {
using B=__nv_bfloat16;
using S=signed char;
constexpr int stageBytes=2*128*64, smemBytes=3*stageBytes;
__device__ __forceinline__ void dot(int* d,const unsigned* a,unsigned b0,unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
     : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
     : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ __forceinline__ unsigned bf2(float x,float y){
  unsigned z;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(z):"f"(y),"f"(x));
  return z;
}
__device__ __forceinline__ int addr(int r,int k){
  return 64*r+(k^(((r>>1)&3)*16));
}
// Both dimensions are 64-aligned. K=448 needs no padding. The last
// 64 columns of the 448-wide output gate are zero-filled in the weight buffer.
template<int K,bool Tri>
__global__ void __launch_bounds__(128) gemm(const S* __restrict__ x,const S* __restrict__ w,
    const float* __restrict__ xs,const float2* __restrict__ wb,B* __restrict__ a,
    B* __restrict__ b,half* __restrict__ gate,int rows,int n,int np) {
  extern __shared__ __align__(16) unsigned char shared[];
  const int tile=blockIdx.x, r0=blockIdx.y*128, tid=threadIdx.x;
  const int warp=tid>>5,lane=tid&31,group=lane>>2,sub=lane&3;
  const int m=(warp&1)*64, o=tile*128+(warp>>1)*64;
  const int d=addr(tid>>2,(tid&3)*16);
  const int la=addr(m+(lane&15),(lane>>4)*16);
  const int lb=addr((warp>>1)*64+(lane&15),(lane>>4)*16);
  constexpr int tiles=K/64;
  const S* px[4];
  bool live[4];
  #pragma unroll
  for(int i=0;i<4;++i){
    int row=r0+32*i+(tid>>2);
    live[i]=row<rows;
    px[i]=x+(live[i]?row:0)*K+(tid&3)*16;
  }
  const S* pw=w+(tile*128+(tid>>2))*K+(tid&3)*16;
  auto issue=[&](int k){
    if(k<tiles){
      auto* p=shared+(k%3)*stageBytes+d;
      #pragma unroll
      for(int i=0;i<4;++i){
        cpAsync16(p+i*2048,px[i]+k*64,live[i]);
        cpAsync16(p+8192+i*2048,pw+i*32*K+k*64,true);
      }
    }
    cpCommit();
  };
  unsigned aa[2][4][4],bb[2][4][4];
  int acc[4][8][4]={};
  auto load=[&](int buf,int k,int h){
    auto* p=shared+(k%3)*stageBytes;
    #pragma unroll
    for(int i=0;i<4;++i){
      ldsm4(aa[buf][i],p+(la^(32*h))+i*1024);
      ldsm4(bb[buf][i],p+8192+(lb^(32*h))+i*1024);
    }
  };
  auto compute=[&](int buf){
    #pragma unroll
    for(int i=0;i<4;++i){
      #pragma unroll
      for(int j=0;j<4;++j){
        const auto* z=bb[buf][j];
        dot(acc[i][2*j],aa[buf][i],z[0],z[2]);
        dot(acc[i][2*j+1],aa[buf][i],z[1],z[3]);
      }
    }
  };
  issue(0);issue(1);cpWait<1>();__syncthreads();issue(2);load(0,0,0);
  #pragma unroll
  for(int k=0;k<tiles;++k){
    load(1,k,1);
    compute(0);
    if(k+1<tiles){
      cpWait<1>();__syncthreads();issue(k+3);load(0,k+1,0);
    }
    compute(1);
  }
  cpWait<0>();
  __syncthreads();
  const int base=r0+m;
  if(base>=rows)return;
  unsigned* tmp=reinterpret_cast<unsigned*>(shared)+warp*2048;
  const int col=o+2*sub;
  // Last gate: row-major FP16. No activation, no read from a padded column.
  if constexpr(Tri){
    if(o>=4*K){
      if(o>=5*K)return;
      #pragma unroll
      for(int j=0;j<8;++j){
        float2 s=wb[col+8*j],t=wb[col+8*j+1];
        #pragma unroll
        for(int i=0;i<4;++i){
          #pragma unroll
          for(int h=0;h<2;++h){
            const int row=base+16*i+8*h+group;
            int* v=acc[i][j]+2*h;
            *reinterpret_cast<half2*>(gate+row*K+col+8*j-4*K)=__floats2half2_rn(
              fmaf(float(v[0]),xs[row]*s.x,s.y),fmaf(float(v[1]),xs[row]*t.x,t.y));
          }
        }
      }
      return;
    }
  }
  float sr[8];
  #pragma unroll
  for(int l=0;l<8;++l){
    int row=base+8*l+group;
    sr[l]=row<rows?xs[row]:0.f;
  }
  // Each warp owns 32 values and their 32 gates. A negative scale marks
  // a padded triangle row. Mask after the affine correction.
  #pragma unroll
  for(int j=0;j<4;++j){
    const int c=j*4+sub;
    const float2 u=wb[col+8*j],v=wb[col+8*j+1],g=wb[col+8*j+32],h=wb[col+8*j+33];
    #pragma unroll
    for(int i=0;i<4;++i){
      #pragma unroll
      for(int q=0;q<2;++q){
        float s=sr[2*i+q];
        const int r=16*i+8*q+group;
        const int *f=acc[i][j]+2*q,*z=acc[i][j+4]+2*q;
        float x0=fmaf(float(f[0]),s*u.x,u.y),x1=fmaf(float(f[1]),s*v.x,v.y);
        float y0=fmaf(float(z[0]),s*g.x,g.y),y1=fmaf(float(z[1]),s*h.x,h.y);
        if constexpr(Tri)tmp[c*64+(r^((c&3)*8))]=s<0?0:bf2(x0*sigmH(y0),x1*sigmH(y1));
        else tmp[r*16+(c^((r&3)*4))]=bf2(x0*sigmH(x0)*y0,x1*sigmH(x1)*y1);
      }
    }
  }
  __syncwarp();
  if constexpr(Tri){
    #pragma unroll
    for(int it=0;it<4;++it){
      int c=it*4+(lane>>3),r=(lane&7)*8;
      auto* p=tmp+c*64+(r^((c&3)*8));
      uint4 v=*reinterpret_cast<uint4*>(p),z=*reinterpret_cast<uint4*>(p+4);
      auto split=[](uint4 x,uint4 y,int pat){
        return make_uint4(__byte_perm(x.x,x.y,pat),__byte_perm(x.z,x.w,pat),
                          __byte_perm(y.x,y.y,pat),__byte_perm(y.z,y.w,pat));
      };
      const size_t dst=size_t(o/4+c)*rows+base+r;
      *reinterpret_cast<uint4*>(a+dst)=split(v,z,0x5410);
      *reinterpret_cast<uint4*>(b+dst)=split(v,z,0x7632);
    }
  }else{
    #pragma unroll
    for(int it=0;it<8;++it){
      int r=it*8+(lane>>2),c=lane&3;
      if(base+r<rows)*reinterpret_cast<uint4*>(a+size_t(base+r)*gridDim.x*64+o/2+c*8)=
          *reinterpret_cast<uint4*>(tmp+r*16+(c^(r&3))*4);
    }
  }
}
} // namespace cf7
