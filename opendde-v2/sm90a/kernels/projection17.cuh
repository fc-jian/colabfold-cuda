#pragma once
#include "mma.cuh"
#include "mma17.inc"
#include <type_traits>
namespace cf17 {
using cf15::B16;
using cf15::L;
using cf15::U;

DEV15 unsigned short narrow(float x,float y){
  unsigned short t;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(t):"f"(y),"f"(x));
  return t;
}

// Two independent sets of 64 pair positions share each 256-column
// weight tile. A single producer warp serves both consumer warp groups.
// Each K slice is 128 bytes per row irrespective of FP16 or FP8.
template<int Stages,int Groups> __host__ __device__ constexpr int storage(){
  return Stages*(Groups*64+256)*128+Groups*16384+1024+128;
}

template<Kind Op,int Stages,int Groups,int Delay,bool Bulk,class Param>
__global__ __launch_bounds__(32+128*Groups,1)
void coop(const __grid_constant__ Param p){
  constexpr bool fp8=Op!=TRI16;
  constexpr int KC=fp8?128:64,Steps=512/KC,Step=(Groups*64+256)*128;
  static_assert(Delay<Stages && storage<Stages,Groups>()<=232448);
  extern __shared__ unsigned char raw17[];
  auto sm=(unsigned char*)((uintptr_t(raw17)+1023)&~uintptr_t(1023));
  L* done=(L*)(sm+Stages*Step+Groups*16384);
  L* free=done+Stages;
  const int id=threadIdx.x,group=id/128,t=id%128,w=t/32,l=t%32;
  const int m=blockIdx.y*Groups*64,n0=blockIdx.x*256;
  if(!id){
    #pragma unroll
    for(int i=0;i<Stages;++i){cf15::init(done+i,1);cf15::init(free+i,Groups);}
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
  }
  __syncthreads();
  if(group==Groups){
    if(!t){
      #pragma unroll
      for(int k=0;k<Steps;k++){
        int s=k%Stages;
        if(k>=Stages)cf15::wait(free+s,((k/Stages)-1)&1);
        unsigned char* st=sm+s*Step;
        cf15::expect(done+s,Step);
        #pragma unroll
        for(int r=0;r<Groups;r++)cf15::fetch(st+8192*r,&p.tm_x,done+s,k*KC,m+r*64,0);
        cf15::fetch(st+8192*Groups,&p.tm_w,done+s,k*KC,n0,0);
      }
    }
    return;
  }
  float acc[128]={};
  q90::fence_regs(acc);
  cf15::fence();
  #pragma unroll
  for(int k=0;k<Steps;k++){
    int s=k%Stages;
    cf15::wait(done+s,(k/Stages)&1);
    auto a=cf15::addr(sm+s*Step+8192*group);
    auto b=cf15::addr(sm+s*Step+8192*Groups);
    #pragma unroll
    for(int j=0;j<4;++j){
      if constexpr(fp8)q90::mma256(acc,q90::desc(a+j*32),q90::desc(b+j*32));
      else tri90::mma256(acc,q90::desc(a+j*32),q90::desc(b+j*32));
    }
    cf15::commit();
    if(k>=Delay){
      cf15::drain<Delay>();
      if(!t)cf15::release(free+(k-Delay)%Stages);
    }
  }
  cf15::drain<0>();
  q90::fence_regs(acc);
  int m0=m+group*64;
  if(m0>=p.rows)return;
  int rl=w*16+l/4,row=m0+rl;
  float s0=0.f,s1=0.f;
  if constexpr(fp8){
    if(row<p.rows)s0=p.xs[row];
    if(row+8<p.rows)s1=p.xs[row+8];
  }
  U* stage=(U*)(sm+Stages*Step+group*16384);
  if constexpr(Op==GLU8){
    auto dst=(unsigned short*)stage;
    #pragma unroll
    for(int j=0;j<16;j++){
      int c=n0+8*j+2*(l&3);
      float2 a=*(const float2*)(p.colsum+c),b=*(const float2*)(p.colsum+c+128);
      float2 va=*(const float2*)(p.bias+c),vb=*(const float2*)(p.bias+c+128);
      float z[4];
      #pragma unroll
      for(int e=0;e<4;e++){
        float r=e<2?s0:s1;
        float x=fmaf(r*((e&1)?a.y:a.x),acc[4*j+e],(e&1)?va.y:va.x);
        float y=fmaf(r*((e&1)?b.y:b.x),acc[4*j+64+e],(e&1)?vb.y:vb.x);
        z[e]=p.mul*(x*q90::sigm(x)*y);
      }
      dst[rl*64+(c-n0)/2]=narrow(z[0],z[1]);
      dst[(rl+8)*64+(c-n0)/2]=narrow(z[2],z[3]);
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    asm volatile("bar.sync %0,128;"::"r"(group+1):"memory");
    if(!t){
      q90::tma_store3(&p.tm_o,dst,n0/2,m0);
      asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;":::"memory");
    }
    return;
  }
  if constexpr(fp8){
    #pragma unroll
    for(int j=0;j<32;++j){
      int c=n0+8*j+2*(l&3);
      float2 a=*(const float2*)(p.colsum+c),v=*(const float2*)(p.bias+c);
      acc[j*4]=fmaf(s0*a.x,acc[j*4],v.x);acc[j*4+1]=fmaf(s0*a.y,acc[j*4+1],v.y);
      acc[j*4+2]=fmaf(s1*a.x,acc[j*4+2],v.x);acc[j*4+3]=fmaf(s1*a.y,acc[j*4+3],v.y);
    }
  }
  if(n0<2048){
    float r0=(row/p.np<p.n && row%p.np<p.n)?1.f:0.f;
    float r1=((row+8)/p.np<p.n && (row+8)%p.np<p.n)?1.f:0.f;
    #pragma unroll
    for(int j=0;j<16;++j){
      int c=j*4+(l&3);
      auto a=acc+j*4;
      stage[c*64+(rl^((c&3)*8))]=q90::pack_bf16(a[0]*q90::sigm(a[64])*r0,a[1]*q90::sigm(a[65])*r0);
      stage[c*64+((rl+8)^((c&3)*8))]=q90::pack_bf16(a[2]*q90::sigm(a[66])*r1,a[3]*q90::sigm(a[67])*r1);
    }
    asm volatile("bar.sync %0,128;"::"r"(group+1):"memory");
    #pragma unroll
    for(int i=0;i<4;i++){
      const int c=i*16+t/8,r=(t&7)*8;
      U* q=stage+c*64+(r^((c&3)*8));
      uint4 x=*(uint4*)q,y=*(uint4*)(q+4);
      auto unzip=[](uint4 x,uint4 y,int p){
        return make_uint4(__byte_perm(x.x,x.y,p),__byte_perm(x.z,x.w,p),__byte_perm(y.x,y.y,p),__byte_perm(y.z,y.w,p));
      };
      size_t at=size_t(n0/4+c)*p.rows+m0+r;
      *(uint4*)(p.a+at)=unzip(x,y,0x5410);
      *(uint4*)(p.b+at)=unzip(x,y,0x7632);
    }
  } else {
    // Warp-private transpose shortens the final store from 32 pairs
    // of 4-byte stores to sixteen aligned vector stores per thread.
    #pragma unroll
    for(int b=0;b<2;b++){
      #pragma unroll
      for(int j=0;j<16;j++){
        int c=j*4+(l&3);
        auto a=acc+64*b+4*j;
        auto d=(half2*)(p.t2+size_t(row)*512+n0-2048+b*128);
        half2 lo=__floats2half2_rn(a[0],a[1]),hi=__floats2half2_rn(a[2],a[3]);
        if constexpr(Bulk){
          stage[rl*64+(c^((rl&7)*4))]=cf15::pack(lo);
          stage[(rl+8)*64+(c^((rl&7)*4))]=cf15::pack(hi);
        }else{d[c]=lo;d[8*256+c]=hi;}
      }
      if constexpr(Bulk){
        __syncwarp();
        #pragma unroll
        for(int j=0;j<8;j++){
          int r=w*16+j*2+l/16,c=(l&15)*4;
          *(uint4*)(p.t2+size_t(m0+r)*512+n0-2048+b*128+c*2)=*(uint4*)(stage+r*64+(c^((r&7)*4)));
        }
        __syncwarp();
      }
    }
  }
}
template<Kind Op,int Stages,int Groups,int Delay,bool Bulk,class P>
void enqueue(const P& p,cudaStream_t stream){
  constexpr int bytes=storage<Stages,Groups>();
  static thread_local bool set=false;
  if(!set){
    OK15(cudaFuncSetAttribute(coop<Op,Stages,Groups,Delay,Bulk,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    set=true;
  }
  dim3 grid(p.tiles_n,(p.rows+64*Groups-1)/(64*Groups));
  coop<Op,Stages,Groups,Delay,Bulk,P><<<grid,32+128*Groups,bytes,stream>>>(p);
}
}
