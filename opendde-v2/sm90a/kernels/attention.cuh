#pragma once
#include "mma.cuh"
#include <type_traits>

namespace cf15 {
#include "arith.inc"
DEV15 float sigm(float x){return 1.f/(1.f+__expf(-x));}

// Keep v7's 32 queries per warp, key width, speculative vote and FP32
// normalization. Only transport, CTA shape and the cross-warp reuse change.
template<int BK,int WARPS,int RR,int Depth,bool WS,int Pad,int Pitch,class OT>
__global__ __launch_bounds__(32*(WARPS*RR+WS), (Pad==5?5:(Pad==3?4:(Pad==6?3:(WARPS*RR+WS>4 ? 2 : 3)))))
void tiled(const __grid_constant__ CUtensorMap mx16,
           const __grid_constant__ CUtensorMap mb16,const half* __restrict__ packed,
           OT* __restrict__ out,int n,int rows,float scale,int outRowStride,int outPosStride){
  constexpr int D=32,Wd=512,MT=2,BQ=WARPS*32,posStride=2048;
  constexpr bool SPEC=true,NB=false,HALFACC=false,LF_ACC16=false,ONE=false,GATE_SM=false;
  constexpr int span=RR*64*BK+BQ*Pitch, STAGE=2*span;
  static_assert(span%512==0 && Depth>=2);
  extern __shared__ unsigned char buf16[];
  half* smem=reinterpret_cast<half*>((uintptr_t(buf16)+1023)&~uintptr_t(1023));
  L* full=reinterpret_cast<L*>(smem+span*Depth);
  int t=threadIdx.x,lane=t%32,rg=t/(32*WARPS),warp=(t/32)%WARPS,g=lane/4,tig=lane%4;
  int q0=blockIdx.x*BQ,h=blockIdx.z,rl=blockIdx.y*RR+rg;
  if constexpr(Pad==4){q0=blockIdx.z*BQ;h=blockIdx.x;}
  bool live=rl<rows;
  const half* base=packed+size_t(live?rl:0)*n*posStride+h*D;
  const float* qBias=nullptr;
  auto issue=[&](int i){
    int s=i%Depth;
    half* p=smem+s*span;
    expect(full+s,STAGE);
    #pragma unroll
    for(int r=0;r<RR;r++){
      fetch(p+(r*2)*BK*D,&mx16,full+s,512+h*D,i*BK,blockIdx.y*RR+r);
      fetch(p+(r*2+1)*BK*D,&mx16,full+s,1024+h*D,i*BK,blockIdx.y*RR+r);
    }
    fetch(p+RR*64*BK,&mb16,full+s,i*BK,q0,h);
  };
  L* empty=full+Depth;
  if(!t){
    #pragma unroll
    for(int s=0;s<Depth;s++){
      init(full+s,1);
      if constexpr(WS)init(empty+s,32*WARPS*RR);
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if constexpr(!WS){
      #pragma unroll
      for(int i=0;i<Depth-1;i++)if(i*BK<n)issue(i);
    }
  }
  __syncthreads();
  if constexpr(WS){
    if(t>=32*WARPS*RR){
      if(t==32*WARPS*RR){
        for(int i=0;i*BK<n;++i){
          if(i>=Depth)wait(empty+i%Depth,((i/Depth)-1)&1);
          issue(i);
        }
      }
      return;
    }
  }
  #include "query.inc"
  half2 bound[MT]={};
  for(int tile=0;tile<tiles;tile++){
    int s=tile%Depth;
    wait(full+s,(tile/Depth)&1);
    // The next producer reuses only the stage all readers just left.
    if constexpr(!WS){
      __syncthreads();
      if(!t && tile+Depth-1<tiles)issue(tile+Depth-1);
    }
    if(warpLive){
      const half* K=smem+span*s+rg*64*BK;
      const half* V=K+32*BK;
      const half* B=smem+span*s+RR*64*BK;
      U sh[MT][BK/8][2];
      #pragma unroll
      for(int mt=0;mt<MT;mt++){
        int r=warp*32+mt*16+(lane&15);
        #pragma unroll
        for(int nt=0;nt<BK/8;nt+=2){
          int col=nt*8+(lane>>4)*8;
          if constexpr(Pitch==64)col^=(r&7)*8;
          U v[4];
          ldsm4(v,B+r*Pitch+col);
          sh[mt][nt][0]=v[0];sh[mt][nt][1]=v[1];
          sh[mt][nt+1][0]=v[2];sh[mt][nt+1][1]=v[3];
        }
      }
      // Each imported body has one trailing brace.
      if constexpr(Pad>=2){
        #include "vote.inc"
      else if constexpr(Pad){
        #include "padded.inc"
      else {
        #include "reduce.inc"
    }
    if constexpr(WS)release(empty+s);
  }
  #include "store.inc"

template<int K,int W,int R,int S,bool WS,int Pad,int Pitch,class OT>
void tileLaunch(const CUtensorMap& xmap,const CUtensorMap& bmap,const half* x,OT* y,int n,int nr,
                float scale,bool flip,cudaStream_t stream){
  constexpr int bytes=2*(R*64*K+W*32*Pitch)*S+1024+S*16;
  static thread_local bool attr=false;
  if(!attr){
    OK15(cudaFuncSetAttribute(tiled<K,W,R,S,WS,Pad,Pitch,OT>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    attr=true;
  }
  dim3 grid((n+32*W-1)/(32*W),(nr+R-1)/R,16);
  if constexpr(Pad==4)std::swap(grid.x,grid.z);
  tiled<K,W,R,S,WS,Pad,Pitch,OT><<<grid,32*(W*R+WS),bytes,stream>>>(xmap,bmap,x,y,n,nr,scale,flip?512:512*n,flip?512*n:512);
}

inline CUtensorMap biasMap(const half* b,int n,int ld,int bk,int bq){
  cuuint64_t dims[]={cuuint64_t(ld),cuuint64_t(n),16};
  cuuint64_t stride[]={cuuint64_t(2*ld),cuuint64_t(2*ld)*n};
  cuuint32_t box[]={cuuint32_t(bk),cuuint32_t(bq),1},one[]={1,1,1};
  CUtensorMap m;
  OK15(cuTensorMapEncodeTiled(&m,CU_TENSOR_MAP_DATA_TYPE_FLOAT16,3,const_cast<half*>(b),dims,stride,box,one,
       CU_TENSOR_MAP_INTERLEAVE_NONE,bk==64?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_NONE,
       CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}
}
