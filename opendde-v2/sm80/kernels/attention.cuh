#pragma once
#include "bridge.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <type_traits>

#define DEV15 __device__ __forceinline__
namespace cf15 {
using U=uint32_t;
#include "arith.inc"
DEV15 float sigm(float x){return 1.f/(1.f+__expf(-x));}

// Ampere uses cp.async instead of TMA. A pair of rows shares the
// 64-query bias tile. K/V and bias are XOR-swizzled for ldmatrix.
template<int BK,class OT>
__global__ __launch_bounds__(128,3)
void attention80(const half* __restrict__ packed,const half* __restrict__ bias,OT* __restrict__ out,
                 int n,int rows,int ld,float scale,int outRowStride,int outPosStride){
    constexpr int D=32,Wd=512,MT=2,WARPS=2,RR=2,BQ=64,posStride=2048,Pitch=64;
    constexpr bool SPEC=true, NB=false, LF_ACC16=false, ONE=false, GATE_SM=false;
    constexpr int span=RR*64*BK+BQ*Pitch,STAGE=2*span;
    __shared__ __align__(16) half smem[2*span];
    int t=threadIdx.x,lane=t%32,rg=t/64,warp=t/32%2,g=lane/4,tig=lane%4;
    int q0=blockIdx.x*BQ,h=blockIdx.z,rl=blockIdx.y*RR+rg;
    bool live=rl<rows;
    const half* base=packed+size_t(live?rl:0)*n*posStride+h*D;
    const half* bh=bias+h*n*ld;
    const float* qBias=nullptr;
    auto issue=[&](int tile){
        half* p=smem+(tile&1)*span;
        half* k=p+rg*64*BK;
        #pragma unroll
        for(int i=0;i<BK/16;++i){
            int r=i*16+(t%64)/4,c=t%4*8,j=tile*BK+r;
            int at=fa2Kv<32>(r,c);
            auto src=base+(j<n?j:0)*posStride+Wd+c;
            cpAsync16(k+at,src,j<n);
            cpAsync16(k+BK*32+at,src+Wd,j<n);
        }
        // The caller physically pads every bias row up to BK with -inf.
        #pragma unroll
        for(int i=0;i<BK/16;++i){
            int u=t+128*i,r=u/(BK/8),c=(u%(BK/8))*8;
            bool valid=q0+r<n;
            cpAsync16(p+RR*64*BK+r*Pitch+(c^((r&7)*8)),
                      valid?bh+(q0+r)*ld+tile*BK+c:bh,valid);
        }
        cpCommit();
    };
    issue(0);
    #include "query.inc"
    half2 bound[MT]={};
    for(int tile=0;tile<tiles;tile++){
        int s=tile&1;
        cpWait<0>();
        __syncthreads();
        if(tile+1<tiles)issue(tile+1);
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
      #include "vote.inc"
    }
    #include "store.inc"
}
