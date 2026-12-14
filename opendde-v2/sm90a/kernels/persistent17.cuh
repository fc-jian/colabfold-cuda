#pragma once
namespace q90 {
Q90_DEVI void gateStore17(const Params& p,__nv_bfloat16* outs,const float* acc,int m0,int n0,int t){
    int w=t/32,l=t%32,rl=w*16+l/4;
    unsigned* tile=(unsigned*)outs;
    #pragma unroll
    for(int b=0;b<2;b++){
        #pragma unroll
        for(int j=0;j<16;j++){
            int c=j*4+l%4;
            auto v=acc+64*b+4*j;
            tile[rl*64+(c^((rl&7)*4))]=cf15::pack(__floats2half2_rn(v[0],v[1]));
            tile[(rl+8)*64+(c^((rl&7)*4))]=cf15::pack(__floats2half2_rn(v[2],v[3]));
        }
        __syncwarp();
        #pragma unroll
        for(int j=0;j<8;j++){
            int r=w*16+j*2+l/16,c=(l&15)*4;
            *(uint4*)(p.t2+size_t(m0+r)*512+n0-2048+b*128+c*2)=*(uint4*)(tile+r*64+(c^((r&7)*4)));
        }
        __syncwarp();
    }
}
#include "persistent17.inc"
template<bool Tri,int Lag,bool Vec>
void fixedLaunch(const Params& p,int sm,cudaStream_t s){
    static thread_local bool attr=false;
    if(!attr){
        OK15(cudaFuncSetAttribute(fixed17<Tri,Lag,Vec>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));
        attr=true;
    }
    fixed17<Tri,Lag,Vec><<<std::min(sm,p.num_tiles),NTHR,SMEM,s>>>(p);
}
}
