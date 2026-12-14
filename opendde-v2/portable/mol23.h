#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <cstdio>
namespace mol23 {
inline unsigned ops(){
    static const unsigned value=[](){
        const char* s=std::getenv("MOL23");
        if(!s)return 0u;
        char* end=nullptr;
        unsigned long mask=strtoul(s,&end,10);
        if(!*s || *end || mask>31)std::abort();
        return (unsigned)mask;
    }();
    return value;
}
inline void mark(int c,int op,int dir,int n){
    static thread_local bool seen[4][17][2]={};
    auto& flag=seen[c==256?0:c==320?1:c==448?2:3][op][dir];
    if(!flag){
        std::printf("MOL23 C=%d op=%d tr=%d n=%d\n",c,op,dir,n);
        flag=true;
    }
}
void gate(const half*,half*,half*,int,int,int,cudaStream_t);
void normRows(const float*,half*,size_t,int,int,const float*,const float*,int,bool,cudaStream_t);
bool attention(const half*,const half*,int,__nv_bfloat16*,int,int,int,float,bool,bool,bool,cudaStream_t);
bool attention(const half*,const half*,int,half*,int,int,int,float,bool,bool,bool,cudaStream_t);
}
