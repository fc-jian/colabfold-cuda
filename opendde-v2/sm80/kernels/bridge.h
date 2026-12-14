#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
namespace cf15 {
using B16=__nv_bfloat16;
using Reference=void(*)(const half*,const half*,int,void*,int,int,float,bool,int);
// n is the true key/query extent. r0 and nr address a logical stripe of pair rows.
bool attention(const half*,const half*,int,void*,int,int,int,float,bool,bool,bool,
               const char*,bool,Reference,cudaStream_t);
bool scatter(const half*,const half*,B16*,int,int,int,const char*,cudaStream_t);
bool output(const B16*,const float*,const float*,const half*,const half*,B16*,int,int,cudaStream_t);
extern thread_local half* workspace;
extern thread_local int level;
extern thread_local bool usePad;
void setShape(int,int,size_t,size_t);
}
