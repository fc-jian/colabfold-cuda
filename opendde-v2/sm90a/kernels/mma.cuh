#pragma once
#include "bridge.h"
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <map>
#include <string>
namespace cf15 {
#define DEV15 __device__ __forceinline__
#define OK15(x) do {auto ec15=(x); if(ec15!=0){fprintf(stderr,"CF15 %s line %d code %d\n",#x,__LINE__,(int)ec15); abort();}}while(0)
using U=uint32_t;
using L=uint64_t;
DEV15 U addr(const void* x){return __cvta_generic_to_shared(x);}
DEV15 void init(L* p,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(addr(p)),"r"(n):"memory");}
DEV15 void wait(L* p,int parity){
    U ready;
    do {asm volatile("{.reg .pred r; mbarrier.try_wait.parity.shared::cta.b64 r,[%1],%2; selp.u32 %0,1,0,r;}"
         :"=r"(ready):"r"(addr(p)),"r"(parity):"memory");}while(!ready);
}
DEV15 void release(L* p){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(addr(p)):"memory");}
DEV15 void expect(L* p,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(addr(p)),"r"(bytes):"memory");}
DEV15 void fetch(void* s,const CUtensorMap* m,L* bar,int x,int y,int z){
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%3,%4,%5}],[%2];"
        ::"r"(addr(s)),"l"(m),"r"(addr(bar)),"r"(x),"r"(y),"r"(z):"memory");
}
inline CUtensorMap map3(const void* p,int x,int y,int z,int sx,int bx,int by){
    cuuint64_t dims[]={cuuint64_t(x),cuuint64_t(y),cuuint64_t(z)};
    cuuint64_t strides[]={cuuint64_t(2*sx),cuuint64_t(2*sx)*y};
    cuuint32_t box[]={cuuint32_t(bx),cuuint32_t(by),1},ones[]={1,1,1};
    CUtensorMap m;
    OK15(cuTensorMapEncodeTiled(&m,CU_TENSOR_MAP_DATA_TYPE_FLOAT16,3,const_cast<void*>(p),dims,strides,box,ones,
         CU_TENSOR_MAP_INTERLEAVE_NONE,bx==64?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_64B,
         CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return m;
}
DEV15 L desc(const void* p,int width){
    return L(addr(p)>>4) | (1ull<<16) | (L(width)<<32) | ((width==32?2ull:1ull)<<62);
}
DEV15 void fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}
DEV15 void commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}
template<int N> DEV15 void drain(){asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(N):"memory");}
DEV15 U pack(half2 x){return reinterpret_cast<U&>(x);}
DEV15 half2 unpack(U x){return reinterpret_cast<half2&>(x);}
DEV15 U ex2(U v){U out;asm("ex2.approx.f16x2 %0, %1;":"=r"(out):"r"(v));return out;}
DEV15 void sum16(float& x,float& y,U* a){
    float t,u;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,0f00000000,%2,0f00000000};"
        :"+f"(x),"=f"(t),"+f"(y),"=f"(u):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(0x3c003c00u),"r"(0x3c003c00u));
}
#define CF15_LIST16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define CF15_REGS(T,x) T(x[0]),T(x[1]),T(x[2]),T(x[3]),T(x[4]),T(x[5]),T(x[6]),T(x[7]),T(x[8]),T(x[9]),T(x[10]),T(x[11]),T(x[12]),T(x[13]),T(x[14]),T(x[15])
DEV15 void qkmma(U* x,const U* q,L k) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 " CF15_LIST16 ",{%16,%17,%18,%19},%20,1,1,1,0;"
        :CF15_REGS("+r",x):"r"(q[0]),"r"(q[1]),"r"(q[2]),"r"(q[3]),"l"(k):"memory");
}
DEV15 void pvmma(float* x,const U* p,L v){
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 " CF15_LIST16 ",{%16,%17,%18,%19},%20,1,1,1,1;"
        :CF15_REGS("+f",x):"r"(p[0]),"r"(p[1]),"r"(p[2]),"r"(p[3]),"l"(v):"memory");
}
DEV15 void guard(U* a){asm volatile("" : CF15_REGS("+r",a)::"memory");}
DEV15 void guard(float* a){asm volatile("" : CF15_REGS("+f",a)::"memory");}
}
