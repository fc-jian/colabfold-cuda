#include "mol23.h"
#include <type_traits>
#include "width.cuh"
namespace mol23 {
using B16=__nv_bfloat16;
// Match the runtime-width fallback, including the warp reduction and divisor.
// For column attention, write [j,i,c] once and exchange i,j when packing bias.
template<int C,bool Column>
__global__ void pairNorm(const B16* __restrict__ x,half* __restrict__ y,int rows,int width,
                         const float* __restrict__ scale,const float* __restrict__ off,int n){
    const int lane=threadIdx.x%32,r=blockIdx.x*8+threadIdx.x/32;
    if(r>=rows)return;
    const int dst=Column?(r%n*n+r/n):r;
    float val[C/32],s=0.f,ss=0.f;
    #pragma unroll
    for(int k=0;k<C/32;k++){
        float f=__bfloat162float(x[r*C+32*k+lane]);
        val[k]=f;
        s+=f;
        ss+=f*f;
    }
    #pragma unroll
    for(int d=16;d;d>>=1){
        s+=__shfl_xor_sync(0xffffffff,s,d);
        ss+=__shfl_xor_sync(0xffffffff,ss,d);
    }
    float mean=s/width,inv=rsqrtf(ss/width-mean*mean+1.e-5f);
    #pragma unroll
    for(int k=0;k<C/32;k++){
        int c=32*k+lane;
        y[dst*C+c]=__float2half_rn((val[k]-mean)*inv*__ldg(scale+c)+__ldg(off+c));
    }
}
void normRows(const float* in,half* out,size_t start,int rows,int c,const float* scale,const float* off,
              int n,bool flip,cudaStream_t stream){
    mark(c,16,flip,n);
    const B16* x=reinterpret_cast<const B16*>(in)+start*c;
    auto launch=[&](auto w){
        constexpr int C=decltype(w)::value;
        if(flip)pairNorm<C,true><<<(rows+7)/8,256,0,stream>>>(x,out,rows,c,scale,off,n);
        else pairNorm<C,false><<<(rows+7)/8,256,0,stream>>>(x,out,rows,c,scale,off,n);
    };
    if(c==320)launch(std::integral_constant<int,320>{});
    else launch(std::integral_constant<int,448>{});
}
// Transpose a 64-pair by 64-channel tile. The gate is evaluated in
// FP32 on the same rounded FP16 projection as in cf-af3. A and B keep
// the original FP16 contract and the two padded axes are zero-filled.
template<int C>
__global__ void gateTile(const half* __restrict__ pg,half* __restrict__ a,
                         half* __restrict__ b,int n,int np){
    __shared__ half2 tile[64][65];
    const int t=threadIdx.x, u=t%16, v=t/16;
    const int q0=blockIdx.x*64, c0=blockIdx.y*64;
    #pragma unroll
    for(int k=0;k<4;k++){
        int r=v+16*k, p=q0+r, i=p/np,j=p%np;
        uint4 pv={},gv={};
        if(i<n && j<n){
            const half* x=pg+size_t(i*n+j)*(4*C)+2*c0+8*u;
            pv=*reinterpret_cast<const uint4*>(x);
            gv=*reinterpret_cast<const uint4*>(x+2*C);
        }
        #pragma unroll
        for(int s=0;s<4;s++){
            float2 x=__half22float2(reinterpret_cast<half2*>(&pv)[s]);
            float2 g=__half22float2(reinterpret_cast<half2*>(&gv)[s]);
            tile[r][4*u+s]=__floats2half2_rn(x.x*cf15::sigm(g.x),x.y*cf15::sigm(g.y));
        }
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<4;k++){
        int c=v+16*k;
        uint2 x={},y={};
        #pragma unroll
        for(int j=0;j<4;j++){
            half2 z=tile[4*u+j][c];
            reinterpret_cast<half*>(&x)[j]=__low2half(z);
            reinterpret_cast<half*>(&y)[j]=__high2half(z);
        }
        size_t off=size_t(c0+c)*np*np+q0+4*u;
        *reinterpret_cast<uint2*>(a+off)=x;
        *reinterpret_cast<uint2*>(b+off)=y;
    }
}
void gate(const half* pg,half* a,half* b,int n,int np,int c,cudaStream_t stream){
    mark(c,4,0,n);
    const dim3 grid(np*np/64,c/64);
    if(c==256)gateTile<256><<<grid,256,0,stream>>>(pg,a,b,n,np);
    else if(c==512)gateTile<512><<<grid,256,0,stream>>>(pg,a,b,n,np);
    else if(c==320)gateTile<320><<<grid,256,0,stream>>>(pg,a,b,n,np);
    else gateTile<448><<<grid,256,0,stream>>>(pg,a,b,n,np);
}
template<int C,class OT>
void att(const half* x,const half* bias,int ld,OT* out,int n,int rows,float s,bool flip,bool wide,cudaStream_t stream){
#ifdef HOPPER23
    const int bk=wide?64:48;
    const bool four=(((n+63)/64)&1)==0;
    auto xm=cf15::map3(x,4*C,n,rows,4*C,32,bk);
    auto bm=cf15::biasMap<C>(bias,n,ld,64,four?128:64);
    if(four){
        if(wide)cf15::tileLaunch<C,64,4,1,2,false,3,64>(xm,bm,x,out,n,rows,s,flip,stream);
        else cf15::tileLaunch<C,48,4,1,2,false,3,64>(xm,bm,x,out,n,rows,s,flip,stream);
    }else{
        if(wide)cf15::tileLaunch<C,64,2,2,2,false,3,64>(xm,bm,x,out,n,rows,s,flip,stream);
        else cf15::tileLaunch<C,48,2,2,2,false,3,64>(xm,bm,x,out,n,rows,s,flip,stream);
    }
#else
    const dim3 grid((n+63)/64,(rows+1)/2,C/32);
    int rs=flip?C:n*C,ps=flip?n*C:C;
    if(wide)cf15::attention80<C,64><<<grid,128,0,stream>>>(x,bias,out,n,rows,ld,s,rs,ps);
    else cf15::attention80<C,48><<<grid,128,0,stream>>>(x,bias,out,n,rows,ld,s,rs,ps);
#endif
}
template<class OT>
bool dispatch(const half* x,const half* b,int ld,OT* y,int n,int rows,int c,float s,bool tr,bool flip,bool wide,cudaStream_t stream){
    const int k=wide?64:48;
    if((c!=256 && c!=320 && c!=448 && c!=512) || ld!=(n+k-1)/k*k || ((uintptr_t(x)|uintptr_t(b)|uintptr_t(y))&15))return false;
    mark(c,1,tr,n);
    if(c==256)att<256>(x,b,ld,y,n,rows,s,flip,wide,stream);
    else if(c==512)att<512>(x,b,ld,y,n,rows,s,flip,wide,stream);
    else if(c==320)att<320>(x,b,ld,y,n,rows,s,flip,wide,stream);
    else att<448>(x,b,ld,y,n,rows,s,flip,wide,stream);
    return true;
}
#define ROUTE(T) bool attention(const half* x,const half* b,int ld,T* y,int n,int rows,int c,float s,bool tr,bool flip,bool wide,cudaStream_t stream){return dispatch(x,b,ld,y,n,rows,c,s,tr,flip,wide,stream);}
ROUTE(B16)
ROUTE(half)
}
