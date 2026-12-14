#include "attention.cuh"
#include "projection.cuh"

namespace cf15 {
struct Error { double sq,ref; U high,changed,invalid; };
__global__ void difference(const half* a,const half* b,int size,bool bf,Error* er){
    float err=0,norm=0,peak=0;U diff=0,fail=0;
    for(int u=blockIdx.x*blockDim.x+threadIdx.x;u<size;u+=gridDim.x*blockDim.x){
        float x=bf?__bfloat162float(((B16*)a)[u]):__half2float(a[u]);
        float y=bf?__bfloat162float(((B16*)b)[u]):__half2float(b[u]);
        float v=x-y;
        err+=v*v;norm+=x*x;peak=fmaxf(peak,fabsf(v));diff+=((const unsigned short*)a)[u]!=((const unsigned short*)b)[u];fail+=!isfinite(v);
    }
    for(int o=16;o;o>>=1){
        err+=__shfl_xor_sync(~0u,err,o); norm+=__shfl_xor_sync(~0u,norm,o);
        diff+=__shfl_xor_sync(~0u,diff,o);fail+=__shfl_xor_sync(~0u,fail,o);
        peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,o));
    }
    if(!(threadIdx.x&31)){
        atomicAdd(&er->sq,(double)err);atomicAdd(&er->ref,(double)norm);atomicMax(&er->high,__float_as_uint(peak));
        atomicAdd(&er->changed,diff);atomicAdd(&er->invalid,fail);
    }
}
static Error compare(void* a,void* b,int size,bool bf,cudaStream_t s){
    Error* e;Error h;
    OK15(cudaMalloc(&e,sizeof(h)));
    OK15(cudaMemsetAsync(e,0,sizeof(h),s));
    difference<<<1024,256,0,s>>>((half*)a,(half*)b,size,bf,e);
    OK15(cudaMemcpyAsync(&h,e,sizeof(h),cudaMemcpyDeviceToHost,s));
    OK15(cudaStreamSynchronize(s));
    OK15(cudaFree(e));
    return h;
}
static const std::string mode=std::getenv("CF15")?std::getenv("CF15"):"base";

thread_local int level=0;
thread_local bool usePad=false;
thread_local half* workspace=nullptr;
void setShape(int n,int ns,size_t f,size_t z){
    // Conservative working-set estimate in bytes, excluding occupied weights.
    const size_t head=std::max<size_t>(2000000000ULL,z/12);
    const size_t need=6000000000ULL+16000ULL*n*n+6500ULL*ns*ns;
    level=mode=="base"?0:(f<need+head?2:(n>=700 || ns>=1350));
    // The extra pad is at most 16 heads * 63 keys * n * 2 bytes.
    // Retain v7's mask on tight devices when headroom is exhausted.
    usePad=mode=="sweep" || mode=="shapes" || mode=="occupancy" ||
           (mode=="auto" && f>=head+size_t(n)*n*512*4*12+size_t(n)*2016);
    printf("CF16 plan n=%d ns=%d free=%zu total=%zu need=%zu head=%zu tier=%d pad=%d\n",n,ns,f,z,need,head,level,int(usePad));
}
template<class F> float elapsed(F fn,cudaStream_t stream,int n=3){
    cudaEvent_t a,b;OK15(cudaEventCreate(&a));OK15(cudaEventCreate(&b));
    OK15(cudaEventRecord(a,stream));for(int j=0;j<n;j++)fn();
    OK15(cudaEventRecord(b,stream));OK15(cudaEventSynchronize(b));
    float ms;OK15(cudaEventElapsedTime(&ms,a,b));OK15(cudaEventDestroy(a));OK15(cudaEventDestroy(b));return ms/n;
}
static void marker(const char* op,int variant,int n,int r0,int rows,int dir,int bf){
    static std::map<std::string,int> count;
    auto k=std::string(op)+std::to_string(n)+"-"+std::to_string(r0)+"-"+std::to_string(dir)+"-"+std::to_string(bf);
    if(count[k]++==0)printf("CF15 route op=%s variant=%d n=%d start=%d rows=%d dir=%d bf=%d\n",op,variant,n,r0,rows,dir,bf);
}
bool attention(const half* x,const half* b,int ld,void* y,int n,int r0,int rows,float scale,bool tr,bool flip,bool bf,
               const char* key,bool wide,Reference ref,cudaStream_t stream){
    const int old=wide?64:48;
    const bool sweep=mode=="sweep" || mode=="shapes" || mode=="occupancy";
    // Both selected shapes target four CTAs per SM. Never round up a
    // 64-query final tile to 128 merely for cross-warp reuse.
    const bool fullWidth=(n+63)/64%2==0;
    const int variant=mode=="tma"?1:mode=="auto"?(usePad?(fullWidth?19:16):1):0;
    if(!sweep && !variant)return false;
    if((ld&7) || (uintptr_t(x)&15) || (uintptr_t(b)&15))return false;
    if(sweep){
        cudaStreamCaptureStatus st;
        OK15(cudaStreamIsCapturing(stream,&st));
        if(st!=cudaStreamCaptureStatusNone)return false;
        static thread_local std::map<std::string,int> seen;
        auto id=std::to_string(n)+"-"+std::to_string(tr)+"-"+std::to_string(bf);
        if(seen[id]++)return false;
    }
    marker("attention",variant,n,r0,rows,tr,bf);
    auto xm=map3(x,2048,n,rows,2048,32,old);
    auto bm=biasMap(b,n,ld,old,64);
    auto bm2=sweep?biasMap(b,n,ld,old,128):bm;
    auto bm3=(sweep || variant==16)?biasMap(b,n,ld,64,64):bm;
    auto bm4=sweep?biasMap(b,n,ld,64,96):bm;
    auto bm5=sweep?biasMap(b,n,ld,64,32):bm;
    auto bm6=(sweep || variant==19)?biasMap(b,n,ld,64,128):bm;
    auto launch=[&](int op,void* dest){
        auto select=[&](auto* ptr){
#define START(W,R,S,WS,PAD,PITCH,M) if(wide)tileLaunch<64,W,R,S,WS,PAD,64>(xm,M,x,ptr,n,rows,scale,flip,stream); \
                       else tileLaunch<48,W,R,S,WS,PAD,PITCH>(xm,M,x,ptr,n,rows,scale,flip,stream)
            if(op==1){START(2,2,2,false,false,48,bm);}
            else if(op==5){START(2,2,2,false,true,48,bm);}
            else if(op==6){START(4,1,2,false,true,48,bm2);}
            else if(op==7){START(2,2,2,true,true,48,bm);}
            else if(op==8){START(2,2,3,true,true,48,bm);}
            else if(op==9){START(2,2,2,false,true,64,bm3);}
            else if(op==10){START(2,2,2,true,true,64,bm3);}
            else if(op==11){START(2,2,2,false,2,64,bm3);}
            else if(op==12){START(2,2,2,true,2,64,bm3);}
            else if(op==13){START(2,1,2,false,2,64,bm3);}
            else if(op==14){START(3,1,2,false,2,64,bm4);}
            else if(op==15){START(1,2,2,false,2,64,bm5);}
            else if(op==16){START(2,2,2,false,3,64,bm3);}
            else if(op==17){START(2,2,2,false,4,64,bm3);}
            else if(op==18){START(4,1,2,false,2,64,bm6);}
            else if(op==19){START(4,1,2,false,3,64,bm6);}
            else if(op==20){START(3,1,2,false,5,64,bm4);}
            else if(op==21){START(3,2,2,false,6,64,bm4);}
            else if(op==22){START(2,4,2,false,2,64,bm3);}
            else if(op==23){START(4,2,2,false,2,64,bm6);}
            else if(op==24){START(2,2,2,false,5,64,bm3);}
            else ref(x,b,ld,dest,n,rows,scale,flip,old);
#undef START
        };
        if(bf)select((B16*)dest);else select((half*)dest);
    };
    if(!sweep){launch(variant,y);return true;}
    int size=rows*n*512;
    void* test;
    OK15(cudaMalloc(&test,size*2ull));
    launch(old,y);
    std::vector<int> order={old,1,5,6,7,8,9,10,11,12};
    if(mode=="shapes")order={old,6,11,13,14,15,16,17,18};
    if(mode=="occupancy")order={old,16,19,20,21,22,23,24};
    for(auto op:order){
        OK15(cudaMemsetAsync(test,0xff,size*2ull,stream));
        launch(op,test);
        auto e=compare(y,test,size,bf,stream);
        float peak;memcpy(&peak,&e.high,4);
        printf("CF15 check n=%d r0=%d rows=%d tr=%d bf=%d v=%d old=%d count=%d changed=%u invalid=%u rel=%.9g max=%.9g key=%s\n",
                n,r0,rows,tr,bf,op,old,size,e.changed,e.invalid,sqrt(e.sq/std::max(1.e-30,e.ref)),peak,key);
    }
    for(int j=0;j<6;j++){
        for(int op:order){
            float ms=elapsed([&](){launch(op,test);},stream);
            printf("CF15 bench n=%d r0=%d rows=%d tr=%d bf=%d v=%d rep=%d ms=%.7f\n",n,r0,rows,tr,bf,op,j,ms);
        }
        std::reverse(order.begin(),order.end());
    }
    OK15(cudaFree(test));
    return true;
}
bool scatter(const half* x,const half* w,B16* y,int n,int r0,int nr,const char*,cudaStream_t s){
    return false;
}
#include "residual17.cuh"
bool output(const B16* x,const float* sc,const float* of,const half* wt,const half* t2,B16* y,int n,int np,cudaStream_t s){
    if(!workspace || (mode!="auto" && mode!="k3" && mode!="tma") || np%8)return false;
    marker("k3",1,n,0,n,0,1);
    norm512<<<(np*np+31)/32,256,0,s>>>(x,sc,of,workspace,n,np);
    if(!tail17(workspace,wt,t2,y,n,np,s))
        project<true>(workspace,wt,y,n,0,n,np,t2,s);
    return true;
}
}
