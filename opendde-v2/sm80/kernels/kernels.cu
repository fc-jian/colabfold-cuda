#include "attention.cuh"
#include "projection.cuh"

namespace cf15 {
static const std::string mode=[](){
    const char* arg=std::getenv("CF18");
    return std::string(arg?arg:"auto");
}();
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
    usePad=(mode=="auto" || mode=="attention") && f>=head+size_t(n)*n*512*4*12+size_t(n)*2016;
#ifdef CF18_SELECTED
    // SM80: keep flashGrid2R on BK=64. Only BK=48 benefited from
    // the speculative vote and physical key padding on both A100s.
    const int p64=(n+63)/64*64,p48=(n+47)/48*48;
    usePad=usePad && p64>1.025*p48;
#endif
    printf("CF18 plan n=%d ns=%d free=%zu total=%zu need=%zu head=%zu tier=%d pad=%d\n",n,ns,f,z,need,head,level,int(usePad));
}
static void marker(const char* op,int variant,int n,int r0,int rows,int dir,int bf){
    static thread_local std::map<std::string,int> count;
    auto k=std::string(op)+std::to_string(n)+"-"+std::to_string(r0)+"-"+std::to_string(dir)+"-"+std::to_string(bf);
    if(count[k]++==0)printf("CF18 route op=%s variant=%d n=%d start=%d rows=%d dir=%d bf=%d\n",op,variant,n,r0,rows,dir,bf);
}
bool attention(const half* x,const half* b,int ld,void* y,int n,int r0,int rows,float scale,bool tr,bool flip,bool bf,
               const char* key,bool wide,Reference ref,cudaStream_t stream){
    int bk=wide?64:48;
    if(!usePad || ld!=(n+bk-1)/bk*bk || (uintptr_t(x)&15) || (uintptr_t(b)&15))return false;
    marker("attention",bk,n,r0,rows,tr,bf);
    auto launch=[&](auto* out){
        int rs=flip?512:n*512,ps=flip?n*512:512;
        dim3 grid((n+63)/64,(rows+1)/2,16);
        if(wide)attention80<64><<<grid,128,0,stream>>>(x,b,out,n,rows,ld,scale,rs,ps);
        else attention80<48><<<grid,128,0,stream>>>(x,b,out,n,rows,ld,scale,rs,ps);
    };
    if(bf)launch((B16*)y);else launch((half*)y);
    return true;
}
bool scatter(const half* x,const half* w,B16* y,int n,int r0,int nr,const char*,cudaStream_t s){
    return false;
}
bool output(const B16* x,const float* sc,const float* of,const half* wt,const half* t2,B16* y,int n,int np,cudaStream_t s){
    if(!workspace || (mode!="auto" && mode!="k3") || np%8)return false;
    marker("k3",1,n,0,n,0,1);
    norm512<<<(np*np+31)/32,256,0,s>>>(x,sc,of,workspace,n,np);
#ifdef CF18_SELECTED
    project80<2><<<dim3(4,(n*n+63)/64),128,0,s>>>(workspace,wt,t2,y,n,np);
#else
    project80<3><<<dim3(4,(n*n+63)/64),128,0,s>>>(workspace,wt,t2,y,n,np);
#endif
    return true;
}
}
