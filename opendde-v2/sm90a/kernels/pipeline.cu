#include "projection17.cuh"
#include "persistent17.cuh"
#include <cublasLt.h>
#include <set>
#include <tuple>

namespace cf17 {
static const std::string mode=getenv("CF17")?getenv("CF17"):"off";
static const char* tags[]={"tri8","tri16","glu8","qkvg","out","in"};
static bool first(Kind op,int rows,cudaStream_t s){
    cudaStreamCaptureStatus cap;
    OK15(cudaStreamIsCapturing(s,&cap));
    if(cap!=cudaStreamCaptureStatusNone)return false;
    static thread_local std::set<std::pair<int,int>> seen;
    return seen.emplace(int(op),rows).second;
}
static void mark(Kind op,int key,int r,int n){
    static thread_local std::set<std::tuple<int,int,int,int>> seen;
    if(seen.emplace(int(op),key,r,n).second)
        printf("CF17 route op=%s v=%d rows=%d n=%d\n",tags[op],key,r,n);
}
struct Range {void* ptr; size_t bytes;};
__global__ void differ(const U* a,const U* b,int n,U* counts){
    U bad=0;
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*gridDim.x){
        U v=a[j]^b[j];
        bad+=!!(v&255)+!!(v&65280)+!!(v&16711680)+!!(v&4278190080u);
    }
    if(bad)atomicAdd(counts,bad);
}
template<class F>
void measure(Kind op,int rows,int n,cudaStream_t s,std::vector<Range> dst,std::vector<int> keys,F run){
    size_t size=0;
    for(auto r:dst){if(r.bytes%4)abort();size+=r.bytes;}
    char* saved=nullptr;U* mismatch;
    OK15(cudaMalloc(&saved,size));OK15(cudaMalloc(&mismatch,sizeof(U)));
    run(0);
    size_t off=0;
    for(auto r:dst){
        OK15(cudaMemcpyAsync(saved+off,r.ptr,r.bytes,cudaMemcpyDeviceToDevice,s));off+=r.bytes;
    }
    for(int v:keys){
        for(auto r:dst)OK15(cudaMemsetAsync(r.ptr,0xff,r.bytes,s));
        run(v);off=0;
        OK15(cudaMemsetAsync(mismatch,0,sizeof(U),s));
        for(auto r:dst){
            differ<<<1536,256,0,s>>>((U*)(saved+off),(U*)r.ptr,r.bytes/4,mismatch);
            off+=r.bytes;
        }
        U changed;
        OK15(cudaMemcpyAsync(&changed,mismatch,sizeof(U),cudaMemcpyDeviceToHost,s));
        OK15(cudaStreamSynchronize(s));
        printf("CF17 check op=%s v=%d rows=%d n=%d bytes=%zu changed=%u\n",tags[op],v,rows,n,size,changed);
    }
    cudaEvent_t start,stop;
    OK15(cudaEventCreate(&start));OK15(cudaEventCreate(&stop));
    for(int j=0;j<6;j++){
        for(int v:keys){
            OK15(cudaEventRecord(start,s));
            for(int i=0;i<3;i++)run(v);
            OK15(cudaEventRecord(stop,s));OK15(cudaEventSynchronize(stop));
            float ms;OK15(cudaEventElapsedTime(&ms,start,stop));
            printf("CF17 bench op=%s v=%d rows=%d n=%d rep=%d ms=%.8f\n",tags[op],v,rows,n,j,ms/3.f);
        }
        std::reverse(keys.begin(),keys.end());
    }
    off=0;
    for(auto r:dst){
        OK15(cudaMemcpyAsync(r.ptr,saved+off,r.bytes,cudaMemcpyDeviceToDevice,s));off+=r.bytes;
    }
    OK15(cudaStreamSynchronize(s));OK15(cudaEventDestroy(start));OK15(cudaEventDestroy(stop));
    OK15(cudaFree(saved));OK15(cudaFree(mismatch));
}
static int choice(Kind op){
    if((mode.size()==6 || mode.size()==7) && std::all_of(mode.begin(),mode.end(),[](char a){return a>='0' && a<='9';}))return int(mode[op]-'0');
    return 0;
}
template<Kind Op,class P>bool handle(const P& p,int sm,Reference original,cudaStream_t s){
    bool tune8=mode=="fixed17";
    if(tune8 && Op==TRI16)return false;
    bool test=mode=="profile17" || tune8;
    int key=choice(Op);
    if(!test && key==0)return false;
    if(test && !first(Op,p.rows,s))return false;
    auto call=[&](int v){
        if(v==0)original(&p,sm,s);
        else if(v==1)enqueue<Op,4,2,2,true>(p,s);
        else if(v==2)enqueue<Op,3,2,1,true>(p,s);
        else if(v==3)enqueue<Op,4,2,2,false>(p,s);
        else if(v==4)enqueue<Op,2,1,1,true>(p,s);
        else if(v==5)enqueue<Op,4,1,2,true>(p,s);
        else if constexpr(Op==TRI8 || Op==GLU8){
            if(v==6)q90::fixedLaunch<Op==TRI8,1,false>(p,sm,s);
            else if(v==7)q90::fixedLaunch<Op==TRI8,2,false>(p,sm,s);
            else if(v==8)q90::fixedLaunch<Op==TRI8,1,true>(p,sm,s);
            else if(v==9)q90::fixedLaunch<Op==TRI8,2,true>(p,sm,s);
            else abort();
        }else abort();
    };
    mark(Op,key,p.rows,p.n);
    if(!test){call(key);return true;}
    size_t bytes=size_t(p.rows)*1024;
    if constexpr(Op==GLU8)
        measure(Op,p.rows,0,s,{{p.a,size_t(p.rows)*p.tiles_n*128}},tune8?std::vector<int>{0,6,7}:std::vector<int>{0,1,2,4,5},call);
    else measure(Op,p.rows,p.n,s,{{p.a,bytes},{p.b,bytes},{p.t2,bytes}},tune8?std::vector<int>{0,6,7,8,9}:std::vector<int>{0,1,2,3,4,5},call);
    return true;
}
bool project(Kind op,const void* p,int sm,Reference orig,cudaStream_t s){
    if(op==TRI16)return handle<TRI16>(*(const tri90::Params*)p,sm,orig,s);
    if(op==TRI8)return handle<TRI8>(*(const q90::Params*)p,sm,orig,s);
    return handle<GLU8>(*(const q90::Params*)p,sm,orig,s);
}

// Query cuBLASLt alternatives (diagnostic QKVG may use scratch) at unchanged
// precision and K order. Never enable split-K or reduced-precision accumulation.
struct Plans {
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t a{},b{},out{};
    std::vector<cublasLtMatmulAlgo_t> choices;
    void* tmp=nullptr;
    size_t bytes=0;
    void prepare(Kind op,int r){
        bool grid=op==QKVG;
        int m=grid?2048:r,k=grid?512:r,batch=grid?1:512;
        long long stride=grid?0:1LL*r*r;
        OK15(cublasLtCreate(&lt));
        OK15(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t ta=op==INCOMING?CUBLAS_OP_N:CUBLAS_OP_T;
        cublasOperation_t tb=op==INCOMING?CUBLAS_OP_T:CUBLAS_OP_N;
        OK15(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
        OK15(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
        auto matrix=[&](cublasLtMatrixLayout_t& x,cudaDataType t,int h,int w){
            OK15(cublasLtMatrixLayoutCreate(&x,t,h,w,h));
            OK15(cublasLtMatrixLayoutSetAttribute(x,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&batch,sizeof(batch)));
            OK15(cublasLtMatrixLayoutSetAttribute(x,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride)));
        };
        auto t=grid?CUDA_R_8F_E4M3:CUDA_R_16BF;
        matrix(a,t,k,m);matrix(b,t,k,r);matrix(out,grid?CUDA_R_16F:CUDA_R_16BF,m,r);
        cublasLtMatmulPreference_t pref;
        OK15(cublasLtMatmulPreferenceCreate(&pref));
        cublasLtMatmulHeuristicResult_t results[20];int count=0;
        size_t budget=grid && mode=="profile17"?32u<<20:0;
        OK15(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&budget,sizeof(budget)));
        auto status=cublasLtMatmulAlgoGetHeuristic(lt,desc,a,b,out,out,pref,20,results,&count);
        OK15(cublasLtMatmulPreferenceDestroy(pref));
        printf("CF17 search op=%s rows=%d count=%d status=%d budget=%zu\n",tags[op],r,count,int(status),budget);
        if(status!=CUBLAS_STATUS_SUCCESS)return;
        for(int i=0;i<count && choices.size()<9;i++){
            auto& v=results[i];
            if(v.state!=CUBLAS_STATUS_SUCCESS || v.workspaceSize>budget)continue;
            auto value=[&](cublasLtMatmulAlgoConfigAttributes_t name){
                int x=-1;size_t size=0;
                OK15(cublasLtMatmulAlgoConfigGetAttribute(&v.algo,name,&x,sizeof(x),&size));return x;
            };
            if(value(CUBLASLT_ALGO_CONFIG_SPLITK_NUM)>1)continue;
            bytes=std::max(bytes,v.workspaceSize);
            choices.push_back(v.algo);
            printf("CF17 algo op=%s v=%zu rows=%d id=%d tile=%d stages=%d ws=%zu\n",tags[op],choices.size(),r,
                   value(CUBLASLT_ALGO_CONFIG_ID),value(CUBLASLT_ALGO_CONFIG_TILE_ID),value(CUBLASLT_ALGO_CONFIG_STAGES_ID),v.workspaceSize);
        }
        if(bytes)OK15(cudaMalloc(&tmp,bytes));
    }
    ~Plans(){
        if(tmp)cudaFree(tmp);
        if(out)cublasLtMatrixLayoutDestroy(out);
        if(b)cublasLtMatrixLayoutDestroy(b);
        if(a)cublasLtMatrixLayoutDestroy(a);
        if(desc)cublasLtMatmulDescDestroy(desc);
        if(lt)cublasLtDestroy(lt);
    }
};
bool dense(Kind op,const Dense& p,Reference ref,cudaStream_t s){
    int key=choice(op);bool test=mode=="profile17";
    if(!test && !key)return false;
    if(test && !first(op,p.rows,s))return false;
    static thread_local std::map<std::pair<int,int>,Plans> cache;
    auto& h=cache[{int(op),p.rows}];
    if(!h.lt)h.prepare(op,p.rows);
    if(h.choices.empty() || key>int(h.choices.size()))return false;
    auto call=[&](int v){
        if(!v){ref(&p,int(op),s);return;}
        float zero=0;
        OK15(cublasLtMatmul(h.lt,h.desc,&p.alpha,op==OUTGOING?p.x:p.w,h.a,op==OUTGOING?p.w:p.x,h.b,
            &zero,p.out,h.out,p.out,h.out,&h.choices[v-1],h.tmp,h.bytes,s));
    };
    mark(op,key,p.rows,p.n);
    if(!test){call(key);return true;}
    std::vector<int> options;
    for(int j=0;j<=int(h.choices.size());++j)options.push_back(j);
    size_t bytes=op==QKVG?size_t(p.rows)*4096:size_t(p.rows)*p.rows*1024;
    measure(op,p.rows,p.n,s,{{p.out,bytes}},options,call);
    return true;
}
}
