#pragma once
// Included inside cf15, where the original project<true> and timers are defined.
// Keep the original K order, FP32 accumulators, gate and residual FMA.
template<int Groups,int Stages> constexpr int scratch17(){
    return (Groups+2)*8192*Stages+1024+128;
}
template<int Groups,int Stages,int Prefetch,int Lag>
__global__ __launch_bounds__(Groups*128+32,Groups==1?2:1)
void residual17(const __grid_constant__ Proj p){
    extern __shared__ unsigned char resbuf[];
    half* sm=(half*)((uintptr_t(resbuf)+1023)&~uintptr_t(1023));
    constexpr int STEP=4096*(Groups+2);
    static_assert(Stages>Lag && STEP*Stages>=Groups*16*136*4*2);
    L* full=(L*)(sm+STEP*Stages);
    L* empty=full+Stages;
    int g=threadIdx.x/128,t=threadIdx.x%128;
    int base=blockIdx.y*(64*Groups),rb=base+g*64,cb=blockIdx.x*128;
    if(threadIdx.x==128*Groups){
        #pragma unroll
        for(int i=0;i<Stages;i++){init(full+i,1);init(empty+i,128*Groups);}
        asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
    if(g==Groups){
        if(!t){
            #pragma unroll
            for(int k=0;k<8;k++){
                int b=k%Stages;
                half* ptr=sm+b*STEP;
                if(k>=Stages)wait(empty+b,(k/Stages-1)&1);
                expect(full+b,STEP*2);
                #pragma unroll
                for(int h=0;h<Groups;h++)fetch(ptr+4096*h,&p.left,full+b,k*64,base+64*h,0);
                ptr+=Groups*4096;
                fetch(ptr,&p.right,full+b,cb,k*64,0);
                fetch(ptr+4096,&p.right,full+b,cb+64,k*64,0);
            }
        }
        return;
    }
    int l=t&31,w=t/32;
    int row=rb+w*16+l/16,col=cb+(l&15)*8,total=p.n*p.n;
    int i=row/p.n,x=row-i*p.n;
    uint4 z[8],a[8];
    // The largest offset is 14. An entire warp can cross at most one
    // padding boundary for these N. Padded input, dense residual.
    auto load=[&](){
        #pragma unroll
        for(int j=0;j<8;j++){
            int u=row+2*j;
            int v=(i+(x+2*j>=p.n))*(p.padded-p.n)+u;
            if(u<total){
                z[j]=*(const uint4*)(p.pair+512*u+col);
                a[j]=*(const uint4*)(p.gates+512*v+col);
            }
        }
    };
    if constexpr(Prefetch==0)load();
    float acc[64]={};
    #pragma unroll
    for(int j=0;j<4;j++)guard(acc+j*16);
    fence();
    #pragma unroll
    for(int k=0;k<8;k++){
        int b=k%Stages;
        wait(full+b,(k/Stages)&1);
        half* ptr=sm+b*STEP;
        L da=desc(ptr+4096*g,64),db=desc(ptr+4096*Groups,64);
        #pragma unroll
        for(int j=0;j<4;j++){
            mul64(acc,da+2*j,db+128*j);
            mul64(acc+32,da+2*j,db+512+128*j);
        }
        commit();
        if(k>=Lag){drain<Lag>();release(empty+(k-Lag)%Stages);}
        if constexpr(Prefetch>0)if(k+1==Prefetch)load();
    }
    drain<0>();
    #pragma unroll
    for(int j=0;j<4;j++)guard(acc+j*16);
    asm volatile("bar.sync 2,%0;"::"n"(Groups*128):"memory");
    float* stage=(float*)sm+(4*g+w)*16*136;
    #pragma unroll
    for(int j=0;j<16;j++){
        int u=(l>>2)*136+j*8+(l&3)*2;
        *(float2*)(stage+u)=make_float2(acc[j*4],acc[j*4+1]);
        *(float2*)(stage+u+8*136)=make_float2(acc[j*4+2],acc[j*4+3]);
    }
    __syncwarp();
    #pragma unroll
    for(int j=0;j<8;j++){
        int u=row+2*j;
        if(u<total){
            float* vals=stage+(j*2+l/16)*136+(l%16)*8;
            #pragma unroll
            for(int k=0;k<8;k++){
                float v=__bfloat162float(((B16*)&z[j])[k]);
                v+=vals[k]*gate(__half2float(((half*)&a[j])[k]));
                ((B16*)&z[j])[k]=__float2bfloat16_rn(v);
            }
            *(uint4*)(p.pair+u*512+col)=z[j];
        }
    }
}

template<int G,int S,int P,int Lag>
void enqueue17(Proj p,cudaStream_t s){
    constexpr int bytes=scratch17<G,S>();
    static const int ready=[](){
        OK15(cudaFuncSetAttribute(residual17<G,S,P,Lag>,cudaFuncAttributeMaxDynamicSharedMemorySize,scratch17<G,S>()));
        return 1;
    }();
    (void)ready;
    residual17<G,S,P,Lag><<<dim3(4,(p.n*p.n+64*G-1)/(64*G)),32+128*G,bytes,s>>>(p);
}
bool tail17(const half* act,const half* wt,const half* gates,B16* dst,int n,int np,cudaStream_t s){
    static const std::string opt=getenv("CF17")?getenv("CF17"):"off";
    bool test=opt=="tail17";
    int key=opt.size()==7 && opt.find_first_not_of("0123456789")==std::string::npos ? opt.back()-'0':0;
    if((!test && !key) || n<192 || n>1024 || np<n)return false;
    static thread_local std::map<int,int> seen;
    if(test){
        cudaStreamCaptureStatus cap;
        OK15(cudaStreamIsCapturing(s,&cap));
        if(cap!=cudaStreamCaptureStatusNone || seen.count(n))return false;
    }
    if(seen.emplace(n,key).second)printf("CF17 route op=k3 v=%d rows=%d n=%d\n",key,n*n,n);
    auto execute=[&](int v,B16* y){
        if(!v){project<true>(act,wt,y,n,0,n,np,gates,s);return;}
        Proj p{map3(act,512,n*n,1,512,64,64),map3(wt,512,512,1,512,64,64),y,gates,n,0,n,np};
        switch(v){
            case 1:enqueue17<1,4,0,2>(p,s);break;
            case 2:enqueue17<1,4,3,2>(p,s);break;
            case 3:enqueue17<1,3,4,1>(p,s);break;
            case 4:enqueue17<2,4,0,2>(p,s);break;
            case 5:enqueue17<2,4,3,2>(p,s);break;
            case 6:enqueue17<2,3,3,1>(p,s);break;
            default:abort();
        }
    };
    if(!test){execute(key,dst);return true;}
    int size=n*n*512;
    B16 *base,*tmp;
    size_t bytes=size*2ull;
    OK15(cudaMalloc(&base,bytes));OK15(cudaMalloc(&tmp,bytes));
    OK15(cudaMemcpyAsync(base,dst,bytes,cudaMemcpyDeviceToDevice,s));
    execute(0,dst);
    std::vector<int> keys={0,1,2,3,4,5,6};
    for(int v:keys){
        OK15(cudaMemcpyAsync(tmp,base,bytes,cudaMemcpyDeviceToDevice,s));
        execute(v,tmp);
        auto e=compare(dst,tmp,size,true,s);
        printf("CF17 check op=k3 v=%d rows=%d n=%d bytes=%zu changed=%u invalid=%u\n",v,n*n,n,bytes,e.changed,e.invalid);
    }
    for(int j=0;j<6;++j){
        for(int v:keys){
            OK15(cudaMemcpyAsync(tmp,base,bytes,cudaMemcpyDeviceToDevice,s));
            float ms=elapsed([&](){execute(v,tmp);},s);
            printf("CF17 bench op=k3 v=%d rows=%d n=%d rep=%d ms=%.8f\n",v,n*n,n,j,ms);
        }
        std::reverse(keys.begin(),keys.end());
    }
    OK15(cudaFree(base));OK15(cudaFree(tmp));
    return true;
}
