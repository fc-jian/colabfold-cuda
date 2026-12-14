#pragma once
#include "mma.cuh"

namespace cf15 {
DEV15 void mul64(float* x,L a,L b){
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,1,1,1,0,1;"
        :"+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3]),"+f"(x[4]),"+f"(x[5]),"+f"(x[6]),"+f"(x[7]),"+f"(x[8]),"+f"(x[9]),"+f"(x[10]),"+f"(x[11]),"+f"(x[12]),"+f"(x[13]),"+f"(x[14]),"+f"(x[15]),"+f"(x[16]),"+f"(x[17]),"+f"(x[18]),"+f"(x[19]),"+f"(x[20]),"+f"(x[21]),"+f"(x[22]),"+f"(x[23]),"+f"(x[24]),"+f"(x[25]),"+f"(x[26]),"+f"(x[27]),"+f"(x[28]),"+f"(x[29]),"+f"(x[30]),"+f"(x[31]):"l"(a),"l"(b):"memory");
}
DEV15 float gate(float x){
    float v;
    asm("tanh.approx.f32 %0,%1;":"=f"(v):"f"(.5f*x));
    return fmaf(.5f,v,.5f);
}
// Convert the plane-major product into normalized dense rows. Preserve v7's
// lane-to-channel mapping and its two 32-way reductions, including epsilon.
__global__ void norm512(const B16* __restrict__ prod,const float* __restrict__ scale,
                        const float* __restrict__ shift,half* __restrict__ dst,int n,int padded){
    constexpr int ROWS=32;
    __shared__ __align__(16) B16 tile[512][ROWS+8];
    int t=threadIdx.x,l=t%32,w=t/32;
    int start=blockIdx.x*ROWS;
    int plane=padded*padded;
    #pragma unroll
    for(int j=0;j<8;j++){
        int k=j*64+t/4, off=(t%4)*8;
        if(start+off<plane)
            *(uint4*)(&tile[k][off])=*(const uint4*)(prod+k*plane+start+off);
    }
    __syncthreads();
    #pragma unroll
    for(int ii=0;ii<4;ii++){
        int rr=w+ii*8,i=(start+rr)/padded,j=(start+rr)%padded;
        if(i<n && j<n){
            float v[16],s=0,ss=0;
            #pragma unroll
            for(int k=0;k<16;k++){
                v[k]=__bfloat162float(tile[l+32*k][rr]);
                s+=v[k];
            }
            #pragma unroll
            for(int o=16;o;o>>=1)s+=__shfl_xor_sync(~0u,s,o);
            s*=1.f/512;
            #pragma unroll
            for(int k=0;k<16;k++){float x=v[k]-s;ss+=x*x;}
            #pragma unroll
            for(int o=16;o;o>>=1)ss+=__shfl_xor_sync(~0u,ss,o);
            float inv=rsqrtf(ss*(1.f/512)+1.e-5f);
            #pragma unroll
            for(int k=0;k<16;k++){
                int c=l+32*k;
                dst[(i*n+j)*512+c]=__float2half_rn((v[k]-s)*inv*scale[c]+shift[c]);
            }
        }
    }
}
struct alignas(64) Proj {
    CUtensorMap left,right;
    B16* pair;
    const half* gates;
    int n,r0,rows,padded;
};
constexpr int ST=12288,STAGES=4,PROJ_BYTES=ST*2*STAGES+1024+128;
// Both operands are row-major. The output stage owns complete, disjoint
// residual vectors, either in direct layout or in a partial column stripe.
template<bool TRI> __global__ void __launch_bounds__(160,2) project90(const __grid_constant__ Proj p){
    extern __shared__ unsigned char buf15[];
    half* sm=(half*)((uintptr_t(buf15)+1023)&~uintptr_t(1023));
    L* full=(L*)(sm+ST*STAGES);
    L* empty=full+STAGES;
    int t=threadIdx.x,rb=blockIdx.y*64,cb=blockIdx.x*128;
    if(t==128){
        #pragma unroll
        for(int i=0;i<STAGES;i++){init(full+i,1);init(empty+i,128);}
        asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
    if(t>=128){
        if(t==128) {
            #pragma unroll
            for(int k=0;k<8;k++){
                int b=k%STAGES;
                half* ptr=sm+b*ST;
                if(k>=STAGES)wait(empty+b,0);
                expect(full+b,ST*2);
                fetch(ptr,&p.left,full+b,k*64,rb,0);
                fetch(ptr+4096,&p.right,full+b,cb,k*64,0);
                fetch(ptr+8192,&p.right,full+b,cb+64,k*64,0);
            }
        }
        return;
    }
    int l=t&31,w=t/32;
    float acc[64]={};
    #pragma unroll
    for(int j=0;j<4;j++)guard(acc+j*16);
    fence();
    #pragma unroll
    for(int k=0;k<8;k++){
        int b=k%STAGES;
        wait(full+b,k/STAGES);
        half* ptr=sm+b*ST;
        L da=desc(ptr,64),db=desc(ptr+4096,64);
        #pragma unroll
        for(int j=0;j<4;j++){
            mul64(acc,da+2*j,db+128*j);
            mul64(acc+32,da+2*j,db+512+128*j);
        }
        commit();
        if(k>=2){ drain<2>();release(empty+(k-2)%STAGES); }
    }
    drain<0>();
    #pragma unroll
    for(int j=0;j<4;j++)guard(acc+j*16);
    asm volatile("bar.sync 2,128;":::"memory");
    float* stage=(float*)sm+w*16*136;
    #pragma unroll
    for(int j=0;j<16;j++){
        int a=(l>>2)*136+j*8+(l&3)*2;
        *(float2*)(stage+a)=make_float2(acc[j*4],acc[j*4+1]);
        *(float2*)(stage+a+8*136)=make_float2(acc[j*4+2],acc[j*4+3]);
    }
    // Each warp writes sixteen rows. 16 lanes per row, eight BF16s per lane.
    __syncwarp();
    #pragma unroll
    for(int j=0;j<8;j++){
        int u=rb+w*16+j*2+l/16,i=u/p.n,x=u%p.n;
        if(i>=p.rows)continue;
        int at=(TRI?u:x*p.n+p.r0+i)*512+cb+(l%16)*8;
        uint4 z=*(uint4*)(p.pair+at),g{};
        if constexpr(TRI)g=*(const uint4*)(p.gates+(i*p.padded+x)*512+cb+(l%16)*8);
        float* vals=stage+(j*2+l/16)*136+(l%16)*8;
        #pragma unroll
        for(int k=0;k<8;k++){
            float v=__bfloat162float(((B16*)&z)[k]);
            if constexpr(TRI)v+=vals[k]*gate(__half2float(((half*)&g)[k]));
            else v+=__half2float(__float2half_rn(vals[k]));
            ((B16*)&z)[k]=__float2bfloat16_rn(v);
        }
        *(uint4*)(p.pair+at)=z;
    }
}
template<bool TRI> inline void project(const half* act,const half* W,B16* dst,int n,int start,int count,int np,const half* gates,cudaStream_t s){
    static const int ready=[](){
        OK15(cudaFuncSetAttribute(project90<TRI>,cudaFuncAttributeMaxDynamicSharedMemorySize,PROJ_BYTES));
        return 1;
    }();
    (void)ready;
    Proj p{map3(act,512,n*count,1,512,64,64),map3(W,512,512,1,512,64,64),dst,gates,n,start,count,np};
    project90<TRI><<<dim3(4,(n*count+63)/64),160,PROJ_BYTES,s>>>(p);
}
}
