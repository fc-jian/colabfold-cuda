#pragma once
namespace cf15 {
DEV15 float gate(float x){
    float v;
    asm("tanh.approx.f32 %0,%1;":"=f"(v):"f"(.5f*x));
    return fmaf(.5f,v,.5f);
}
// Convert the plane-major product into normalized dense rows. Preserve the original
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

// A 64x128 tile uses four warps. Both operands have a 512-element row
// stride. Write directly to the BF16 residual, never materialize FP32 C.
template<int Stages>
__global__ __launch_bounds__(128,3) void project80(
        const half* __restrict__ x,const half* __restrict__ wt,const half* __restrict__ gates,
        B16* __restrict__ y,int n,int np){
    constexpr int ST=64*32+32*128;
    __shared__ __align__(16) half sm[Stages*ST];
    int t=threadIdx.x,l=t&31,w=t>>5;
    int rb=blockIdx.y*64, cb=blockIdx.x*128;
    int wr=(w>>1)*32,wc=(w&1)*64;
    auto sw=[](int r,int c){return c^((r&7)*8);};
    auto issue=[&](int k){
        half* ptr=sm+(k%Stages)*ST;
        #pragma unroll
        for(int a=0;a<2;++a){
            int r=t/4+a*32,c=t%4*8;
            bool live=rb+r<n*n;
            cpAsync16(ptr+fa2Kv<32>(r,c),live?x+(rb+r)*512+k*32+c:x,live);
        }
        #pragma unroll
        for(int a=0;a<4;++a){
            int r=t/16+a*8,c=t%16*8;
            cpAsync16(ptr+2048+r*128+sw(r,c),wt+(k*32+r)*512+cb+c,true);
        }
        cpCommit();
    };
    float acc[2][8][4]={};
    #pragma unroll
    for(int i=0;i<Stages-1;++i)issue(i);
    #pragma unroll 2
    for(int k=0;k<16;k++){
        if(k+Stages-1<16)issue(k+Stages-1);
        else cpCommit();
        cpWait<Stages-1>();
        __syncthreads();
        const half* p=sm+(k%Stages)*ST;
        #pragma unroll
        for(int a=0;a<2;a++){
            uint32_t left[2][4];
            #pragma unroll
            for(int i=0;i<2;i++)
                ldsm4(left[i],p+fa2Kv<32>(wr+i*16+(l&15),a*16+(l>>4)*8));
            #pragma unroll
            for(int b=0;b<4;b++){
                uint32_t right[4];
                int r=a*16+(l&15),c=wc+b*16+(l>>4)*8;
                ldsm4t(right,p+2048+r*128+sw(r,c));
                #pragma unroll
                for(int i=0;i<2;i++){
                    mma16816(acc[i][b*2],left[i],right[0],right[1]);
                    mma16816(acc[i][b*2+1],left[i],right[2],right[3]);
                }
            }
        }
        __syncthreads();
    }
    cpWait<0>();
    // Keep the gate in the original padded layout. Each lane owns two
    // contiguous output columns. The final FMA performs just one rounding.
    #pragma unroll
    for(int i=0;i<4;i++){
        int u=rb+wr+i*8+(l>>2);
        if(u>=n*n)continue;
        int col=cb+wc+(l&3)*2, pos=u*512+col, gc=(u/n*np+u%n)*512+col;
        #pragma unroll
        for(int j=0;j<8;j++){
            float2 z=__bfloat1622float2(*(const __nv_bfloat162*)(y+pos+8*j));
            float2 g=__half22float2(*(const half2*)(gates+gc+8*j));
            z.x+=acc[i/2][j][(i&1)*2]*gate(g.x);
            z.y+=acc[i/2][j][(i&1)*2+1]*gate(g.y);
            *(__nv_bfloat162*)(y+pos+8*j)=__floats2bfloat162_rn(z.x,z.y);
        }
    }
}
}
