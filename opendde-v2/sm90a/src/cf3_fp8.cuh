// The SM90a main loop and the two result layouts are generated from the pinned
// implementation. Inputs are centered *before* FP8 rounding. Normalization's
// learned offset stays out of the low-precision dot product.
#pragma once
#include "cf4_policy.cuh"
namespace cf3 {
using B = __nv_bfloat16;
using E = __nv_fp8_e4m3;
struct Plan {
  int bits=0, rotate=0, lo=0, hi=48, grid=0;
  int tri=0, up=0, out=0, att=0, down=0, qkv=0;
  // bits 1=triangle, 2=transition, 4=32-column output, 8=FP16 PV.
  bool use(const std::string& key,int f) const {
    if(!(bits&f) || !cf4::allow(key,f))return false;
    if(key.rfind("trunk.pairMixerBlocks.",0)==0)return true;
    if(key.rfind("trunk.pairformerBlocks.",0)==0 && M.flag("trunk.dialect.pairMixer"))return false;
    if(f==4 || f==8)return key.rfind("trunk.",0)==0;
    const char* root="trunk.pairformerBlocks.";
    if(key.rfind(root,0)!=0)return lo==0 && key.rfind("trunk.msaBlocks.",0)==0;
    int id=atoi(key.c_str()+strlen(root));
    return id>=lo && id<hi;
  }
};
inline LF_TLS Plan plan;
inline void configure(){
  plan=Plan{};
  const char* opt=getenv("CF3_PLAN");
  if(!opt)return;
  char end=0;
  if(sscanf(opt,"%d,%d,%d,%d,%d%c",&plan.bits,&plan.rotate,&plan.lo,&plan.hi,&plan.grid,&end)!=5 ||
     plan.bits<1 || plan.bits>63 || ((plan.bits&16) && !(plan.bits&2)) || plan.rotate<0 || plan.rotate>1 ||
     plan.lo<0 || plan.lo>=plan.hi || plan.hi>48 || plan.grid<0 || plan.grid>2 ||
     !cf2::tri || !hopperKernels() || !MASK_ALL_ONES || mg::WORLD!=1 || proc().noFp8) {
    fprintf(stderr,"Invalid CF3_PLAN or unsupported execution path\n"); lfExit(2);
  }
}
__device__ __forceinline__ void rotate8(float *a){
  // Orthogonal up to sqrt(8). Same signed butterflies on both inputs.
  #pragma unroll
  for(int i=0;i<8;i++) if((0xb2>>i)&1)a[i]=-a[i];
  #pragma unroll
  for(int b=1;b<=4;b*=2){
    #pragma unroll
    for(int j=0;j<8;j++) if(!(j&b)){
      float x=a[j],y=a[j+b]; a[j]=x+y; a[j+b]=x-y;
    }
  }
}
__device__ __forceinline__ unsigned short fp8x2(float x,float y){
  unsigned short t;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(t) : "f"(y),"f"(x));
  return t;
}
template<bool ROT, bool PAD, int C=512>
__global__ void packRows(const B* __restrict__ in,E* __restrict__ out,float* __restrict__ scales,
                        int rows,int n,int np){
  int r=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
  if(r>=rows)return;
  int i=PAD?r/np:0,j=r-i*np;
  bool valid=!PAD || (i<n && j<n);
  int source=PAD?i*n+j:r;
  float v[16],sum=0;
  #pragma unroll
  for(int t=0;t<2;t++){
    uint4 word=valid && lane*8+t*256<C?*reinterpret_cast<const uint4*>(in+source*C+lane*8+t*256):make_uint4(0,0,0,0);
    #pragma unroll
    for(int k=0;k<8;k++){
      v[8*t+k]=__bfloat162float(reinterpret_cast<const B*>(&word)[k]);
      sum+=v[8*t+k];
    }
  }
  #pragma unroll
  for(int m=16;m;m>>=1)sum+=__shfl_xor_sync(~0u,sum,m);
  float sumsq=0,peak=1.e-10f;
  #pragma unroll
  for(int k=0;k<16;k++){
    v[k]=(lane*8+(k/8)*256<C)?v[k]-sum*(1.f/C):0.f; sumsq+=v[k]*v[k];
  }
  if constexpr(ROT){rotate8(v);rotate8(v+8);}
  #pragma unroll
  for(int k=0;k<16;k++)peak=fmaxf(peak,fabsf(v[k]));
  #pragma unroll
  for(int m=16;m;m>>=1){
    sumsq+=__shfl_xor_sync(~0u,sumsq,m);
    peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,m));
  }
  float scale=448.f/peak;
  if(lane==0)scales[r]=rsqrtf(sumsq*(1.f/C)+1e-5f)*(peak*(1.f/448));
  #pragma unroll
  for(int t=0;t<2;t++){
    uint2 word;
    #pragma unroll
    for(int k=0;k<4;k++)
      reinterpret_cast<unsigned short*>(&word)[k]=fp8x2(v[t*8+2*k]*scale,v[t*8+2*k+1]*scale);
    *reinterpret_cast<uint2*>(out+r*512+lane*8+t*256)=word;
  }
}
// Each output channel gets a separately fitted scale. Search one exponent
// interval, fitting a real-valued least-squares rescale for each FP8 codebook.
// The projection onto the all-ones vector vanishes on centered inputs.
template<bool TRI,bool ROT,int C=512>
__global__ void fitK(const half* proj,const half* gate,const half* finalGate,
                     const float* gamma,const float* beta,int width,E* dst,float* scale,float* bias){
  int o=blockIdx.x*4+threadIdx.x/32, l=threadIdx.x%32;
  int col=o/256*128+o%128, ld=TRI?2*C:width;
  const half* src=proj;
  if constexpr(TRI) {
    if(o>=4*C){src=finalGate;col=o-4*C;ld=C;}
    else if(o&128)src=gate;
  } else if(o&128)col+=width/2;
  float a[16],bs=0.f,mean=0.f;
  #pragma unroll
  for(int t=0;t<16;t++){
    int k=l*16+t;
    if(k>=C || (TRI && o>=5*C)){a[t]=0.f;continue;}
    float h=__half2float(src[k*ld+col]);
    a[t]=h*gamma[k]; mean+=a[t]; bs+=h*beta[k];
  }
  #pragma unroll
  for(int m=16;m;m>>=1){
    bs+=__shfl_xor_sync(~0u,bs,m);
    mean+=__shfl_xor_sync(~0u,mean,m);
  }
  #pragma unroll
  for(int t=0;t<16;t++)if(l*16+t<C)a[t]-=mean*(1.f/C);
  if constexpr(ROT){rotate8(a);rotate8(a+8);}
  float peak=1e-10f;
  #pragma unroll
  for(int t=0;t<16;t++)peak=fmaxf(peak,fabsf(a[t]));
  #pragma unroll
  for(int m=16;m;m>>=1)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,m));
  float best=-1.f,gain=0.f,inv=0.f;
  #pragma unroll 1
  for(int b=0;b<6;b++){
    float s=(248.f+b*40.f)/peak,dot=0.f,norm=1.e-16f;
    #pragma unroll
    for(int t=0;t<16;t++){
      float q=float(E(a[t]*s));
      dot+=q*a[t];norm+=q*q;
    }
    #pragma unroll
    for(int m=16;m;m>>=1){
      dot+=__shfl_xor_sync(~0u,dot,m);
      norm+=__shfl_xor_sync(~0u,norm,m);
    }
    float quality=dot*(dot/norm);
    if(quality>best){best=quality;gain=s;inv=dot/norm;}
  }
  if(l==0){scale[o]=inv*(ROT?.125f:1.f);bias[o]=bs;}
  uint4 word;
  #pragma unroll
  for(int j=0;j<8;j++)
    reinterpret_cast<unsigned short*>(&word)[j]=fp8x2(a[2*j]*gain,a[2*j+1]*gain);
  *reinterpret_cast<uint4*>(dst+o*512+l*16)=word;
}
struct Packed {E* w;float *scale,*bias;};
template<bool TRI,bool ROT,int C=512>
inline Packed weights(const std::string& key,int width,const float* gamma,const float* beta){
  static LF_TLS std::map<std::string,Packed> cache;
  static LF_TLS bool hook=false;
  if(!hook){
    FORGET_HOOKS.push_back([]{
      for(auto &kv:cache){
        CK(cudaFreeAsync(kv.second.w,STREAM)); CK(cudaFreeAsync(kv.second.scale,STREAM));
        CK(cudaFreeAsync(kv.second.bias,STREAM));
      }cache.clear();
    });hook=true;
  }
  auto it=cache.find(key);if(it!=cache.end())return it->second;
  Packed w{poolAllocT<E>(width*512),poolAllocT<float>(width),poolAllocT<float>(width)};
  fitK<TRI,ROT,C><<<width/4,128,0,STREAM>>>(Wh(key+(TRI?".projection":".transition1")),
      TRI?Wh(key+".gate"):nullptr,TRI?Wh(key+".gatingLinear"):nullptr,gamma,beta,width,w.w,w.scale,w.bias);
  return cache[key]=w;
}
} // cf3

