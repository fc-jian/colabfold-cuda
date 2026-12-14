// CF5 opt-in on SM80. Fold gamma into weights, retain W^T beta in float.
// K is 448 or 512. Keep attention, the contraction and the down projection
// in their original precision. No FP8 instructions in this specialization.
#pragma once
#include "cf7_mma.cuh"
namespace cf7 {
inline LF_TLS int tri=0,up=0,precise=0,opts=0;
inline LF_TLS const char* mask=nullptr;
inline void init(int C,int n,bool p16,bool adaptive){
  tri=up=precise=opts=0;mask=nullptr;
  const char* s=getenv("CF7_KERNELS");
  if(!s)return;
  mask=getenv("CF7_MASK");
  if(!cf2::integer(s,opts,1,3) || !mask || strlen(mask)!=104 ||
     strspn(mask,"0123456789abcdef")!=104 || !cf2::tri || ccOf()!=80 ||
     !p16 || !MASK_ALL_ONES || adaptive || mg::WORLD!=1 ||
     n>(C==512?1408:1024) || (C!=512 && C!=448) ||
     (C==448?!M.flag("trunk.dialect.pairMixer"):!M.flag("trunk.dialect.structuralTokens"))){
    fprintf(stderr,"CF7 unsupported shape, hardware or precision policy\n");lfExit(2);
  }
}
inline bool use(const std::string& k,int flag){
  if(!(opts&flag))return false;
  const char *msa="trunk.msaBlocks.",*mx="trunk.pairMixerBlocks.",*pf="trunk.pairformerBlocks.";
  int i=-1;
  if(k.rfind(msa,0)==0)i=atoi(k.c_str()+strlen(msa));
  else if(k.rfind(mx,0)==0)i=4+atoi(k.c_str()+strlen(mx));
  else if(k.rfind(pf,0)==0 && !M.flag("trunk.dialect.pairMixer"))i=4+atoi(k.c_str()+strlen(pf));
  if(i<0 || i>=52)return false;
  auto digit=[](char c){return c<='9'?c-'0':c-'a'+10;};
  int bits=digit(mask[i*2])*16+digit(mask[i*2+1]);
  return bits & (flag==2?16:k.find(".triangleMultiplicationIncoming")!=std::string::npos?2:1);
}
__device__ __forceinline__ int nearest(float v){
  return max(-127,min(127,__float2int_rn(v)));
}
template<int K,bool Pad>
__global__ void center(const B* x,S* out,float* scale,int rows,int n,int np){
  int r=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
  if(r>=rows)return;
  int i=Pad?r/np:0,j=r-i*np;
  bool valid=!Pad || (i<n && j<n);
  int row=Pad?i*n+j:r;
  float v[16],sum=0;
  #pragma unroll
  for(int t=0;t<2;++t){
    int off=t*256+l*8;
    uint4 raw=(valid && off<K)?*reinterpret_cast<const uint4*>(x+row*K+off):make_uint4(0,0,0,0);
    #pragma unroll
    for(int e=0;e<8;++e){
      float a=__bfloat162float(reinterpret_cast<B*>(&raw)[e]);
      v[t*8+e]=a;sum+=a;
    }
  }
  #pragma unroll
  for(int m=16;m;m>>=1)sum+=__shfl_xor_sync(~0u,sum,m);
  float sq=0,peak=1.e-10f;
  #pragma unroll
  for(int t=0;t<16;++t){
    v[t]=l*8+(t/8)*256<K?v[t]-sum*(1.f/K):0.f;
    sq+=v[t]*v[t];peak=fmaxf(peak,fabsf(v[t]));
  }
  #pragma unroll
  for(int m=16;m;m>>=1){
    sq+=__shfl_xor_sync(~0u,sq,m);peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,m));
  }
  if(!l)scale[r]=valid?rsqrtf(sq*(1.f/K)+1.e-5f)*(peak/127.f):-1.f;
  #pragma unroll
  for(int t=0;t<2;++t){
    uint2 q;
    #pragma unroll
    for(int k=0;k<8;++k)reinterpret_cast<S*>(&q)[k]=S(nearest(v[t*8+k]*(127.f/peak)));
    int off=l*8+t*256;
    if(off<K)*reinterpret_cast<uint2*>(out+r*K+off)=q;
  }
}
template<int K,bool Tri>
__global__ void pack(const half* proj,const half* gate,const half* final,
                     const float* gamma,const float* beta,int width,S* out,float2* wb){
  int o=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
  int col=(o/64)*32+o%32,ld=Tri?2*K:width;
  const half* ptr=proj;
  if constexpr(Tri){
    if(o>=4*K){ptr=final;col=o-4*K;ld=K;}
    else if(o&32)ptr=gate;
  }else if(o&32)col+=width/2;
  float v[16],offset=0,mean=0;
  #pragma unroll
  for(int t=0;t<16;++t){
    int k=l*16+t;
    float w=(k<K && (!Tri || o<5*K))?__half2float(ptr[k*ld+col]):0.f;
    v[t]=k<K?w*gamma[k]:0.f;mean+=v[t];
    if(k<K)offset+=w*beta[k];
  }
  #pragma unroll
  for(int m=16;m;m>>=1){
    mean+=__shfl_xor_sync(~0u,mean,m);offset+=__shfl_xor_sync(~0u,offset,m);
  }
  float peak=1.e-10f;
  #pragma unroll
  for(int t=0;t<16;++t){
    if(l*16+t<K)v[t]-=mean*(1.f/K);
    peak=fmaxf(peak,fabsf(v[t]));
  }
  #pragma unroll
  for(int m=16;m;m>>=1)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,m));
  // Minimize the reconstruction error of each column at model load.
  float best=-1.f,gain=0.f,inv=0.f;
  #pragma unroll 1
  for(int trial=0;trial<5;++trial){
    float s=(125.f+trial)/peak,prod=0,ss=1.e-16f;
    #pragma unroll
    for(int t=0;t<16;++t){
      float q=float(nearest(v[t]*s));prod+=q*v[t];ss+=q*q;
    }
    #pragma unroll
    for(int m=16;m;m>>=1){
      prod+=__shfl_xor_sync(~0u,prod,m);ss+=__shfl_xor_sync(~0u,ss,m);
    }
    float quality=prod*(prod/ss);
    if(quality>best){best=quality;gain=s;inv=prod/ss;}
  }
  if(!l)wb[o]=make_float2(inv,offset);
  if(l*16<K){
    uint4 q;
    #pragma unroll
    for(int t=0;t<16;++t)reinterpret_cast<S*>(&q)[t]=S(nearest(v[t]*gain));
    *reinterpret_cast<uint4*>(out+o*K+l*16)=q;
  }
}
struct Packed { S* weight;float2* coeff; };
template<int K,bool Tri> inline void launch(const B* x,const std::string& key,int rows,int width,
    const float* gamma,const float* beta,int n,int np,B* a,B* b,half* gate){
  if(rows<=0 || width%128 || (Tri && (np%8 || rows!=np*np || width!=(5*K+127)/128*128)))lfExit(2);
  static LF_TLS std::map<std::string,Packed> cache;
  static LF_TLS bool init=false;
  if(!init){
    FORGET_HOOKS.push_back([]{
      for(auto &it:cache){
        CK(cudaFreeAsync(it.second.weight,STREAM));CK(cudaFreeAsync(it.second.coeff,STREAM));
      }
      cache.clear();
    });
    smemAttrNamed(gemm<K,Tri>,smemBytes,"cf7::gemm");
    init=true;
  }
  auto& wt=cache[key];
  if(!wt.weight){
    wt={poolAllocT<S>(width*K),poolAllocT<float2>(width)};
    pack<K,Tri><<<width/4,128,0,STREAM>>>(Wh(key+(Tri?".projection":".transition1")),
        Tri?Wh(key+".gate"):nullptr,Tri?Wh(key+".gatingLinear"):nullptr,gamma,beta,width,wt.weight,wt.coeff);
  }
  S* q=scratch<S>("cf7.int8",size_t(rows)*K);
  float* sc=scratch<float>("cf7.scale",rows);
  center<K,Tri><<<(rows+7)/8,256,0,STREAM>>>(x,q,sc,rows,n,np);
  gemm<K,Tri><<<dim3(width/128,(rows+127)/128),128,smemBytes,STREAM>>>(q,wt.weight,sc,wt.coeff,a,b,gate,rows,n,np);
  if(Tri)++tri;else ++up;
}
} // namespace cf7
