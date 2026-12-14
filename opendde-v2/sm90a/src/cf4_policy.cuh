// Runtime masks and shadow measurements for the 4 MSA + 48 Pairformer updates.
// Keep the original trajectory: no diagnostic output is ever recycled.
#pragma once
namespace cf4 {
using BF=__nv_bfloat16;
struct Totals {
  double sq, ref, update, err, extra, count, tail, clip, under;
  unsigned peak, maxerr;
};
struct Config{
  int mask[52]{}, exp[52][3]{}, pass=0, warm=0, test=0, slot=-1;
  bool probing=false,enabled=false;
  Totals* stats=nullptr;
  size_t taps=0;
};
inline LF_TLS Config cfg;
inline int layer(const std::string& s){
  const char* p="trunk.pairformerBlocks.",*m="trunk.msaBlocks.";
  const char* mx="trunk.pairMixerBlocks.";
  if(s.rfind(mx,0)==0)return atoi(s.c_str()+strlen(mx))+4;
  if(s.rfind(p,0)==0)return atoi(s.c_str()+strlen(p))+4;
  if(s.rfind(m,0)==0)return atoi(s.c_str()+strlen(m));
  return -1;
}
inline void bad(){fprintf(stderr,"Invalid CF4 policy or incompatible path\n");lfExit(2);}
inline void init(int plan,int nPass,bool adaptive){
  cfg=Config{};
  auto *mask=getenv("CF4_MASK"),*scale=getenv("CF4_SCALE"),*warm=getenv("CF4_WARM"),*probe=getenv("CF4_PROBE");
  if(!mask&&!scale&&!warm&&!probe)return;
  if(plan!=51 || adaptive || !mask || strlen(mask)!=104 || (scale && strlen(scale)!=156))bad();
  cfg.enabled=true;
  if(probe){if(strcmp(probe,"1") || scale || warm)bad();cfg.probing=true;}
  if(warm && !cf2::integer(warm,cfg.warm,1,nPass-3))bad();
  for(int l=0;l<52;l++){
    auto nibble=[](char c){if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;bad();return 0;};
    int v=cfg.mask[l]=16*nibble(mask[2*l])+nibble(mask[2*l+1]);
    if(v>63 || ((v&32) && !(v&16)) || (probe && v!=63))bad();
    for(int k=0;k<3;k++){
      int e=scale?scale[l*3+k]-'0':0;
      if(e<0||e>9)bad();
      cfg.exp[l][k]=e;
    }
  }
  printf("CF4 mask=%s scale=%s warm=%d probe=%d\n",mask,scale?scale:"base",cfg.warm,int(cfg.probing));
}
inline int direction(const std::string& s){return s.find(".pairAttention2")!=std::string::npos;}
inline float gain(const std::string& s,int k){
  int l=layer(s);if(!cfg.enabled || l<0 || l>=52)return 4.f;
  return 4.f/float(1<<cfg.exp[l][k]);
}
inline bool allow(const std::string& key,int flag){
  if(!cfg.enabled)return true;
  int l=layer(key);
  if(l<0)return false;
  if(l>=52)return false;
  int m=cfg.probing?cfg.test:(cfg.pass<cfg.warm?0:cfg.mask[l]);
  if(flag==1)return m & (key.find(".triangleMultiplicationIncoming")!=std::string::npos?2:1);
  if(flag==32)return m & (4<<direction(key));
  return flag==2?(m&16):flag==16?(m&32):false;
}
__device__ inline void reduce(double *out,float v){
  for(int i=16;i;i>>=1)v+=__shfl_down_sync(0xffffffff,v,i);
  if(!(threadIdx.x&31))atomicAdd(out,double(v));
}
__device__ inline void maximum(unsigned* out,float v){
  for(int i=16;i;i>>=1)v=fmaxf(v,__shfl_down_sync(0xffffffff,v,i));
  if(!(threadIdx.x&31))atomicMax(out,__float_as_uint(v));
}
// ACT: pre-quantization range. DIFF: errors of the actual residual update.
// One partial sum per warp in FP32, global accumulation in FP64.
template<class T,bool ACT>
__global__ void tally(const T* x,const BF* ref,const BF* q,const BF* extra,size_t n,Totals* o) {
  float a=0,b=0,c=0,d=0,e=0,top=0,peak=0,clip=0,tail=0,under=0,num=0;
  for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=size_t(gridDim.x)*blockDim.x){
    float v=float(x[j]);
    if constexpr(ACT){
      num+=1; a+=v*v; peak=fmaxf(peak,fabsf(v));
      clip+=fabsf(v)>112.f; tail+=fabsf(v)>16.f;
      under+=v!=0.f && fabsf(v)<0.000244140625f;
    }else{
      float r=float(ref[j]),u=float(q[j]);
      b+=r*r;c+=(r-v)*(r-v);d+=(u-r)*(u-r);top=fmaxf(top,fabsf(u-r));
      if(extra){float z=float(extra[j])-u;e+=z*z;}
    }
  }
  if constexpr(ACT){
    reduce(&o->sq,a);reduce(&o->count,num);reduce(&o->tail,tail);
    reduce(&o->clip,clip);reduce(&o->under,under);maximum(&o->peak,peak);
  }else{
    reduce(&o->ref,b);reduce(&o->update,c);reduce(&o->err,d);reduce(&o->extra,e);
    maximum(&o->maxerr,top);
  }
}
template<class T> inline void tap(const T* x,size_t n,int index){
  if(!cfg.probing || cfg.slot<0)return;
  tally<T,true><<<1024,256,0,STREAM>>>(x,nullptr,nullptr,nullptr,n,cfg.stats+index);
  cfg.taps+=n;
}
inline float asFloat(unsigned u){float f;memcpy(&f,&u,4);return f;}
inline void emit(int l,int op,const Totals& o){
  printf("CF4STAT %d %d %d %.0f %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.0f %.0f %.0f\n",
       cfg.pass+1,l,op,o.count,o.sq,o.ref,o.update,o.err,o.extra,asFloat(o.peak),
       asFloat(o.maxerr),o.tail,o.clip,o.under);
}
template<class Op>
void shadow(float* pair,int n,int layerId,int op,Op run){
  size_t z=size_t(n)*n*512;
  BF *x0=scratch<BF>("cf4.initial",z),*temp=scratch<BF>("cf4.trial",z);
  BF *other=op==4?scratch<BF>("cf4.extra",z):nullptr;
  auto* stats=scratch<Totals>("cf4.stats",2);
  CK(cudaMemsetAsync(stats,0,2*sizeof(Totals),STREAM));
  cfg.stats=stats;cfg.taps=0;cfg.slot=op;
  CK(cudaMemcpyAsync(x0,pair,z*sizeof(BF),cudaMemcpyDeviceToDevice,STREAM));
  CK(cudaMemcpyAsync(temp,pair,z*sizeof(BF),cudaMemcpyDeviceToDevice,STREAM));
  if(op<=1 || op==4)tap(x0,z,0);
  cfg.test=0;run(pair); // only this reference path modifies the trajectory
  cfg.test=1<<op;run(reinterpret_cast<float*>(temp));
  if(op==4){
    CK(cudaMemcpyAsync(other,x0,z*sizeof(BF),cudaMemcpyDeviceToDevice,STREAM));
    cfg.test=48;run(reinterpret_cast<float*>(other));
  }
  cfg.test=0;cfg.slot=-1;
  auto* ref=reinterpret_cast<BF*>(pair);
  tally<BF,false><<<1024,256,0,STREAM>>>(x0,ref,temp,other,z,stats);
  if(other)tally<BF,false><<<1024,256,0,STREAM>>>(x0,ref,other,nullptr,z,stats+1);
  Totals t[2];
  CK(cudaMemcpyAsync(t,stats,sizeof(t),cudaMemcpyDeviceToHost,STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if(t[0].count!=double(z) || (other && t[1].count<z))bad();
  emit(layerId,op,t[0]);if(other)emit(layerId,5,t[1]);
}
} // cf4

