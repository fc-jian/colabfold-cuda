// OpenDDE v2 and Mol-1 early exit. Compiled after trunk.cuh. Off unless explicitly requested.
// Each warp reads two contiguous logit rows and handles up to 128 bins for one unordered pair.
// The symmetric matrix is never materialised. Keep one private expectation per pair across passes.
#pragma once
namespace cfperf {
struct Partial { double all, cross; unsigned count, inter, invalid; };

__global__ void changeDist(const float* __restrict__ raw, const int* __restrict__ chain,
                         int n, int bins, float fb, float lb, float scale, float* __restrict__ prior, Partial* __restrict__ part, bool first) {
  const unsigned lane=threadIdx.x & 31;
  const unsigned i=blockIdx.y, j=blockIdx.x*8 + (threadIdx.x>>5);
  if (j>=n || j<=i) return;
  const size_t k=(size_t)i*n+j, kT=(size_t)j*n+i;
  float v[4], hi=-INFINITY;
  #pragma unroll
  for (int t=0;t<4;++t) {
    const unsigned b=lane+t*32;
    v[t]=b<bins?(raw[k*bins+b]+raw[kT*bins+b])*scale:-INFINITY;
    hi=fmaxf(hi,v[t]);
  }
  #pragma unroll
  for (int s=16;s;s>>=1) hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,s));
  float z=0.f, d=0.f;
  #pragma unroll
  for (int t=0;t<4;++t) {
    const unsigned b=lane+t*32;
    // OpenDDE breaks in contactBinsDevice: first 2.25, last 25.75. Open bins use the endpoint.
    float x=b==0?fb:b==bins-1?lb:fb+((lb-fb)/(bins-2))*(float(b)-0.5f);
    float a=expf(v[t]-hi);
    z+=a; d+=a*x;
  }
  #pragma unroll
  for (int s=16;s;s>>=1) {
    z+=__shfl_xor_sync(0xffffffff,z,s);
    d+=__shfl_xor_sync(0xffffffff,d,s);
  }
  if (lane==0) {
    const float val=d/z;
    const float diff=first?0.f:val-prior[k];
    const bool bad=!(isfinite(diff)&&isfinite(val)&&val>0.f);
    prior[k]=val;
    // No contention between blocks or seeds. A second reduction has deterministic order.
    part[k].all=bad?0.0:double(diff)*double(diff);
    part[k].cross=chain[i]==chain[j]?0.0:part[k].all;
    part[k].count=1; part[k].inter=unsigned(chain[i]!=chain[j]); part[k].invalid=unsigned(bad);
  }
}
__global__ void finishDist(const Partial* __restrict__ part, int n, Partial* __restrict__ dst) {
  __shared__ Partial sm[256];
  Partial a{};
  const unsigned tid=threadIdx.x;
  for (int k=tid;k<n*n;k+=256) {
    if (k/n>=k%n) continue;
    Partial b=part[k];
    a.all+=b.all; a.cross+=b.cross; a.inter+=b.inter; a.invalid+=b.invalid; a.count+=b.count;
  }
  sm[tid]=a;
  __syncthreads();
  for (int s=128;s;s>>=1) {
    if (tid<s) {
      sm[tid].all+=sm[tid+s].all; sm[tid].cross+=sm[tid+s].cross;
      sm[tid].count+=sm[tid+s].count; sm[tid].inter+=sm[tid+s].inter; sm[tid].invalid+=sm[tid+s].invalid;
    }
    __syncthreads();
  }
  if (tid==0) *dst=sm[0];
}
} // namespace cfperf

struct PerfRecycle {
  bool active=false, verify=false;
  int limit=0, floor=0, stable=0, bins=0;
  float fb=0,lb=0,scale=1;
  double tolerance=0;
  std::vector<double> cpuPrev;
  PerfRecycle(Trunk& t, int last, double original):limit(last+1) {
    if(!cf2::adaptive)return;
    floor=cf2::minPass;tolerance=cf2::rms;
    verify=std::getenv("CFPERF_CHECK")!=nullptr;
    bins=int(M.meta("trunk.distogram.bins")); scale=distogramSymScale();
    bool dde=M.flag("trunk.dialect.structuralTokens");
    fb=dde?2.25f:2.3125f;lb=dde?25.75f:21.6875f;
    if(!(bins>=3 && bins<=128 && M.has("batch.asymId") && MASK_ALL_ONES &&
         mg::WORLD==1 && original==0 && t.n>=2 && t.n<=((dde && ccOf()==80 && t.C==512)?1408:1024) && floor<=limit &&
         limit==cf2::maxPass && !M.flag("trunk.dialect.recycleFromInit"))) {
      fprintf(stderr,"adaptive-recycle unsupported n=%d C=%d bins=%d mask=%d limit=%d\n",
              t.n,t.C,bins,int(MASK_ALL_ONES),limit);lfExit(2);
    }
    printf("CF2 distance bins=%d scale=%g endpoints=%g,%g\n",bins,scale,fb,lb);
    active=true;
  }
  bool stop(Trunk& t,int pass) {
    using namespace cfperf;
    if (pass+1<floor-2 || pass+1>=limit) return false;
    const int n=t.n;
    const size_t P=size_t(n)*n;
    const bool first=(pass+1==floor-2);
    float* raw=scratchNamed<float>("perf.raw",P*bins);
    float* prev=scratchNamed<float>("perf.prev",P);
    Partial* tmp=scratchNamed<Partial>("perf.part",P);
    Partial* sum=scratchNamed<Partial>("perf.total",1);
    distogramHalfP(t.pair,t.p16,raw,P,t.C,bins);
    changeDist<<<dim3((n+7)/8,n),256,0,STREAM>>>(raw,Idev("batch.asymId"),n,bins,fb,lb,scale,prev,tmp,first);
    finishDist<<<1,256,0,STREAM>>>(tmp,n,sum);
    Partial h{};
    CK(cudaMemcpyAsync(&h,sum,sizeof(h),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (h.invalid || h.count!=n*(n-1)/2) { fprintf(stderr,"invalid convergence statistics\n"); lfExit(2); }
    double all=std::sqrt(h.all/h.count), inter=h.inter?std::sqrt(h.cross/h.inter):all;
    if (verify) {
      std::vector<float> v(P*bins); CK(cudaMemcpy(v.data(),raw,P*bins*sizeof(float),cudaMemcpyDeviceToHost));
      const int* chains=M.i("batch.asymId");
      cpuPrev.resize(P);
      double a=0, b=0;
      for (int i=0;i<n;++i) for(int j=i+1;j<n;++j) {
        size_t k=size_t(i)*n+j, l=size_t(j)*n+i;
        double z=0, y=0, m=-INFINITY;
        for(int r=0;r<bins;++r) m=std::max(m,(double(v[k*bins+r])+double(v[l*bins+r]))*scale);
        for(int r=0;r<bins;++r) {
          double w=std::exp((double(v[k*bins+r])+double(v[l*bins+r]))*scale-m);
          z+=w; y+=w*(r==0?fb:r==bins-1?lb:fb+(lb-fb)*(r-.5)/(bins-2));
        }
        double e=first?0:y/z-cpuPrev[k]; cpuPrev[k]=y/z;
        a+=e*e; if(chains[i]!=chains[j]) b+=e*e;
      }
      double err=std::max(std::abs(std::sqrt(a/h.count)-all),std::abs((h.inter?std::sqrt(b/h.inter):std::sqrt(a/h.count))-inter));
      printf("CFPERF_CHECK maxabs=%.10g\n",err);
      if (!(err<2e-5)) lfExit(3);
    }
    stable=!first && all<tolerance && inter<tolerance?stable+1:0;
    bool done=pass+1>=floor && stable>=2;
    printf("CFPERF pass=%d rms=%.7f cross=%.7f streak=%d stop=%d\n",pass+1,all,inter,stable,int(done));
    return done;
  }
};
