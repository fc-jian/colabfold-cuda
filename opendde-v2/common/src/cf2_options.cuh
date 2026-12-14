#pragma once
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <string>
namespace cf2 {
inline bool tri=false,adaptive=false;
inline int minPass=8,maxPass=20,sourceSteps=0;
inline double rms=.35;
inline int calls=0;
inline bool integer(const char* s,int& out,int low,int high) {
  if(!*s || strspn(s,"0123456789")!=strlen(s)) return false;
  char* end=nullptr;
  long k=strtol(s,&end,10);
  if(*end || k<low || k>high) return false;
  out=int(k); return true;
}
inline bool options(int& argc,char** argv) {
  int tail=1, nr=-1;
  bool tune=false, cap=false, conflict=false, server=false, exact=false;
  std::string model;
  for(int i=1;i<argc;++i){
    const char* s=argv[i];
    if(!strcmp(s,"--help") || !strcmp(s,"-h"))
      printf("cf2 options: --adaptive-recycle [--adaptive-min=8 --adaptive-max=20 --adaptive-rms=0.35] (actual passes), --tri-fast, --sde-base=200 (use --steps for actual denoiser calls)\n");
    if(!strcmp(s,"--adaptive-recycle")) { adaptive=true; continue; }
    if(!strncmp(s,"--adaptive-min=",15)) { if(!integer(s+15,minPass,3,1024))return false; tune=true; continue; }
    if(!strncmp(s,"--adaptive-max=",15)) { if(!integer(s+15,maxPass,3,1024))return false; tune=cap=true; continue; }
    if(!strncmp(s,"--adaptive-rms=",15)) {
      char* e=nullptr; rms=strtod(s+15,&e);
      if(*e || !(rms>0 && rms<=1) || !std::isfinite(rms)) return false;
      tune=true;continue;
    }
    if(!strcmp(s,"--tri-fast")) { tri=true;continue; }
    if(!strncmp(s,"--sde-base=",11)) { if(!integer(s+11,sourceSteps,3,4096))return false; continue; }
    if(!strncmp(s,"--model=",8)) model=s+8;
    if(!strncmp(s,"--recycles=",11)) { if(!integer(s+11,nr,0,1023)) nr=-2; }
    if(!strncmp(s,"--recycle-tolerance=",20)) conflict=true;
    if(!strncmp(s,"--serve",7))server=true;
    if(!strcmp(s,"--exact"))exact=true;
    argv[tail++]=argv[i];
  }
  argc=tail;argv[tail]=nullptr;
  if(tune && !adaptive)return false;
  if(!adaptive && !tri && !sourceSteps)return true;
  if((model!="opendde_v2" && model!="mol1") || (tri && exact))return false;
  if(adaptive){
    if(conflict || nr==-2 || (cap && nr>=0 && nr+1!=maxPass))return false;
    if(nr>=0) maxPass=nr+1;
    if(minPass>maxPass)return false;
  }
  printf("CF2 model=%s adaptive=%d min=%d max=%d rms=%.9g tri=%d base=%d\n",model.c_str(),adaptive,minPass,maxPass,rms,tri,sourceSteps);
  return true;
}
} // cf2
