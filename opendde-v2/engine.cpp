// Link-time wrapper. Only the native CLI
// parses input, shell-quoted batch rows, seed lists and output options.
#include <unistd.h>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "common/plan.h"
#include "cycles.h"
using namespace std;

static int fail(const string& s) {
    cerr << "Error: " << s << '\n';
    return 2;
}
static bool whole(const string& s, int low, int& dest) {
    int n=0;
    auto r=from_chars(s.data(),s.data()+s.size(),n);
    if(r.ec!=errc() || r.ptr!=s.data()+s.size() || n<low || n==2147483647) return false;
    dest=n;
    return true;
}
static void force_env(const char* k,const char* v) {
    if(setenv(k,v,1)!=0) _exit(125);
}
#if CF13_ENGINE != 80 && CF13_ENGINE != 90
#error "Choose CF13_ENGINE=80 or 90"
#endif
extern "C" int __real_main(int,char**);
extern "C" int __wrap_main(int argc,char** argv) {
    try {
    CyclePlan policy(argc,argv);
    if (policy.original || policy.query) return fail("Use the image dispatcher for route selection");
    bool client=policy.client, server=policy.worker;
    if (client && (policy.hasLo || policy.hasHi || policy.hasSteps))
        return fail("Set cycle and step options on the resident worker");
    map<string,string> values;
    for(const auto& a:policy.args){
        auto pos=a.find('=');
        string k=a.substr(0,pos), v=pos==string::npos?"":a.substr(pos+1);
        if(k=="--model" && v!="opendde_v2") return fail("Only --model=opendde_v2 is available");
        if(k=="--preset" || k=="--tri-fast" || k=="--sde-base" ||
           k.compare(0,10,"--adaptive")==0 || k=="--sample-batch" || k=="--seed-batch" ||
           k=="--original" || k=="--cf5" || k=="--no-fp8" || k=="--exact")
            return fail(k+" is unavailable in this OpenDDE v2 build");
        if(a.empty() || (a.rfind("--",0)!=0 && a!="-h")) return fail("Use native --flag=value arguments");
        if(k=="--samples" || k=="--max-msa" ||
           k=="--model" || k=="--server" || k=="--serve"){
            if(v.empty() || (values.count(k) && values[k]!=v)) return fail("Invalid or conflicting "+k);
        }
        values[k]=v;
    }
    if(server && (values.count("--batch") || values.count("--job") || values.count("--sequence")))
        return fail("--serve takes no input");
    if(values.count("--gpus") && values["--gpus"]!="1" && values["--gpus"]!="all")
        return fail("OpenDDE v2 uses one GPU");
    if(values.count("--batch") && values.count("--out")) return fail("--batch names outputs on each line");
    if(!server && !values.count("--batch") && !values.count("--job") && !values.count("--sequence"))
        return fail("Provide --job, --sequence, --batch or --serve");
    int samples=5, msa=0;
    if(values.count("--samples") && !whole(values["--samples"],1,samples)) return fail("Invalid sample count");
    if(values.count("--max-msa") && !whole(values["--max-msa"],1,msa)) return fail("Invalid MSA depth");
    const bool adaptive=policy.adaptive() && policy.hi>=3;
    const int rec=policy.recycles(), steps=policy.steps, base=policy.compressed()?200:0;
    auto &args=policy.args;
    if(!client){
        policy.nativeBudget();
        if(adaptive) {
            args.push_back("--adaptive-recycle");
            args.push_back("--adaptive-min="+to_string(max(3,policy.lo)));
            args.push_back("--adaptive-max="+to_string(policy.hi));
        }
        if(base) args.push_back("--sde-base=200");
        args.push_back("--tri-fast");
    }
    for(auto k:{"CF3_PLAN","CF3_REFINE","CF4_MASK","CF4_SCALE","CF4_PROBE","CF4_WARM",
                "CF7_KERNELS","CF7_MASK","CFPERF_CHECK","CF5_SAMPLE_BATCH"}) unsetenv(k);
    constexpr bool amp=CF13_ENGINE==80;
    force_env("CF5_SAMPLE_BATCH","auto");
    if(amp){
        force_env("CF18","auto");
        force_env("CF19_MASK",OPEN_MASK);
        force_env("CF7_KERNELS","3");
        force_env("CF7_MASK",OPEN_MASK);
        fprintf(stderr,"CF19 sm80 mask=%s\n",OPEN_MASK);
    } else {
        force_env("CF15","auto");
        force_env("CF17","9200001");
        force_env("CF3_PLAN","51,0,0,48,0");
        force_env("CF4_MASK",OPEN_GUARD16);
        force_env("CF4_SCALE",OPEN_SCALE);
    }
    if(!client) fprintf(stderr,"CF13 arch=%s model=opendde_v2 precision=%s sample_batch=auto adaptive=%d recycles=%d steps=%d base=%d\n",
            amp?"sm80":"sm90a",amp?"int8":"fp8",int(adaptive),rec,steps,base);
    vector<char*> raw{argv[0]};
    for(auto& a:args) raw.push_back(a.data());
    raw.push_back(nullptr);
    return __real_main(int(raw.size())-1,raw.data());
    } catch(const std::exception& e) { return fail(e.what()); }
}
