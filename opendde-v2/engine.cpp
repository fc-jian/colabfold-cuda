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
    bool client=false, server=false, defaults=false, af3=false, custom=false;
    map<string,string> values;
    vector<string> args;
    for(int i=1;i<argc;i++){
        string a=argv[i];
        auto pos=a.find('=');
        string k=a.substr(0,pos), v=pos==string::npos?"":a.substr(pos+1);
        if(k=="--model" && v!="opendde_v2") return fail("Only --model=opendde_v2 is available");
        if(k=="--preset" || k=="--tri-fast" || k=="--sde-base" ||
           k.compare(0,10,"--adaptive")==0 || k=="--sample-batch" || k=="--seed-batch" ||
           k=="--original" || k=="--cf5" || k=="--no-fp8" || k=="--exact")
            return fail(k+" is unavailable in this OpenDDE v2 build");
        if(a.empty() || (a.rfind("--",0)!=0 && a!="-h")) return fail("Use native --flag=value arguments");
        if(k=="--recycles" || k=="--steps" || k=="--samples" || k=="--max-msa" ||
           k=="--recycle-tolerance" || k=="--model" || k=="--server" || k=="--serve"){
            if(v.empty() || (values.count(k) && values[k]!=v)) return fail("Invalid or conflicting "+k);
        }
        values[k]=v;
        client |= k=="--server"; server |= k=="--serve";
        defaults |= a=="--defaults"; af3 |= a=="--af3-defaults";
        custom |= a=="--no-churn" || k=="--schedule-split" || k=="--sigma-max" ||
                  (k=="--update" && v!="exponential") || (k=="--schedule" && v!="geometric");
        args.push_back(a);
    }
    if(defaults && af3) return fail("Choose one of --defaults and --af3-defaults");
    if(server && client) return fail("Choose one of --serve and --server");
    if(server && (values.count("--batch") || values.count("--job") || values.count("--sequence")))
        return fail("--serve takes no input");
    if(values.count("--gpus") && values["--gpus"]!="1" && values["--gpus"]!="all")
        return fail("OpenDDE v2 uses one GPU");
    if(values.count("--batch") && values.count("--out")) return fail("--batch names outputs on each line");
    if(!server && !values.count("--batch") && !values.count("--job") && !values.count("--sequence"))
        return fail("Provide --job, --sequence, --batch or --serve");
    bool hasR=values.count("--recycles"), hasS=values.count("--steps");
    bool adaptive=!hasR && !hasS && !defaults && !af3 && !values.count("--recycle-tolerance");
    int rec=af3?10:(defaults || hasS?9:19), steps=af3 || defaults?200:144, samples=5;
    if(hasR && !whole(values["--recycles"],0,rec)) return fail("--recycles needs a nonnegative integer");
    if(hasS && !whole(values["--steps"],1,steps)) return fail("--steps needs a positive integer");
    if(values.count("--samples") && !whole(values["--samples"],1,samples)) return fail("--samples needs a positive integer");
    if(values.count("--recycle-tolerance")) {
        const char* s=values["--recycle-tolerance"].c_str();
        char* end=nullptr;
        double x=strtod(s,&end);
        if(*end || !isfinite(x) || x<0) return fail("Invalid --recycle-tolerance");
    }
    if(!values.count("--model")) args.push_back("--model=opendde_v2");
    if(!server && !values.count("--max-msa")) args.push_back("--max-msa=1280");
    int base=!custom && (steps==128 || steps==144) ? 200 : 0;
    if(!client) {
        if(!hasR) args.push_back("--recycles="+to_string(rec));
        if(!hasS) args.push_back("--steps="+to_string(steps));
        if(!values.count("--samples")) args.push_back("--samples=5");
        if(adaptive) args.push_back("--adaptive-recycle");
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
}
