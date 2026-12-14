#pragma once
#include "cycles.h"
#include <cstdlib>
#include <cstdio>

namespace cf2 {
inline bool adaptive=false, dual=false;
inline int minPass=8, maxPass=20, sourceSteps=0;
inline double rms=.35;
inline std::vector<std::string> options;
inline std::vector<char*> pointers;

inline bool configure(int& argc, char**& argv) {
    try {
        CyclePlan plan(argc,argv);
        if(plan.original || plan.query) throw std::invalid_argument("Use the image dispatcher for --original or --show-target");
        dual=plan.dual();
        adaptive=plan.adaptive();
        minPass=plan.lo;
        maxPass=plan.hi;
        sourceSteps=plan.compressed()?200:0;
        // Only switch on native-precision fusions for the validated model families.
        int ops=plan.model=="mol1"?31:(plan.model=="protenix2" || plan.model=="opendde_v2")?15:0;
        for (auto& a:plan.args) if(a=="--exact")ops=0;
        if(setenv("MOL23",std::to_string(ops).c_str(),1)) return false;
        if(!plan.client)plan.nativeBudget();
        options=plan.args;
        pointers={argv[0]};
        for(auto& a:options)pointers.push_back(a.data());
        argc=int(pointers.size());
        pointers.push_back(nullptr);
        argv=pointers.data();
        std::fprintf(stderr,"CF27 model=%s min=%d max=%d steps=%d base=%d ops=%d\n",
                       plan.model.c_str(),minPass,maxPass,plan.steps,sourceSteps,ops);
        return true;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"Error: %s\n",e.what());
        return false;
    }
}
} // namespace cf2
