#pragma once
#include <charconv>
#include <stdexcept>
#include <string>
#include <vector>

// One cycle means one execution of the trunk, including the initial pass.
// Keep the upstream extra-recycle convention private to the engine adapter.
struct CyclePlan {
    std::string model = "opendde_v2";
    int lo = 0, hi = 0, steps = 0;
    bool hasLo = false, hasHi = false, hasSteps = false, samples = false;
    bool original = false, named = false, custom = false, multi = false;
    bool client = false, worker = false, query = false, help = false, preset = false;
    std::vector<std::string> args;
    bool adaptive() const { return lo < hi; }
    bool dual() const { return model == "opendde_v2" || model == "mol1"; }
    bool compressed() const {
        return !original && dual() && !custom && (steps == 144 || steps == 128);
    }
    int recycles() const { return hi - (model == "chai1" ? 0 : 1); }
    static int positive(const std::string& s, const std::string& key, int limit) {
        int v = 0;
        const char* end = s.data()+s.size();
        auto r = std::from_chars(s.data(), end, v);
        if (r.ec != std::errc() || r.ptr != end || v < 1 || v > limit)
            throw std::invalid_argument(key+" expects an integer in [1,"+std::to_string(limit)+"]");
        return v;
    }
    CyclePlan(int argc, char** argv) {
        using std::string;
        for (int i=1; i<argc; ++i) {
            string a(argv[i]);
            auto p = a.find('=');
            string k=a.substr(0,p), v=p==string::npos?"":a.substr(p+1);
            if (k=="--recycle" || k=="--recycles" || k=="--recycle-tolerance" ||
                k.rfind("--adaptive",0)==0 || k=="--sde-base")
                throw std::invalid_argument("Use --min-cycle and --max-cycle (first pass included)");
            if (k=="--min-cycle" || k=="--max-cycle" || k=="--steps") {
                bool &seen=k=="--min-cycle"?hasLo:k=="--max-cycle"?hasHi:hasSteps;
                if (seen) throw std::invalid_argument("Duplicate "+k);
                if (p==string::npos && i+1<argc) v=argv[++i];
                (k=="--min-cycle"?lo:k=="--max-cycle"?hi:steps)=positive(v,k,k=="--steps"?65535:1024);
                seen=true;
                continue;
            }
            if (a=="--original") { original=true; continue; }
            if (a=="--show-target") { query=true; continue; }
            if (k=="--model") {
                if (v.empty() || (named && v!=model)) throw std::invalid_argument("Specify one --model=NAME");
                if (v.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")!=string::npos)
                    throw std::invalid_argument("Invalid model");
                named=true; model=v;
            }
            if (a=="--defaults" || a=="--af3-defaults") preset=true;
            samples |= k=="--samples";
            client |= k=="--server"; worker |= k=="--serve";
            help |= a=="--help" || a=="-h";
            multi |= k=="--gpus" && v!="1";
            custom |= a=="--no-churn" || k=="--schedule-split" || k=="--sigma-max" ||
                      (k=="--update" && v!="exponential") || (k=="--schedule" && v!="geometric");
            args.push_back(a);
        }
        if (client && worker) throw std::invalid_argument("Choose --serve or --server");
        if (preset && !original) throw std::invalid_argument("Use cycle bounds and --steps, or --original for upstream presets");
        if (original && (hasLo || hasHi) && !named) throw std::invalid_argument("Specify --model=NAME for original cycle overrides");
        if (!hasLo) lo=model=="opendde_v2"?8:model=="mol1"?20:10;
        if (!hasHi) hi=dual()?20:10;
        // A single outlying bound clamps the unspecified endpoint.
        if (lo>hi && !hasLo) lo=hi;
        if (lo>hi && !hasHi) hi=lo;
        if (lo>hi) throw std::invalid_argument("--min-cycle cannot exceed --max-cycle");
        if (!hasSteps) steps=dual()?144:200;
        if (original && (hasLo || hasHi) && adaptive())
            throw std::invalid_argument("An unmodified original engine requires fixed cycle counts");
        if (!original && !named) args.push_back("--model="+model);
    }
    void nativeBudget() {
        if (!original || hasLo || hasHi) args.push_back("--recycles="+std::to_string(recycles()));
        if (!original || hasSteps) args.push_back("--steps="+std::to_string(steps));
        if (!original && !samples && model=="opendde_v2") args.push_back("--samples=5");
    }
};
