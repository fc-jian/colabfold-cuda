#include "../cycles.h"
#include "../common/plan.h"
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <unistd.h>
#ifndef ROUTE_TEST
#include <cuda_runtime_api.h>
#endif

struct Device {
    int count = 0, major = 0, minor = 0, runtime = 0, driver = 0;
    std::string name;

    const char *target() const {
        if (major == 8) return "sm80";
        if (major == 9 && minor == 0) return "sm90a";
        return nullptr;
    }
    bool optimized() const {
        return count == 1 && minor == 0 &&
            ((major == 8 && name.find("A100") != std::string::npos) ||
             (major == 9 && name.find("H100") != std::string::npos));
    }
};

static Device device() {
    Device d;
#ifdef ROUTE_TEST
    std::cin >> d.count >> d.major >> d.minor >> d.name;
#else
    cudaDeviceProp p{};
    if (cudaGetDeviceCount(&d.count) != cudaSuccess || d.count < 1 ||
        cudaGetDeviceProperties(&p, 0) != cudaSuccess) return Device{};
    d.major = p.major;
    d.minor = p.minor;
    d.name = p.name;
    cudaRuntimeGetVersion(&d.runtime);
    cudaDriverGetVersion(&d.driver);
#endif
    return d;
}

static int error(const std::string &s) {
    std::cerr << "Error: " << s << '\n';
    return 2;
}
static int show(const char *path) {
    std::ifstream f(path);
    if (!f) return error("Missing image metadata");
    std::cout << f.rdbuf();
    return 0;
}

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--info") return show("/opt/build-manifest.json");
        CyclePlan plan(argc,argv);
        if (plan.help || argc==1) return show("/.singularity.d/runscript.help");
        bool portable=false;
        std::vector<std::string> args;
        for (auto& a:plan.args) {
            if (a=="--portable") { portable=true; continue; }
            if (plan.query && a.rfind("--model=",0)!=0 && a.rfind("--gpus=",0)!=0)
                return error("Use --show-target with model, device and budget options only");
            args.push_back(a);
        }
        if(portable && plan.original) return error("Choose either --portable or --original");
        if(plan.client && (plan.hasLo || plan.hasHi || plan.hasSteps))
            return error("Set cycle and step options on the resident worker");
        Device dev;
        if(!plan.client) dev=device();
        if(!plan.client && (!dev.count || !dev.target()))
            return error("Expected a visible CUDA SM8x or SM90 GPU");
        const std::string arch=plan.client?"sm80":dev.target();
        const bool tuned=!plan.original && !portable && plan.model=="opendde_v2" &&
                         dev.optimized() && !plan.multi;
        const std::string route=plan.original?"original":tuned?"optimized":"portable";
        if (plan.query) {
            std::cout << "{\"target\":\"" << arch << "\",\"route\":\"" << route
                      << "\",\"visible_device\":0,\"compute_capability\":\"" << dev.major << "." << dev.minor
                      << "\",\"cuda_runtime\":" << dev.runtime << ",\"cuda_driver\":" << dev.driver;
            if (!plan.original)
                std::cout << ",\"min_cycle\":" << plan.lo << ",\"max_cycle\":" << plan.hi
                          << ",\"steps\":" << plan.steps << ",\"base\":" << (plan.compressed()?200:0);
            std::cout << "}\n";
            return 0;
        }
        if (plan.original) {
            plan.nativeBudget();
            args=plan.args;
        } else if(!plan.client) {
            args.push_back("--min-cycle="+std::to_string(plan.lo));
            args.push_back("--max-cycle="+std::to_string(plan.hi));
            args.push_back("--steps="+std::to_string(plan.steps));
        }
        if (tuned) {
            // These selectors are read by CUDA translation units before main.
            if (arch=="sm90a") {
                if(setenv("CF15","auto",1)||setenv("CF17","9200001",1))return 125;
            } else if(setenv("CF18","auto",1)||setenv("CF19_MASK",OPEN_MASK,1))return 125;
        }
        std::string exe="/opt/bin/"+arch+"/"+(tuned?"opendde-v2":plan.original?"cf-af3":"portable");
        std::cerr << "CF27 route=" << route << '\n';
#ifdef ROUTE_TEST
        std::cout << exe << '\n';
        for(const auto& s:args) std::cout << s << '\n';
        return 0;
#else
        std::vector<char*> raw{exe.data()};
        for(auto& a:args)raw.push_back(a.data());
        raw.push_back(nullptr);
        execv(exe.c_str(),raw.data());
        std::perror("cf-cuda launcher");
        return 125;
#endif
    } catch(const std::exception& e) { return error(e.what()); }
}
