// Route once before inference. Leave parsing, numerical policy and all outputs to
// the two unmodified releases. In particular, never retry a partially written run.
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
    bool original = false, help = false, query = false, multi = false;
    bool client = false, worker = false, explicit_model = false;
    std::string model = "opendde_v2";
    std::vector<std::string> args;
    if (argc == 2 && std::string(argv[1]) == "--info")
        return show("/opt/build-manifest.json");
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--original") { original = true; continue; }
        if (arg == "--show-target") { query = true; continue; }
        if (arg == "--model" || arg == "--model=") return error("Use --model=NAME");
        if (arg.rfind("--model=", 0) == 0) {
            auto value = arg.substr(8);
            if (explicit_model && value != model) return error("Conflicting --model values");
            model = value;
            explicit_model = true;
        }
        if (arg.rfind("--gpus=", 0) == 0 && arg != "--gpus=all" && arg != "--gpus=1")
            multi = true;
        client |= arg.rfind("--server=", 0) == 0;
        worker |= arg.rfind("--serve=", 0) == 0;
        help |= arg == "--help" || arg == "-h";
        args.push_back(arg);
    }
    if (client && worker) return error("Choose --server or --serve");
    bool candidate = !original && model == "opendde_v2" && !multi;
    if (!query && candidate && (args.empty() || help)) return show("/.singularity.d/runscript.help");
    if (query) {
        for (const auto &s : args)
            if (s.rfind("--model=", 0) != 0 && s.rfind("--gpus=", 0) != 0)
                return error("--show-target accepts only --model, --gpus and --original");
    }
    // A non-OpenDDE model goes straight to the original launch script, including
    // its own argument defaults, device discovery, help and failure behavior.
    Device dev;
    if (query || (candidate && !client)) dev = device();
    const bool fast = candidate && (client || dev.optimized());
    if (query) {
        if (!dev.count) return error("No visible CUDA device");
        if (!dev.target()) return error("Device outside the original image's SM8x/SM90 coverage");
        std::printf("{\"target\":\"%s\",\"route\":\"%s\",\"visible_device\":0,"
                    "\"compute_capability\":\"%d.%d\",\"cuda_runtime\":%d,\"cuda_driver\":%d}\n",
                    dev.target(), fast ? "optimized" : "original", dev.major, dev.minor, dev.runtime, dev.driver);
        return 0;
    }
    // The image defaults to OpenDDE v2 even when the GPU changes. --original
    // without an explicit model keeps the upstream command's own default.
    if (!fast && !explicit_model && !original) args.emplace_back("--model=opendde_v2");
    std::string exe = fast ? "/opt/cf-af3.v8" : "/opt/cf-af3.stock";
    // For a hardware fallback the device query has already been done. Execute
    // the very same stock binary the original shell dispatcher would select.
    if (!fast && dev.target() && !help)
        exe = std::string("/opt/bin/") + dev.target() + "/cf-af3";
    std::cerr << "CF25 route=" << (fast ? "optimized" : "original") << '\n';
#ifdef ROUTE_TEST
    std::cout << exe << '\n';
    for (const auto &s : args) std::cout << s << '\n';
    return 0;
#else
    std::vector<char *> raw{exe.data()};
    for (auto &s : args) raw.push_back(s.data());
    raw.push_back(nullptr);
    execv(exe.c_str(), raw.data());
    std::perror("cf-cuda launcher");
#endif
    return 125;
}
