// Select the engine using the CUDA-visible device, including inside a scheduler.
#include <cuda_runtime_api.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include "common/plan.h"

namespace fs = std::filesystem;

int main(int argc, char **argv) {
    const auto dir = fs::read_symlink("/proc/self/exe").parent_path();
    bool help = argc == 1;
    bool client = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        help |= arg == "--help" || arg == "-h";
        client |= arg.find("--server=") == 0;
    }
    if (help) {
        std::ifstream file(dir / "help.txt");
        if (!file) {
            std::cerr << "Cannot open help.txt next to the launcher\n";
            return 2;
        }
        std::cout << file.rdbuf();
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--info") {
        std::cout << "OpenDDE v2 (inclusive cycles), installed engines:";
        for (auto engine : {"sm80", "sm90a"})
            if (access((dir / engine).c_str(), X_OK) == 0) std::cout << ' ' << engine;
        std::cout << '\n';
        return 0;
    }
    // A resident worker's client only needs the native input parser.
    std::string target = fs::exists(dir / "sm80") ? "sm80" : "sm90a";
    if (!client) {
        int count = 0;
        cudaDeviceProp p{};
        if (cudaGetDeviceCount(&count) != cudaSuccess || count != 1 ||
            cudaGetDeviceProperties(&p, 0) != cudaSuccess ||
            (p.major != 8 && p.major != 9) || p.minor != 0) {
            std::cerr << "Expose one A100 or H100 using CUDA_VISIBLE_DEVICES\n";
            return 2;
        }
        target = p.major == 8 ? "sm80" : "sm90a";
        if (argc == 2 && std::string_view(argv[1]) == "--show-target") {
            size_t available = 0, total = 0;
            if (cudaMemGetInfo(&available, &total) != cudaSuccess) {
                std::cerr << "Could not query visible GPU memory\n";
                return 2;
            }
            std::cout << "{\"arch\":\"" << target << "\",\"free_bytes\":" << available
                      << ",\"total_bytes\":" << total << "}\n";
            return 0;
        }
        if (cudaDeviceReset() != cudaSuccess) return 2;
    }
    auto exe = (dir / target).string();
    if (access(exe.c_str(), X_OK) != 0) {
        std::cerr << "Missing engine. Rebuild with --arch " << target << '\n';
        return 2;
    }
    // Some kernel selectors are namespace-scope constants initialized before
    // main. Setting these only in the link-time wrapper silently disables them.
    if (target == "sm90a") {
        if (setenv("CF15", "auto", 1) || setenv("CF17", "9200001", 1)) return 125;
    } else {
        if (setenv("CF18", "auto", 1) || setenv("CF19_MASK", OPEN_MASK, 1)) return 125;
    }
    argv[0] = exe.data();
    execv(exe.c_str(), argv);
    std::perror("Cannot start OpenDDE v2");
    return 2;
}
