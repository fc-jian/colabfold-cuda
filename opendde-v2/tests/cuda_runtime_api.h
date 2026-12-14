// A minimal CUDA test double for dispatch.cpp. Not on the production include path.
#pragma once
#include <cstddef>
#include <cstdlib>

constexpr int cudaSuccess = 0;
struct cudaDeviceProp { int major, minor; };

inline int fake(const char *key) {
    const char *s = std::getenv(key);
    return s ? std::atoi(s) : 0;
}
inline int cudaGetDeviceCount(int *count) {
    *count = fake("TEST_DEVICES");
    return cudaSuccess;
}
inline int cudaGetDeviceProperties(cudaDeviceProp *p, int) {
    *p = {fake("TEST_CC") / 10, fake("TEST_CC") % 10};
    return cudaSuccess;
}
inline int cudaMemGetInfo(size_t *available, size_t *total) {
    *available = 37'000'000'000;
    *total = 40'000'000'000;
    return cudaSuccess;
}
inline int cudaDeviceReset() { return cudaSuccess; }
