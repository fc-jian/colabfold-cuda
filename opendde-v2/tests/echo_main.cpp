// Exercise the real linker wrapper with a CPU-only stand-in for AF3.
#include <cstdlib>
#include <iostream>
#include <string>

static std::string get(const char *k) {
    const char *v = std::getenv(k);
    return v ? v : "";
}
// Kernel selectors in sm90a are read during static initialization.
static const std::string early = get("CF15") + "/" + get("CF17") + "/" + get("CF18");

int main(int argc, char **argv) {
    std::cout << "early=" << early << '\n';
    std::cout << "mask=" << get("CF4_MASK") << get("CF7_MASK") << '\n';
    std::cout << "samples=" << get("CF5_SAMPLE_BATCH") << '\n';
    for (int i = 1; i < argc; ++i) std::cout << argv[i] << '\n';
    return 0;
}
