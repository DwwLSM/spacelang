// Native CLI probe around `csrc/sp_standalone_vm.hpp` used by
// `tests/test_standalone_vm_parity.py` for differential testing against
// `spacelang/vm_py.py`, `spacelang/vm_trace.py`, and `spacelang/web_bridge.py`.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>

#include "sp_standalone_vm.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: spvm_probe <run|trace|convert|annotate> [mode] [max_steps]\n";
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string mode = argc >= 3 ? argv[2] : "asm";
    const std::uint64_t max_steps = argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : 0ULL;

    const std::string src((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::string out;
    if (cmd == "run") {
        out = sp::vm_run_json(src, mode, max_steps == 0ULL ? 10'000'000ULL : max_steps);
    } else if (cmd == "trace") {
        out = sp::vm_trace_json(src, mode, max_steps == 0ULL ? 10'000ULL : max_steps);
    } else if (cmd == "convert") {
        out = sp::vm_convert_json(src, mode);
    } else if (cmd == "annotate") {
        out = sp::vm_annotate_json(src);
    } else {
        std::cerr << "unknown command: " << cmd << "\n";
        return 2;
    }
    std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    std::cout.flush();
    return 0;
}
