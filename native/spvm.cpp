// spvm.cpp -- thin CLI & embeddable facade over `csrc/sp_standalone_vm.hpp`.
//
//   spvm.exe PROGRAM.sp [ARG ...]
//
// Executes compiled SpaceLang `.sp` programs with no Python dependency by
// delegating decoding and execution to the single authoritative C++20
// standalone VM in `csrc/sp_standalone_vm.hpp` (compile with `-std=c++20` and
// `-Icsrc`).
//
// Embedding contract (consumed by `native/compiler.cpp` and `native/embed.py`):
//   - Define `SPVM_NO_MAIN` before `#include "spvm.cpp"` to omit `main()`.
//   - `read_file(path)` reads a `.sp` file as raw bytes.
//   - `spvm_run_text(text, path, arguments)` and
//     `spvm_run_text_with_error_global(text, path, arguments, error_global)`
//     decode, load an optional sidecar `.names.json`, opt into trusted host CLI
//     I/O (`sp::VmConfig::cli_trusted()`), and return the process exit code.

#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sp_standalone_vm.hpp"

// Read a `.sp` (or sidecar) file verbatim as bytes. Kept inline so embedders
// that `#include "spvm.cpp"` without calling `read_file` trigger no warnings.
inline std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

namespace {

// Programs produced by some quine workflows keep names in a sidecar file.
std::string spvm_sidecar_path(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::size_t dot = path.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return path.substr(0, dot) + ".names.json";
    }
    return path + ".names.json";
}

}  // namespace

// Shared entry point: decode `text` and run it. Kept outside `main()` so
// embedded builds (`native/compiler.cpp`, `native/embed.py`) reuse it verbatim.
int spvm_run_text_with_error_global(
    const std::string& text,
    const std::string& path,
    const std::vector<std::string>& arguments,
    const std::string& error_global
) {
    try {
        sp::RuntimeGuard rt_guard;
        const sp::VmConfig cfg = sp::VmConfig::cli_trusted();
        sp::BigIntLimitsGuard bi_guard(cfg.max_int_bits, cfg.max_str_digits);

        sp::IrProgram program = sp::decode_sp(text);
        if (program.names.empty()) {
            std::ifstream sidecar(spvm_sidecar_path(path), std::ios::binary);
            if (sidecar) {
                std::ostringstream buffer;
                buffer << sidecar.rdbuf();
                program.names = sp::parse_name_table_json(buffer.str());
                sp::rebuild_program_tables(program);
            }
        }

        sp::StandaloneVM vm(program, cfg);
        vm.set_program_arguments(path, arguments);
        try {
            (void)vm.run_fast(nullptr);
        } catch (const sp::ExitSignal& sig) {
            std::cout.flush();
            return sig.code;
        }
        std::cout.flush();
        if (!error_global.empty() && vm.global_is_nonzero(error_global)) {
            return 1;
        }
        return 0;
    } catch (const sp::Error& error) {
        std::cout.flush();
        std::fprintf(stderr, "spvm: %s\n", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::cout.flush();
        std::fprintf(stderr, "spvm: %s\n", error.what());
        return 1;
    }
}

int spvm_run_text(
    const std::string& text,
    const std::string& path,
    const std::vector<std::string>& arguments
) {
    return spvm_run_text_with_error_global(text, path, arguments, "");
}

#ifndef SPVM_NO_MAIN
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: spvm PROGRAM.sp [ARG ...]\n");
        return 2;
    }
    try {
        const std::string path = argv[1];
        std::vector<std::string> arguments;
        for (int index = 2; index < argc; ++index) {
            arguments.push_back(argv[index]);
        }
        return spvm_run_text(read_file(path), path, arguments);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "spvm: %s\n", error.what());
        return 1;
    }
}
#endif
