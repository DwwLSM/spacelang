cmake_minimum_required(VERSION 3.18)
project(spacelang_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SPACELANG_BUILD_PYTHON_EXT "Build the _spacelang_cpp Python extension module" ON)
option(SPACELANG_BUILD_CPP_TESTS "Build standalone GoogleTest C++20 unit tests" OFF)
option(SPACELANG_CPP_TESTS_SANITIZERS "Enable ASan/UBSan on spacelang_cpp_tests (GCC/Clang)" OFF)

if(SPACELANG_BUILD_PYTHON_EXT)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_spacelang_cpp MODULE
        csrc/binding.cpp
        csrc/lowering.cpp
        csrc/sandbox.cpp
        csrc/vm.cpp
    )
    target_compile_features(_spacelang_cpp PRIVATE cxx_std_20)
    target_include_directories(_spacelang_cpp PRIVATE csrc)
    if(MSVC)
        target_compile_options(_spacelang_cpp PRIVATE /W3 /utf-8)
    else()
        target_compile_options(_spacelang_cpp PRIVATE -Wall -Wextra)
    endif()
    install(TARGETS _spacelang_cpp LIBRARY DESTINATION spacelang)

    pybind11_add_module(_spacelang_std MODULE
        csrc/std_binding.cpp
    )
    target_compile_features(_spacelang_std PRIVATE cxx_std_20)
    target_include_directories(_spacelang_std PRIVATE csrc)
    if(MSVC)
        target_compile_options(_spacelang_std PRIVATE /W3 /utf-8)
    else()
        target_compile_options(_spacelang_std PRIVATE -Wall -Wextra)
    endif()
    install(TARGETS _spacelang_std LIBRARY DESTINATION spacelang)

    # Install all local C++ headers into wheels so `spacelang aot` and `@spacelang.jit`
    # work from an installed wheel without needing the source repository tree, and
    # `spacelang/_include` stays aligned with directory-based header fingerprints.
    install(
        FILES
            csrc/aot_runtime_py.hpp
            csrc/exec_ir.hpp
            csrc/ir.hpp
            csrc/sandbox.hpp
            csrc/sandbox_utils.hpp
            csrc/sp_bigint.hpp
            csrc/sp_codec_asm.hpp
            csrc/sp_json.hpp
            csrc/sp_standalone_vm.hpp
            csrc/std_capi.hpp
            csrc/std_kernels.hpp
            csrc/value.hpp
            csrc/vm.hpp
            native/aot_runtime_standalone.hpp
        DESTINATION spacelang/_include
    )
endif()

if(SPACELANG_BUILD_CPP_TESTS)
    include(FetchContent)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59 # v1.15.2
    )
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)

    add_executable(spacelang_cpp_tests
        tests/cpp/test_aot_standalone.cpp
        tests/cpp/test_bigint.cpp
        tests/cpp/test_exec_ir.cpp
        tests/cpp/test_sandbox_helpers.cpp
        tests/cpp/test_standalone_vm.cpp
        tests/cpp/test_std_kernels.cpp
    )
    target_compile_features(spacelang_cpp_tests PRIVATE cxx_std_20)
    target_include_directories(spacelang_cpp_tests PRIVATE csrc native)
    if(MSVC)
        target_compile_options(spacelang_cpp_tests PRIVATE /W3 /utf-8)
    else()
        target_compile_options(spacelang_cpp_tests PRIVATE -Wall -Wextra)
        if(SPACELANG_CPP_TESTS_SANITIZERS)
            target_compile_options(spacelang_cpp_tests PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(spacelang_cpp_tests PRIVATE -fsanitize=address,undefined)
        endif()
    endif()
    target_link_libraries(spacelang_cpp_tests PRIVATE GTest::gtest_main)
    gtest_discover_tests(spacelang_cpp_tests)
endif()
