#include <exception>

#include <pybind11/pybind11.h>

#include "vm.hpp"

PYBIND11_MODULE(_spacelang_cpp, module) {
    pybind11::register_exception_translator([](std::exception_ptr ptr) {
        try {
            if (ptr) {
                std::rethrow_exception(ptr);
            }
        } catch (const spacelang::SandboxAbort& abort) {
            const auto errors = pybind11::module_::import("spacelang.errors");
            const auto exc = errors.attr("SandboxAbort")(abort.code, abort.what());
            PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(exc.ptr())), exc.ptr());
        }
    });

    pybind11::class_<spacelang::VM>(module, "VM")
        .def(pybind11::init<pybind11::object>())
        .def("run", &spacelang::VM::run)
        .def(
            "run_sandboxed",
            &spacelang::VM::run_sandboxed,
            pybind11::arg("max_steps") = 50000,
            pybind11::arg("builtin_overrides") = pybind11::none(),
            pybind11::arg("record_calls") = false,
            pybind11::arg("max_power_exp") = 1000,
            pybind11::arg("max_seq_len") = 100000,
            pybind11::arg("max_seconds") = 0.0,
            pybind11::arg("max_int_bits") = 16384,
            pybind11::arg("import_override") = pybind11::none(),
            pybind11::arg("format_validator") = pybind11::none()
        )
        .def(
            "call_function_sandboxed",
            &spacelang::VM::call_function_sandboxed,
            pybind11::arg("func_id"),
            pybind11::arg("args"),
            pybind11::arg("closure_cells") = pybind11::none(),
            pybind11::arg("max_steps") = 50000,
            pybind11::arg("builtin_overrides") = pybind11::none(),
            pybind11::arg("max_power_exp") = 1000,
            pybind11::arg("max_seq_len") = 100000,
            pybind11::arg("max_seconds") = 0.0,
            pybind11::arg("max_int_bits") = 16384,
            pybind11::arg("import_override") = pybind11::none(),
            pybind11::arg("format_validator") = pybind11::none()
        )
        .def_property_readonly("stack", &spacelang::VM::stack)
        .def_property_readonly("globals", &spacelang::VM::globals)
        .def_property_readonly("last_steps", &spacelang::VM::last_steps);
}
