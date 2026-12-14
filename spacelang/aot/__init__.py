"""SpaceLang AOT (IL2CPP) compiler package: Core IR -> Mid-IR -> C++ -> Native / PyExt."""

from .cfg_ir import AOTError, BasicBlock, MidFunction, MidModule, MidOp, lower_program_to_mid_ir
from .codegen_cpp import CodegenResult, emit_cpp_from_mid
from .driver import (
    AOTOptions,
    AOTResult,
    build_aot,
    default_output_path,
    emit_cpp,
    find_cxx_compiler,
    load_pyext_module,
    run_aot_cached,
)
from .types import FunctionTypes, ModuleTypes, ValType, infer_module_types

__all__ = [
    "AOTError",
    "AOTOptions",
    "AOTResult",
    "BasicBlock",
    "CodegenResult",
    "FunctionTypes",
    "MidFunction",
    "MidModule",
    "MidOp",
    "ModuleTypes",
    "ValType",
    "build_aot",
    "default_output_path",
    "emit_cpp",
    "emit_cpp_from_mid",
    "find_cxx_compiler",
    "infer_module_types",
    "load_pyext_module",
    "lower_program_to_mid_ir",
    "run_aot_cached",
]
