from __future__ import annotations

from typing import Any

from ._spacelang_cpp import VM as _NativeVM
from .ir import Program

SUPPORTS_SANDBOX = hasattr(_NativeVM, "run_sandboxed") and hasattr(_NativeVM, "call_function_sandboxed")


class VM:
    def __init__(self, program: Program):
        self._vm = _NativeVM(program)

    @property
    def stack(self):
        return self._vm.stack

    @property
    def globals_(self):
        return self._vm.globals

    @property
    def last_steps(self) -> int:
        return int(getattr(self._vm, "last_steps", 0))

    def run(self):
        return self._vm.run()

    def run_sandboxed(
        self,
        *,
        max_steps: int = 50000,
        builtin_overrides: dict[int, Any] | None = None,
        record_calls: bool = False,
        max_power_exp: int = 1000,
        max_seq_len: int = 100000,
        max_seconds: float = 0.0,
        max_int_bits: int = 16384,
        import_override: Any = None,
        format_validator: Any = None,
    ) -> dict[str, Any]:
        return self._vm.run_sandboxed(
            max_steps=max_steps,
            builtin_overrides=builtin_overrides,
            record_calls=record_calls,
            max_power_exp=max_power_exp,
            max_seq_len=max_seq_len,
            max_seconds=max_seconds,
            max_int_bits=max_int_bits,
            import_override=import_override,
            format_validator=format_validator,
        )

    def call_function_sandboxed(
        self,
        func_id: int,
        args: list[Any] | tuple[Any, ...],
        *,
        closure_cells: list[Any] | None = None,
        max_steps: int = 50000,
        builtin_overrides: dict[int, Any] | None = None,
        max_power_exp: int = 1000,
        max_seq_len: int = 100000,
        max_seconds: float = 0.0,
        max_int_bits: int = 16384,
        import_override: Any = None,
        format_validator: Any = None,
    ) -> dict[str, Any]:
        return self._vm.call_function_sandboxed(
            func_id,
            list(args),
            closure_cells=closure_cells,
            max_steps=max_steps,
            builtin_overrides=builtin_overrides,
            max_power_exp=max_power_exp,
            max_seq_len=max_seq_len,
            max_seconds=max_seconds,
            max_int_bits=max_int_bits,
            import_override=import_override,
            format_validator=format_validator,
        )


__all__ = ["SUPPORTS_SANDBOX", "VM"]
