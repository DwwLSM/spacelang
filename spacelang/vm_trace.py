"""Instruction trace schema:

Trace = list[Step]
Step = {
    "step": int, "ip": int, "opcode": str, "arg": int | str | None,
    "source_line": int | None, "operand_stack": list[Value],
    "call_stack": list[Frame], "globals": dict[str, Value],
    "heap": dict[str, HeapObj], "output": str, "error": str | None,
}
Value = {"type": str, "repr": str, "ref": str | None}
Frame = {"func": str, "locals": dict[str, Value]}
HeapObj = {"type": str, "repr": str, "refs": list[str]}
"""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import reprlib
from types import FunctionType, ModuleType
from typing import Any

from .equivalence import SafeVM, SandboxConfig, SandboxEnv
from .ir import Instr, OP
from .vm_py import Cell, Closure, Frame, VM

_MAX_HEAP_OBJECTS = 256
_TRACE_REPR = reprlib.Repr()
_TRACE_REPR.maxlevel = 4
_TRACE_REPR.maxtuple = 20
_TRACE_REPR.maxlist = 20
_TRACE_REPR.maxdict = 20
_TRACE_REPR.maxset = 20
_TRACE_REPR.maxfrozenset = 20
_TRACE_REPR.maxstring = 200
_TRACE_REPR.maxother = 200


class _TraceStepLimit(BaseException):
    """Internal control-flow signal when a traced VM reaches its step budget."""


class _TracedMixin:
    def _init_trace(
        self,
        *,
        max_steps: int | None = None,
        include_heap: bool = True,
    ) -> None:
        if max_steps is not None and max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        self.trace: list[dict[str, Any]] = []
        self._executing_ip = 0
        self._trace_max_steps = max_steps
        self._include_heap = include_heap
        self._steps_seen = 0
        self.truncated = False

    def _get_current_output(self) -> str:
        return ""

    @staticmethod
    def _is_heap_object(value: Any) -> bool:
        return (
            isinstance(value, (list, dict, tuple, set, Cell, Closure))
            or (
                hasattr(value, "__dict__")
                and not isinstance(value, (ModuleType, FunctionType, type))
            )
        )

    @staticmethod
    def _safe_repr(value: Any) -> str:
        try:
            return _TRACE_REPR.repr(value)
        except Exception as exc:
            return f"<{type(value).__name__} repr failed: {exc}>"

    def _snapshot_value(self, value: Any) -> dict[str, str | None]:
        return {
            "type": type(value).__name__,
            "repr": self._safe_repr(value),
            "ref": str(id(value)) if self._is_heap_object(value) else None,
        }

    def _children(self, value: Any) -> list[Any]:
        if isinstance(value, dict):
            return [item for pair in value.items() for item in pair]
        if isinstance(value, (list, tuple, set)):
            return list(value)
        if isinstance(value, Cell):
            return [value.value] if value.initialized else []
        if isinstance(value, Closure):
            return [*value.cells, *value.defaults.values()]
        if self._is_heap_object(value):
            return list(vars(value).values())
        return []

    def _collect_heap(self, roots: list[Any]) -> dict[str, dict[str, Any]]:
        heap: dict[str, dict[str, Any]] = {}
        pending = list(roots)
        while pending and len(heap) < _MAX_HEAP_OBJECTS:
            value = pending.pop()
            if not self._is_heap_object(value):
                continue
            ref = str(id(value))
            if ref in heap:
                continue
            children = self._children(value)
            refs = sorted(
                {str(id(child)) for child in children if self._is_heap_object(child)}
            )
            heap[ref] = {
                "type": type(value).__name__,
                "repr": self._safe_repr(value),
                "refs": refs,
            }
            if len(heap) < _MAX_HEAP_OBJECTS:
                pending.extend(children)
        return heap

    def _frame_snapshot(self, frame: Frame) -> dict[str, Any]:
        locals_ = {}
        for index, value in enumerate(frame.locals):
            initialized = index < len(frame.initialized) and frame.initialized[index]
            if not initialized:
                continue
            if isinstance(value, Cell):
                if not value.initialized:
                    continue
                value = value.value
            locals_[f"local_{index}"] = self._snapshot_value(value)
        return {
            "func": f"func_{frame.func_id}",
            "locals": locals_,
        }

    def _record_trace_step(self, instr: Instr, error: Exception | None = None) -> None:
        ip = self._executing_ip
        try:
            op = OP(instr.op)
            opcode = op.name
        except ValueError:
            opcode = str(instr.op)
        arg = instr.args[0] if instr.args else None
        frames = [self._frame_snapshot(frame) for frame in self.call_stack]
        roots = list(self.stack) + list(self.globals_.values()) if self._include_heap else []
        if self._include_heap:
            for frame in self.call_stack:
                roots.extend(frame.locals)
                roots.extend(frame.closure_cells)
        self.trace.append({
            "step": len(self.trace),
            "ip": ip,
            "opcode": opcode,
            "arg": arg,
            "source_line": instr.line or None,
            "operand_stack": [self._snapshot_value(value) for value in self.stack],
            "call_stack": frames,
            "globals": {
                name: self._snapshot_value(value)
                for name, value in self.globals_.items()
            },
            "heap": self._collect_heap(roots) if self._include_heap else {},
            "output": self._get_current_output(),
            "error": None if error is None else str(error),
        })

    def get_trace(self) -> list[dict[str, Any]]:
        return self.trace


class _UnsafeTracedVM(_TracedMixin, VM):
    """Internal-only unsandboxed traced VM for ``spacelang trace --allow-unsafe``."""

    def __init__(
        self,
        program,
        *,
        max_steps: int | None = None,
        include_heap: bool = True,
    ):
        VM.__init__(self, program)
        self._output = StringIO()
        self._init_trace(max_steps=max_steps, include_heap=include_heap)

    def _get_current_output(self) -> str:
        return self._output.getvalue()

    def _before_step(self, instr: Instr) -> None:
        if self._trace_max_steps is not None and self._steps_seen >= self._trace_max_steps:
            self.truncated = True
            raise _TraceStepLimit()
        self._steps_seen += 1
        self._executing_ip = self.ip

    def _after_step(self, instr: Instr, error: Exception | None = None) -> None:
        self._record_trace_step(instr, error)

    def run(self):
        with redirect_stdout(self._output):
            try:
                return VM.run(self)
            except _TraceStepLimit:
                return None

    def get_output(self) -> str:
        return self._output.getvalue()


class SafeTracedVM(_TracedMixin, SafeVM):
    """Sandboxed traced VM using ``SandboxEnv`` for bounded I/O and resource ceilings."""

    def __init__(
        self,
        program,
        *,
        max_steps: int | None = 10_000,
        include_heap: bool = True,
        stdin_lines: tuple[str, ...] = (),
        config: SandboxConfig | None = None,
    ):
        if max_steps is not None and max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        cfg = config if config is not None else SandboxConfig(max_seconds=0.0)
        self._sandbox_env = SandboxEnv.create(stdin_lines=stdin_lines, config=cfg)
        safe_step_cap = (
            (max_steps + 1)
            if max_steps is not None
            else (config.max_steps if config is not None else max(cfg.max_steps, 1_000_000))
        )
        SafeVM.__init__(
            self,
            program,
            config=cfg,
            max_steps=safe_step_cap,
            builtin_overrides=self._sandbox_env.builtin_overrides,
            import_override=self._sandbox_env.import_override,
            format_validator=self._sandbox_env.format_validator,
        )
        self._init_trace(max_steps=max_steps, include_heap=include_heap)

    def _get_current_output(self) -> str:
        return self._sandbox_env.stdout()

    def _before_step(self, instr: Instr) -> None:
        if self._trace_max_steps is not None and self._steps_seen >= self._trace_max_steps:
            self.truncated = True
            raise _TraceStepLimit()
        self._steps_seen += 1
        self._executing_ip = self.ip
        SafeVM._before_step(self, instr)

    def _after_step(self, instr: Instr, error: Exception | None = None) -> None:
        SafeVM._after_step(self, instr, error)
        self._record_trace_step(instr, error)

    def run(self):
        try:
            return SafeVM.run(self)
        except _TraceStepLimit:
            return None

    def get_output(self) -> str:
        return self._sandbox_env.stdout()


__all__ = ["SafeTracedVM"]
