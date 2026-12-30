from __future__ import annotations

import ast
from dataclasses import dataclass, field
import textwrap

from .errors import ParseError
from .ir import (
    AST_TO_BINOP,
    AUGASSIGN_AST_TO_BINOP,
    BinOp,
    BuiltinID,
    CLOSURE_FLAG_KWARGS,
    CLOSURE_FLAG_VARARGS,
    COMPARE_AST_TO_BINOP,
    FuncMutabilityMeta,
    Instr,
    ModuleID,
    OP,
    Program,
)
from .pyfront_contracts import ModuleContractAnalysis, analyze_module_contracts
from .pyfront_desugar import desugar_module

BUILTIN_IDS = {
    "print": int(BuiltinID.PRINT),
    "input": int(BuiltinID.INPUT),
    "len": int(BuiltinID.LEN),
    "int": int(BuiltinID.INT),
    "float": int(BuiltinID.FLOAT),
    "str": int(BuiltinID.STR),
    "bool": int(BuiltinID.BOOL),
    "abs": int(BuiltinID.ABS),
    "range": int(BuiltinID.RANGE),
    "type": int(BuiltinID.TYPE),
    "open": int(BuiltinID.OPEN),
    "getattr": int(BuiltinID.GETATTR),
    "setattr": int(BuiltinID.SETATTR),
    "callable": int(BuiltinID.CALLABLE),
    "repr": int(BuiltinID.REPR),
    "isinstance": int(BuiltinID.ISINSTANCE),
    "set": int(BuiltinID.SET),
}
MODULE_IDS = {
    "math": int(ModuleID.MATH),
    "random": int(ModuleID.RANDOM),
    "os": int(ModuleID.OS),
    "re": int(ModuleID.RE),
    "sys": int(ModuleID.SYS),
    "spacelang.std": int(ModuleID.STD),
}


def _emit(instrs: list[Instr], op: OP, *args: int | str, line: int = 0) -> None:
    instrs.append(Instr(op, list(args), line=line))


def _comp_kind(node: ast.ListComp | ast.DictComp | ast.SetComp) -> str:
    if isinstance(node, ast.DictComp):
        return "dict"
    if isinstance(node, ast.SetComp):
        return "set"
    return "list"


def _comp_body_exprs(node: ast.ListComp | ast.DictComp | ast.SetComp) -> list[ast.expr]:
    if isinstance(node, ast.DictComp):
        return [node.key, node.value]
    return [node.elt]


def _expr_contains_lambda(expr: ast.AST) -> bool:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Lambda):
            return True
    return False


def _comprehension_has_lambda(
    generators: list[ast.comprehension],
    body_exprs: list[ast.expr],
) -> bool:
    for idx, gen in enumerate(generators):
        if idx > 0 and _expr_contains_lambda(gen.iter):
            return True
        for cond in gen.ifs:
            if _expr_contains_lambda(cond):
                return True
    return any(_expr_contains_lambda(expr) for expr in body_exprs)


def _collect_comp_walrus_targets(
    generators: list[ast.comprehension],
    body_exprs: list[ast.expr],
) -> list[str]:
    """Collect PEP 572 walrus target names owned by enclosing scope for this comprehension."""
    targets: list[str] = []
    seen: set[str] = set()

    def walk_expr(node: ast.AST) -> None:
        if isinstance(node, ast.NamedExpr):
            if isinstance(node.target, ast.Name) and node.target.id not in seen:
                seen.add(node.target.id)
                targets.append(node.target.id)
            walk_expr(node.value)
            return
        if isinstance(node, ast.Lambda):
            # Defaults run in the enclosing comprehension scope; lambda body has its own scope.
            for default in node.args.defaults:
                walk_expr(default)
            for default in node.args.kw_defaults:
                if default is not None:
                    walk_expr(default)
            return
        if isinstance(node, ast.FunctionDef):
            for default in node.args.defaults:
                walk_expr(default)
            for default in node.args.kw_defaults:
                if default is not None:
                    walk_expr(default)
            return
        for child in ast.iter_child_nodes(node):
            walk_expr(child)

    for idx, gen in enumerate(generators):
        if idx > 0:
            walk_expr(gen.iter)
        for cond in gen.ifs:
            walk_expr(cond)
    for expr in body_exprs:
        walk_expr(expr)
    return targets


class _LocalNameCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: list[str] = []
        self.global_names: set[str] = set()
        self.nonlocal_names: set[str] = set()
        self.loaded_names: set[str] = set()
        self.nested_functions: list[ast.FunctionDef | ast.Lambda] = []
        self.nested_def_counts: dict[str, int] = {}
        self.conditional_nested_defs: set[str] = set()
        self.non_def_assigned_names: set[str] = set()
        self.capturing_comps: list[ast.ListComp | ast.DictComp | ast.SetComp] = []
        self._excluded_loads: set[str] = set()
        self._conditional_depth = 0

    def _bind(self, name: str) -> None:
        if name not in self.names:
            self.names.append(name)

    def _visit_conditional_stmts(self, stmts: list[ast.stmt]) -> None:
        self._conditional_depth += 1
        try:
            for stmt in stmts:
                self.visit(stmt)
        finally:
            self._conditional_depth -= 1

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._bind(node.id)
            self.non_def_assigned_names.add(node.id)
        elif isinstance(node.ctx, ast.Del):
            self.non_def_assigned_names.add(node.id)
        elif isinstance(node.ctx, ast.Load) and node.id not in self._excluded_loads:
            self.loaded_names.add(node.id)

    def visit_Global(self, node: ast.Global) -> None:
        self.global_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.nonlocal_names.update(node.names)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            self._bind(bound)
            self.non_def_assigned_names.add(bound)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "__future__":
            return
        for alias in node.names:
            if alias.name != "*":
                bound = alias.asname or alias.name
                self._bind(bound)
                self.non_def_assigned_names.add(bound)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        # Never visit `node.annotation` so type annotations never become runtime loads/closures.
        if node.value is not None:
            self.visit(node.target)
            self.visit(node.value)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self._visit_conditional_stmts(node.body)
        self._visit_conditional_stmts(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._visit_conditional_stmts(node.body)
        self._visit_conditional_stmts(node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._conditional_depth += 1
        try:
            self.visit(node.target)
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)
        finally:
            self._conditional_depth -= 1

    def visit_Try(self, node: ast.Try) -> None:
        self._conditional_depth += 1
        try:
            for stmt in node.body:
                self.visit(stmt)
            for handler in node.handlers:
                self.visit(handler)
            for stmt in node.orelse:
                self.visit(stmt)
            for stmt in node.finalbody:
                self.visit(stmt)
        finally:
            self._conditional_depth -= 1

    def visit_TryStar(self, node: ast.AST) -> None:
        self._conditional_depth += 1
        try:
            self.generic_visit(node)
        finally:
            self._conditional_depth -= 1

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._bind(node.name)
            self.non_def_assigned_names.add(node.name)
        if node.type is not None:
            self.visit(node.type)
        self._visit_conditional_stmts(node.body)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
        self._visit_conditional_stmts(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._bind(node.name)
        self.nested_def_counts[node.name] = self.nested_def_counts.get(node.name, 0) + 1
        if self._conditional_depth > 0:
            self.conditional_nested_defs.add(node.name)
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        self.nested_functions.append(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        self.nested_functions.append(node)

    @staticmethod
    def _target_names(target: ast.expr) -> set[str]:
        if isinstance(target, ast.Name):
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            out: set[str] = set()
            for element in target.elts:
                out.update(_LocalNameCollector._target_names(element))
            return out
        return set()

    def _visit_comprehension(
        self,
        generators: list[ast.comprehension],
        body_exprs: list[ast.expr],
        node: ast.ListComp | ast.DictComp | ast.SetComp | None = None,
    ) -> None:
        if node is not None and generators and _comprehension_has_lambda(generators, body_exprs):
            self.visit(generators[0].iter)
            for wname in _collect_comp_walrus_targets(generators, body_exprs):
                self._bind(wname)
                self.non_def_assigned_names.add(wname)
            self.capturing_comps.append(node)
            return
        saved_excluded = self._excluded_loads
        bound = set(saved_excluded)
        try:
            for idx, generator in enumerate(generators):
                if idx == 0:
                    self._excluded_loads = saved_excluded
                else:
                    self._excluded_loads = bound
                self.visit(generator.iter)
                bound = bound | self._target_names(generator.target)
                self._excluded_loads = bound
                for condition in generator.ifs:
                    self.visit(condition)
            self._excluded_loads = bound
            for expr in body_exprs:
                self.visit(expr)
        finally:
            self._excluded_loads = saved_excluded

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, [node.elt], node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, [node.key, node.value], node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, [node.elt], node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, [node.elt])


class _ModuleAnalyzer(ast.NodeVisitor):
    """Collect module-level functions, lambdas, rebindings, and value loads."""

    def __init__(self) -> None:
        self.toplevel_defs: list[tuple[ast.FunctionDef, bool]] = []
        self.toplevel_lambdas: list[ast.Lambda] = []
        self.toplevel_capturing_comps: list[ast.ListComp | ast.DictComp | ast.SetComp] = []
        self.module_assigned_names: set[str] = set()
        self.value_loaded_names: set[str] = set()
        self._in_function_depth = 0
        self._in_conditional_depth = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        if self._in_function_depth == 0:
            self.toplevel_defs.append((node, self._in_conditional_depth > 0))
        self._in_function_depth += 1
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._in_function_depth -= 1

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        if self._in_function_depth == 0:
            self.toplevel_lambdas.append(node)
        self._in_function_depth += 1
        try:
            self.visit(node.body)
        finally:
            self._in_function_depth -= 1

    def _visit_conditional_block(self, node: ast.AST) -> None:
        if self._in_function_depth == 0:
            self._in_conditional_depth += 1
            try:
                self.generic_visit(node)
            finally:
                self._in_conditional_depth -= 1
        else:
            self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        if self._in_function_depth == 0:
            self._in_conditional_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
                for stmt in node.orelse:
                    self.visit(stmt)
            finally:
                self._in_conditional_depth -= 1
        else:
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)

    def visit_While(self, node: ast.While) -> None:
        self._visit_conditional_block(node)

    def visit_For(self, node: ast.For) -> None:
        self._visit_conditional_block(node)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_conditional_block(node)

    def visit_With(self, node: ast.With) -> None:
        self._visit_conditional_block(node)

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name):
            self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for kw in node.keywords:
            self.visit(kw.value)

    def visit_Import(self, node: ast.Import) -> None:
        if self._in_function_depth == 0:
            for alias in node.names:
                self.module_assigned_names.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "__future__":
            return
        if self._in_function_depth == 0:
            for alias in node.names:
                if alias.name != "*":
                    self.module_assigned_names.add(alias.asname or alias.name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.target)
            self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            if self._in_function_depth == 0:
                self.module_assigned_names.add(node.id)
        elif isinstance(node.ctx, ast.Load):
            self.value_loaded_names.add(node.id)

    def _visit_comp(
        self,
        generators: list[ast.comprehension],
        body_exprs: list[ast.expr],
        node: ast.ListComp | ast.DictComp | ast.SetComp | None = None,
    ) -> None:
        # Comprehension `for` targets bind only comprehension-local temp slots,
        # not module globals, whereas `:=` inside comprehensions DOES bind in
        # the enclosing scope (handled normally by visit_Name).
        if (
            self._in_function_depth == 0
            and node is not None
            and generators
            and _comprehension_has_lambda(generators, body_exprs)
        ):
            self.visit(generators[0].iter)
            for wname in _collect_comp_walrus_targets(generators, body_exprs):
                self.module_assigned_names.add(wname)
            self.toplevel_capturing_comps.append(node)
            self._in_function_depth += 1
            try:
                for idx, gen in enumerate(generators):
                    if idx > 0:
                        self.visit(gen.iter)
                    for cond in gen.ifs:
                        self.visit(cond)
                for expr in body_exprs:
                    self.visit(expr)
            finally:
                self._in_function_depth -= 1
            return
        for gen in generators:
            self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        for expr in body_exprs:
            self.visit(expr)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node.generators, [node.elt], node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node.generators, [node.elt], node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node.generators, [node.key, node.value], node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node.generators, [node.elt])


@dataclass
class _FunctionScope:
    node: ast.FunctionDef | ast.Lambda
    local_names: set[str]
    assigned_names: list[str]
    global_names: set[str]
    nonlocal_names: set[str]
    loaded_names: set[str]
    free_names: list[str] = field(default_factory=list)
    captured_names: set[str] = field(default_factory=set)
    children: list[_FunctionScope] = field(default_factory=list)
    unique_nested_defs: dict[str, ast.FunctionDef] = field(default_factory=dict)
    dynamic_nested_names: set[str] = field(default_factory=set)
    nonlocal_rebound_names: set[str] = field(default_factory=set)


@dataclass
class _LoopContext:
    break_label: str
    continue_label: str
    break_drops_iterator: bool


@dataclass
class _FunctionSignature:
    positional_names: list[str]
    keyword_only_names: list[str]
    defaults: dict[str, ast.expr]
    vararg_name: str | None = None
    kwarg_name: str | None = None
    positional_only_count: int = 0
    default_temps: dict[str, str] = field(default_factory=dict)

    @property
    def parameter_names(self) -> list[str]:
        return [*self.positional_names, *self.keyword_only_names]

    @property
    def positional_defaults(self) -> list[tuple[str, ast.expr]]:
        pos_default_names = [name for name in self.positional_names if name in self.defaults]
        return [(name, self.defaults[name]) for name in pos_default_names]

    @property
    def keyword_only_defaults(self) -> list[tuple[str, ast.expr]]:
        return [(name, self.defaults[name]) for name in self.keyword_only_names if name in self.defaults]

    @property
    def all_local_parameters(self) -> list[str]:
        return [
            *self.parameter_names,
            *([self.vararg_name] if self.vararg_name else []),
            *([self.kwarg_name] if self.kwarg_name else []),
        ]


def _extract_signature(
    node: ast.FunctionDef | ast.Lambda,
    default_temps: dict[str, str] | None = None,
) -> _FunctionSignature:
    positional_only_names = [arg.arg for arg in node.args.posonlyargs]
    positional_names = [*positional_only_names, *(arg.arg for arg in node.args.args)]
    keyword_only_names = [arg.arg for arg in node.args.kwonlyargs]
    required_count = len(positional_names) - len(node.args.defaults)
    defaults = dict(zip(positional_names[required_count:], node.args.defaults))
    defaults.update(
        (name, default)
        for name, default in zip(keyword_only_names, node.args.kw_defaults)
        if default is not None
    )
    return _FunctionSignature(
        positional_names=positional_names,
        keyword_only_names=keyword_only_names,
        defaults=defaults,
        vararg_name=node.args.vararg.arg if node.args.vararg else None,
        kwarg_name=node.args.kwarg.arg if node.args.kwarg else None,
        positional_only_count=len(positional_only_names),
        default_temps=default_temps or {},
    )


class PyFront:
    def __init__(
        self,
        filename: str = "<stdin>",
        *,
        external_hints: dict[str, str] | None = None,
        external_param_qualifiers: dict[str, str] | None = None,
    ):
        del filename
        self.instrs: list[Instr] = []
        self.names: dict[str, int] = {}
        self.labels: dict[str, int] = {}
        self.locals_stack: list[dict[str, int]] = [dict()]
        self.funcs: dict[int, tuple[int, int]] = {}
        self.mutability_meta: dict[int, FuncMutabilityMeta] = {}
        self.external_hints: dict[str, str] = dict(external_hints or {})
        self.external_param_qualifiers: dict[str, str] = dict(external_param_qualifiers or {})
        self._contract_analysis: ModuleContractAnalysis = ModuleContractAnalysis()
        self.function_ids: dict[str, int] = {}
        self.function_signatures: dict[str, _FunctionSignature] = {}
        self.function_nodes: dict[str, ast.FunctionDef] = {}
        self.function_id_by_node: dict[int, int] = {}
        self.function_scopes: dict[int, _FunctionScope] = {}
        self.comp_helper_by_node: dict[int, ast.FunctionDef] = {}
        self.function_value_temps: dict[str, str] = {}
        self.rebound_function_names: set[str] = set()
        self.next_func_id = 0
        self.pending_nested_functions: list[ast.FunctionDef | ast.Lambda] = []
        self.next_temp_id = 0
        self._comp_helper_counter = 0
        self._label_counter = 0
        self.source_names: set[str] = set()
        self.name_overrides: list[dict[str, str]] = []
        self.loop_stack: list[_LoopContext] = []
        self.global_names_stack: list[set[str]] = [set()]
        self.function_scope_stack: list[_FunctionScope] = []

    def _next_func_id(self) -> int:
        func_id = self.next_func_id
        self.next_func_id += 1
        return func_id

    def _name_id(self, name: str) -> int:
        key = self.names.get(name)
        if key is None:
            key = len(self.names)
            self.names[name] = key
        return key

    def _next_label(self, prefix: str) -> str:
        label = f"{prefix}_{self._label_counter}"
        self._label_counter += 1
        return label

    def _new_default_temp_name(self, func_id: int, idx: int) -> str:
        base = f"__spacelang_temp_default_{func_id}_{idx}"
        name = base
        suffix = 0
        while (
            name in self.source_names
            or name in self.names
            or any(name in scope for scope in self.locals_stack)
        ):
            suffix += 1
            name = f"{base}_{suffix}"
        self._name_id(name)
        return name

    def _emit_label(self, name: str) -> None:
        self.labels[name] = len(self.instrs)

    def _resolve_labels(self) -> None:
        for instr in self.instrs:
            for idx, arg in enumerate(instr.args):
                if isinstance(arg, str):
                    if arg not in self.labels:
                        raise ParseError(line=instr.line, ip=0, msg=f"undefined label: {arg}")
                    instr.args[idx] = self.labels[arg]

    def _new_temp_name(self) -> str:
        while True:
            name = f"__spacelang_temp_{self.next_temp_id}"
            self.next_temp_id += 1
            if (
                name not in self.source_names
                and name not in self.names
                and all(name not in scope for scope in self.locals_stack)
            ):
                if len(self.locals_stack) > 1:
                    self.locals_stack[-1][name] = len(self.locals_stack[-1])
                else:
                    self._name_id(name)
                return name

    def _load_name(self, name: str, line: int) -> None:
        for overrides in reversed(self.name_overrides):
            if name in overrides:
                name = overrides[name]
                break
        if (
            len(self.locals_stack) > 1
            and name not in self.global_names_stack[-1]
            and name in self.locals_stack[-1]
        ):
            _emit(self.instrs, OP.LOAD_LOCAL, self.locals_stack[-1][name], line=line)
        elif name in self.function_value_temps:
            _emit(self.instrs, OP.LOAD_GLOBAL, self._name_id(self.function_value_temps[name]), line=line)
        else:
            _emit(self.instrs, OP.LOAD_GLOBAL, self._name_id(name), line=line)

    def _store_name(self, name: str, line: int) -> None:
        if (
            len(self.locals_stack) > 1
            and name not in self.global_names_stack[-1]
            and name in self.locals_stack[-1]
        ):
            _emit(self.instrs, OP.STORE_LOCAL, self.locals_stack[-1][name], line=line)
        else:
            _emit(self.instrs, OP.STORE_GLOBAL, self._name_id(name), line=line)

    def _is_local_name(self, name: str) -> bool:
        for overrides in reversed(self.name_overrides):
            if name in overrides:
                return True
        return (
            len(self.locals_stack) > 1
            and name not in self.global_names_stack[-1]
            and name in self.locals_stack[-1]
        )

    def _resolve_enclosing_name(
        self,
        name: str,
        ancestors: list[_FunctionScope],
    ) -> bool:
        for scope in ancestors:
            if name in scope.global_names:
                return False
            if name in scope.local_names or name in scope.free_names:
                return True
        return False

    def _nested_function_for_call(self, name: str) -> ast.FunctionDef | None:
        for scope in reversed(self.function_scope_stack):
            if name in scope.global_names:
                return None
            if name in scope.local_names:
                if name in scope.dynamic_nested_names:
                    return None
                return scope.unique_nested_defs.get(name)
        return None

    def _build_function_scope(
        self,
        node: ast.FunctionDef | ast.Lambda,
        ancestors: list[_FunctionScope],
    ) -> _FunctionScope:
        collector = _LocalNameCollector()
        if isinstance(node, ast.Lambda):
            collector.visit(node.body)
        else:
            for stmt in node.body:
                collector.visit(stmt)
        sig = _extract_signature(node)
        parameter_names = set(sig.all_local_parameters)
        conflicting = collector.global_names & collector.nonlocal_names
        if conflicting:
            name = sorted(conflicting)[0]
            raise ParseError(line=node.lineno, ip=0, msg=f"name {name!r} is nonlocal and global")
        local_names = (
            parameter_names | set(collector.names)
        ) - collector.global_names - collector.nonlocal_names
        dynamic_nested_names = {
            name
            for name, count in collector.nested_def_counts.items()
            if count > 1
            or name in collector.conditional_nested_defs
            or name in collector.non_def_assigned_names
            or name in parameter_names
        }
        unique_nested_defs = {
            child_node.name: child_node
            for child_node in collector.nested_functions
            if isinstance(child_node, ast.FunctionDef)
            and child_node.name in local_names
            and child_node.name not in dynamic_nested_names
        }
        own_nonlocal_rebinds = set(collector.names) & collector.nonlocal_names
        scope = _FunctionScope(
            node=node,
            local_names=local_names,
            assigned_names=list(collector.names),
            global_names=collector.global_names,
            nonlocal_names=collector.nonlocal_names,
            loaded_names=collector.loaded_names,
            unique_nested_defs=unique_nested_defs,
            dynamic_nested_names=dynamic_nested_names,
            nonlocal_rebound_names=set(own_nonlocal_rebinds),
        )
        self.function_scopes[id(node)] = scope

        candidates = collector.loaded_names | collector.nonlocal_names
        for name in sorted(candidates):
            if name in local_names or name in collector.global_names:
                continue
            if name in collector.nonlocal_names:
                if not self._resolve_enclosing_name(name, ancestors):
                    raise ParseError(
                        line=node.lineno,
                        ip=0,
                        msg=f"no binding for nonlocal {name!r} found",
                    )
                scope.free_names.append(name)
            elif self._resolve_enclosing_name(name, ancestors):
                scope.free_names.append(name)

        for child_node in collector.nested_functions:
            child = self._build_function_scope(child_node, [scope, *ancestors])
            scope.children.append(child)
            for name in child.free_names:
                if name in scope.local_names:
                    scope.captured_names.add(name)
                elif name not in scope.global_names and self._resolve_enclosing_name(name, ancestors):
                    if name not in scope.free_names:
                        scope.free_names.append(name)
            for name in child.nonlocal_rebound_names:
                if name in scope.local_names:
                    scope.dynamic_nested_names.add(name)
                    scope.unique_nested_defs.pop(name, None)
                elif name not in scope.global_names:
                    scope.nonlocal_rebound_names.add(name)

        for comp_node in collector.capturing_comps:
            walrus_targets = _collect_comp_walrus_targets(comp_node.generators, _comp_body_exprs(comp_node))
            walrus_globals = [w for w in walrus_targets if w in scope.global_names]
            walrus_nonlocals = [w for w in walrus_targets if w not in scope.global_names]
            helper_fn = self._build_comp_helper_ast(
                comp_node,
                walrus_globals=walrus_globals,
                walrus_nonlocals=walrus_nonlocals,
            )
            self.comp_helper_by_node[id(comp_node)] = helper_fn
            child = self._build_function_scope(helper_fn, [scope, *ancestors])
            scope.children.append(child)
            for name in child.free_names:
                if name in scope.local_names:
                    scope.captured_names.add(name)
                elif name not in scope.global_names and self._resolve_enclosing_name(name, ancestors):
                    if name not in scope.free_names:
                        scope.free_names.append(name)
            for name in child.nonlocal_rebound_names:
                if name in scope.local_names:
                    scope.dynamic_nested_names.add(name)
                    scope.unique_nested_defs.pop(name, None)
                elif name not in scope.global_names:
                    scope.nonlocal_rebound_names.add(name)

        return scope

    def _new_comp_symbol(self, prefix: str) -> str:
        while True:
            name = f"__spacelang_{prefix}_{self._comp_helper_counter}"
            self._comp_helper_counter += 1
            if name not in self.source_names:
                self.source_names.add(name)
                return name

    def _build_comp_helper_ast(
        self,
        node: ast.ListComp | ast.DictComp | ast.SetComp,
        *,
        walrus_globals: list[str],
        walrus_nonlocals: list[str],
    ) -> ast.FunctionDef:
        """Synthesize a hidden Python-3-style comprehension scope for lambda capture."""
        line = getattr(node, "lineno", 0)
        kind = _comp_kind(node)
        kind_name = {"list": "list", "dict": "dictionary", "set": "set"}[kind]

        def validate_target(target: ast.expr) -> None:
            if isinstance(target, ast.Name):
                return
            if isinstance(target, (ast.Tuple, ast.List)):
                for element in target.elts:
                    if isinstance(element, ast.Starred):
                        raise ParseError(line=line, ip=0, msg="starred comprehension targets are unsupported")
                    validate_target(element)
                return
            raise ParseError(
                line=line,
                ip=0,
                msg=f"{kind_name} comprehension targets must be names or unpacking targets",
            )

        for gen in node.generators:
            validate_target(gen.target)

        fn_name = self._new_comp_symbol("comp_fn")
        iter_name = self._new_comp_symbol("comp_iter")
        res_name = self._new_comp_symbol("comp_res")

        # Innermost accumulation statement preserves exact evaluation order.
        if isinstance(node, ast.DictComp):
            # Evaluate key before value via `{key: value}`, then merge in place via `|=`.
            update_stmt: ast.stmt = ast.AugAssign(
                target=ast.Name(id=res_name, ctx=ast.Store()),
                op=ast.BitOr(),
                value=ast.Dict(keys=[node.key], values=[node.value]),
            )
            ast.copy_location(update_stmt, node)
            inner_body: list[ast.stmt] = [update_stmt]
            init_expr: ast.expr = ast.Dict(keys=[], values=[])
        elif isinstance(node, ast.SetComp):
            call_add = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=res_name, ctx=ast.Load()),
                    attr="add",
                    ctx=ast.Load(),
                ),
                args=[node.elt],
                keywords=[],
            )
            inner_body = [ast.Expr(value=call_add)]
            init_expr = ast.Set(elts=[])
        else:
            call_append = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=res_name, ctx=ast.Load()),
                    attr="append",
                    ctx=ast.Load(),
                ),
                args=[node.elt],
                keywords=[],
            )
            inner_body = [ast.Expr(value=call_append)]
            init_expr = ast.List(elts=[], ctx=ast.Load())

        body_stmts = inner_body
        for idx in range(len(node.generators) - 1, -1, -1):
            gen = node.generators[idx]
            for cond in reversed(gen.ifs):
                body_stmts = [ast.If(test=cond, body=body_stmts, orelse=[])]
            iter_expr: ast.expr = (
                ast.Name(id=iter_name, ctx=ast.Load()) if idx == 0 else gen.iter
            )
            body_stmts = [
                ast.For(
                    target=gen.target,
                    iter=iter_expr,
                    body=body_stmts,
                    orelse=[],
                )
            ]

        fn_body: list[ast.stmt] = []
        if walrus_globals:
            fn_body.append(ast.Global(names=list(walrus_globals)))
        if walrus_nonlocals:
            fn_body.append(ast.Nonlocal(names=list(walrus_nonlocals)))
        fn_body.append(
            ast.Assign(
                targets=[ast.Name(id=res_name, ctx=ast.Store())],
                value=init_expr,
            )
        )
        fn_body.extend(body_stmts)
        fn_body.append(ast.Return(value=ast.Name(id=res_name, ctx=ast.Load())))

        helper_fn = ast.FunctionDef(
            name=fn_name,
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=iter_name)],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=fn_body,
            decorator_list=[],
            returns=None,
            type_comment=None,
        )
        ast.copy_location(helper_fn, node)
        ast.fix_missing_locations(helper_fn)
        return helper_fn

    def _compile_comp_helper_call(
        self,
        node: ast.ListComp | ast.DictComp | ast.SetComp,
        helper_fn: ast.FunctionDef,
    ) -> None:
        line = getattr(node, "lineno", 0)
        scope = self.function_scopes[id(helper_fn)]
        func_id = self.function_id_by_node[id(helper_fn)]
        if not scope.free_names:
            self._compile_expr(node.generators[0].iter)
            _emit(self.instrs, OP.CALL_USER, func_id, 1, line=line)
        else:
            for name in scope.free_names:
                if (
                    name not in self.global_names_stack[-1]
                    and name in self.locals_stack[-1]
                ):
                    _emit(
                        self.instrs,
                        OP.LOAD_CELL_REF,
                        self.locals_stack[-1][name],
                        line=line,
                    )
                else:
                    raise ParseError(
                        line=line,
                        ip=0,
                        msg=f"cannot capture enclosing name {name!r}",
                    )
            self._emit_closure(
                func_id,
                _extract_signature(helper_fn),
                cell_count=len(scope.free_names),
                default_temps=None,
                line=line,
            )
            self._compile_expr(node.generators[0].iter)
            _emit(self.instrs, OP.CALL_OBJ, 1, line=line)
        self.pending_nested_functions.append(helper_fn)

    def _compile_expr(self, node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool):
                _emit(self.instrs, OP.PUSH_INT, int(value), line=getattr(node, "lineno", 0))
                _emit(self.instrs, OP.CALL_BUILTIN, BUILTIN_IDS["bool"], 1, line=getattr(node, "lineno", 0))
            elif isinstance(value, int):
                _emit(self.instrs, OP.PUSH_INT, value, line=getattr(node, "lineno", 0))
            elif isinstance(value, float):
                literal = repr(value)
                chars = [ord(ch) for ch in literal]
                _emit(self.instrs, OP.PUSH_STR, len(chars), *chars, line=getattr(node, "lineno", 0))
                _emit(self.instrs, OP.CALL_BUILTIN, BUILTIN_IDS["float"], 1, line=getattr(node, "lineno", 0))
            elif isinstance(value, str):
                chars = [ord(ch) for ch in value]
                chunks = [chars[index:index + 1000] for index in range(0, len(chars), 1000)]
                if not chunks:
                    chunks = [[]]
                for chunk in chunks:
                    _emit(self.instrs, OP.PUSH_STR, len(chunk), *chunk, line=getattr(node, "lineno", 0))
                if len(chunks) > 1:
                    _emit(self.instrs, OP.CONCAT, len(chunks), line=getattr(node, "lineno", 0))
            elif value is None:
                _emit(self.instrs, OP.PUSH_NONE, line=getattr(node, "lineno", 0))
            else:
                raise ParseError(line=getattr(node, "lineno", 0), ip=0, msg=f"unsupported constant: {type(value).__name__}")
            return

        if isinstance(node, ast.JoinedStr):
            line = getattr(node, "lineno", 0)
            part_count = 0
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    chars = [ord(ch) for ch in value.value]
                    chunks = [chars[index:index + 1000] for index in range(0, len(chars), 1000)] or [[]]
                    for chunk in chunks:
                        _emit(self.instrs, OP.PUSH_STR, len(chunk), *chunk, line=line)
                    if len(chunks) > 1:
                        _emit(self.instrs, OP.CONCAT, len(chunks), line=line)
                elif isinstance(value, ast.FormattedValue) and value.format_spec is None:
                    if value.conversion not in (-1, ord("s"), ord("r")):
                        raise ParseError(line=line, ip=0, msg="f-string conversion is unsupported")
                    self._compile_expr(value.value)
                    formatter = "repr" if value.conversion == ord("r") else "str"
                    _emit(self.instrs, OP.CALL_BUILTIN, BUILTIN_IDS[formatter], 1, line=line)
                else:
                    raise ParseError(line=line, ip=0, msg="unsupported f-string format specifier")
                part_count += 1
            if part_count == 0:
                _emit(self.instrs, OP.PUSH_STR, 0, line=line)
            elif part_count > 1:
                _emit(self.instrs, OP.CONCAT, part_count, line=line)
            return

        if isinstance(node, ast.Name):
            self._load_name(node.id, getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.NamedExpr):
            line = getattr(node, "lineno", 0)
            if not isinstance(node.target, ast.Name):
                raise ParseError(line=line, ip=0, msg="assignment expression target must be a name")
            target_name = node.target.id
            if any(target_name in overrides for overrides in self.name_overrides):
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"assignment expression cannot rebind comprehension iteration variable {target_name!r}",
                )
            self._compile_expr(node.value)
            _emit(self.instrs, OP.STACK, 1, line=line)
            self._store_name(target_name, line)
            return

        if isinstance(node, ast.Lambda):
            self._compile_lambda(node)
            return

        if isinstance(node, ast.IfExp):
            line = getattr(node, "lineno", 0)
            else_label = self._next_label("ifexp_else")
            end_label = self._next_label("ifexp_end")
            self._compile_expr(node.test)
            _emit(self.instrs, OP.JZ, else_label, line=line)
            self._compile_expr(node.body)
            _emit(self.instrs, OP.JMP, end_label, line=line)
            self._emit_label(else_label)
            self._compile_expr(node.orelse)
            self._emit_label(end_label)
            return

        if isinstance(node, ast.Assign):
            self._compile_expr(node.value)
            for index, target in enumerate(node.targets):
                if index + 1 < len(node.targets):
                    _emit(self.instrs, OP.STACK, 1, line=getattr(node, "lineno", 0))
                self._compile_store_target(target, getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.AnnAssign):
            if node.value is None:
                return
            self._compile_expr(node.value)
            self._compile_store_target(node.target, getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.AugAssign):
            op = AUGASSIGN_AST_TO_BINOP.get(type(node.op))
            if op is None:
                raise ParseError(line=getattr(node, "lineno", 0), ip=0, msg=f"unsupported augmented assignment op: {type(node.op).__name__}")
            line = getattr(node, "lineno", 0)
            target = node.target
            if isinstance(target, ast.Name):
                self._load_name(target.id, line)
            elif isinstance(target, ast.Attribute):
                object_name = self._new_temp_name()
                self._compile_expr(target.value)
                self._store_name(object_name, line)
                self._load_name(object_name, line)
                _emit(self.instrs, OP.GET_ATTR, self._name_id(target.attr), line=line)
            elif isinstance(target, ast.Subscript):
                object_name = self._new_temp_name()
                index_name = self._new_temp_name()
                self._compile_expr(target.value)
                self._store_name(object_name, line)
                self._compile_subscript_index(target.slice, line)
                self._store_name(index_name, line)
                self._load_name(object_name, line)
                self._load_name(index_name, line)
                _emit(self.instrs, OP.INDEX, line=line)
            else:
                raise ParseError(line=line, ip=0, msg="unsupported augmented assignment target")
            self._compile_expr(node.value)
            _emit(self.instrs, OP.OP, int(op), line=getattr(node, "lineno", 0))
            if isinstance(target, ast.Name):
                self._store_name(target.id, line)
            elif isinstance(target, ast.Attribute):
                self._load_name(object_name, line)
                _emit(self.instrs, OP.STORE_ATTR, self._name_id(target.attr), line=line)
            else:
                self._load_name(object_name, line)
                self._load_name(index_name, line)
                _emit(self.instrs, OP.STORE_INDEX, line=line)
            return

        if isinstance(node, ast.Expr):
            self._compile_expr(node.value)
            _emit(self.instrs, OP.STACK, 3, line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.BinOp):
            self._compile_expr(node.left)
            self._compile_expr(node.right)
            op = AST_TO_BINOP.get(type(node.op))
            if op is None:
                raise ParseError(line=getattr(node, "lineno", 0), ip=0, msg=f"unsupported binary op: {type(node.op).__name__}")
            _emit(self.instrs, OP.OP, int(op), line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.UnaryOp):
            line = getattr(node, "lineno", 0)
            if isinstance(node.op, ast.UAdd):
                self._compile_expr(node.operand)
            elif isinstance(node.op, ast.USub):
                self._compile_expr(node.operand)
                _emit(self.instrs, OP.PUSH_INT, -1, line=line)
                _emit(self.instrs, OP.OP, int(BinOp.MUL), line=line)
            elif isinstance(node.op, ast.Invert):
                self._compile_expr(node.operand)
                _emit(self.instrs, OP.UNARY_INVERT, line=line)
            elif isinstance(node.op, ast.Not):
                true_label = self._next_label("not_true")
                end_label = self._next_label("not_end")
                self._compile_expr(node.operand)
                _emit(self.instrs, OP.JZ, true_label, line=line)
                _emit(self.instrs, OP.PUSH_INT, 0, line=line)
                _emit(self.instrs, OP.JMP, end_label, line=line)
                self._emit_label(true_label)
                _emit(self.instrs, OP.PUSH_INT, 1, line=line)
                self._emit_label(end_label)
                _emit(self.instrs, OP.CALL_BUILTIN, BUILTIN_IDS["bool"], 1, line=line)
            else:
                raise ParseError(line=line, ip=0, msg=f"unsupported unary op: {type(node.op).__name__}")
            return

        if isinstance(node, ast.BoolOp):
            line = getattr(node, "lineno", 0)
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise ParseError(line=line, ip=0, msg=f"unsupported boolean op: {type(node.op).__name__}")
            end_label = self._next_label("bool_end")
            jump_op = OP.JZ if isinstance(node.op, ast.And) else OP.JNZ
            for value in node.values[:-1]:
                self._compile_expr(value)
                _emit(self.instrs, OP.STACK, 1, line=line)
                _emit(self.instrs, jump_op, end_label, line=line)
                _emit(self.instrs, OP.STACK, 3, line=line)
            self._compile_expr(node.values[-1])
            self._emit_label(end_label)
            return

        if isinstance(node, ast.Compare):
            line = getattr(node, "lineno", 0)
            false_label = self._next_label("compare_false")
            end_label = self._next_label("compare_end")
            left_name = self._new_temp_name() if len(node.ops) > 1 else None
            right_name = self._new_temp_name() if len(node.ops) > 1 else None
            self._compile_expr(node.left)
            if left_name is not None:
                self._store_name(left_name, line)
            for idx, op in enumerate(node.ops):
                mapped = COMPARE_AST_TO_BINOP.get(type(op))
                if mapped is None:
                    raise ParseError(line=line, ip=0, msg=f"unsupported compare op: {type(op).__name__}")
                if left_name is not None:
                    self._load_name(left_name, line)
                self._compile_expr(node.comparators[idx])
                if right_name is not None and idx < len(node.ops) - 1:
                    _emit(self.instrs, OP.STACK, 1, line=line)
                    self._store_name(right_name, line)
                _emit(self.instrs, OP.OP, int(mapped), line=line)
                if idx < len(node.ops) - 1:
                    _emit(self.instrs, OP.JZ, false_label, line=line)
                    if left_name is not None and right_name is not None:
                        self._load_name(right_name, line)
                        self._store_name(left_name, line)
            if len(node.ops) > 1:
                _emit(self.instrs, OP.JMP, end_label, line=line)
                self._emit_label(false_label)
                _emit(self.instrs, OP.PUSH_INT, 0, line=line)
                _emit(self.instrs, OP.CALL_BUILTIN, BUILTIN_IDS["bool"], 1, line=line)
                self._emit_label(end_label)
            return

        if isinstance(node, ast.Call):
            line = getattr(node, "lineno", 0)
            if id(node) in self._contract_analysis.freeze_call_ids:
                self._compile_expr(node.args[0])
                return
            if isinstance(node.func, ast.Name):
                name = node.func.id
                local_callable = self._is_local_name(name)
                if name in BUILTIN_IDS and not local_callable:
                    if self._has_expanded_arguments(node):
                        self._compile_call_argument_containers(node)
                        _emit(self.instrs, OP.CALL_BUILTIN_EX, BUILTIN_IDS[name], line=line)
                        return
                    if node.keywords:
                        for keyword in node.keywords:
                            _emit(self.instrs, OP.PUSH_INT, self._name_id(keyword.arg), line=line)  # type: ignore[arg-type]
                            self._compile_expr(keyword.value)
                        for arg in node.args:
                            self._compile_expr(arg)
                        _emit(
                            self.instrs,
                            OP.CALL_BUILTIN_KW,
                            BUILTIN_IDS[name],
                            len(node.args),
                            len(node.keywords),
                            line=line,
                        )
                    else:
                        for arg in node.args:
                            self._compile_expr(arg)
                        _emit(self.instrs, OP.CALL_BUILTIN, BUILTIN_IDS[name], len(node.args), line=line)
                    return
                if name in self.function_ids and not local_callable:
                    self._compile_user_function_call(node, name)
                    return
                nested_function = self._nested_function_for_call(name) if local_callable else None
                if nested_function is not None:
                    self._compile_nested_function_call(node, nested_function)
                    return
                self._compile_dynamic_call(node, line)
                return
            if isinstance(node.func, ast.Attribute) and not node.keywords and not self._has_expanded_arguments(node):
                self._compile_expr(node.func.value)
                for arg in node.args:
                    self._compile_expr(arg)
                _emit(self.instrs, OP.CALL_METHOD, self._name_id(node.func.attr), len(node.args), line=line)
                return
            self._compile_dynamic_call(node, line)
            return

        if isinstance(node, ast.Attribute):
            self._compile_expr(node.value)
            _emit(self.instrs, OP.GET_ATTR, self._name_id(node.attr), line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.Subscript):
            self._compile_expr(node.value)
            self._compile_subscript_index(node.slice, getattr(node, "lineno", 0))
            _emit(self.instrs, OP.INDEX, line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.List):
            for item in node.elts:
                self._compile_expr(item)
            _emit(self.instrs, OP.BUILD_LIST, len(node.elts), line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.Tuple):
            for item in node.elts:
                self._compile_expr(item)
            _emit(self.instrs, OP.BUILD_TUPLE, len(node.elts), line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.Set):
            for item in node.elts:
                self._compile_expr(item)
            _emit(self.instrs, OP.BUILD_SET, len(node.elts), line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.Dict):
            line = getattr(node, "lineno", 0)
            if all(key is not None for key in node.keys):
                for key, value in zip(node.keys, node.values):
                    self._compile_expr(key)
                    self._compile_expr(value)
                _emit(self.instrs, OP.BUILD_DICT, len(node.keys), line=line)
                return

            _emit(self.instrs, OP.BUILD_DICT, 0, line=line)
            for key, value in zip(node.keys, node.values):
                if key is None:
                    self._compile_expr(value)
                else:
                    self._compile_expr(key)
                    self._compile_expr(value)
                    _emit(self.instrs, OP.BUILD_DICT, 1, line=line)
                _emit(self.instrs, OP.DICT_UPDATE, line=line)
            return

        if isinstance(node, ast.ListComp):
            self._compile_listcomp(node)
            return

        if isinstance(node, ast.DictComp):
            self._compile_dictcomp(node)
            return

        if isinstance(node, ast.SetComp):
            self._compile_setcomp(node)
            return

        if isinstance(node, ast.If):
            self._compile_expr(node.test)
            false_label = self._next_label("if_false")
            end_label = self._next_label("if_end")
            _emit(self.instrs, OP.JZ, false_label, line=getattr(node, "lineno", 0))
            for stmt in node.body:
                self._compile_stmt(stmt)
            if node.orelse:
                _emit(self.instrs, OP.JMP, end_label, line=getattr(node, "lineno", 0))
                self._emit_label(false_label)
                for stmt in node.orelse:
                    self._compile_stmt(stmt)
                self._emit_label(end_label)
            else:
                self._emit_label(false_label)
            return

        if isinstance(node, ast.While):
            loop_label = self._next_label("while_loop")
            normal_exit_label = self._next_label("while_normal_exit")
            break_label = self._next_label("while_break")
            self._emit_label(loop_label)
            self._compile_expr(node.test)
            _emit(self.instrs, OP.JZ, normal_exit_label, line=getattr(node, "lineno", 0))
            self.loop_stack.append(_LoopContext(break_label, loop_label, False))
            for stmt in node.body:
                self._compile_stmt(stmt)
            self.loop_stack.pop()
            _emit(self.instrs, OP.JMP, loop_label, line=getattr(node, "lineno", 0))
            self._emit_label(normal_exit_label)
            for stmt in node.orelse:
                self._compile_stmt(stmt)
            self._emit_label(break_label)
            return

        if isinstance(node, ast.For):
            self._compile_for(node)
            return

        if isinstance(node, ast.Import):
            line = getattr(node, "lineno", 0)
            for alias in node.names:
                if alias.name == "spacelang.std.hints":
                    if not alias.asname:
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg="use 'import spacelang.std.hints as <alias>' or 'from spacelang.std import hints'",
                        )
                    _emit(self.instrs, OP.IMPORT, int(ModuleID.STD), line=line)
                    _emit(self.instrs, OP.GET_ATTR, self._name_id("hints"), line=line)
                    self._store_name(alias.asname, line)
                    continue
                mid = MODULE_IDS.get(alias.name)
                if mid is not None:
                    if "." in alias.name and not alias.asname:
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg=f"use 'import {alias.name} as <alias>' or 'from spacelang import std'",
                        )
                    _emit(self.instrs, OP.IMPORT, mid, line=line)
                    self._store_name(alias.asname or alias.name, line)
                    continue
                module_name = alias.name.split(".", 1)[0]
                mid = MODULE_IDS.get(module_name)
                if mid is None:
                    raise ParseError(line=line, ip=0, msg=f"unsupported module: {alias.name}")
                _emit(self.instrs, OP.IMPORT, mid, line=line)
                bound_name = alias.asname or module_name
                self._store_name(bound_name, line)
            return

        if isinstance(node, ast.ImportFrom):
            line = getattr(node, "lineno", 0)
            mod_name = node.module or ""
            if node.level != 0:
                raise ParseError(line=line, ip=0, msg="relative imports are unsupported")
            if mod_name == "__future__":
                for alias in node.names:
                    if alias.name != "annotations":
                        raise ParseError(line=line, ip=0, msg=f"unsupported __future__ import: {alias.name}")
                return
            if mod_name == "spacelang":
                for alias in node.names:
                    if alias.name != "std":
                        raise ParseError(line=line, ip=0, msg=f"unsupported spacelang import: {alias.name}")
                    _emit(self.instrs, OP.IMPORT, int(ModuleID.STD), line=line)
                    self._store_name(alias.asname or alias.name, line)
                return
            if mod_name == "spacelang.std.hints":
                for alias in node.names:
                    if alias.name == "*":
                        raise ParseError(line=line, ip=0, msg="star imports are unsupported")
                    bound = alias.asname or alias.name
                    if (id(node), bound) in self._contract_analysis.elide_hint_imports:
                        continue
                    _emit(self.instrs, OP.IMPORT, int(ModuleID.STD), line=line)
                    _emit(self.instrs, OP.GET_ATTR, self._name_id("hints"), line=line)
                    _emit(self.instrs, OP.GET_ATTR, self._name_id(alias.name), line=line)
                    self._store_name(bound, line)
                return
            mid = MODULE_IDS.get(mod_name)
            if mid is None:
                raise ParseError(line=line, ip=0, msg="unsupported import module")
            for alias in node.names:
                if alias.name == "*":
                    raise ParseError(line=line, ip=0, msg="star imports are unsupported")
                _emit(self.instrs, OP.IMPORT, mid, line=line)
                _emit(self.instrs, OP.GET_ATTR, self._name_id(alias.name), line=line)
                self._store_name(alias.asname or alias.name, line)
            return

        if isinstance(node, ast.Return):
            line = getattr(node, "lineno", 0)
            if node.value is not None:
                self._compile_expr(node.value)
            else:
                _emit(self.instrs, OP.PUSH_NONE, line=line)
            iterators_to_drop = sum(1 for loop in self.loop_stack if loop.break_drops_iterator)
            for _ in range(iterators_to_drop):
                _emit(self.instrs, OP.STACK, 2, line=line)
                _emit(self.instrs, OP.STACK, 3, line=line)
            _emit(self.instrs, OP.RET, line=line)
            return

        if isinstance(node, ast.Pass):
            return

        if isinstance(node, ast.Global):
            return

        if isinstance(node, ast.Nonlocal):
            return

        if isinstance(node, ast.Break):
            if not self.loop_stack:
                raise ParseError(line=getattr(node, "lineno", 0), ip=0, msg="'break' outside loop")
            loop = self.loop_stack[-1]
            if loop.break_drops_iterator:
                _emit(self.instrs, OP.STACK, 3, line=getattr(node, "lineno", 0))
            _emit(self.instrs, OP.JMP, loop.break_label, line=getattr(node, "lineno", 0))
            return

        if isinstance(node, ast.Continue):
            if not self.loop_stack:
                raise ParseError(line=getattr(node, "lineno", 0), ip=0, msg="'continue' outside loop")
            _emit(self.instrs, OP.JMP, self.loop_stack[-1].continue_label, line=getattr(node, "lineno", 0))
            return

        raise ParseError(line=getattr(node, "lineno", 0), ip=0, msg=f"unsupported AST node: {type(node).__name__}")

    def _compile_for(self, node: ast.For) -> None:
        line = getattr(node, "lineno", 0)
        self._compile_expr(node.iter)
        _emit(self.instrs, OP.GET_ITER, line=line)

        loop_label = self._next_label("for_loop")
        normal_exit_label = self._next_label("for_normal_exit")
        break_label = self._next_label("for_break")
        self._emit_label(loop_label)
        _emit(self.instrs, OP.FOR_ITER, normal_exit_label, line=line)
        self._compile_store_target(node.target, line)
        self.loop_stack.append(_LoopContext(break_label, loop_label, True))
        for stmt in node.body:
            self._compile_stmt(stmt)
        self.loop_stack.pop()
        _emit(self.instrs, OP.JMP, loop_label, line=line)
        self._emit_label(normal_exit_label)
        for stmt in node.orelse:
            self._compile_stmt(stmt)
        self._emit_label(break_label)

    def _compile_store_target(self, target: ast.expr, line: int) -> None:
        if isinstance(target, ast.Name):
            name = target.id
            for overrides in reversed(self.name_overrides):
                if name in overrides:
                    name = overrides[name]
                    break
            self._store_name(name, line)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if any(isinstance(item, ast.Starred) for item in target.elts):
                raise ParseError(line=line, ip=0, msg="starred assignment targets are unsupported")
            _emit(self.instrs, OP.UNPACK_SEQUENCE, len(target.elts), line=line)
            for item in target.elts:
                self._compile_store_target(item, line)
            return
        if isinstance(target, ast.Attribute):
            self._compile_expr(target.value)
            _emit(self.instrs, OP.STORE_ATTR, self._name_id(target.attr), line=line)
            return
        if isinstance(target, ast.Subscript):
            self._compile_expr(target.value)
            self._compile_subscript_index(target.slice, line)
            _emit(self.instrs, OP.STORE_INDEX, line=line)
            return
        raise ParseError(line=line, ip=0, msg="unsupported assignment target")

    def _compile_subscript_index(self, index: ast.expr, line: int) -> None:
        if not isinstance(index, ast.Slice):
            self._compile_expr(index)
            return
        for component in (index.lower, index.upper, index.step):
            if component is None:
                _emit(self.instrs, OP.PUSH_NONE, line=line)
            else:
                self._compile_expr(component)
        _emit(self.instrs, OP.BUILD_SLICE, line=line)

    def _compile_listcomp(self, node: ast.ListComp) -> None:
        helper_fn = self.comp_helper_by_node.get(id(node))
        if helper_fn is not None:
            self._compile_comp_helper_call(node, helper_fn)
            return
        line = getattr(node, "lineno", 0)
        result_name = self._new_temp_name()
        _emit(self.instrs, OP.BUILD_LIST, 0, line=line)
        self._store_name(result_name, line)

        self._compile_comprehension(node.generators, line, result_name, node.elt)

    def _compile_dictcomp(self, node: ast.DictComp) -> None:
        helper_fn = self.comp_helper_by_node.get(id(node))
        if helper_fn is not None:
            self._compile_comp_helper_call(node, helper_fn)
            return
        line = getattr(node, "lineno", 0)
        result_name = self._new_temp_name()
        _emit(self.instrs, OP.BUILD_DICT, 0, line=line)
        self._store_name(result_name, line)

        self._compile_comprehension(node.generators, line, result_name, (node.key, node.value))

    def _compile_setcomp(self, node: ast.SetComp) -> None:
        helper_fn = self.comp_helper_by_node.get(id(node))
        if helper_fn is not None:
            self._compile_comp_helper_call(node, helper_fn)
            return
        line = getattr(node, "lineno", 0)
        result_name = self._new_temp_name()
        _emit(self.instrs, OP.BUILD_SET, 0, line=line)
        self._store_name(result_name, line)

        self._compile_comprehension(node.generators, line, result_name, node.elt, kind="set")

    def _compile_comprehension(
        self,
        generators: list[ast.comprehension],
        line: int,
        result_name: str,
        item: ast.expr | tuple[ast.expr, ast.expr],
        kind: str = "list",
    ) -> None:
        if any(generator.is_async for generator in generators):
            kind_name = {"list": "list", "dict": "dictionary", "set": "set"}[kind]
            raise ParseError(
                line=line,
                ip=0,
                msg=f"{kind_name} comprehensions require synchronous generators",
            )

        def target_names(target: ast.expr) -> list[str]:
            if isinstance(target, ast.Name):
                return [target.id]
            if isinstance(target, (ast.Tuple, ast.List)):
                names: list[str] = []
                for element in target.elts:
                    if isinstance(element, ast.Starred):
                        raise ParseError(line=line, ip=0, msg="starred comprehension targets are unsupported")
                    names.extend(target_names(element))
                return names
            kind_name = {"list": "list", "dict": "dictionary", "set": "set"}[kind]
            raise ParseError(
                line=line,
                ip=0,
                msg=f"{kind_name} comprehension targets must be names or unpacking targets",
            )

        def compile_generator(index: int) -> None:
            generator = generators[index]
            self._compile_expr(generator.iter)
            _emit(self.instrs, OP.GET_ITER, line=line)

            loop_label = self._next_label("comprehension_loop")
            exit_label = self._next_label("comprehension_exit")
            self._emit_label(loop_label)
            _emit(self.instrs, OP.FOR_ITER, exit_label, line=line)
            overrides = {name: self._new_temp_name() for name in target_names(generator.target)}
            self.name_overrides.append(overrides)
            self._compile_store_target(generator.target, line)

            for condition in generator.ifs:
                self._compile_expr(condition)
                _emit(self.instrs, OP.JZ, loop_label, line=line)

            if index + 1 == len(generators):
                self._load_name(result_name, line)
                if isinstance(item, tuple):
                    self._compile_expr(item[0])
                    self._compile_expr(item[1])
                    _emit(self.instrs, OP.BUILD_DICT, 1, line=line)
                    _emit(self.instrs, OP.DICT_UPDATE, line=line)
                else:
                    self._compile_expr(item)
                    method = "add" if kind == "set" else "append"
                    _emit(self.instrs, OP.CALL_METHOD, self._name_id(method), 1, line=line)
                _emit(self.instrs, OP.STACK, 3, line=line)
            else:
                compile_generator(index + 1)

            self.name_overrides.pop()
            _emit(self.instrs, OP.JMP, loop_label, line=line)
            self._emit_label(exit_label)

        compile_generator(0)
        self._load_name(result_name, line)

    def _compile_stmt(self, node: ast.AST) -> None:
        if isinstance(
            node,
            (
                ast.Assign,
                ast.AnnAssign,
                ast.AugAssign,
                ast.Expr,
                ast.Return,
                ast.If,
                ast.While,
                ast.For,
                ast.Import,
                ast.ImportFrom,
                ast.Global,
                ast.Nonlocal,
                ast.Pass,
                ast.Break,
                ast.Continue,
            ),
        ):
            self._compile_expr(node)
            return
        if isinstance(node, ast.FunctionDef):
            if len(self.locals_stack) > 1:
                self._compile_nested_function(node)
            else:
                self._compile_function(node)
            return
        raise ParseError(line=getattr(node, "lineno", 0), ip=0, msg=f"unsupported statement: {type(node).__name__}")

    def _compile_dynamic_call(self, node: ast.Call, line: int) -> None:
        self._compile_expr(node.func)
        if self._has_expanded_arguments(node):
            self._compile_call_argument_containers(node)
            _emit(self.instrs, OP.CALL_OBJ_EX, line=line)
            return
        for arg in node.args:
            self._compile_expr(arg)
        if node.keywords:
            for keyword in node.keywords:
                _emit(self.instrs, OP.PUSH_INT, self._name_id(keyword.arg), line=line)  # type: ignore[arg-type]
                self._compile_expr(keyword.value)
            _emit(self.instrs, OP.CALL_OBJ_KW, len(node.args), len(node.keywords), line=line)
        else:
            _emit(self.instrs, OP.CALL_OBJ, len(node.args), line=line)

    def _emit_closure(
        self,
        func_id: int,
        sig: _FunctionSignature,
        *,
        cell_count: int,
        default_temps: dict[str, str] | None,
        line: int,
    ) -> None:
        for name in sig.parameter_names:
            _emit(self.instrs, OP.PUSH_INT, self._name_id(name), line=line)
        pos_defaults = sig.positional_defaults
        kw_defaults = sig.keyword_only_defaults
        for parameter_name, default in pos_defaults:
            if default_temps is not None and parameter_name in default_temps:
                self._load_name(default_temps[parameter_name], line)
            else:
                self._compile_expr(default)
        for parameter_name, default in kw_defaults:
            _emit(self.instrs, OP.PUSH_INT, self._name_id(parameter_name), line=line)
            if default_temps is not None and parameter_name in default_temps:
                self._load_name(default_temps[parameter_name], line)
            else:
                self._compile_expr(default)
        if sig.vararg_name:
            _emit(self.instrs, OP.PUSH_INT, self._name_id(sig.vararg_name), line=line)
        if sig.kwarg_name:
            _emit(self.instrs, OP.PUSH_INT, self._name_id(sig.kwarg_name), line=line)
        flags = (
            (CLOSURE_FLAG_VARARGS if sig.vararg_name is not None else 0)
            | (CLOSURE_FLAG_KWARGS if sig.kwarg_name is not None else 0)
        )
        _emit(
            self.instrs,
            OP.MAKE_CLOSURE,
            func_id,
            cell_count,
            sig.positional_only_count,
            len(sig.positional_names),
            len(sig.keyword_only_names),
            len(pos_defaults),
            len(kw_defaults),
            flags,
            line=line,
        )

    def _compile_function(self, node: ast.FunctionDef | ast.Lambda, *, nested: bool = False) -> None:
        line = getattr(node, "lineno", 0)
        sig = _extract_signature(node)
        if any(
            isinstance(child, (ast.AsyncFunctionDef, ast.ClassDef))
            for child in ast.walk(node)
        ):
            raise ParseError(line=line, ip=0, msg="async functions and classes are unsupported")
        func_id = self.function_id_by_node.get(id(node))
        if func_id is None:
            func_id = self._next_func_id()
            self.function_id_by_node[id(node)] = func_id
        signature = sig
        if not nested:
            assert isinstance(node, ast.FunctionDef)
            ordered_default_names = [
                *(parameter_name for parameter_name, _ in sig.positional_defaults),
                *(parameter_name for parameter_name, _ in sig.keyword_only_defaults),
            ]
            if node.name in self.rebound_function_names:
                sig.default_temps = {
                    parameter_name: self._new_default_temp_name(func_id, idx)
                    for idx, parameter_name in enumerate(ordered_default_names)
                }
                signature = sig
            else:
                self.function_ids[node.name] = func_id
                existing_sig = self.function_signatures.get(node.name)
                if existing_sig is None:
                    sig.default_temps = {
                        parameter_name: self._new_default_temp_name(func_id, idx)
                        for idx, parameter_name in enumerate(ordered_default_names)
                    }
                    self.function_signatures[node.name] = sig
                    signature = sig
                else:
                    sig.default_temps = existing_sig.default_temps
                    self.function_signatures[node.name] = sig
                    signature = sig
            for parameter_name, default in (*sig.positional_defaults, *sig.keyword_only_defaults):
                self._compile_expr(default)
                self._store_name(signature.default_temps[parameter_name], line)
        local_parameter_names = sig.all_local_parameters
        _emit(self.instrs, OP.DEF, func_id, len(local_parameter_names), line=line)
        start_ip = len(self.instrs)
        self.funcs[func_id] = (start_ip, start_ip)

        scope = self.function_scopes.get(id(node))
        if scope is None:
            scope = self._build_function_scope(node, [])

        conflicting_globals = set(local_parameter_names) & scope.global_names
        if conflicting_globals:
            name = sorted(conflicting_globals)[0]
            raise ParseError(
                line=line,
                ip=0,
                msg=f"parameter {name!r} cannot be declared global",
            )
        local_scope: dict[str, int] = {name: idx for idx, name in enumerate(local_parameter_names)}
        for name in scope.assigned_names:
            if name in scope.local_names and name not in local_scope:
                local_scope[name] = len(local_scope)
        for name in scope.free_names:
            if name not in local_scope:
                local_scope[name] = len(local_scope)
        contract = self._contract_analysis.func_contracts.get(id(node))
        if contract is not None and (
            contract.unmut_param_names
            or contract.mut_param_names
            or contract.unmut_local_names
            or contract.deep_unmut_local_names
        ):
            self.mutability_meta[func_id] = FuncMutabilityMeta(
                unmut_params=frozenset(
                    idx for idx, pname in enumerate(local_parameter_names) if pname in contract.unmut_param_names
                ),
                mut_params=frozenset(
                    idx for idx, pname in enumerate(local_parameter_names) if pname in contract.mut_param_names
                ),
                unmut_locals=frozenset(
                    local_scope[name] for name in contract.unmut_local_names if name in local_scope
                ),
                deep_unmut_locals=frozenset(
                    local_scope[name] for name in contract.deep_unmut_local_names if name in local_scope
                ),
            )
        enclosing_loops, self.loop_stack = self.loop_stack, []
        self.locals_stack.append(local_scope)
        self.global_names_stack.append(scope.global_names)
        self.function_scope_stack.append(scope)

        for name in sorted(scope.captured_names):
            _emit(self.instrs, OP.CELLIFY, local_scope[name], line=line)
        for index, name in enumerate(scope.free_names):
            _emit(self.instrs, OP.LOAD_DEREF, index, line=line)
            _emit(self.instrs, OP.STORE_LOCAL, local_scope[name], line=line)

        if isinstance(node, ast.Lambda):
            self._compile_expr(node.body)
            self.global_names_stack.pop()
            self.locals_stack.pop()
            self.function_scope_stack.pop()
            self.loop_stack = enclosing_loops
            _emit(self.instrs, OP.RET, line=line)
            self.funcs[func_id] = (start_ip, len(self.instrs))
            return

        for stmt in node.body:
            self._compile_stmt(stmt)
        self.global_names_stack.pop()
        self.locals_stack.pop()
        self.function_scope_stack.pop()
        self.loop_stack = enclosing_loops
        _emit(self.instrs, OP.PUSH_NONE, line=line)
        _emit(self.instrs, OP.RET, line=line)
        self.funcs[func_id] = (start_ip, len(self.instrs))
        if not nested:
            if node.name in self.rebound_function_names:
                self._emit_closure(
                    func_id,
                    signature,
                    cell_count=0,
                    default_temps=signature.default_temps,
                    line=line,
                )
                _emit(self.instrs, OP.STORE_GLOBAL, self._name_id(node.name), line=line)
            elif node.name in self.function_value_temps:
                self._emit_closure(
                    func_id,
                    signature,
                    cell_count=0,
                    default_temps=signature.default_temps,
                    line=line,
                )
                _emit(
                    self.instrs,
                    OP.STORE_GLOBAL,
                    self._name_id(self.function_value_temps[node.name]),
                    line=line,
                )

    def _compile_lambda(self, node: ast.Lambda) -> None:
        line = getattr(node, "lineno", 0)
        scope = self.function_scopes[id(node)]
        func_id = self.function_id_by_node[id(node)]
        for name in scope.free_names:
            if (
                name not in self.global_names_stack[-1]
                and name in self.locals_stack[-1]
            ):
                _emit(
                    self.instrs,
                    OP.LOAD_CELL_REF,
                    self.locals_stack[-1][name],
                    line=line,
                )
            else:
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"cannot capture enclosing name {name!r}",
                )
        self._emit_closure(
            func_id,
            _extract_signature(node),
            cell_count=len(scope.free_names),
            default_temps=None,
            line=line,
        )
        self.pending_nested_functions.append(node)

    def _compile_nested_function(self, node: ast.FunctionDef) -> None:
        line = getattr(node, "lineno", 0)
        scope = self.function_scopes[id(node)]
        func_id = self.function_id_by_node[id(node)]
        for name in scope.free_names:
            if (
                name not in self.global_names_stack[-1]
                and name in self.locals_stack[-1]
            ):
                _emit(
                    self.instrs,
                    OP.LOAD_CELL_REF,
                    self.locals_stack[-1][name],
                    line=line,
                )
            else:
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"cannot capture enclosing name {name!r}",
                )
        self._emit_closure(
            func_id,
            _extract_signature(node),
            cell_count=len(scope.free_names),
            default_temps=None,
            line=line,
        )
        self._store_name(node.name, line)
        self.pending_nested_functions.append(node)

    def _compile_nested_function_call(
        self,
        node: ast.Call,
        function: ast.FunctionDef,
    ) -> None:
        line = getattr(node, "lineno", 0)
        if self._has_expanded_arguments(node):
            self._load_name(function.name, line)
            self._compile_call_argument_containers(node)
            _emit(self.instrs, OP.CALL_OBJ_EX, line=line)
            return
        sig = _extract_signature(function)
        positional_names = sig.positional_names
        parameter_names = sig.parameter_names
        positional_only_names = set(positional_names[:sig.positional_only_count])
        if len(node.args) > len(positional_names) and sig.vararg_name is None:
            raise ParseError(line=line, ip=0, msg=f"too many positional arguments for {function.name}")

        provided_names = set(positional_names[:len(node.args)])
        ordered_names = positional_names[:len(node.args)]
        keyword_names: set[str] = set()
        for keyword in node.keywords:
            kw_arg = keyword.arg
            assert kw_arg is not None
            if kw_arg in positional_only_names:
                if sig.kwarg_name is None:
                    raise ParseError(
                        line=line,
                        ip=0,
                        msg=f"positional-only argument {kw_arg!r} passed as a keyword",
                    )
                if kw_arg in keyword_names:
                    raise ParseError(line=line, ip=0, msg=f"multiple values for keyword {kw_arg!r}")
                keyword_names.add(kw_arg)
                continue
            if kw_arg not in parameter_names and sig.kwarg_name is None:
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"unexpected keyword argument {kw_arg!r} for {function.name}",
                )
            if kw_arg in ordered_names or kw_arg in keyword_names:
                raise ParseError(line=line, ip=0, msg=f"multiple values for argument {kw_arg!r}")
            keyword_names.add(kw_arg)
            ordered_names.append(kw_arg)

        provided_names.update(keyword_names - positional_only_names)

        for parameter_name in parameter_names:
            if parameter_name not in provided_names and parameter_name not in sig.defaults:
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"missing required argument {parameter_name!r} for {function.name}",
                )
        self._load_name(function.name, line)
        for argument in node.args:
            self._compile_expr(argument)
        for keyword in node.keywords:
            _emit(self.instrs, OP.PUSH_INT, self._name_id(keyword.arg), line=line)  # type: ignore[arg-type]
            self._compile_expr(keyword.value)
        _emit(self.instrs, OP.CALL_OBJ_KW, len(node.args), len(node.keywords), line=line)

    def _has_expanded_arguments(self, node: ast.Call) -> bool:
        return any(isinstance(argument, ast.Starred) for argument in node.args) or any(
            keyword.arg is None for keyword in node.keywords
        )

    def _compile_call_argument_containers(self, node: ast.Call) -> None:
        line = getattr(node, "lineno", 0)
        _emit(self.instrs, OP.BUILD_LIST, 0, line=line)
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                self._compile_expr(argument.value)
            else:
                self._compile_expr(argument)
                _emit(self.instrs, OP.BUILD_LIST, 1, line=line)
            _emit(self.instrs, OP.LIST_EXTEND, line=line)

        _emit(self.instrs, OP.BUILD_DICT, 0, line=line)
        for keyword in node.keywords:
            if keyword.arg is None:
                self._compile_expr(keyword.value)
            else:
                _emit(
                    self.instrs,
                    OP.PUSH_STR,
                    len(keyword.arg),
                    *map(ord, keyword.arg),
                    line=line,
                )
                self._compile_expr(keyword.value)
                _emit(self.instrs, OP.BUILD_DICT, 1, line=line)
            _emit(self.instrs, OP.DICT_MERGE, line=line)

    def _compile_function_closure(self, node: ast.FunctionDef, func_id: int, line: int) -> None:
        signature = self.function_signatures.get(node.name)
        sig = signature if signature is not None else _extract_signature(node)
        self._emit_closure(
            func_id,
            sig,
            cell_count=0,
            default_temps=sig.default_temps if signature is not None else None,
            line=line,
        )

    def _compile_user_function_call(self, node: ast.Call, name: str) -> None:
        line = getattr(node, "lineno", 0)
        if self._has_expanded_arguments(node):
            self._compile_function_closure(self.function_nodes[name], self.function_ids[name], line)
            self._compile_call_argument_containers(node)
            _emit(self.instrs, OP.CALL_OBJ_EX, line=line)
            return
        signature = self.function_signatures[name]
        positional_names = signature.positional_names
        parameter_names = signature.parameter_names
        positional_only_names = set(positional_names[:signature.positional_only_count])
        bound: dict[str, str] = {}
        provided_names = positional_names[:min(len(node.args), len(positional_names))]
        if len(node.args) > len(positional_names) and signature.vararg_name is None:
            raise ParseError(line=line, ip=0, msg=f"too many positional arguments for {name}")

        keyword_names: set[str] = set()
        for keyword in node.keywords:
            kw_arg = keyword.arg
            assert kw_arg is not None
            if kw_arg in positional_only_names:
                if signature.kwarg_name is None:
                    raise ParseError(
                        line=line,
                        ip=0,
                        msg=f"positional-only argument {kw_arg!r} passed as a keyword",
                    )
                if kw_arg in keyword_names:
                    raise ParseError(line=line, ip=0, msg=f"multiple values for keyword {kw_arg!r}")
                keyword_names.add(kw_arg)
                continue
            if kw_arg not in parameter_names and signature.kwarg_name is None:
                raise ParseError(line=line, ip=0, msg=f"unexpected keyword argument {kw_arg!r} for {name}")
            if kw_arg in provided_names or kw_arg in keyword_names:
                raise ParseError(line=line, ip=0, msg=f"multiple values for argument {kw_arg!r}")
            keyword_names.add(kw_arg)
            if kw_arg in parameter_names:
                bound[kw_arg] = self._new_temp_name()

        for parameter_name, value in zip(provided_names, node.args):
            temp_name = self._new_temp_name()
            self._compile_expr(value)
            self._store_name(temp_name, line)
            bound[parameter_name] = temp_name
        vararg_temps = []
        if signature.vararg_name:
            for value in node.args[len(positional_names):]:
                temp_name = self._new_temp_name()
                self._compile_expr(value)
                self._store_name(temp_name, line)
                vararg_temps.append(temp_name)
        for parameter_name in parameter_names:
            if parameter_name in bound or parameter_name in signature.defaults:
                continue
            raise ParseError(
                line=line,
                ip=0,
                msg=f"missing required argument {parameter_name!r} for {name}",
            )
        extra_keyword_temps = {
            keyword.arg: self._new_temp_name()
            for keyword in node.keywords
            if keyword.arg is not None
            and (keyword.arg not in parameter_names or keyword.arg in positional_only_names)
        }
        for keyword in node.keywords:
            kw_arg = keyword.arg
            assert kw_arg is not None
            temp_name = None if kw_arg in positional_only_names else bound.get(kw_arg)
            if temp_name is None:
                temp_name = extra_keyword_temps.get(kw_arg)
            assert temp_name is not None
            self._compile_expr(keyword.value)
            self._store_name(temp_name, line)
        for parameter_name in parameter_names:
            if parameter_name in bound:
                self._load_name(bound[parameter_name], line)
            elif parameter_name in signature.defaults:
                self._load_name(signature.default_temps[parameter_name], line)
        if signature.vararg_name:
            for temp_name in vararg_temps:
                self._load_name(temp_name, line)
            _emit(self.instrs, OP.BUILD_TUPLE, len(vararg_temps), line=line)
        if signature.kwarg_name:
            for keyword_name, temp_name in extra_keyword_temps.items():
                _emit(self.instrs, OP.PUSH_STR, len(keyword_name), *map(ord, keyword_name), line=line)
                self._load_name(temp_name, line)
            _emit(self.instrs, OP.BUILD_DICT, len(extra_keyword_temps), line=line)
        argument_count = len(signature.all_local_parameters)
        _emit(self.instrs, OP.CALL_USER, self.function_ids[name], argument_count, line=line)

    def compile(self) -> Program:
        self._contract_analysis = analyze_module_contracts(
            self._module,
            external_hints=self.external_hints,
            external_param_qualifiers=self.external_param_qualifiers,
        )
        self.source_names = set()
        for node in ast.walk(self._module):
            if isinstance(node, ast.Name):
                self.source_names.add(node.id)
            elif isinstance(node, ast.arg):
                self.source_names.add(node.arg)
            elif isinstance(node, ast.FunctionDef):
                self.source_names.add(node.name)
        analyzer = _ModuleAnalyzer()
        analyzer.visit(self._module)

        def assign_function_ids(scope: _FunctionScope) -> None:
            func_id = self._next_func_id()
            self.function_id_by_node[id(scope.node)] = func_id
            for child in scope.children:
                assign_function_ids(child)

        def_counts: dict[str, int] = {}
        conditional_defs: set[str] = set()
        for fn_node, is_conditional in analyzer.toplevel_defs:
            def_counts[fn_node.name] = def_counts.get(fn_node.name, 0) + 1
            if is_conditional:
                conditional_defs.add(fn_node.name)
            scope = self._build_function_scope(fn_node, [])
            assign_function_ids(scope)

        for lam_node in analyzer.toplevel_lambdas:
            scope = self._build_function_scope(lam_node, [])
            assign_function_ids(scope)

        for comp_node in analyzer.toplevel_capturing_comps:
            walrus_targets = _collect_comp_walrus_targets(comp_node.generators, _comp_body_exprs(comp_node))
            helper_fn = self._build_comp_helper_ast(
                comp_node,
                walrus_globals=walrus_targets,
                walrus_nonlocals=[],
            )
            self.comp_helper_by_node[id(comp_node)] = helper_fn
            scope = self._build_function_scope(helper_fn, [])
            assign_function_ids(scope)

        rebound_via_global: set[str] = set()
        for scope in self.function_scopes.values():
            rebound_via_global.update(set(scope.assigned_names) & scope.global_names)

        self.rebound_function_names = {
            name
            for name, count in def_counts.items()
            if count > 1
            or name in conditional_defs
            or name in analyzer.module_assigned_names
            or name in rebound_via_global
        }

        for fn_node, _is_conditional in analyzer.toplevel_defs:
            if fn_node.name in self.rebound_function_names:
                continue
            func_id = self.function_id_by_node[id(fn_node)]
            self.function_ids[fn_node.name] = func_id
            self.function_nodes[fn_node.name] = fn_node
            sig = _extract_signature(fn_node)
            ordered_default_names = [
                *(parameter_name for parameter_name, _ in sig.positional_defaults),
                *(parameter_name for parameter_name, _ in sig.keyword_only_defaults),
            ]
            sig.default_temps = {
                parameter_name: self._new_default_temp_name(func_id, idx)
                for idx, parameter_name in enumerate(ordered_default_names)
            }
            self.function_signatures[fn_node.name] = sig
            if fn_node.name in analyzer.value_loaded_names:
                self.function_value_temps[fn_node.name] = self._new_temp_name()

        for stmt in self._module.body:
            self._compile_stmt(stmt)
        _emit(self.instrs, OP.HALT)
        pending_index = 0
        while pending_index < len(self.pending_nested_functions):
            node = self.pending_nested_functions[pending_index]
            pending_index += 1
            self._compile_function(node, nested=True)
        self._resolve_labels()
        return Program(
            instrs=self.instrs,
            names=self.names,
            labels=self.labels,
            funcs=self.funcs,
            try_table=[],
            mutability_meta=self.mutability_meta,
        )

    def compile_module(self, node: ast.Module) -> Program:
        self._module = desugar_module(node)
        return self.compile()


def compile_py(
    src: str,
    filename: str = "<stdin>",
    *,
    external_hints: dict[str, str] | None = None,
) -> Program:
    cleaned = textwrap.dedent(src)
    tree = ast.parse(cleaned, filename=filename)
    front = PyFront(filename, external_hints=external_hints)
    return front.compile_module(tree)


__all__ = ["compile_py"]
