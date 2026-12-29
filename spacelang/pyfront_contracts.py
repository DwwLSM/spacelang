"""Static frontend analysis for `unmut[T]`, `mut[T]`, and `freeze(expr)` contracts.

Enforces binding and interior/container immutability at compile time in SpaceLang
(`compile_py` and `@spacelang.jit`), lowers `freeze(expr)` transparently without
emitting Core IR calls, and produces in-memory per-function mutability metadata
for downstream AOT/JIT optimization without altering the 49-opcode Core IR or
`.sp` v2 serialization.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from .errors import ParseError

_MUTATING_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "clear",
        "reverse",
        "sort",
        "resize",
        "update",
        "add",
        "discard",
        "setdefault",
        "popitem",
        "fill",
    }
)

_READONLY_METHODS: frozenset[str] = frozenset(
    {
        "copy",
        "count",
        "index",
        "to_list",
        "to_bytes",
        "keys",
        "values",
        "items",
        "get",
        "find",
        "rfind",
        "startswith",
        "endswith",
        "split",
        "rsplit",
        "splitlines",
        "join",
        "strip",
        "lstrip",
        "rstrip",
        "lower",
        "upper",
        "replace",
        "encode",
        "decode",
        "isdigit",
        "isalpha",
        "isalnum",
        "isspace",
    }
)

_READONLY_BUILTINS: frozenset[str] = frozenset(
    {
        "len",
        "sum",
        "min",
        "max",
        "abs",
        "int",
        "float",
        "str",
        "bool",
        "repr",
        "type",
        "isinstance",
        "callable",
        "range",
        "print",
        "set",
        "list",
        "tuple",
        "dict",
        "enumerate",
        "zip",
        "sorted",
        "reversed",
        "all",
        "any",
        "hash",
        "id",
    }
)

_STD_READONLY_FUNCS: frozenset[str] = frozenset(
    {
        "sum",
        "dot",
        "min",
        "max",
        "argmin",
        "argmax",
        "lower_bound",
        "prefix_sum",
        "popcount",
        "clz",
        "ctz",
        "rotl64",
        "rotr64",
        "gcd",
        "isqrt",
        "powmod",
        "is_prime",
    }
)

_STD_MUTATING_FUNCS: frozenset[str] = frozenset({"sort", "fill"})
_HINTS_COMPILE_ONLY: frozenset[str] = frozenset({"unmut", "mut", "freeze"})


@dataclass(frozen=True, slots=True)
class FunctionParamContract:
    name: str
    param_names: tuple[str, ...]
    unmut_params: frozenset[str]
    mut_params: frozenset[str]


@dataclass(frozen=True, slots=True)
class FunctionContract:
    unmut_param_names: frozenset[str] = frozenset()
    mut_param_names: frozenset[str] = frozenset()
    unmut_local_names: frozenset[str] = frozenset()
    deep_unmut_local_names: frozenset[str] = frozenset()


@dataclass(slots=True)
class ModuleContractAnalysis:
    func_contracts: dict[int, FunctionContract] = field(default_factory=dict)
    freeze_call_ids: frozenset[int] = frozenset()
    elide_hint_imports: frozenset[tuple[int, str]] = frozenset()


def _classify_expr_role(node: ast.AST, hint_env: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return hint_env.get(node.id)
    if isinstance(node, ast.Attribute):
        parent_role = _classify_expr_role(node.value, hint_env)
        if parent_role == "mod.std":
            if node.attr == "hints":
                return "mod.hints"
            if node.attr == "view":
                return "std.view"
            if node.attr in _STD_MUTATING_FUNCS:
                return f"std.{node.attr}"
            if node.attr in _STD_READONLY_FUNCS:
                return "std.readonly"
        elif parent_role == "mod.hints":
            if node.attr in ("unmut", "mut", "freeze", "likely", "unlikely", "unroll"):
                return f"hints.{node.attr}"
    return None


def _is_annotated_ref(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "Annotated"
    if isinstance(node, ast.Attribute):
        return node.attr == "Annotated"
    return False


def _parse_annotation_qualifier(
    ann_node: ast.AST | None,
    hint_env: dict[str, str],
    line: int,
) -> str | None:
    """Return `'unmut'`, `'mut'`, or `None` for a parameter or local annotation."""
    if ann_node is None:
        return None
    if isinstance(ann_node, ast.Constant) and isinstance(ann_node.value, str):
        text = ann_node.value.strip()
        if not text:
            return None
        try:
            parsed = ast.parse(text, mode="eval").body
        except SyntaxError:
            return None
        return _parse_annotation_qualifier(parsed, hint_env, line)

    quals: set[str] = set()

    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.strip()
            if text:
                try:
                    sub = ast.parse(text, mode="eval").body
                except SyntaxError:
                    return
                walk(sub)
            return
        if isinstance(node, ast.Subscript):
            role = _classify_expr_role(node.value, hint_env)
            if role == "hints.unmut":
                quals.add("unmut")
                walk(node.slice)
                return
            if role == "hints.mut":
                quals.add("mut")
                walk(node.slice)
                return
            if _is_annotated_ref(node.value) and isinstance(node.slice, ast.Tuple) and len(node.slice.elts) >= 2:
                for meta in node.slice.elts[1:]:
                    if isinstance(meta, ast.Constant) and meta.value in ("unmut", "mut"):
                        quals.add(str(meta.value))
                walk(node.slice.elts[0])
                return
            return
        role = _classify_expr_role(node, hint_env)
        if role == "hints.unmut":
            raise ParseError(
                line=line,
                ip=0,
                msg="'unmut' qualifier requires a type argument, e.g. 'unmut[int]' or 'unmut[IntArray]'",
            )
        if role == "hints.mut":
            raise ParseError(
                line=line,
                ip=0,
                msg="'mut' qualifier requires a type argument, e.g. 'mut[IntArray]'",
            )

    walk(ann_node)
    if "unmut" in quals and "mut" in quals:
        raise ParseError(
            line=line,
            ip=0,
            msg="conflicting 'unmut' and 'mut' qualifiers in annotation",
        )
    if "unmut" in quals:
        return "unmut"
    if "mut" in quals:
        return "mut"
    return None


def _update_hint_env_for_import(node: ast.Import | ast.ImportFrom, env: dict[str, str]) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            if alias.name == "spacelang.std":
                env[bound] = "mod.std"
            elif alias.name == "spacelang.std.hints":
                env[bound] = "mod.hints"
            else:
                env.pop(bound, None)
        return
    mod_name = node.module or ""
    if node.level != 0:
        return
    for alias in node.names:
        if alias.name == "*":
            continue
        bound = alias.asname or alias.name
        if mod_name == "spacelang" and alias.name == "std":
            env[bound] = "mod.std"
        elif mod_name == "spacelang.std":
            if alias.name == "hints":
                env[bound] = "mod.hints"
            elif alias.name == "view":
                env[bound] = "std.view"
            elif alias.name in _STD_MUTATING_FUNCS:
                env[bound] = f"std.{alias.name}"
            elif alias.name in _STD_READONLY_FUNCS:
                env[bound] = "std.readonly"
            else:
                env.pop(bound, None)
        elif mod_name == "spacelang.std.hints":
            if alias.name in ("unmut", "mut", "freeze", "likely", "unlikely", "unroll"):
                env[bound] = f"hints.{alias.name}"
            else:
                env.pop(bound, None)
        else:
            env.pop(bound, None)


def _target_bound_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_target_bound_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _target_bound_names(target.value)
    return []


def _all_param_args(args: ast.arguments) -> list[ast.arg]:
    out = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        out.append(args.vararg)
    if args.kwarg is not None:
        out.append(args.kwarg)
    return out


def _collect_scope_shadowed_names(stmts: list[ast.stmt], param_names: set[str]) -> set[str]:
    """Collect names assigned or defined in this scope (excluding imports) that shadow outer hints."""
    shadowed = set(param_names)

    def walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            shadowed.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            shadowed.add(node.id)
            return
        if isinstance(node, ast.ExceptHandler) and node.name:
            shadowed.add(node.name)
        for child in ast.iter_child_nodes(node):
            walk(child)

    for s in stmts:
        walk(s)
    return shadowed


@dataclass
class _ScopeState:
    hint_env: dict[str, str]
    unmut_bindings: set[str] = field(default_factory=set)
    unmut_decl_node: dict[str, int] = field(default_factory=dict)
    loop_declared_unmut: set[str] = field(default_factory=set)
    # var name -> set of root unmut binding names whose container/value this var may alias
    unmut_value_origins: dict[str, set[str]] = field(default_factory=dict)
    # mutable alias tracking (var -> set of mutable root names) to detect post-freeze alias writes
    mut_aliases: dict[str, set[str]] = field(default_factory=dict)
    # mutable source name -> set of frozen binding names derived from it via `table = freeze(buf)`
    frozen_from_source: dict[str, set[str]] = field(default_factory=dict)
    compromised_deep: set[str] = field(default_factory=set)

    def clone(self) -> _ScopeState:
        return _ScopeState(
            hint_env=dict(self.hint_env),
            unmut_bindings=set(self.unmut_bindings),
            unmut_decl_node=dict(self.unmut_decl_node),
            loop_declared_unmut=set(self.loop_declared_unmut),
            unmut_value_origins={k: set(v) for k, v in self.unmut_value_origins.items()},
            mut_aliases={k: set(v) for k, v in self.mut_aliases.items()},
            frozen_from_source={k: set(v) for k, v in self.frozen_from_source.items()},
            compromised_deep=set(self.compromised_deep),
        )

    def merge_from(self, other: _ScopeState) -> None:
        self.unmut_bindings |= other.unmut_bindings
        for k, v in other.unmut_decl_node.items():
            self.unmut_decl_node.setdefault(k, v)
        self.loop_declared_unmut |= other.loop_declared_unmut
        for k, v in other.unmut_value_origins.items():
            self.unmut_value_origins.setdefault(k, set()).update(v)
        for k, v in other.mut_aliases.items():
            self.mut_aliases.setdefault(k, set()).update(v)
        for k, v in other.frozen_from_source.items():
            self.frozen_from_source.setdefault(k, set()).update(v)
        self.compromised_deep |= other.compromised_deep


class _ContractAnalyzer:
    def __init__(
        self,
        module: ast.Module,
        external_hints: dict[str, str] | None = None,
        external_param_qualifiers: dict[str, str] | None = None,
    ) -> None:
        self.module = module
        self.external_hints: dict[str, str] = dict(external_hints or {})
        self.external_param_qualifiers: dict[str, str] = dict(external_param_qualifiers or {})
        self.func_param_contracts: dict[int, FunctionParamContract] = {}
        self.toplevel_func_contracts: dict[str, FunctionParamContract | None] = {}
        self.func_contracts: dict[int, FunctionContract] = {}
        self.freeze_call_ids: set[int] = set()
        self._hint_import_sites: list[tuple[int, str, str]] = []  # (import_node_id, orig_name, bound_name)
        self._runtime_loaded_names: set[str] = set()

    def _prescan_module_hints_and_signatures(self) -> dict[str, str]:
        mod_env = dict(self.external_hints)
        # Pre-scan module-level imports so annotations anywhere in the module see them.
        for stmt in self.module.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                _update_hint_env_for_import(stmt, mod_env)
                if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and (stmt.module or "") == "spacelang.std.hints":
                    for alias in stmt.names:
                        if alias.name in _HINTS_COMPILE_ONLY:
                            self._hint_import_sites.append((id(stmt), alias.name, alias.asname or alias.name))
        # Shadowed module names that are NOT imports should not resolve as external hints.
        mod_shadowed = _collect_scope_shadowed_names(self.module.body, set())
        for name in mod_shadowed:
            # Keep names explicitly imported by this module; drop only external hints shadowed by defs/assigns.
            if name in self.external_hints:
                # Re-check whether this module imported it.
                imported_here = any(
                    (
                        isinstance(s, ast.Import)
                        and any((a.asname or a.name.split(".", 1)[0]) == name for a in s.names)
                    )
                    or (
                        isinstance(s, ast.ImportFrom)
                        and any((a.asname or a.name) == name for a in s.names)
                    )
                    for s in self.module.body
                )
                if not imported_here:
                    mod_env.pop(name, None)

        # Pre-scan top-level function signatures (handling duplicates conservatively as None).
        def_counts: dict[str, int] = {}
        for stmt in self.module.body:
            if isinstance(stmt, ast.FunctionDef):
                def_counts[stmt.name] = def_counts.get(stmt.name, 0) + 1
        for stmt in self.module.body:
            if isinstance(stmt, ast.FunctionDef):
                pc = self._extract_param_contract(
                    stmt, mod_env, external_quals=self.external_param_qualifiers
                )
                self.func_param_contracts[id(stmt)] = pc
                if def_counts.get(stmt.name, 0) == 1:
                    self.toplevel_func_contracts[stmt.name] = pc
                else:
                    self.toplevel_func_contracts[stmt.name] = None
        return mod_env

    def _extract_param_contract(
        self,
        fn_node: ast.FunctionDef,
        hint_env: dict[str, str],
        *,
        external_quals: dict[str, str] | None = None,
    ) -> FunctionParamContract:
        params = _all_param_args(fn_node.args)
        unmut_p: set[str] = set()
        mut_p: set[str] = set()
        ext = external_quals or {}
        for arg in params:
            qual = _parse_annotation_qualifier(arg.annotation, hint_env, getattr(arg, "lineno", fn_node.lineno))
            if qual is None:
                qual = ext.get(arg.arg)
            if qual == "unmut":
                unmut_p.add(arg.arg)
            elif qual == "mut":
                mut_p.add(arg.arg)
        return FunctionParamContract(
            name=fn_node.name,
            param_names=tuple(a.arg for a in params),
            unmut_params=frozenset(unmut_p),
            mut_params=frozenset(mut_p),
        )

    def _is_freeze_call(self, node: ast.AST, state: _ScopeState) -> bool:
        return isinstance(node, ast.Call) and _classify_expr_role(node.func, state.hint_env) == "hints.freeze"

    def _validate_freeze_call(self, node: ast.Call) -> ast.expr:
        line = getattr(node, "lineno", 0)
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args) or len(node.args) != 1:
            raise ParseError(
                line=line,
                ip=0,
                msg="freeze() takes exactly 1 positional argument",
            )
        self.freeze_call_ids.add(id(node))
        return node.args[0]

    def _expr_unmut_origins(self, node: ast.AST, state: _ScopeState) -> set[str]:
        if isinstance(node, ast.Name):
            return set(state.unmut_value_origins.get(node.id, ()))
        if isinstance(node, ast.Call):
            role = _classify_expr_role(node.func, state.hint_env)
            if role == "std.view" and node.args:
                return self._expr_unmut_origins(node.args[0], state)
            if role == "hints.freeze" and len(node.args) == 1 and not node.keywords:
                return self._expr_unmut_origins(node.args[0], state)
            if isinstance(node.func, ast.Name) and node.func.id == "memoryview" and node.args:
                return self._expr_unmut_origins(node.args[0], state)
        if isinstance(node, ast.IfExp):
            return self._expr_unmut_origins(node.body, state) | self._expr_unmut_origins(node.orelse, state)
        return set()

    def _expr_mut_roots(self, node: ast.AST, state: _ScopeState) -> set[str]:
        if isinstance(node, ast.Name):
            roots = set(state.mut_aliases.get(node.id, ()))
            roots.add(node.id)
            return roots
        if isinstance(node, ast.Call):
            role = _classify_expr_role(node.func, state.hint_env)
            if role == "std.view" and node.args:
                return self._expr_mut_roots(node.args[0], state)
            if isinstance(node.func, ast.Name) and node.func.id == "memoryview" and node.args:
                return self._expr_mut_roots(node.args[0], state)
        return set()

    def _note_mutable_write(self, expr: ast.AST, state: _ScopeState) -> None:
        """If mutating `expr` touches a source aliased by an earlier `freeze()`, drop deep_unmut."""
        for root in self._expr_mut_roots(expr, state):
            frozen_targets = state.frozen_from_source.get(root)
            if frozen_targets:
                state.compromised_deep.update(frozen_targets)

    def _check_rebind_name(
        self,
        name: str,
        line: int,
        state: _ScopeState,
        *,
        decl_stmt_id: int | None = None,
    ) -> None:
        if name in state.unmut_bindings:
            if decl_stmt_id is not None and state.unmut_decl_node.get(name) == decl_stmt_id:
                return
            raise ParseError(
                line=line,
                ip=0,
                msg=f"cannot reassign unmut binding {name!r}",
            )

    def _check_store_target(
        self,
        target: ast.AST,
        line: int,
        state: _ScopeState,
        nested_sigs: dict[str, FunctionParamContract | None],
        *,
        rhs_origins: set[str] | None = None,
        rhs_mut_roots: set[str] | None = None,
        decl_stmt_id: int | None = None,
    ) -> None:
        if isinstance(target, ast.Name):
            self._check_rebind_name(target.id, line, state, decl_stmt_id=decl_stmt_id)
            if rhs_origins:
                state.unmut_value_origins[target.id] = set(rhs_origins)
            elif decl_stmt_id is None:
                state.unmut_value_origins.pop(target.id, None)
            if rhs_mut_roots:
                state.mut_aliases[target.id] = set(rhs_mut_roots)
            else:
                state.mut_aliases.pop(target.id, None)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._check_store_target(
                    elt, line, state, nested_sigs, rhs_origins=None, rhs_mut_roots=None
                )
            return
        if isinstance(target, ast.Starred):
            self._check_store_target(target.value, line, state, nested_sigs)
            return
        if isinstance(target, ast.Subscript):
            self._check_expr(target.value, state, nested_sigs)
            self._check_expr(target.slice, state, nested_sigs)
            origins = self._expr_unmut_origins(target.value, state)
            if origins:
                who = sorted(origins)[0]
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"cannot mutate element of unmut container {who!r}",
                )
            self._note_mutable_write(target.value, state)
            return
        if isinstance(target, ast.Attribute):
            self._check_expr(target.value, state, nested_sigs)
            origins = self._expr_unmut_origins(target.value, state)
            if origins:
                who = sorted(origins)[0]
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"cannot mutate attribute '.{target.attr}' on unmut object {who!r}",
                )
            self._note_mutable_write(target.value, state)
            return

    def _resolve_callee_contract(
        self,
        func_expr: ast.AST,
        nested_sigs: dict[str, FunctionParamContract | None],
    ) -> FunctionParamContract | None:
        if isinstance(func_expr, ast.Name):
            if func_expr.id in nested_sigs:
                return nested_sigs[func_expr.id]
            return self.toplevel_func_contracts.get(func_expr.id)
        return None

    def _check_expr(
        self,
        node: ast.AST,
        state: _ScopeState,
        nested_sigs: dict[str, FunctionParamContract | None],
    ) -> None:
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                self._runtime_loaded_names.add(node.id)
            return
        if isinstance(node, ast.NamedExpr):
            self._check_expr(node.value, state, nested_sigs)
            if isinstance(node.target, ast.Name):
                origins = self._expr_unmut_origins(node.value, state)
                mroots = self._expr_mut_roots(node.value, state)
                self._check_store_target(
                    node.target,
                    line,
                    state,
                    nested_sigs,
                    rhs_origins=origins,
                    rhs_mut_roots=mroots,
                )
            return
        if isinstance(node, ast.Call):
            if self._is_freeze_call(node, state):
                arg = self._validate_freeze_call(node)
                # Do NOT count `freeze` itself in `_runtime_loaded_names` because it lowers away!
                self._check_expr(arg, state, nested_sigs)
                return

            role = _classify_expr_role(node.func, state.hint_env)

            # Check arguments first (except method receiver handled below).
            if isinstance(node.func, ast.Attribute):
                self._check_expr(node.func.value, state, nested_sigs)
            else:
                self._check_expr(node.func, state, nested_sigs)
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    self._check_expr(arg.value, state, nested_sigs)
                else:
                    self._check_expr(arg, state, nested_sigs)
            for kw in node.keywords:
                self._check_expr(kw.value, state, nested_sigs)

            # 1. std.sort(x) / std.fill(x, ...)
            if role in ("std.sort", "std.fill"):
                if node.args:
                    origins = self._expr_unmut_origins(node.args[0], state)
                    if origins:
                        who = sorted(origins)[0]
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg=f"cannot pass unmut container {who!r} to mutating helper '{role}'",
                        )
                    self._note_mutable_write(node.args[0], state)
                return

            # 2. Known read-only std/hints calls (`std.sum`, `std.view`, `hints.likely`, etc.)
            if role in ("std.readonly", "std.view", "hints.likely", "hints.unlikely", "hints.unroll"):
                return

            # 3. `memoryview(src)`: conservatively withhold deep_unmut on `src`.
            if isinstance(node.func, ast.Name) and node.func.id == "memoryview":
                for arg in node.args:
                    state.compromised_deep.update(self._expr_unmut_origins(arg, state))
                return

            # 4. Method calls `recv.method(...)`
            if isinstance(node.func, ast.Attribute):
                mname = node.func.attr
                recv_origins = self._expr_unmut_origins(node.func.value, state)
                if mname in _MUTATING_METHODS:
                    if recv_origins:
                        who = sorted(recv_origins)[0]
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg=f"cannot call mutating method '.{mname}()' on unmut container {who!r}",
                        )
                    self._note_mutable_write(node.func.value, state)
                elif recv_origins and mname not in _READONLY_METHODS:
                    state.compromised_deep.update(recv_origins)
                # Arguments passed to an arbitrary method call conservatively compromise deep_unmut.
                if mname not in _READONLY_METHODS:
                    for arg in node.args:
                        arg_expr = arg.value if isinstance(arg, ast.Starred) else arg
                        state.compromised_deep.update(self._expr_unmut_origins(arg_expr, state))
                    for kw in node.keywords:
                        state.compromised_deep.update(self._expr_unmut_origins(kw.value, state))
                return

            # 5. Known read-only Python builtins (`len`, `sum`, `print`, etc.)
            if isinstance(node.func, ast.Name) and node.func.id in _READONLY_BUILTINS:
                if node.func.id not in nested_sigs and node.func.id not in self.toplevel_func_contracts:
                    return

            # 6. Calls to known module/nested SpaceLang functions: check `unmut` -> `mut` boundary!
            callee = self._resolve_callee_contract(node.func, nested_sigs)
            if callee is not None:
                has_starred = any(isinstance(a, ast.Starred) for a in node.args) or any(
                    kw.arg is None for kw in node.keywords
                )
                if has_starred:
                    for arg in node.args:
                        arg_expr = arg.value if isinstance(arg, ast.Starred) else arg
                        state.compromised_deep.update(self._expr_unmut_origins(arg_expr, state))
                    for kw in node.keywords:
                        state.compromised_deep.update(self._expr_unmut_origins(kw.value, state))
                    return
                for idx, arg in enumerate(node.args):
                    origins = self._expr_unmut_origins(arg, state)
                    if not origins:
                        continue
                    if idx < len(callee.param_names):
                        pname = callee.param_names[idx]
                        if pname in callee.mut_params:
                            who = sorted(origins)[0]
                            raise ParseError(
                                line=line,
                                ip=0,
                                msg=(
                                    f"cannot pass unmut value {who!r} to mut parameter "
                                    f"{pname!r} of {callee.name}()"
                                ),
                            )
                        if pname not in callee.unmut_params:
                            state.compromised_deep.update(origins)
                    else:
                        state.compromised_deep.update(origins)
                for kw in node.keywords:
                    origins = self._expr_unmut_origins(kw.value, state)
                    if not origins or kw.arg is None:
                        continue
                    if kw.arg in callee.mut_params:
                        who = sorted(origins)[0]
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg=(
                                f"cannot pass unmut value {who!r} to mut parameter "
                                f"{kw.arg!r} of {callee.name}()"
                            ),
                        )
                    if kw.arg not in callee.unmut_params:
                        state.compromised_deep.update(origins)
                return

            # 7. Opaque / unannotated callable: conservatively withhold deep_unmut on passed unmut containers.
            for arg in node.args:
                arg_expr = arg.value if isinstance(arg, ast.Starred) else arg
                state.compromised_deep.update(self._expr_unmut_origins(arg_expr, state))
            for kw in node.keywords:
                state.compromised_deep.update(self._expr_unmut_origins(kw.value, state))
            return

        if isinstance(node, (ast.List, ast.Set)):
            for elt in node.elts:
                elem = elt.value if isinstance(elt, ast.Starred) else elt
                self._check_expr(elem, state, nested_sigs)
                state.compromised_deep.update(self._expr_unmut_origins(elem, state))
            return
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if k is not None:
                    self._check_expr(k, state, nested_sigs)
                    state.compromised_deep.update(self._expr_unmut_origins(k, state))
                self._check_expr(v, state, nested_sigs)
                state.compromised_deep.update(self._expr_unmut_origins(v, state))
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                self._check_expr(d, state, nested_sigs)
            for d in node.args.kw_defaults:
                if d is not None:
                    self._check_expr(d, state, nested_sigs)
            lam_state = state.clone()
            for a in _all_param_args(node.args):
                lam_state.unmut_bindings.discard(a.arg)
                lam_state.unmut_value_origins.pop(a.arg, None)
                lam_state.hint_env.pop(a.arg, None)
            self._check_expr(node.body, lam_state, nested_sigs)
            state.compromised_deep |= lam_state.compromised_deep
            return
        for child in ast.iter_child_nodes(node):
            self._check_expr(child, state, nested_sigs)

    def _seal_binding(
        self,
        target_name: str,
        src_expr: ast.expr,
        line: int,
        stmt_id: int,
        state: _ScopeState,
        *,
        in_loop: bool,
    ) -> None:
        self._check_rebind_name(target_name, line, state, decl_stmt_id=stmt_id)
        src_origins = self._expr_unmut_origins(src_expr, state)
        src_mut_roots = self._expr_mut_roots(src_expr, state)
        state.unmut_bindings.add(target_name)
        state.unmut_decl_node.setdefault(target_name, stmt_id)
        if in_loop:
            state.loop_declared_unmut.add(target_name)
        state.unmut_value_origins[target_name] = {target_name} | src_origins

        # Record any distinct mutable aliases pointing to the same underlying container.
        distinct_roots = set(src_mut_roots) - {target_name}
        for other_var, other_roots in list(state.mut_aliases.items()):
            if other_var == target_name:
                continue
            if other_roots & src_mut_roots or target_name in other_roots:
                distinct_roots.add(other_var)
                distinct_roots.update(other_roots)
        distinct_roots.discard(target_name)
        for root in distinct_roots:
            state.frozen_from_source.setdefault(root, set()).add(target_name)
        state.mut_aliases.pop(target_name, None)

    def _check_stmts(
        self,
        stmts: list[ast.stmt],
        state: _ScopeState,
        nested_sigs: dict[str, FunctionParamContract | None],
        *,
        in_loop: bool = False,
    ) -> None:
        for stmt in stmts:
            self._check_stmt(stmt, state, nested_sigs, in_loop=in_loop)

    def _check_stmt(
        self,
        stmt: ast.stmt,
        state: _ScopeState,
        nested_sigs: dict[str, FunctionParamContract | None],
        *,
        in_loop: bool = False,
    ) -> None:
        line = getattr(stmt, "lineno", 0)
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                if alias.name != "*":
                    bound = alias.asname or (
                        alias.name.split(".", 1)[0] if isinstance(stmt, ast.Import) else alias.name
                    )
                    self._check_rebind_name(bound, line, state)
            _update_hint_env_for_import(stmt, state.hint_env)
            return

        if isinstance(stmt, ast.AnnAssign):
            qual = _parse_annotation_qualifier(stmt.annotation, state.hint_env, line)
            if stmt.value is None:
                if qual == "unmut":
                    tname = stmt.target.id if isinstance(stmt.target, ast.Name) else "<target>"
                    raise ParseError(
                        line=line,
                        ip=0,
                        msg=f"uninitialized 'unmut' binding {tname!r} must have an initial value",
                    )
                return
            if qual in ("unmut", "mut") and not isinstance(stmt.target, ast.Name):
                raise ParseError(
                    line=line,
                    ip=0,
                    msg=f"'{qual}' qualifier is only valid on variable bindings",
                )
            is_freeze = self._is_freeze_call(stmt.value, state)
            if is_freeze:
                freeze_arg = self._validate_freeze_call(stmt.value)  # type: ignore[arg-type]
                self._check_expr(freeze_arg, state, nested_sigs)
                if qual == "mut":
                    raise ParseError(
                        line=line,
                        ip=0,
                        msg="cannot bind freeze() result to a 'mut'-qualified variable",
                    )
                if isinstance(stmt.target, ast.Name):
                    self._seal_binding(stmt.target.id, freeze_arg, line, id(stmt), state, in_loop=in_loop)
                else:
                    self._check_store_target(stmt.target, line, state, nested_sigs)
                return

            self._check_expr(stmt.value, state, nested_sigs)
            if qual == "unmut":
                assert isinstance(stmt.target, ast.Name)
                self._seal_binding(stmt.target.id, stmt.value, line, id(stmt), state, in_loop=in_loop)
                return
            origins = self._expr_unmut_origins(stmt.value, state)
            mroots = self._expr_mut_roots(stmt.value, state)
            self._check_store_target(
                stmt.target,
                line,
                state,
                nested_sigs,
                rhs_origins=origins,
                rhs_mut_roots=mroots,
            )
            return

        if isinstance(stmt, ast.Assign):
            if self._is_freeze_call(stmt.value, state):
                freeze_arg = self._validate_freeze_call(stmt.value)  # type: ignore[arg-type]
                self._check_expr(freeze_arg, state, nested_sigs)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        self._seal_binding(target.id, freeze_arg, line, id(stmt), state, in_loop=in_loop)
                    else:
                        self._check_store_target(target, line, state, nested_sigs)
                return
            self._check_expr(stmt.value, state, nested_sigs)
            origins = self._expr_unmut_origins(stmt.value, state)
            mroots = self._expr_mut_roots(stmt.value, state)
            for target in stmt.targets:
                self._check_store_target(
                    target,
                    line,
                    state,
                    nested_sigs,
                    rhs_origins=origins,
                    rhs_mut_roots=mroots,
                )
            return

        if isinstance(stmt, ast.AugAssign):
            self._check_expr(stmt.value, state, nested_sigs)
            target = stmt.target
            if isinstance(target, ast.Name):
                self._check_rebind_name(target.id, line, state)
                origins = state.unmut_value_origins.get(target.id)
                if origins:
                    who = sorted(origins)[0]
                    raise ParseError(
                        line=line,
                        ip=0,
                        msg=f"cannot mutate unmut container {who!r} via augmented assignment",
                    )
                self._note_mutable_write(target, state)
            else:
                self._check_store_target(target, line, state, nested_sigs)
            return

        if isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if target.id in state.unmut_bindings:
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg=f"cannot delete unmut binding {target.id!r}",
                        )
                elif isinstance(target, ast.Subscript):
                    self._check_expr(target.value, state, nested_sigs)
                    self._check_expr(target.slice, state, nested_sigs)
                    origins = self._expr_unmut_origins(target.value, state)
                    if origins:
                        who = sorted(origins)[0]
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg=f"cannot delete element of unmut container {who!r}",
                        )
                    self._note_mutable_write(target.value, state)
                elif isinstance(target, ast.Attribute):
                    self._check_expr(target.value, state, nested_sigs)
                    origins = self._expr_unmut_origins(target.value, state)
                    if origins:
                        who = sorted(origins)[0]
                        raise ParseError(
                            line=line,
                            ip=0,
                            msg=f"cannot delete attribute '.{target.attr}' on unmut object {who!r}",
                        )
                    self._note_mutable_write(target.value, state)
            return

        if isinstance(stmt, ast.Expr):
            self._check_expr(stmt.value, state, nested_sigs)
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                self._check_expr(stmt.value, state, nested_sigs)
            return

        if isinstance(stmt, ast.If):
            self._check_expr(stmt.test, state, nested_sigs)
            then_state = state.clone()
            else_state = state.clone()
            self._check_stmts(stmt.body, then_state, nested_sigs, in_loop=in_loop)
            self._check_stmts(stmt.orelse, else_state, nested_sigs, in_loop=in_loop)
            state.merge_from(then_state)
            state.merge_from(else_state)
            return

        if isinstance(stmt, ast.While):
            self._check_expr(stmt.test, state, nested_sigs)
            loop_state = state.clone()
            for _ in range(2):
                self._check_expr(stmt.test, loop_state, nested_sigs)
                self._check_stmts(stmt.body, loop_state, nested_sigs, in_loop=True)
            state.merge_from(loop_state)
            if stmt.orelse:
                else_state = state.clone()
                self._check_stmts(stmt.orelse, else_state, nested_sigs, in_loop=in_loop)
                state.merge_from(else_state)
            return

        if isinstance(stmt, ast.For):
            self._check_expr(stmt.iter, state, nested_sigs)
            loop_state = state.clone()
            for _ in range(2):
                self._check_store_target(stmt.target, line, loop_state, nested_sigs)
                self._check_stmts(stmt.body, loop_state, nested_sigs, in_loop=True)
            state.merge_from(loop_state)
            if stmt.orelse:
                else_state = state.clone()
                self._check_stmts(stmt.orelse, else_state, nested_sigs, in_loop=in_loop)
                state.merge_from(else_state)
            return

        if isinstance(stmt, ast.Try):
            try_state = state.clone()
            self._check_stmts(stmt.body, try_state, nested_sigs, in_loop=in_loop)
            state.merge_from(try_state)
            for handler in stmt.handlers:
                h_state = state.clone()
                if handler.type is not None:
                    self._check_expr(handler.type, h_state, nested_sigs)
                if handler.name:
                    self._check_rebind_name(handler.name, getattr(handler, "lineno", line), h_state)
                    h_state.unmut_value_origins.pop(handler.name, None)
                    h_state.mut_aliases.pop(handler.name, None)
                self._check_stmts(handler.body, h_state, nested_sigs, in_loop=in_loop)
                state.merge_from(h_state)
            if stmt.orelse:
                o_state = state.clone()
                self._check_stmts(stmt.orelse, o_state, nested_sigs, in_loop=in_loop)
                state.merge_from(o_state)
            if stmt.finalbody:
                self._check_stmts(stmt.finalbody, state, nested_sigs, in_loop=in_loop)
            return

        if isinstance(stmt, ast.With):
            for item in stmt.items:
                self._check_expr(item.context_expr, state, nested_sigs)
                if item.optional_vars is not None:
                    self._check_store_target(item.optional_vars, line, state, nested_sigs)
            self._check_stmts(stmt.body, state, nested_sigs, in_loop=in_loop)
            return

        if isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                self._check_expr(stmt.exc, state, nested_sigs)
            if stmt.cause is not None:
                self._check_expr(stmt.cause, state, nested_sigs)
            return

        if isinstance(stmt, ast.Assert):
            self._check_expr(stmt.test, state, nested_sigs)
            if stmt.msg is not None:
                self._check_expr(stmt.msg, state, nested_sigs)
            return

        if isinstance(stmt, ast.FunctionDef):
            self._check_rebind_name(stmt.name, line, state)
            for d in stmt.decorator_list:
                self._check_expr(d, state, nested_sigs)
            for d in stmt.args.defaults:
                self._check_expr(d, state, nested_sigs)
            for d in stmt.args.kw_defaults:
                if d is not None:
                    self._check_expr(d, state, nested_sigs)
            self._analyze_function(stmt, state.hint_env, outer_unmut=state.unmut_bindings)
            return

    def _analyze_function(
        self,
        fn_node: ast.FunctionDef,
        parent_hint_env: dict[str, str],
        *,
        outer_unmut: set[str] | None = None,
    ) -> None:
        param_contract = self.func_param_contracts.get(id(fn_node))
        if param_contract is None:
            param_contract = self._extract_param_contract(fn_node, parent_hint_env)
            self.func_param_contracts[id(fn_node)] = param_contract

        param_set = set(param_contract.param_names)
        shadowed = _collect_scope_shadowed_names(fn_node.body, param_set)
        fn_hint_env = {k: v for k, v in parent_hint_env.items() if k not in shadowed}
        # Pre-scan local imports inside function body.
        for stmt in fn_node.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                _update_hint_env_for_import(stmt, fn_hint_env)
                if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and (stmt.module or "") == "spacelang.std.hints":
                    for alias in stmt.names:
                        if alias.name in _HINTS_COMPILE_ONLY:
                            self._hint_import_sites.append((id(stmt), alias.name, alias.asname or alias.name))

        # Pre-scan direct nested defs for call-boundary checking inside this function.
        nested_counts: dict[str, int] = {}
        for stmt in fn_node.body:
            if isinstance(stmt, ast.FunctionDef):
                nested_counts[stmt.name] = nested_counts.get(stmt.name, 0) + 1
        nested_sigs: dict[str, FunctionParamContract | None] = {}
        for stmt in fn_node.body:
            if isinstance(stmt, ast.FunctionDef):
                npc = self._extract_param_contract(stmt, fn_hint_env)
                self.func_param_contracts[id(stmt)] = npc
                if nested_counts.get(stmt.name, 0) == 1:
                    nested_sigs[stmt.name] = npc
                else:
                    nested_sigs[stmt.name] = None

        # Reject `nonlocal x` mutations of enclosing `unmut` bindings.
        enclosing_unmut = outer_unmut or set()
        nonlocal_names: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Nonlocal):
                nonlocal_names.update(sub.names)

        state = _ScopeState(hint_env=fn_hint_env)
        for pname in param_contract.unmut_params:
            state.unmut_bindings.add(pname)
            state.unmut_value_origins[pname] = {pname}
        for name in enclosing_unmut & nonlocal_names:
            state.unmut_bindings.add(name)
            state.unmut_value_origins[name] = {name}

        self._check_stmts(fn_node.body, state, nested_sigs, in_loop=False)

        local_unmut = frozenset(state.unmut_bindings - nonlocal_names)
        deep_unmut = frozenset(
            name
            for name in local_unmut
            if name not in state.compromised_deep and name not in state.loop_declared_unmut
        )
        self.func_contracts[id(fn_node)] = FunctionContract(
            unmut_param_names=param_contract.unmut_params,
            mut_param_names=param_contract.mut_params,
            unmut_local_names=local_unmut,
            deep_unmut_local_names=deep_unmut,
        )

    def run(self) -> ModuleContractAnalysis:
        mod_env = self._prescan_module_hints_and_signatures()
        mod_state = _ScopeState(hint_env=mod_env)
        self._check_stmts(self.module.body, mod_state, {}, in_loop=False)

        elided: set[tuple[int, str]] = set()
        for imp_id, orig_name, bound_name in self._hint_import_sites:
            if orig_name in ("unmut", "mut") and bound_name not in self._runtime_loaded_names:
                elided.add((imp_id, bound_name))
            elif orig_name == "freeze" and bound_name not in self._runtime_loaded_names:
                elided.add((imp_id, bound_name))

        return ModuleContractAnalysis(
            func_contracts=self.func_contracts,
            freeze_call_ids=frozenset(self.freeze_call_ids),
            elide_hint_imports=frozenset(elided),
        )


def analyze_module_contracts(
    module: ast.Module,
    *,
    external_hints: dict[str, str] | None = None,
    external_param_qualifiers: dict[str, str] | None = None,
) -> ModuleContractAnalysis:
    """Validate `unmut`/`mut`/`freeze` contracts on `module` and return side-channel metadata."""
    return _ContractAnalyzer(
        module,
        external_hints=external_hints,
        external_param_qualifiers=external_param_qualifiers,
    ).run()


__all__ = [
    "FunctionContract",
    "ModuleContractAnalysis",
    "analyze_module_contracts",
]
