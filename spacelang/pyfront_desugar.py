"""Pure-frontend AST desugaring and static syntax validation passes.

Runs before ``PyFront`` scope analysis and Core IR emission so higher-level
Python syntax (function decorators, future syntax sugar) lowers cleanly to
existing Core IR constructs with zero changes to any VM backend.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable

from .errors import ParseError


def _collect_all_names(tree: ast.AST) -> set[str]:
    """Collect every identifier in ``tree`` so generated temps never collide."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def _target_names(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in target.elts:
            out.update(_target_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return set()


def _validate_comprehension_walrus(
    node: ast.AST,
    active_comp_targets: frozenset[str] = frozenset(),
) -> None:
    """Enforce PEP 572 restrictions on ``:=`` inside comprehensions."""
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        _validate_comprehension_parts(node.generators, [node.elt], active_comp_targets)
        return
    if isinstance(node, ast.DictComp):
        _validate_comprehension_parts(node.generators, [node.key, node.value], active_comp_targets)
        return
    if isinstance(node, ast.NamedExpr):
        line = getattr(node, "lineno", 0)
        if not isinstance(node.target, ast.Name):
            raise ParseError(line=line, ip=0, msg="assignment expression target must be a name")
        _validate_comprehension_walrus(node.value, active_comp_targets)
        if node.target.id in active_comp_targets:
            raise ParseError(
                line=line,
                ip=0,
                msg=f"assignment expression cannot rebind comprehension iteration variable {node.target.id!r}",
            )
        return
    if isinstance(node, ast.Lambda):
        # Defaults evaluate in the enclosing scope; the lambda body starts a fresh scope.
        for default in node.args.defaults:
            _validate_comprehension_walrus(default, active_comp_targets)
        for default in node.args.kw_defaults:
            if default is not None:
                _validate_comprehension_walrus(default, active_comp_targets)
        _validate_comprehension_walrus(node.body, frozenset())
        return
    if isinstance(node, ast.AnnAssign):
        # Skip `node.annotation` (type expressions are compile-time metadata only).
        if node.value is not None:
            _validate_comprehension_walrus(node.value, active_comp_targets)
        return
    if isinstance(node, ast.FunctionDef):
        for dec in node.decorator_list:
            _validate_comprehension_walrus(dec, active_comp_targets)
        for default in node.args.defaults:
            _validate_comprehension_walrus(default, active_comp_targets)
        for default in node.args.kw_defaults:
            if default is not None:
                _validate_comprehension_walrus(default, active_comp_targets)
        for stmt in node.body:
            _validate_comprehension_walrus(stmt, frozenset())
        return
    for child in ast.iter_child_nodes(node):
        _validate_comprehension_walrus(child, active_comp_targets)


def _validate_comprehension_parts(
    generators: list[ast.comprehension],
    body_exprs: Iterable[ast.expr],
    outer_comp_targets: frozenset[str],
) -> None:
    if not generators:
        for expr in body_exprs:
            _validate_comprehension_walrus(expr, outer_comp_targets)
        return
    # Per PEP 572, the outermost generator's iterable is evaluated in the
    # enclosing scope (before this comprehension's loop variables exist).
    _validate_comprehension_walrus(generators[0].iter, outer_comp_targets)
    own_targets: set[str] = set()
    for gen in generators:
        own_targets.update(_target_names(gen.target))
    inner_targets = outer_comp_targets | frozenset(own_targets)
    for gen in generators[1:]:
        _validate_comprehension_walrus(gen.iter, inner_targets)
    for gen in generators:
        for cond in gen.ifs:
            _validate_comprehension_walrus(cond, inner_targets)
    for expr in body_exprs:
        _validate_comprehension_walrus(expr, inner_targets)


class _DecoratorDesugarer:
    """Lower decorated ``ast.FunctionDef`` nodes to plain AST statements.

    Preserves exact CPython evaluation order:
    1. Evaluate decorator expressions top-down into ``__spacelang_temp_dec_*``.
    2. Define the undecorated function under a fresh internal name
       ``__spacelang_temp_decoratee_*`` (excluding the original name from static
       ``CALL_USER`` dispatch so external calls and recursive self-calls route
       through the decorated binding).
    3. Apply wrappers bottom-up and assign the result to the original name.
    """

    def __init__(self, used_names: set[str]) -> None:
        self._used_names = used_names
        self._counter = 0

    def _new_temp(self, tag: str) -> str:
        while True:
            name = f"__spacelang_temp_{tag}_{self._counter}"
            self._counter += 1
            if name not in self._used_names:
                self._used_names.add(name)
                return name

    def desugar_block(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            out.extend(self._desugar_stmt(stmt))
        return out

    def _desugar_stmt(self, stmt: ast.stmt) -> list[ast.stmt]:
        if isinstance(stmt, ast.FunctionDef):
            new_body = self.desugar_block(stmt.body)
            if not stmt.decorator_list:
                cloned = ast.FunctionDef(
                    name=stmt.name,
                    args=stmt.args,
                    body=new_body,
                    decorator_list=[],
                    returns=stmt.returns,
                    type_comment=stmt.type_comment,
                )
                ast.copy_location(cloned, stmt)
                return [cloned]

            emitted: list[ast.stmt] = []
            dec_temps: list[str] = []
            for dec_expr in stmt.decorator_list:
                dec_temp = self._new_temp("dec")
                dec_temps.append(dec_temp)
                target = ast.Name(id=dec_temp, ctx=ast.Store())
                ast.copy_location(target, dec_expr)
                assign_dec = ast.Assign(targets=[target], value=dec_expr)
                ast.copy_location(assign_dec, dec_expr)
                emitted.append(assign_dec)

            raw_name = self._new_temp("decoratee")
            raw_def = ast.FunctionDef(
                name=raw_name,
                args=stmt.args,
                body=new_body,
                decorator_list=[],
                returns=stmt.returns,
                type_comment=stmt.type_comment,
            )
            ast.copy_location(raw_def, stmt)
            emitted.append(raw_def)

            wrapped: ast.expr = ast.Name(id=raw_name, ctx=ast.Load())
            ast.copy_location(wrapped, stmt)
            for dec_temp, dec_expr in zip(reversed(dec_temps), reversed(stmt.decorator_list)):
                fn_ref = ast.Name(id=dec_temp, ctx=ast.Load())
                ast.copy_location(fn_ref, dec_expr)
                wrapped = ast.Call(func=fn_ref, args=[wrapped], keywords=[])
                ast.copy_location(wrapped, dec_expr)

            final_target = ast.Name(id=stmt.name, ctx=ast.Store())
            ast.copy_location(final_target, stmt)
            final_assign = ast.Assign(targets=[final_target], value=wrapped)
            ast.copy_location(final_assign, stmt)
            emitted.append(final_assign)
            return emitted

        if isinstance(stmt, ast.If):
            cloned_if = ast.If(
                test=stmt.test,
                body=self.desugar_block(stmt.body),
                orelse=self.desugar_block(stmt.orelse),
            )
            ast.copy_location(cloned_if, stmt)
            return [cloned_if]

        if isinstance(stmt, ast.While):
            cloned_while = ast.While(
                test=stmt.test,
                body=self.desugar_block(stmt.body),
                orelse=self.desugar_block(stmt.orelse),
            )
            ast.copy_location(cloned_while, stmt)
            return [cloned_while]

        if isinstance(stmt, ast.For):
            cloned_for = ast.For(
                target=stmt.target,
                iter=stmt.iter,
                body=self.desugar_block(stmt.body),
                orelse=self.desugar_block(stmt.orelse),
                type_comment=stmt.type_comment,
            )
            ast.copy_location(cloned_for, stmt)
            return [cloned_for]

        if isinstance(stmt, ast.Try):
            new_handlers: list[ast.ExceptHandler] = []
            for handler in stmt.handlers:
                cloned_h = ast.ExceptHandler(
                    type=handler.type,
                    name=handler.name,
                    body=self.desugar_block(handler.body),
                )
                ast.copy_location(cloned_h, handler)
                new_handlers.append(cloned_h)
            cloned_try = ast.Try(
                body=self.desugar_block(stmt.body),
                handlers=new_handlers,
                orelse=self.desugar_block(stmt.orelse),
                finalbody=self.desugar_block(stmt.finalbody),
            )
            ast.copy_location(cloned_try, stmt)
            return [cloned_try]

        if isinstance(stmt, ast.With):
            cloned_with = ast.With(
                items=stmt.items,
                body=self.desugar_block(stmt.body),
                type_comment=stmt.type_comment,
            )
            ast.copy_location(cloned_with, stmt)
            return [cloned_with]

        return [stmt]


def desugar_module(tree: ast.Module) -> ast.Module:
    """Validate PEP 572 rules and desugar frontend syntax on ``tree``."""
    _validate_comprehension_walrus(tree)
    used_names = _collect_all_names(tree)
    desugarer = _DecoratorDesugarer(used_names)
    new_module = ast.Module(
        body=desugarer.desugar_block(tree.body),
        type_ignores=list(tree.type_ignores),
    )
    ast.fix_missing_locations(new_module)
    return new_module


__all__ = ["desugar_module"]
