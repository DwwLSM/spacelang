from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

from .asm import assemble
from .cli_tools import dispatch_subcommand, register_subcommands
from .compress import pack_file, unpack_bytes, unpack_file
from .disasm import disassemble
from .encoder import encode
from .ir import Program
from .lexer import tokenize
from .parser import parse
from .peephole import optimize
from .pyfront import compile_py
from .vm_py import VM


def _load_program(path: Path) -> Program:
    data = path.read_bytes()
    if path.suffix.lower() == ".spz":
        data = unpack_bytes(data)
    program = parse(tokenize(data.decode("ascii")))
    names_path = path.with_suffix(".names.json")
    if names_path.exists() and not program.names:
        names = json.loads(names_path.read_text(encoding="utf-8"))
        if not isinstance(names, dict) or any(
            not isinstance(name, str) or not isinstance(name_id, int)
            for name, name_id in names.items()
        ):
            raise ValueError(f"invalid name table: {names_path}")
        program.names = names
    return program


def _write_program(program: Program, path: Path) -> None:
    encoded = encode(program, include_names=True).encode("ascii")
    if path.suffix.lower() == ".spz":
        encoded = gzip.compress(encoded, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)


_warned_missing_native = False


def _warn_missing_native() -> None:
    global _warned_missing_native
    if _warned_missing_native:
        return
    _warned_missing_native = True
    print(
        "spacelang: the native C++ engine is not built; using the Python engine",
        file=sys.stderr,
    )


def _select_vm(engine: str) -> type:
    """Return the VM class for ``engine``; ``auto`` prefers the native engine."""
    if engine == "py":
        return VM
    if engine == "cpp":
        from .vm_cpp import VM as NativeVM

        return NativeVM
    try:
        from .vm_cpp import VM as NativeVM
    except ImportError:
        _warn_missing_native()
        return VM
    return NativeVM


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spacelang")
    commands = parser.add_subparsers(dest="command", required=True)

    compile_command = commands.add_parser("compile-py", help="compile supported Python source")
    compile_command.add_argument("src", type=Path)
    compile_command.add_argument("dst", type=Path)
    compile_command.add_argument("--no-optimize", action="store_true")
    compile_command.add_argument("--compress-source", action="store_true")

    asm_command = commands.add_parser("asm", help="assemble mnemonic SpaceLang source")
    asm_command.add_argument("src", type=Path)
    asm_command.add_argument("dst", type=Path)

    disasm_command = commands.add_parser("disasm", help="disassemble a .sp or .spz program")
    disasm_command.add_argument("src", type=Path)
    disasm_command.add_argument("-o", "--output", type=Path)
    disasm_command.add_argument(
        "--annotate",
        action="store_true",
        help="emit ; line=... spaces=... annotations in the .spasm output",
    )

    run_command = commands.add_parser("run", help="run a .sp or .spz program")
    run_command.add_argument("src", type=Path)
    run_command.add_argument(
        "args",
        nargs="*",
        help="extra arguments exposed to the program as the __argv__ global",
    )
    run_command.add_argument(
        "--engine",
        choices=("auto", "py", "cpp", "aot"),
        default="auto",
        help="auto uses the native engine when it is built (default); aot compiles to a cached native extension",
    )

    pack_command = commands.add_parser("pack", help="compress a .sp file into .spz")
    pack_command.add_argument("src", type=Path)
    pack_command.add_argument("dst", nargs="?", type=Path)

    unpack_command = commands.add_parser("unpack", help="decompress a .spz file into .sp")
    unpack_command.add_argument("src", type=Path)
    unpack_command.add_argument("dst", nargs="?", type=Path)

    register_subcommands(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "compile-py":
        program = compile_py(args.src.read_text(encoding="utf-8"), str(args.src))
        if not args.no_optimize:
            program = optimize(program, compress_source=args.compress_source)
        _write_program(program, args.dst)
        return 0

    if args.command == "asm":
        program = assemble(args.src.read_text(encoding="utf-8"))
        _write_program(program, args.dst)
        return 0

    if args.command == "disasm":
        output = disassemble(_load_program(args.src), annotate=args.annotate)
        if args.output is None:
            sys.stdout.write(output)
        else:
            args.output.write_text(output, encoding="utf-8")
        return 0

    if args.command == "run":
        program = _load_program(args.src)
        if args.engine == "aot":
            from .aot import AOTError, run_aot_cached

            try:
                run_aot_cached(
                    program,
                    init_globals={
                        "__file__": str(args.src),
                        "__argv__": [str(args.src), *args.args],
                    },
                )
            except AOTError as exc:
                print(f"aot error: {exc}", file=sys.stderr)
                return 1
            return 0
        vm = _select_vm(args.engine)(program)
        vm.globals_["__file__"] = str(args.src)
        vm.globals_["__argv__"] = [str(args.src), *args.args]
        vm.run()
        return 0

    if args.command == "pack":
        destination = args.dst or args.src.with_suffix(".spz")
        pack_file(args.src, destination)
        return 0

    if args.command == "unpack":
        destination = args.dst or args.src.with_suffix(".sp")
        unpack_file(args.src, destination)
        return 0

    handled = dispatch_subcommand(args)
    if handled is not None:
        return handled

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
