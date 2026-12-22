"""Reproducible CPU micro-benchmark for the native codec / assembler fast paths.

Compares the pure-Python reference implementations in
`spacelang.asm`, `spacelang.disasm`, `spacelang.encoder`,
`spacelang.decoder`, and `training.common` against the C++20
`_spacelang_cpp` fast paths on a deterministic batch of Stage-A-like
programs compiled through `spacelang.pyfront.compile_py`.

Run with the native extension built (and importable as
`spacelang._spacelang_cpp`):

    py -3.13 benchmarks/bench_codec_asm.py
    py -3.13 benchmarks/bench_codec_asm.py --repeat 7 --variants 96
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spacelang.pyfront import compile_py  # noqa: E402
from training import common as training_common  # noqa: E402

asm = importlib.import_module("spacelang.asm")
disasm = importlib.import_module("spacelang.disasm")
encoder = importlib.import_module("spacelang.encoder")
decoder = importlib.import_module("spacelang.decoder")

try:
    import spacelang._spacelang_cpp as native_codec  # noqa: F401
except ImportError as exc:  # pragma: no cover - harness guard
    raise SystemExit(
        "spacelang._spacelang_cpp is not built/importable; build the native extension first"
    ) from exc


TEMPLATES = [
    "result = 0\nfor i in range({n}):\n    result = result + i * {k}\nprint(result)\n",
    "def compute(x):\n    if x < 3:\n        return x + {k}\n    return compute(x - 1) * 2\ndef main():\n    return compute({n})\nprint(main())\n",
    "text = \"stage-a-{k}\"\njoined = \"prefix:\" + text + str({n})\nprint(joined, len(joined))\n",
    "values = [i * {k} for i in range({n})]\nselected = [v for v in values if v % 2 == 0]\nprint(selected)\n",
    "box = {{\"id\": {k}, \"values\": [1, 2, 3]}}\nbox[\"total\"] = sum(box[\"values\"]) + {n}\nprint(box)\n",
    "def make_adder(base):\n    def add(value, extra={k}):\n        return base + value + extra\n    return add\nfn = make_adder({n})\nprint(fn(4), fn(value=5))\n",
]


def build_batch(variants: int) -> tuple[list, list[str], list[str]]:
    programs = []
    spasm_sources: list[str] = []
    sp_sources: list[str] = []
    for index in range(variants):
        template = TEMPLATES[index % len(TEMPLATES)]
        source = template.format(n=3 + (index % 7), k=2 + (index % 5))
        program = compile_py(source)
        programs.append(program)
        spasm_sources.append(disasm._disassemble_python(program))
        sp_sources.append(encoder._encode_python(program, include_names=True))
    return programs, spasm_sources, sp_sources


def _time_stage(fn, repeat: int, inner: int) -> tuple[float, int]:
    # Warm caches once before measuring.
    for _ in range(inner):
        fn()
    samples: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(inner):
            fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), inner


def measure(
    label: str,
    pure_fn,
    native_fn,
    *,
    count: int,
    repeat: int,
    inner: int,
) -> dict[str, object]:
    pure_seconds, units = _time_stage(pure_fn, repeat, inner)
    native_seconds, _ = _time_stage(native_fn, repeat, inner)
    total = count * units
    pure_rate = total / pure_seconds if pure_seconds > 0 else float("inf")
    native_rate = total / native_seconds if native_seconds > 0 else float("inf")
    return {
        "stage": label,
        "pure_ms": round(pure_seconds * 1000.0, 3),
        "native_ms": round(native_seconds * 1000.0, 3),
        "speedup": round(pure_seconds / native_seconds, 2) if native_seconds > 0 else float("inf"),
        "pure_programs_per_s": round(pure_rate, 1),
        "native_programs_per_s": round(native_rate, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=int, default=60, help="number of compiled programs")
    parser.add_argument("--repeat", type=int, default=5, help="timed samples per stage")
    parser.add_argument("--inner", type=int, default=1, help="batch repetitions per sample")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    if args.variants < 1 or args.repeat < 1 or args.inner < 1:
        parser.error("--variants, --repeat, and --inner must be positive")

    programs, spasm_sources, sp_sources = build_batch(args.variants)
    instrs = sum(len(program.instrs) for program in programs)
    stage_specs = [
        (
            "assemble(.spasm)",
            lambda: [asm._assemble_python(src) for src in spasm_sources],
            lambda: [asm.assemble(src) for src in spasm_sources],
        ),
        (
            "disassemble(Program)",
            lambda: [disasm._disassemble_python(program) for program in programs],
            lambda: [disasm.disassemble(program) for program in programs],
        ),
        (
            "encode(Program,+names)",
            lambda: [encoder._encode_python(program, include_names=True) for program in programs],
            lambda: [encoder.encode(program, include_names=True) for program in programs],
        ),
        (
            "decode(.sp)",
            lambda: [decoder._decode_python(src) for src in sp_sources],
            lambda: [decoder.decode(src) for src in sp_sources],
        ),
        (
            "strip_spasm_annotations",
            lambda: [training_common._strip_spasm_annotations_python(src) for src in spasm_sources],
            lambda: [training_common.strip_spasm_annotations(src) for src in spasm_sources],
        ),
    ]

    rows = [
        measure(
            label,
            pure_fn,
            native_fn,
            count=args.variants,
            repeat=args.repeat,
            inner=args.inner,
        )
        for label, pure_fn, native_fn in stage_specs
    ]
    metadata = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "variants": args.variants,
        "total_instrs": instrs,
        "repeat": args.repeat,
        "inner": args.inner,
    }
    if args.json:
        print(json.dumps({"meta": metadata, "rows": rows}, indent=2))
        return 0

    print(
        f"codec micro-benchmark: {args.variants} programs / {instrs} instrs, "
        f"Python {metadata['python']} on {metadata['platform']}, "
        f"median of {args.repeat} samples x {args.inner} batch"
    )
    print(
        f"{'stage':<28} {'pure ms':>10} {'native ms':>10} {'speedup':>8} "
        f"{'pure prog/s':>13} {'native prog/s':>14}"
    )
    for row in rows:
        print(
            f"{row['stage']:<28} {row['pure_ms']:>10.3f} {row['native_ms']:>10.3f} "
            f"{row['speedup']:>7.2f}x {row['pure_programs_per_s']:>13.1f} "
            f"{row['native_programs_per_s']:>14.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
