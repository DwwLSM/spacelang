#!/usr/bin/env python3
"""Benchmark tracker for SpaceLang Milestone 5: `.sp` lexer, `spacelang.std`, `@jit` & native `spc_aot`.

Measures:
  1. `.sp` whitespace lexer throughput on `spc.sp` (~500 KB): Stage 0 (pure Python)
     vs. Stage 1 (native C++20 `_spacelang_std.tokenize_sp`).
  2. `@spacelang.jit` + `spacelang.std` + Milestone 2 `[val] * n` kernels vs. pure Python
     (verifying `unboxed` / `unboxed_lists` and active BCE on every kernel).
  3. Optional `--aot-spc`: standalone C++20 AOT compilation & self-hosting wall time
     of `native/spc.py` (verifying byte-identical output against the C++ VM).

Usage:
    python benchmarks/profile_std_jit.py
    python benchmarks/profile_std_jit.py --aot-spc --json build/std_jit_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spacelang import jit
from spacelang import std as sp_std
from spacelang.encoder import encode
from spacelang.lexer import tokenize
from spacelang.pyfront import compile_py
from spacelang.std import FloatArray, IntArray
from spacelang.std.hints import freeze, mut, unmut


def _bench_median_ms(fn: Callable[[], Any], *, warmup: int = 1, rounds: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def bench_lexer(rounds: int = 7) -> dict[str, Any]:
    spc_src = (ROOT / "native" / "spc.py").read_text(encoding="utf-8")
    sp_text = encode(compile_py(spc_src))

    prev = os.environ.get("SPACELANG_DISABLE_NATIVE")
    try:
        os.environ["SPACELANG_DISABLE_NATIVE"] = "1"
        py_tokens = tokenize(sp_text)
        py_ms = _bench_median_ms(lambda: tokenize(sp_text), warmup=1, rounds=rounds)

        os.environ.pop("SPACELANG_DISABLE_NATIVE", None)
        nat_tokens = tokenize(sp_text)
        nat_ms = _bench_median_ms(lambda: tokenize(sp_text), warmup=2, rounds=rounds)
    finally:
        if prev is None:
            os.environ.pop("SPACELANG_DISABLE_NATIVE", None)
        else:
            os.environ["SPACELANG_DISABLE_NATIVE"] = prev

    if nat_tokens != py_tokens:
        raise RuntimeError("Stage 0 vs Stage 1 lexer token mismatch!")
    speedup = py_ms / nat_ms if nat_ms > 0 else 0.0
    return {
        "bytes": len(sp_text),
        "tokens": len(nat_tokens),
        "using_native": sp_std.USING_NATIVE,
        "python_ms": round(py_ms, 3),
        "native_ms": round(nat_ms, 3),
        "speedup": round(speedup, 2),
        "native_mb_per_s": round((len(sp_text) / (1024.0 * 1024.0)) / (nat_ms / 1000.0), 1) if nat_ms > 0 else 0.0,
    }


def bench_jit_kernels(rounds: int = 5) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="spacelang_bench_jit_", ignore_cleanup_errors=True) as tmp:
        cache = Path(tmp)

        @jit(lazy=False, strict=True, cache_dir=cache)
        def dot_loop(a: FloatArray, b: FloatArray) -> float:
            acc = 0.0
            for i in range(len(a)):
                acc = acc + a[i] * b[i]
            return acc

        @jit(lazy=False, strict=True, cache_dir=cache)
        def owned_int_array_work(n: int) -> int:
            arr = IntArray(n, 1)
            for i in range(n):
                arr[i] = arr[i] + i * 3
            return sp_std.sum(arr)

        @jit(lazy=False, strict=True, cache_dir=cache)
        def sieve_primes(n: int) -> int:
            is_prime = [1] * (n + 1)
            is_prime[0] = 0
            is_prime[1] = 0
            p = 2
            while p * p <= n:
                if is_prime[p]:
                    m = p * p
                    while m <= n:
                        is_prime[m] = 0
                        m = m + p
                p = p + 1
            cnt = 0
            for x in is_prime:
                cnt = cnt + x
            return cnt

        @jit(lazy=False, strict=True, cache_dir=cache)
        def float_dp_smooth(n: int) -> float:
            buf = [0.5] * n
            for i in range(1, n):
                buf[i] = buf[i - 1] * 0.99 + 0.01
            tot = 0.0
            for v in buf:
                tot = tot + v
            return tot

        n_vec = 100_000
        fa = FloatArray([float((i % 97) * 0.125) for i in range(n_vec)])
        fb = FloatArray([float(((i * 7) % 89) * 0.25) for i in range(n_vec)])

        results: dict[str, Any] = {}
        cases: list[tuple[str, Any, tuple[Any, ...], str]] = [
            ("dot_loop_100k", dot_loop, (fa, fb), "float"),
            ("owned_int_array_100k", owned_int_array_work, (n_vec,), "int"),
            ("sieve_primes_200k", sieve_primes, (200_000,), "int"),
            ("float_dp_smooth_100k", float_dp_smooth, (n_vec,), "float"),
        ]
        for label, jfn, call_args, kind in cases:
            py_val = jfn.__wrapped__(*call_args)
            jit_val = jfn(*call_args)
            if kind == "float":
                if abs(jit_val - py_val) > 1e-6 * max(1.0, abs(py_val)):
                    raise RuntimeError(f"{label} mismatch: jit={jit_val} vs py={py_val}")
            else:
                if jit_val != py_val:
                    raise RuntimeError(f"{label} mismatch: jit={jit_val} vs py={py_val}")
            rep = jfn.report()
            py_ms = _bench_median_ms(lambda f=jfn.__wrapped__, a=call_args: f(*a), warmup=1, rounds=rounds)
            jit_ms = _bench_median_ms(lambda f=jfn, a=call_args: f(*a), warmup=2, rounds=rounds)
            results[label] = {
                "python_ms": round(py_ms, 3),
                "jit_ms": round(jit_ms, 3),
                "speedup": round(py_ms / jit_ms, 2) if jit_ms > 0 else 0.0,
                "unboxed": rep["unboxed"],
                "bce_active": rep["bce_active"],
                "unboxed_lists": rep["unboxed_lists"],
                "unboxed_buffers": len(rep["unboxed_buffers"]),
            }
        return results


def bench_unmut_kernels(rounds: int = 5) -> dict[str, Any]:
    """Measure multi-buffer `@jit` kernels before/after `unmut[T]`, `mut[T]`, and `freeze()`."""
    with tempfile.TemporaryDirectory(prefix="spacelang_bench_unmut_", ignore_cleanup_errors=True) as tmp:
        cache = Path(tmp)

        @jit(lazy=False, strict=True, cache_dir=cache)
        def filter_pos_plain(src: IntArray, out: IntArray) -> int:
            for i in range(len(src)):
                v = src[i]
                if v > 0:
                    out.append(v)
            return len(out)

        @jit(lazy=False, strict=True, cache_dir=cache)
        def filter_pos_unmut(src: unmut[IntArray], out: mut[IntArray]) -> int:
            for i in range(len(src)):
                v = src[i]
                if v > 0:
                    out.append(v)
            return len(out)

        @jit(lazy=False, strict=True, cache_dir=cache)
        def filter_iter_plain(src: IntArray, out: IntArray) -> int:
            for x in src:
                if x > 0:
                    out.append(x)
            return len(out)

        @jit(lazy=False, strict=True, cache_dir=cache)
        def filter_iter_unmut(src: unmut[IntArray], out: mut[IntArray]) -> int:
            for x in src:
                if x > 0:
                    out.append(x)
            return len(out)

        @jit(lazy=False, strict=True, cache_dir=cache)
        def prefix_sum_plain(src: FloatArray, out: FloatArray) -> float:
            acc = 0.0
            for i in range(len(src)):
                acc = acc + src[i]
                out.append(acc)
            return acc

        @jit(lazy=False, strict=True, cache_dir=cache)
        def prefix_sum_unmut(src: unmut[FloatArray], out: mut[FloatArray]) -> float:
            acc = 0.0
            for i in range(len(src)):
                acc = acc + src[i]
                out.append(acc)
            return acc

        @jit(lazy=False, strict=True, cache_dir=cache)
        def lut_plain(src: IntArray, out: IntArray) -> int:
            tbl = IntArray(64, 0)
            for k in range(64):
                tbl[k] = (k * 37 + 13) & 1023
            s = 0
            for i in range(len(src)):
                v = tbl[src[i] & 63]
                if (v & 31) == 0:
                    out.append(v)
                s = s + v
            return s

        @jit(lazy=False, strict=True, cache_dir=cache)
        def lut_unmut(src: unmut[IntArray], out: mut[IntArray]) -> int:
            tbl = IntArray(64, 0)
            for k in range(64):
                tbl[k] = (k * 37 + 13) & 1023
            tbl = freeze(tbl)
            s = 0
            for i in range(len(src)):
                v = tbl[src[i] & 63]
                if (v & 31) == 0:
                    out.append(v)
                s = s + v
            return s

        n = 300_000
        xs = IntArray([(i % 9) - 4 for i in range(n)])
        fs = FloatArray([float(i % 17) * 0.25 for i in range(n)])

        results: dict[str, Any] = {}
        pairs = [
            ("filter_pos_range_300k", filter_pos_plain, filter_pos_unmut, xs, IntArray, "int"),
            ("filter_pos_iter_300k", filter_iter_plain, filter_iter_unmut, xs, IntArray, "int"),
            ("prefix_sum_into_300k", prefix_sum_plain, prefix_sum_unmut, fs, FloatArray, "float"),
            ("lut_freeze_300k", lut_plain, lut_unmut, xs, IntArray, "int"),
        ]
        for label, plain_fn, unmut_fn, arr, out_cls, kind in pairs:
            o_plain = out_cls()
            o_unmut = out_cls()
            v_plain = plain_fn(arr, o_plain)
            v_unmut = unmut_fn(arr, o_unmut)
            if kind == "float":
                if abs(v_plain - v_unmut) > 1e-6 * max(1.0, abs(v_plain)):
                    raise RuntimeError(f"{label} mismatch: {v_unmut} vs {v_plain}")
            elif v_plain != v_unmut or len(o_plain) != len(o_unmut):
                raise RuntimeError(f"{label} mismatch: {v_unmut} vs {v_plain}")

            plain_ms = _bench_median_ms(lambda f=plain_fn, a=arr, oc=out_cls: f(a, oc()), warmup=1, rounds=rounds)
            unmut_ms = _bench_median_ms(lambda f=unmut_fn, a=arr, oc=out_cls: f(a, oc()), warmup=1, rounds=rounds)
            rp, ru = plain_fn.report(), unmut_fn.report()
            results[label] = {
                "plain_ms": round(plain_ms, 3),
                "unmut_ms": round(unmut_ms, 3),
                "speedup": round(plain_ms / unmut_ms, 2) if unmut_ms > 0 else 0.0,
                "plain_bce": rp["bce_active"],
                "unmut_bce": ru["bce_active"],
                "alias_guard_active": ru["alias_guard_active"],
            }
        return results


def bench_spc_aot(rounds: int = 5) -> dict[str, Any]:
    from spacelang.aot.driver import AOTOptions, build_aot
    from spacelang.vm_cpp import VM

    spc_path = ROOT / "native" / "spc.py"
    prog = compile_py(spc_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="spacelang_bench_spc_aot_", ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        exe = tdir / ("spc_aot.exe" if os.name == "nt" else "spc_aot")
        out_aot = tdir / "spc_aot.sp"
        out_vm = tdir / "spc_vm.sp"

        res = build_aot(
            prog,
            AOTOptions(target="standalone", int_mode="checked", std="c++20", opt_level=2, output_path=exe),
        )
        # Warmup + verify byte identity against C++ VM.
        subprocess.run([str(exe), str(spc_path), str(out_aot)], check=True, capture_output=True)
        vm = VM(prog)
        vm.globals_["__argv__"] = ["spc.py", str(spc_path), str(out_vm)]
        vm.run()
        aot_bytes = out_aot.read_bytes()
        vm_bytes_lf = out_vm.read_bytes().replace(b"\r\n", b"\n")
        if b"\r" in aot_bytes or aot_bytes != vm_bytes_lf:
            raise RuntimeError("spc_aot output differs from C++ VM output!")

        aot_ms = _bench_median_ms(
            lambda: subprocess.run([str(exe), str(spc_path), str(out_aot)], check=True, capture_output=True),
            warmup=1,
            rounds=rounds,
        )

        def _run_vm() -> None:
            v = VM(prog)
            v.globals_["__argv__"] = ["spc.py", str(spc_path), str(out_vm)]
            v.run()

        vm_ms = _bench_median_ms(_run_vm, warmup=1, rounds=rounds)
        return {
            "build_seconds": round(res.compile_seconds, 2),
            "output_bytes": out_aot.stat().st_size,
            "byte_identical": True,
            "spc_aot_ms": round(aot_ms, 2),
            "cpp_vm_ms": round(vm_ms, 2),
            "speedup_vs_cpp_vm": round(vm_ms / aot_ms, 2) if aot_ms > 0 else 0.0,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5, help="timed rounds per benchmark (default: 5)")
    parser.add_argument("--aot-spc", action="store_true", help="also build & benchmark native spc_aot self-hosting")
    parser.add_argument("--json", type=Path, help="write JSON benchmark report to this path")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "lexer": bench_lexer(rounds=max(3, args.rounds)),
        "jit_kernels": bench_jit_kernels(rounds=max(3, args.rounds)),
        "unmut_kernels": bench_unmut_kernels(rounds=max(3, args.rounds)),
    }
    if args.aot_spc:
        report["spc_aot"] = bench_spc_aot(rounds=max(3, args.rounds))

    lex = report["lexer"]
    print(
        f"[lexer spc.sp {lex['bytes']:,}B / {lex['tokens']:,} tokens] "
        f"native={lex['native_ms']:.2f}ms vs py={lex['python_ms']:.2f}ms "
        f"({lex['speedup']:.1f}x, {lex['native_mb_per_s']:.1f} MB/s)"
    )
    print("\n[@spacelang.jit kernels vs pure Python]")
    for name, row in report["jit_kernels"].items():
        print(
            f"  {name:24s} jit={row['jit_ms']:7.3f}ms  py={row['python_ms']:8.3f}ms  "
            f"speedup={row['speedup']:6.1f}x  bce={row['bce_active']}  "
            f"unboxed_lists={row['unboxed_lists']}  unboxed_bufs={row['unboxed_buffers']}"
        )
    print("\n[@spacelang.jit unmut / freeze multi-buffer kernels]")
    for name, row in report["unmut_kernels"].items():
        print(
            f"  {name:24s} unmut={row['unmut_ms']:7.3f}ms  plain={row['plain_ms']:7.3f}ms  "
            f"speedup={row['speedup']:5.2f}x  bce={row['plain_bce']}->{row['unmut_bce']}  "
            f"alias_guard={row['alias_guard_active']}"
        )
    if "spc_aot" in report:
        sa = report["spc_aot"]
        print(
            f"\n[native spc_aot self-host] build={sa['build_seconds']:.2f}s  "
            f"spc_aot={sa['spc_aot_ms']:.1f}ms vs C++VM={sa['cpp_vm_ms']:.1f}ms  "
            f"({sa['speedup_vs_cpp_vm']:.2f}x, byte_identical={sa['byte_identical']}, {sa['output_bytes']:,}B)"
        )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
