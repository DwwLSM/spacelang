/**
 * Lazy off-main-thread Pyodide worker for SpaceLang fallback paths:
 * - Static-hosted `.py` compilation when no local `/api/compile-py` server exists
 * - Legacy v0 `.sp` / `.spasm` programs (`compat_v0.py`)
 * - Python-only modules (`import re`, `import os`)
 * - Fallback when Wasm VM assets are absent or unsupported
 */

import { loadPyodide } from "./pyodide-loader.js";

let pyPromise = null;

async function getPyodide() {
  if (!pyPromise) {
    pyPromise = (async () => {
      const py = await loadPyodide({
        indexURL: new URL("../pyodide/", import.meta.url).href,
      });
      if (!py.FS.analyzePath("/spacelang_pkg").exists) {
        py.FS.mkdirTree("/spacelang_pkg");
      }
      const manifestUrl = new URL("../spacelang_pkg/manifest.json", import.meta.url);
      const response = await fetch(manifestUrl);
      if (!response.ok) {
        throw new Error(`Could not load SpaceLang module manifest (${response.status}).`);
      }
      const manifest = await response.json();
      for (const entry of manifest) {
        const entryUrl = new URL(`../${entry.url}`, import.meta.url);
        const file = await fetch(entryUrl);
        if (!file.ok) throw new Error(`Could not load SpaceLang module ${entry.path}.`);
        const buffer = await file.arrayBuffer();
        const target = `/spacelang_pkg/${entry.path}`;
        py.FS.mkdirTree(target.slice(0, target.lastIndexOf("/")));
        py.FS.writeFile(target, new Uint8Array(buffer));
      }
      py.runPython(`
import json, sys
from contextlib import redirect_stdout
from io import StringIO
sys.path.insert(0, "/spacelang_pkg")
from spacelang.asm import assemble
from spacelang.decoder import decode
from spacelang.pyfront import compile_py
from spacelang.vm_py import VM
from spacelang.web_bridge import trace_program, convert, annotate

def _sp_worker_run(source, mode, max_steps):
    buf = StringIO()
    try:
        if mode == "sp":
            prog = decode(source)
        elif mode in ("asm", "spasm"):
            prog = assemble(source)
        else:
            prog = compile_py(source)
        vm = VM(prog)
        steps = 0
        orig_before = vm._before_step
        def _count_before(instr):
            nonlocal steps
            if max_steps > 0 and steps >= max_steps:
                raise RuntimeError(f"StepLimitError: execution exceeded max_steps ({max_steps})")
            steps += 1
            orig_before(instr)
        vm._before_step = _count_before
        with redirect_stdout(buf):
            ret = vm.run()
        return json.dumps({
            "ok": True,
            "output": buf.getvalue(),
            "result": repr(ret),
            "result_type": type(ret).__name__,
            "steps": steps,
            "error": None,
            "fallback_reason": None,
        })
    except BaseException as exc:
        msg = str(exc).strip()
        name = type(exc).__name__
        return json.dumps({
            "ok": False,
            "output": buf.getvalue(),
            "result": None,
            "result_type": None,
            "steps": 0,
            "error": f"{name}: {msg}" if msg else name,
            "fallback_reason": None,
        })

def _sp_worker_trace(source, mode, max_steps):
    res = trace_program(source, is_asm=(mode in ("asm", "spasm")), is_sp=(mode == "sp"), max_steps=max_steps)
    res.setdefault("output", res["trace"][-1]["output"] if res.get("trace") else "")
    res.setdefault("fallback_reason", None)
    return json.dumps(res)

def _sp_worker_convert(source, src):
    res = convert(source, src)
    res.setdefault("fallback_reason", None)
    return json.dumps(res)

def _sp_worker_annotate(spasm):
    res = annotate(spasm)
    res.setdefault("fallback_reason", None)
    return json.dumps(res)
`);
      return py;
    })().catch((err) => {
      pyPromise = null;
      throw err;
    });
  }
  return pyPromise;
}

self.addEventListener("message", async (event) => {
  const msg = event.data ?? {};
  const { id, cmd } = msg;
  const started = performance.now();
  try {
    const py = await getPyodide();
    if (cmd === "init") {
      self.postMessage({
        id,
        ok: true,
        engine: "pyodide",
        elapsed_ms: performance.now() - started,
      });
      return;
    }

    let fn;
    let args;
    if (cmd === "run") {
      fn = py.globals.get("_sp_worker_run");
      args = [msg.source ?? "", msg.mode ?? "asm", Number(msg.maxSteps) || 10_000_000];
    } else if (cmd === "trace") {
      fn = py.globals.get("_sp_worker_trace");
      args = [msg.source ?? "", msg.mode ?? "asm", Number(msg.maxSteps) || 10_000];
    } else if (cmd === "convert") {
      fn = py.globals.get("_sp_worker_convert");
      args = [msg.source ?? "", msg.src ?? "spasm"];
    } else if (cmd === "annotate") {
      fn = py.globals.get("_sp_worker_annotate");
      args = [msg.spasm ?? ""];
    } else {
      throw new Error(`Unknown Pyodide worker command: ${cmd}`);
    }

    let jsonText;
    try {
      jsonText = fn(...args);
    } finally {
      fn.destroy();
    }
    const result = JSON.parse(jsonText);
    self.postMessage({
      id,
      ok: true,
      engine: "pyodide",
      result,
      elapsed_ms: performance.now() - started,
    });
  } catch (error) {
    self.postMessage({
      id,
      ok: false,
      engine: "pyodide",
      error: error?.message || String(error),
      elapsed_ms: performance.now() - started,
    });
  }
});
