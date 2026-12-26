/**
 * Lazy off-main-thread Pyodide worker for SpaceLang fallback paths:
 * - Static-hosted `.py` compilation when no local `/api/compile-py` server exists
 * - Legacy v0 `.sp` / `.spasm` programs (`compat_v0.py`)
 * - Sandboxed fallback when Wasm VM assets are absent or unsupported
 *
 * Implements the exact same on-demand `trace_open` / `trace_step` / `trace_close`
 * session protocol as `wasm-worker.js` with O(1) main-thread memory and
 * deterministic PRNG + canonical heap ref IDs.
 */

import { loadPyodide } from "./pyodide-loader.js";

const DEFAULT_RUN_MAX_STEPS = 1_618_033_988;
const DEFAULT_PYODIDE_TRACE_MAX_STEPS = 314_159;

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
import json, random, sys
from collections import deque
sys.path.insert(0, "/spacelang_pkg")
from spacelang.asm import assemble
from spacelang.decoder import decode
from spacelang.equivalence import SafeVM, SandboxConfig, SandboxEnv
from spacelang.errors import SandboxAbort
from spacelang.ir import OP
from spacelang.pyfront import compile_py
from spacelang.vm_py import Cell
from spacelang.vm_trace import SafeTracedVM, _MAX_HEAP_OBJECTS
from spacelang.web_bridge import trace_program, convert, annotate, verify_py

_SESSION = None
_SESSION_SEQ = 0
_PY_BATCH_SIZE = 32
_PY_CACHE_LIMIT = 512
_PY_TRACE_CAP = 314159
_PY_RUN_CAP = 1618033988

def _make_worker_sandbox_config(max_steps):
    eff = int(max_steps) if int(max_steps) > 0 else _PY_TRACE_CAP
    return SandboxConfig(max_steps=eff, max_seconds=0.0)

def _parse_for_mode(source, mode):
    if mode == "sp":
        return decode(source)
    if mode in ("asm", "spasm"):
        return assemble(source)
    return compile_py(source)

def _fmt_exc(exc):
    if isinstance(exc, SandboxAbort):
        return str(exc)
    msg = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {msg}" if msg else name

class _StopReplay(BaseException):
    pass

class _CountLimit(BaseException):
    pass

class _SafeCountVM(SafeVM):
    """Sandboxed counting-pass VM whose step count matches SafeTracedVM 1-to-1."""

    def __init__(self, program, *, max_steps):
        cfg = _make_worker_sandbox_config(max_steps + 1)
        self._sandbox_env = SandboxEnv.create(config=cfg)
        super().__init__(
            program,
            config=cfg,
            max_steps=max_steps + 1,
            builtin_overrides=self._sandbox_env.builtin_overrides,
            import_override=self._sandbox_env.import_override,
            format_validator=self._sandbox_env.format_validator,
        )
        self._count_limit = max_steps
        self._steps_done = 0
        self.truncated = False

    def _before_step(self, instr):
        if self._steps_done >= self._count_limit:
            self.truncated = True
            raise _CountLimit()
        super()._before_step(instr)

    def _after_step(self, instr, error=None):
        super()._after_step(instr, error)
        self._steps_done += 1

    def get_output(self):
        return self._sandbox_env.stdout()

class _WindowTracedVM(SafeTracedVM):
    """Records only steps in [start_step, end_step] using canonical deterministic heap ref IDs."""

    def __init__(self, program, *, start_step, end_step, max_steps, config=None):
        cfg = config if config is not None else _make_worker_sandbox_config(max_steps)
        super().__init__(program, max_steps=max_steps, include_heap=True, config=cfg)
        self._win_start = start_step
        self._win_end = end_step
        self._recorded = {}

    def _snapshot_with_refs(self, value, ref_map):
        if self._is_heap_object(value):
            oid = id(value)
            ref = ref_map.get(oid)
            if ref is None:
                ref = str(len(ref_map) + 1)
                ref_map[oid] = ref
        else:
            ref = None
        return {
            "type": type(value).__name__,
            "repr": self._safe_repr(value),
            "ref": ref,
        }

    def _record_trace_step(self, instr, error=None):
        step_idx = self._steps_seen - 1
        if step_idx < self._win_start:
            return
        ip = self._executing_ip
        try:
            opcode = OP(instr.op).name
        except ValueError:
            opcode = str(instr.op)
        arg = instr.args[0] if instr.args else None

        # Canonical BFS heap discovery: globals -> call_stack -> operand_stack.
        ref_map = {}
        queue = deque()
        enqueued = set()
        def _enq(v):
            if not self._is_heap_object(v):
                return
            if len(enqueued) >= _MAX_HEAP_OBJECTS:
                return
            oid = id(v)
            if oid not in enqueued:
                enqueued.add(oid)
                ref_map[oid] = str(len(ref_map) + 1)
                queue.append(v)

        for v in self.globals_.values():
            _enq(v)
        for frame in self.call_stack:
            for idx, lv in enumerate(frame.locals):
                if idx < len(frame.initialized) and frame.initialized[idx]:
                    if isinstance(lv, Cell) and lv.initialized:
                        _enq(lv.value)
                    _enq(lv)
            for cv in frame.closure_cells:
                _enq(cv)
        for v in self.stack:
            _enq(v)

        heap_order = []
        while queue:
            cur = queue.popleft()
            heap_order.append(cur)
            if len(enqueued) < _MAX_HEAP_OBJECTS:
                for ch in self._children(cur):
                    _enq(ch)

        frames = []
        for frame in self.call_stack:
            locs = {}
            for idx, val in enumerate(frame.locals):
                if idx >= len(frame.initialized) or not frame.initialized[idx]:
                    continue
                if isinstance(val, Cell):
                    if not val.initialized:
                        continue
                    val = val.value
                locs[f"local_{idx}"] = self._snapshot_with_refs(val, ref_map)
            frames.append({"func": f"func_{frame.func_id}", "locals": locs})

        heap = {}
        for cur in heap_order:
            ref = ref_map[id(cur)]
            c_refs = sorted(
                {ref_map[id(ch)] for ch in self._children(cur) if self._is_heap_object(ch) and id(ch) in ref_map}
            )
            heap[ref] = {
                "type": type(cur).__name__,
                "repr": self._safe_repr(cur),
                "refs": c_refs,
            }

        self._recorded[step_idx] = {
            "step": step_idx,
            "ip": ip,
            "opcode": opcode,
            "arg": arg,
            "source_line": instr.line or None,
            "operand_stack": [self._snapshot_with_refs(v, ref_map) for v in self.stack],
            "call_stack": frames,
            "globals": {k: self._snapshot_with_refs(v, ref_map) for k, v in self.globals_.items()},
            "heap": heap,
            "output": self._get_current_output(),
            "error": None if error is None else str(error),
        }
        if step_idx >= self._win_end:
            raise _StopReplay()

def _sp_worker_trace_open(source, mode, max_steps, rng_seed):
    global _SESSION, _SESSION_SEQ
    _SESSION = None
    req_max = int(max_steps) if int(max_steps) > 0 else _PY_TRACE_CAP
    eff_max = min(req_max, _PY_TRACE_CAP)
    eff_seed = int(rng_seed) if int(rng_seed) != 0 else 0x5A17C0DE
    try:
        prog = _parse_for_mode(source, mode)
    except BaseException as exc:
        return json.dumps({
            "ok": False, "session_id": 0, "total_steps": 0, "truncated": False,
            "max_steps_cap": eff_max, "first_step": None, "output": "",
            "terminal_error": None, "error": _fmt_exc(exc), "fallback_reason": None,
        })

    # Fast sandboxed counting pass (no snapshot dicts) with deterministic RNG seed.
    vm = _SafeCountVM(prog, max_steps=eff_max)
    terminal_error = None
    random.seed(eff_seed)
    try:
        vm.run()
    except (_CountLimit, SystemExit):
        pass
    except (SandboxAbort, Exception) as exc:
        terminal_error = _fmt_exc(exc)

    steps = vm._steps_done
    truncated = vm.truncated
    output = vm.get_output()
    if steps == 0 and terminal_error is not None:
        return json.dumps({
            "ok": False,
            "session_id": 0,
            "total_steps": 0,
            "truncated": False,
            "max_steps_cap": eff_max,
            "first_step": None,
            "output": output,
            "terminal_error": terminal_error,
            "error": terminal_error,
            "fallback_reason": None,
        })

    _SESSION_SEQ += 1
    sid = _SESSION_SEQ
    cache = {}
    first_step = None
    if steps > 0:
        first_step = _replay_window(prog, eff_seed, eff_max, 0, min(steps - 1, _PY_BATCH_SIZE - 1), cache).get(0)
    _SESSION = {
        "id": sid,
        "program": prog,
        "rng_seed": eff_seed,
        "max_steps": eff_max,
        "total_steps": steps,
        "truncated": truncated,
        "output": output,
        "terminal_error": terminal_error,
        "cache": cache,
        "last_step": 0,
    }
    return json.dumps({
        "ok": True,
        "session_id": sid,
        "total_steps": steps,
        "truncated": truncated,
        "max_steps_cap": eff_max,
        "first_step": first_step,
        "output": output,
        "terminal_error": terminal_error,
        "error": None,
        "fallback_reason": None,
    })

def _replay_window(prog, rng_seed, max_steps, start_step, end_step, cache):
    random.seed(rng_seed)
    cfg = _make_worker_sandbox_config(max_steps)
    tvm = _WindowTracedVM(prog, start_step=start_step, end_step=end_step, max_steps=max_steps, config=cfg)
    try:
        tvm.run()
    except (_StopReplay, SystemExit, SandboxAbort, Exception):
        pass
    if len(cache) + len(tvm._recorded) > _PY_CACHE_LIMIT:
        cache.clear()
    cache.update(tvm._recorded)
    return tvm._recorded

def _sp_worker_trace_step(session_id, step_index):
    s = _SESSION
    if s is None or s["id"] != int(session_id):
        return json.dumps({"ok": False, "session_id": int(session_id), "step": None, "prefetch": [], "error": "trace session expired or invalid"})
    idx = int(step_index)
    if idx < 0 or idx >= s["total_steps"]:
        return json.dumps({"ok": False, "session_id": s["id"], "step": None, "prefetch": [], "error": "trace step index out of range"})
    prefetch = []
    step_obj = s["cache"].get(idx)
    if step_obj is None:
        if idx < s.get("last_step", 0):
            win_start = max(0, idx - _PY_BATCH_SIZE + 1)
            win_end = idx
        else:
            win_start = idx
            win_end = min(s["total_steps"] - 1, idx + _PY_BATCH_SIZE - 1)
        recorded = _replay_window(s["program"], s["rng_seed"], s["max_steps"], win_start, win_end, s["cache"])
        step_obj = recorded.get(idx) or s["cache"].get(idx)
        prefetch = [recorded[k] for k in sorted(recorded) if k != idx]
    s["last_step"] = idx
    if step_obj is None:
        return json.dumps({"ok": False, "session_id": s["id"], "step": None, "prefetch": [], "error": "trace step unavailable"})
    return json.dumps({"ok": True, "session_id": s["id"], "step": step_obj, "prefetch": prefetch, "error": None})

def _sp_worker_trace_close():
    global _SESSION
    _SESSION = None
    return json.dumps({"ok": True})

def _sp_worker_run(source, mode, max_steps):
    eff_max = int(max_steps) if int(max_steps) > 0 else _PY_RUN_CAP
    env = None
    vm = None
    try:
        prog = _parse_for_mode(source, mode)
        cfg = SandboxConfig(max_steps=eff_max, max_seconds=0.0)
        env = SandboxEnv.create(config=cfg)
        vm = SafeVM(
            prog,
            config=cfg,
            max_steps=eff_max,
            builtin_overrides=env.builtin_overrides,
            import_override=env.import_override,
            format_validator=env.format_validator,
        )
        ret = vm.run()
        steps = min(vm._steps, eff_max)
        return json.dumps({
            "ok": True,
            "output": env.stdout(),
            "result": repr(ret),
            "result_type": type(ret).__name__,
            "steps": steps,
            "error": None,
            "fallback_reason": None,
        })
    except BaseException as exc:
        steps = min(vm._steps, eff_max) if vm is not None else 0
        return json.dumps({
            "ok": False,
            "output": env.stdout() if env is not None else "",
            "result": None,
            "result_type": None,
            "steps": steps,
            "error": _fmt_exc(exc),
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

def _sp_worker_verify_py(py_src, spasm_src, mode):
    eff_mode = mode if mode in ("behavioral", "exact") else "behavioral"
    res = verify_py(py_src, spasm_src, mode=eff_mode, engine="py")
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
      args = [msg.source ?? "", msg.mode ?? "asm", Number(msg.maxSteps) || DEFAULT_RUN_MAX_STEPS];
    } else if (cmd === "trace") {
      fn = py.globals.get("_sp_worker_trace");
      args = [msg.source ?? "", msg.mode ?? "asm", Number(msg.maxSteps) || 10_000];
    } else if (cmd === "trace_open") {
      fn = py.globals.get("_sp_worker_trace_open");
      const reqMax = Number.isFinite(msg.maxSteps) && msg.maxSteps > 0
        ? Math.min(Math.floor(msg.maxSteps), DEFAULT_PYODIDE_TRACE_MAX_STEPS)
        : DEFAULT_PYODIDE_TRACE_MAX_STEPS;
      args = [
        msg.source ?? "",
        msg.mode ?? "asm",
        reqMax,
        Number(msg.rngSeed) >>> 0,
      ];
    } else if (cmd === "trace_step") {
      fn = py.globals.get("_sp_worker_trace_step");
      args = [Number(msg.sessionId) >>> 0, Number(msg.stepIndex) >>> 0];
    } else if (cmd === "trace_close") {
      fn = py.globals.get("_sp_worker_trace_close");
      args = [];
    } else if (cmd === "convert") {
      fn = py.globals.get("_sp_worker_convert");
      args = [msg.source ?? "", msg.src ?? "spasm"];
    } else if (cmd === "annotate") {
      fn = py.globals.get("_sp_worker_annotate");
      args = [msg.spasm ?? ""];
    } else if (cmd === "verify_py") {
      fn = py.globals.get("_sp_worker_verify_py");
      args = [msg.py ?? "", msg.spasm ?? "", msg.mode ?? "behavioral"];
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
