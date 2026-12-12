import type { AccentColor } from "./theme";

export type RelativeCaption = {
  readonly from: number;
  readonly to: number;
  readonly text: string;
};

export type ActMeta = {
  readonly id: string;
  readonly number: string;
  readonly label: string;
  readonly shortTitle: string;
  readonly accent: AccentColor;
  readonly duration: number;
  readonly captions: readonly RelativeCaption[];
};

export const VIDEO = {
  width: 1920,
  height: 1080,
  fps: 30,
  transitionFrames: 18,
} as const;

/**
 * 10 Acts totaling 4,950 frames = 165.0 seconds (2m 45s) at 30 fps.
 * Every number and claim is verified against HEAD (PR #23 + PR #24).
 */
export const ACTS: readonly ActMeta[] = [
  {
    id: "cold-open",
    number: "01",
    label: "ACT I · SOURCE",
    shortTitle: "Invisible Code",
    accent: "cyan",
    duration: 450,
    captions: [
      {
        from: 18,
        to: 165,
        text: "What if the invisible spaces inside a file were the entire source code?",
      },
      {
        from: 174,
        to: 315,
        text: "SpaceLang encodes every token in unary runs of spaces and newlines — starting with its canonical v1 header [55, 1].",
      },
      {
        from: 324,
        to: 438,
        text: "Built around .sp is a complete, hardened compiler, virtual machine, studio, and self-hosting toolchain.",
      },
    ],
  },
  {
    id: "architecture",
    number: "02",
    label: "ACT II · ARCHITECTURE",
    shortTitle: "4-Layer Stack",
    accent: "cyan",
    duration: 510,
    captions: [
      {
        from: 18,
        to: 175,
        text: ".sp is the SpaceLang source language proper — .py is only an optional frontend lowered cleanly into .sp.",
      },
      {
        from: 184,
        to: 345,
        text: "Beneath one single-source-of-truth Core IR sit four runtimes: Python reference, C++17 native extension, standalone spvm, and self-hosted sp_vm.sp.",
      },
      {
        from: 354,
        to: 496,
        text: "Stacked above and around them: the Pyodide OPT_SP browser studio, an opt-in AI verifier, and a hardened security core.",
      },
    ],
  },
  {
    id: "wire-v1",
    number: "03",
    label: "ACT III · CORE IR V1",
    shortTitle: "11× Wire Leap",
    accent: "cyan",
    duration: 510,
    captions: [
      {
        from: 18,
        to: 175,
        text: "Canonical v1 replaces bloated 10000-based IDs and absolute addresses with 0-based dense IDs and zig-zag relative jumps.",
      },
      {
        from: 184,
        to: 345,
        text: "The self-compiled compiler shrinks 11× — from 5.6 MB down to 501 KB — and sp_vm.sp drops from 2.82 MB to 578 KB.",
      },
      {
        from: 354,
        to: 496,
        text: "49 opcodes, 22 binary ops, 31 builtins, and marker 49 embedded names — while compat_v0 transparently lifts every legacy v0 artifact.",
      },
    ],
  },
  {
    id: "pyfront",
    number: "04",
    label: "ACT IV · OPTIONAL .PY",
    shortTitle: "Zero-Edit Sugar",
    accent: "gold",
    duration: 480,
    captions: [
      {
        from: 18,
        to: 165,
        text: "Want to author in Python syntax? SpaceLang's optional frontend lowers expressive Python straight into canonical .sp.",
      },
      {
        from: 174,
        to: 330,
        text: "pyfront_desugar adds @decorators, PEP 572 walrus :=, lambdas, closures, comprehensions, and full bitwise operators.",
      },
      {
        from: 339,
        to: 466,
        text: "All higher-level sugar lowers before Core IR emission — enriching the frontend with zero virtual-machine opcode bloat.",
      },
    ],
  },
  {
    id: "cpp-engine",
    number: "05",
    label: "ACT V · C++17 ENGINE",
    shortTitle: "114.7× Speedup",
    accent: "gold",
    duration: 600,
    captions: [
      {
        from: 18,
        to: 175,
        text: "The C++17 VM replaces heap-allocated vectors with compact 24-byte flat Instr structs packed tightly for CPU caches.",
      },
      {
        from: 184,
        to: 365,
        text: "Dense 0-based tables, PEP 590 Vectorcall, and GCC/Clang computed-goto dispatch drive call-heavy code to 7.4 nanoseconds per instruction.",
      },
      {
        from: 374,
        to: 585,
        text: "Measured up to 114.7× faster than the Python VM — alongside spvm, a standalone static C++ runner with zero Python dependency.",
      },
    ],
  },
  {
    id: "opt-sp-studio",
    number: "06",
    label: "ACT VI · OPT_SP STUDIO",
    shortTitle: "Live 3-Pane IDE",
    accent: "purple",
    duration: 540,
    captions: [
      {
        from: 18,
        to: 185,
        text: "OPT_SP Studio puts all three representations side by side in your browser: readable .py, .spasm assembly, and raw .sp whitespace.",
      },
      {
        from: 194,
        to: 365,
        text: "Edit any pane and the derived panes resync automatically — while Pyodide executes and traces your program directly in the browser.",
      },
      {
        from: 374,
        to: 526,
        text: "Step instruction by instruction through live operand stacks, call frames, globals, heap references, and printed output.",
      },
    ],
  },
  {
    id: "ai-verify",
    number: "07",
    label: "ACT VII · AI + PROOF",
    shortTitle: "Verified Sync",
    accent: "purple",
    duration: 510,
    captions: [
      {
        from: 18,
        to: 175,
        text: "Edit the assembly directly and the Python mirror turns stale — triggering SpaceLang's opt-in AI copilot and mirror sync.",
      },
      {
        from: 184,
        to: 345,
        text: "Replies stream live over SSE with BM25 documentation retrieval, cancel controls, and an automated self-repair loop.",
      },
      {
        from: 354,
        to: 496,
        text: "Nothing is ever trusted on faith: every candidate must pass name-aware exact IR matching or sandboxed differential behavioral tests.",
      },
    ],
  },
  {
    id: "security-fortress",
    number: "08",
    label: "ACT VIII · HARDENING",
    shortTitle: "Defense in Depth",
    accent: "green",
    duration: 480,
    captions: [
      {
        from: 18,
        to: 165,
        text: "Recent deep hardening locked down every boundary across the sandbox, C++17 VM, standalone spvm, and OPT_SP local server.",
      },
      {
        from: 174,
        to: 330,
        text: "Strict type and dunder isolation, memory-safe C++ bounds, origin-checked local APIs, no-redirect SSRF guards, and SHA-256 verified Pyodide assets.",
      },
      {
        from: 339,
        to: 466,
        text: "Pinned by over 534 automated tests across 21 suites running on Python 3.10 through 3.14 on Linux, macOS, and Windows.",
      },
    ],
  },
  {
    id: "self-hosting",
    number: "09",
    label: "ACT IX · SELF-HOSTING",
    shortTitle: "Fixed Point",
    accent: "gold",
    duration: 540,
    captions: [
      {
        from: 18,
        to: 185,
        text: "The ultimate test of a programming language: compiling its own compiler with itself — without Python in the loop.",
      },
      {
        from: 194,
        to: 365,
        text: "Stage 0 bootstraps compiler1; Stage 1 compiles spc.py into spc2.sp; Stage 2 compiles spc.py again into spc3.sp.",
      },
      {
        from: 374,
        to: 526,
        text: "SHA-256(spc2.sp) equals SHA-256(spc3.sp) — a byte-identical 501 KB fixed point, paired with a self-hosted 578 KB VM in .sp.",
      },
    ],
  },
  {
    id: "finale",
    number: "10",
    label: "ACT X · EXPLORE",
    shortTitle: "Get SpaceLang",
    accent: "cyan",
    duration: 330,
    captions: [
      {
        from: 16,
        to: 160,
        text: "Install prebuilt wheels on Linux, macOS, and Windows with pip install spacelanguage, then launch spacelang-opt-sp.",
      },
      {
        from: 168,
        to: 315,
        text: "SpaceLang — open-source MIT, engineered from spaces and newlines all the way to a self-hosting fixed point.",
      },
    ],
  },
] as const;

export const ACT_STARTS: readonly number[] = ACTS.reduce<number[]>(
  (acc, _act, index) => {
    const start = index === 0 ? 0 : acc[index - 1] + ACTS[index - 1].duration;
    return [...acc, start];
  },
  [],
);

export const TOTAL_FRAMES = ACTS.reduce((sum, act) => sum + act.duration, 0);

/** Real measured benchmark results from docs/PERF.md (Third pass, commit 51cb72c). */
export const PERF_BENCHMARKS = [
  { name: "calls", nsPerInstr: 7.4, speedup: 114.7, color: "#FFCA5C" },
  { name: "arithmetic", nsPerInstr: 7.2, speedup: 97.4, color: "#4CE8FF" },
  { name: "lists", nsPerInstr: 8.9, speedup: 95.3, color: "#4EF2A1" },
  { name: "higher-order", nsPerInstr: 17.1, speedup: 60.0, color: "#B392FF" },
  { name: "modules", nsPerInstr: 13.9, speedup: 58.0, color: "#2DE2C8" },
  { name: "closure", nsPerInstr: 16.2, speedup: 54.7, color: "#FF9F43" },
  { name: "strings", nsPerInstr: 23.6, speedup: 34.6, color: "#FF6482" },
] as const;

/** Real v1 wire header + hello.sp tokens for Act 01 laser decode. */
export const COLD_OPEN_TOKENS = [
  { spaces: 55, label: "MAGIC_V1", detail: "0x37 · v1 prefix", tone: "cyan" as const },
  { spaces: 1, label: "VERSION", detail: "format v1", tone: "teal" as const },
  { spaces: 15, label: "PUSH_STR", detail: '"Hello, world!"', tone: "gold" as const },
  { spaces: 8, label: "CALL_BUILTIN", detail: "id=0 · print()", tone: "purple" as const },
  { spaces: 48, label: "HALT", detail: "clean exit", tone: "green" as const },
] as const;

export const STUDIO_DEMO_PY = [
  "@trace_call",
  "def score(xs):",
  "    if (n := len(xs)) == 0:",
  "        return 0",
  "    return sum_bits(xs) ^ (n << 2)",
  "print(score([3, 5, 9]))",
] as const;

export const STUDIO_DEMO_SPASM = [
  "DEF 0 1          ; score(xs)",
  "LOAD_LOCAL 0",
  "CALL_BUILTIN 2 1 ; len(xs)",
  "STORE_LOCAL 1    ; n := len",
  "PUSH_INT 2",
  "OP 18            ; n << 2",
  "OP 22            ; ^ xor",
  "RET",
] as const;

export const STUDIO_TRACE_STEPS = [
  { ip: 0, op: "PUSH_INT 17", stack: ["17"], out: "" },
  { ip: 1, op: "PUSH_INT 2", stack: ["17", "2"], out: "" },
  { ip: 2, op: "OP 18 (<<)", stack: ["17", "12"], out: "" },
  { ip: 3, op: "OP 22 (^)", stack: ["29"], out: "" },
  { ip: 4, op: "CALL_BUILTIN 0", stack: [], out: "29" },
] as const;

export const HARDENING_RINGS = [
  {
    title: "Sandbox Containment",
    badge: "Batch 1 & 2.5",
    color: "#4EF2A1",
    items: [
      "1-arg safe type() + str subclass guard",
      "Frozen Closure / Cell metadata",
      "translate / join / repr / format OOM caps",
    ],
  },
  {
    title: "C++17 & Native Safety",
    badge: "Batch 1 & 3",
    color: "#4CE8FF",
    items: [
      "PyIter_Check + Closure bounds checks",
      "NUL-safe interning & surrogate scan",
      "ASan/UBSan clean spvm UTF-8 & int64",
    ],
  },
  {
    title: "OPT_SP Web & Supply Chain",
    badge: "Batch 1 & 4",
    color: "#B392FF",
    items: [
      "Host / Origin / token checks on /api/*",
      "No-redirect SSRF & key-origin guard",
      "SHA-256 pinned Pyodide + PyPI sdist",
    ],
  },
  {
    title: "534+ Automated Tests",
    badge: "21 Test Suites",
    color: "#FFCA5C",
    items: [
      "Differential Py VM ↔ C++17 VM parity",
      "Frozen v0 corpus + 3-stage bootstrap",
      "CI: Python 3.10–3.14 · Win/Mac/Linux",
    ],
  },
] as const;

export const GLOBAL_CAPTIONS: readonly {
  readonly from: number;
  readonly to: number;
  readonly text: string;
}[] = ACTS.flatMap((act, index) =>
  act.captions.map((cue) => ({
    from: ACT_STARTS[index] + cue.from,
    to: ACT_STARTS[index] + cue.to,
    text: cue.text,
  })),
);
