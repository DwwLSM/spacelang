import test from "node:test";
import assert from "node:assert/strict";
import { SyncEngine } from "../../../spacelang/opt_sp/static/js/sync-engine.js";
import { kernel } from "../../../spacelang/opt_sp/static/js/spacelang-kernel.js";

function fakePane(value = "") {
  const listeners = new Map();
  return {
    value,
    selectionStart: 0,
    selectionEnd: 0,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    emit(type) {
      for (const fn of listeners.get(type) ?? []) fn();
    },
  };
}

function makeEngine(spasmValue, annotations = false) {
  const panes = {
    py: fakePane("print(1)"),
    spasm: fakePane(spasmValue),
    sp: fakePane(""),
  };
  const engine = new SyncEngine({ panes, annotations });
  return { engine, panes };
}

test("setAnnotations guards against stale results and concurrent toggles", async () => {
  const original = kernel.annotate;
  try {
    // An edit while annotate() is pending must not be overwritten.
    {
      const { engine, panes } = makeEngine("PUSH_INT 1\nHALT");
      let resolveAnnotate;
      kernel.annotate = () => new Promise((resolve) => { resolveAnnotate = resolve; });
      const pending = engine.setAnnotations(true);
      panes.spasm.value = "PUSH_INT 2\nHALT";
      resolveAnnotate({ ok: true, text: "ANNOTATION-FOR-OLD-TEXT" });
      await pending;
      assert.equal(panes.spasm.value, "PUSH_INT 2\nHALT");
    }

    // Two overlapping toggles: only the latest operation may write.
    {
      const { engine, panes } = makeEngine("PUSH_INT 1\nHALT");
      const resolvers = [];
      kernel.annotate = () => new Promise((resolve) => { resolvers.push(resolve); });
      const first = engine.setAnnotations(true);
      const second = engine.setAnnotations(true);
      assert.equal(resolvers.length, 2);
      resolvers[1]({ ok: true, text: "LATEST-ANNOTATED" });
      await second;
      resolvers[0]({ ok: true, text: "STALE-ANNOTATED" });
      await first;
      assert.equal(panes.spasm.value, "LATEST-ANNOTATED");
    }
  } finally {
    kernel.annotate = original;
  }
});

test("conversion defaults to clean .spasm while annotations are explicit and cached", async () => {
  const originalConvert = kernel.convert;
  const originalAnnotate = kernel.annotate;
  const CLEAN = "PUSH_INT 1\nHALT";
  const ANNOTATED = "PUSH_INT 1 ; line=1 spaces=1,2\nHALT ; line=2 spaces=48";
  try {
    let annotationCalls = 0;
    kernel.convert = async () => ({ ok: true, texts: { spasm: CLEAN } });
    kernel.annotate = async (spasm) => {
      annotationCalls += 1;
      assert.equal(spasm, CLEAN);
      return { ok: true, text: ANNOTATED };
    };

    // Default toggle off: clean output with zero annotation requests.
    {
      const { engine, panes } = makeEngine("", false);
      await engine.start("py");
      assert.equal(panes.spasm.value, CLEAN);
      assert.equal(annotationCalls, 0);

      // Turning annotations on re-renders; toggling off/on restores the cache.
      await engine.setAnnotations(true);
      assert.equal(annotationCalls, 1);
      assert.equal(panes.spasm.value, ANNOTATED);
      await engine.setAnnotations(false);
      assert.equal(panes.spasm.value, CLEAN);
      await engine.setAnnotations(true);
      assert.equal(annotationCalls, 1);
      assert.equal(panes.spasm.value, ANNOTATED);
    }

    // Toggle already on: a new derivation requests annotations explicitly.
    {
      const { engine, panes } = makeEngine("", true);
      annotationCalls = 0;
      await engine.start("py");
      assert.equal(annotationCalls, 1);
      assert.equal(panes.spasm.value, ANNOTATED);
    }

    // Older/annotated conversion output is still stripped clean by default.
    {
      kernel.convert = async () => ({ ok: true, texts: { spasm: ANNOTATED } });
      const { engine, panes } = makeEngine("", false);
      await engine.start("py");
      assert.equal(panes.spasm.value, CLEAN);
      await engine.setAnnotations(true);
      assert.equal(panes.spasm.value, ANNOTATED);
    }
  } finally {
    kernel.convert = originalConvert;
    kernel.annotate = originalAnnotate;
  }
});

test("Wave 4 [FE2-05]: derive() re-checks revisions on annotate() error path and respects concurrent edits", async () => {
  const originalConvert = kernel.convert;
  const originalAnnotate = kernel.annotate;
  try {
    let rejectAnnotate;
    kernel.convert = async () => ({ ok: true, texts: { spasm: "PUSH_INT 1\nHALT" } });
    kernel.annotate = () => new Promise((_resolve, reject) => { rejectAnnotate = reject; });

    const { engine, panes } = makeEngine("INITIAL", true);
    const derivePromise = engine.start("py");
    // Wait a microtask so kernel.convert finishes and kernel.annotate is in-flight.
    await Promise.resolve();
    await Promise.resolve();

    // User edits the spasm pane while kernel.annotate() is still pending.
    panes.spasm.value = "USER_NEWER_EDIT";
    engine.revision.spasm += 1;

    // Now kernel.annotate() rejects — error fallback MUST NOT overwrite USER_NEWER_EDIT!
    rejectAnnotate(new Error("worker busy"));
    await derivePromise;
    assert.equal(panes.spasm.value, "USER_NEWER_EDIT");
  } finally {
    kernel.convert = originalConvert;
    kernel.annotate = originalAnnotate;
  }
});
