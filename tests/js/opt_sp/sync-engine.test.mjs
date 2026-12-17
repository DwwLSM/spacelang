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

function makeEngine(spasmValue) {
  const panes = {
    py: fakePane("print(1)"),
    spasm: fakePane(spasmValue),
    sp: fakePane(""),
  };
  const engine = new SyncEngine({ panes, annotations: false });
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
