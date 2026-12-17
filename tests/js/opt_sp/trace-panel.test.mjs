import test from "node:test";
import assert from "node:assert/strict";
import { TracePanel } from "../../../spacelang/opt_sp/static/js/trace-panel.js";

const fakeRoot = { querySelector: () => null, prepend: () => {} };

function makePanel() {
  return new TracePanel({ root: fakeRoot, codeRoot: null, trace: [], sourceText: "" });
}

test("TracePanel invalidates stale fetches across setTraceSession and setTrace", async () => {
  const panel = makePanel();
  assert.equal(panel._fetchGen, 0);

  let resolveA;
  const sessionA = {
    totalSteps: 5,
    firstStep: null,
    fetchStep: () => new Promise((resolve) => { resolveA = resolve; }),
  };
  panel.setTraceSession(sessionA, "source A");
  const genA = panel._fetchGen;
  const fetchA = panel.render(1);
  assert.equal(panel.fetching, true);

  let resolveB;
  const sessionB = {
    totalSteps: 5,
    firstStep: null,
    fetchStep: () => new Promise((resolve) => { resolveB = resolve; }),
  };
  panel.setTraceSession(sessionB, "source B");
  assert.equal(panel._fetchGen, genA + 1);
  assert.equal(panel.fetching, false);
  const fetchB = panel.render(1);
  assert.equal(panel.fetching, true);

  // Old session's completion must not clear the new session's fetching flag.
  resolveA({ ok: false, aborted: true });
  await fetchA;
  assert.equal(panel.fetching, true);

  resolveB({ ok: false, aborted: true });
  await fetchB;
  assert.equal(panel.fetching, false);

  // Returning to a static trace also advances the generation and clears queued work.
  const genBefore = panel._fetchGen;
  panel.queuedStepIndex = 4;
  panel.setTrace([], "static source");
  assert.equal(panel._fetchGen, genBefore + 1);
  assert.equal(panel.queuedStepIndex, null);
  assert.equal(panel.fetching, false);
});
