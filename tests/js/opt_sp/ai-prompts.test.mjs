import test from "node:test";
import assert from "node:assert/strict";
import {
  assemblyDiff,
  buildChatMessages,
  buildRepairFeedback,
  buildSyncMessages,
  compileSpasmBlocksInReply,
  normaliseChatContext,
  operatorLegend,
  unwrapCodeFence,
} from "../../../spacelang/opt_sp/static/js/ai-prompts.js";

const SAMPLE_BUNDLE = {
  version: 1,
  max_input_chars: 12000,
  python_subset_note: "SpaceLang subset note.",
  system_prompts: {
    diff: "SYS_DIFF",
    exact: "SYS_EXACT",
    behavioral: "SYS_BEHAVIORAL",
    decompile: "SYS_DECOMPILE",
  },
  chat_system_prompts: {
    home: "CHAT_HOME",
    studio: "CHAT_STUDIO",
  },
  chat_page_hints: {
    studio: "studio mirror sync",
  },
  core_reference: "CORE_REF_49_OPCODES",
  legends: {
    binary_operators: { "1": "+", "2": "-" },
    builtins: { "0": "print" },
    stack_ops: { "1": "DUP" },
    modules: { "1": "math" },
  },
};

test("operatorLegend extracts OP, CALL_BUILTIN, STACK, IMPORT, and UNARY_INVERT", () => {
  const spasm = [
    "IMPORT 1",
    "PUSH_INT 2 ; line=1 spaces=1,4",
    "PUSH_INT 3",
    "OP 1",
    "UNARY_INVERT",
    "STACK 1",
    "CALL_BUILTIN 0 1",
    "HALT",
  ].join("\n");
  const legend = operatorLegend(SAMPLE_BUNDLE, spasm);
  assert.match(legend, /OP 1 = \+/);
  assert.match(legend, /0 = print/);
  assert.match(legend, /STACK 1 = DUP/);
  assert.match(legend, /1 = math/);
  assert.match(legend, /UNARY_INVERT/);
});

test("buildSyncMessages selects decompile, diff, behavioral, and enforces size limit", () => {
  const dec = buildSyncMessages(SAMPLE_BUNDLE, {
    py: "",
    spasm: "PUSH_INT 2 ; line=1 spaces=1,4\nHALT",
    verifyMode: "behavioral",
  });
  assert.equal(dec[0].content, "SYS_DECOMPILE");
  assert.ok(!dec[1].content.includes("; line="));

  const diffMsg = buildSyncMessages(SAMPLE_BUNDLE, {
    py: "print(2 + 3)\n",
    previousAsm: "PUSH_INT 2\nPUSH_INT 3\nOP 1\nCALL_BUILTIN 0 1\nHALT",
    spasm: "PUSH_INT 2\nPUSH_INT 3\nOP 2\nCALL_BUILTIN 0 1\nHALT",
  });
  assert.equal(diffMsg[0].content, "SYS_DIFF");
  assert.match(diffMsg[1].content, /-OP 1/);
  assert.match(diffMsg[1].content, /\+OP 2/);
  assert.match(diffMsg[1].content, /OP 2 = -/);

  const fullExact = buildSyncMessages(SAMPLE_BUNDLE, {
    py: "x = 1",
    previousAsm: null,
    spasm: "PUSH_INT 9\nHALT",
    verifyMode: "exact",
  });
  assert.equal(fullExact[0].content, "SYS_EXACT");

  assert.throws(
    () => buildSyncMessages(SAMPLE_BUNDLE, { py: "a".repeat(7000), spasm: "b".repeat(6000) }),
    (err) => err?.code === "input_too_large",
  );
});

test("normaliseChatContext rejects encoded .sp and buildChatMessages attaches context + docs", () => {
  assert.throws(
    () => normaliseChatContext({ sp: "   \n" }),
    (err) => err?.code === "sp_not_allowed",
  );

  const docs = [
    "## Encoding",
    "SpaceLang encodes tokens as runs of spaces.",
    "## Opcodes",
    "PUSH_INT pushes a zigzag integer onto the operand stack.",
  ].join("\n");

  const msgs = buildChatMessages(SAMPLE_BUNDLE, {
    page: "studio",
    messages: [{ role: "user", content: "What does PUSH_INT do here?" }],
    context: { py_state: "stale", spasm: "PUSH_INT 5\nHALT" },
    docMarkdown: docs,
  });
  assert.equal(msgs[0].role, "system");
  assert.match(msgs[0].content, /CHAT_STUDIO/);
  assert.match(msgs[0].content, /CORE_REF_49_OPCODES/);
  assert.match(msgs[0].content, /PUSH_INT pushes a zigzag integer/);
  assert.match(msgs[1].content, /Current assembly pane:/);
  assert.match(msgs[1].content, /\[User question\]/);
});

test("unwrapCodeFence, assemblyDiff, buildRepairFeedback, and compileSpasmBlocksInReply", async () => {
  assert.equal(unwrapCodeFence("```python\nx = 1\n```"), "x = 1");
  assert.equal(unwrapCodeFence("Here you go:\n```py\nprint(5)\n```"), "print(5)");
  assert.equal(assemblyDiff("HALT", "HALT"), null);

  const fb = buildRepairFeedback(SAMPLE_BUNDLE, {
    spasm: "PUSH_INT 2\nHALT",
    candidateAsm: "PUSH_INT 3\nHALT",
    report: {
      error: "not_equivalent",
      first: { index: 0, want: "PUSH_INT 2", got: "PUSH_INT 3" },
      counterexample: { target: "<module>", want: "2", got: "3" },
    },
    verifyMode: "behavioral",
  });
  assert.match(fb, /Behavioral counterexample:/);
  assert.match(fb, /First differing instruction/);

  const rawReply = [
    "Here is the program:",
    "```spasm",
    "PUSH_INT 2",
    "HALT",
    "```",
    "```sp",
    "   ",
    "```",
  ].join("\n");
  const compiled = await compileSpasmBlocksInReply(rawReply, async (src, kind) => {
    assert.equal(kind, "spasm");
    assert.match(src, /PUSH_INT 2/);
    return { ok: true, texts: { sp: "     \n  " } };
  });
  assert.match(compiled, /```sp\n     \n  \n```/);
  assert.ok(!compiled.includes("```sp\n   \n```"));
});
