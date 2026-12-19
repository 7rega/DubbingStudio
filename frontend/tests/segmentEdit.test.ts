import { test } from "node:test";
import assert from "node:assert/strict";
import { buildMergePayload, buildSplitPayload, splitWordsByRatio } from "../src/lib/segmentEdit.ts";

test("splitWordsByRatio handles empty, single-word, and multi-word strings", () => {
  assert.deepEqual(splitWordsByRatio("", 0.5), ["", ""]);
  assert.deepEqual(splitWordsByRatio("   ", 0.5), ["", ""]);
  assert.deepEqual(splitWordsByRatio(undefined, 0.5), ["", ""]);
  assert.deepEqual(splitWordsByRatio("hello", 0.5), ["hello", ""]);
  assert.deepEqual(splitWordsByRatio("one two three four", 0.5), ["one two", "three four"]);
  assert.deepEqual(splitWordsByRatio("one two three four", 0), ["one", "two three four"]);
  assert.deepEqual(splitWordsByRatio("one two three four", 1), ["one two three", "four"]);
});

test("buildSplitPayload divides src_text and tgt_text and clamps split_at", () => {
  const seg = {
    id: "s1",
    start: 10.0,
    end: 14.0,
    src_text: "one two three four",
    tgt_text: "раз два три четыре",
  };
  const payload = buildSplitPayload(seg, 12.0, { newId: "u123" });
  assert.deepEqual(payload, {
    op: "split_segment",
    id: "s1",
    split_at: 12.0,
    new_id: "u123",
    src_text_1: "one two",
    src_text_2: "three four",
    tgt_text_1: "раз два",
    tgt_text_2: "три четыре",
  });

  const clampedLow = buildSplitPayload(seg, 9.0, { newId: "u1" });
  assert.equal(clampedLow?.split_at, 10.1);
  const clampedHigh = buildSplitPayload(seg, 15.0, { newId: "u2" });
  assert.equal(clampedHigh?.split_at, 13.9);
});

test("buildSplitPayload supports cursor overrides and short segments", () => {
  const seg = {
    id: "s2",
    start: 0.0,
    end: 4.0,
    src_text: "alpha beta gamma delta",
    tgt_text: "альфа бета гамма дельта",
  };
  const payload = buildSplitPayload(seg, 1.0, {
    newId: "u42",
    ratioOverride: 0.25,
    tgtTextOverride: ["альфа", "бета гамма дельта"],
  });
  assert.equal(payload?.src_text_1, "alpha");
  assert.equal(payload?.src_text_2, "beta gamma delta");
  assert.equal(payload?.tgt_text_1, "альфа");
  assert.equal(payload?.tgt_text_2, "бета гамма дельта");

  assert.equal(buildSplitPayload({ id: "short", start: 1.0, end: 1.12, src_text: "a b", tgt_text: "а б" }, 1.06), null);
  const mid = buildSplitPayload({ id: "tiny", start: 1.0, end: 1.18, src_text: "a b", tgt_text: "а б" }, 1.01, { newId: "u3" });
  assert.equal(mid?.split_at, 1.09);
});

test("buildSplitPayload keeps empty src_text empty without crashing", () => {
  const payload = buildSplitPayload(
    { id: "s3", start: 0, end: 2, src_text: "", tgt_text: "привет мир" },
    1.0,
    { newId: "u9" },
  );
  assert.equal(payload?.src_text_1, "");
  assert.equal(payload?.src_text_2, "");
  assert.equal(payload?.tgt_text_1, "привет");
  assert.equal(payload?.tgt_text_2, "мир");
});

test("buildMergePayload orders ids chronologically and handles boundaries", () => {
  const segs = [
    { id: "a", start: 0, end: 1 },
    { id: "b", start: 1, end: 2 },
    { id: "c", start: 2, end: 3 },
  ];
  assert.equal(buildMergePayload(segs, "a", "prev"), null);
  assert.deepEqual(buildMergePayload(segs, "b", "prev"), { op: "merge_segments", ids: ["a", "b"] });
  assert.deepEqual(buildMergePayload(segs, "b", "next"), { op: "merge_segments", ids: ["b", "c"] });
  assert.equal(buildMergePayload(segs, "c", "next"), null);
  assert.equal(buildMergePayload(segs, "missing", "prev"), null);
});
