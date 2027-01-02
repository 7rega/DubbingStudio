import assert from "node:assert/strict";
import test from "node:test";
import { diffSynthSettings } from "../src/lib/synthSettings.ts";

test("diffSynthSettings returns empty when snapshot is missing or matches", () => {
  const cur = {
    tts_engine: "higgs",
    timing_mode: "natural",
    emo_ref_on: true,
    emo_ref_clean: false,
    smart_ref_trim: true,
  };
  assert.deepEqual(diffSynthSettings(undefined, cur), []);
  assert.deepEqual(diffSynthSettings(null, cur), []);
  assert.deepEqual(diffSynthSettings(cur, cur), []);
});

test("diffSynthSettings detects timing_mode, emo_ref, smart_ref_trim, and tts_engine changes", () => {
  const snap = {
    tts_engine: "higgs",
    timing_mode: "natural",
    emo_ref_on: true,
    emo_ref_clean: false,
    smart_ref_trim: true,
  };
  assert.deepEqual(
    diffSynthSettings(snap, { ...snap, timing_mode: "free" }),
    ["timing_mode"],
  );
  assert.deepEqual(
    diffSynthSettings(snap, {
      tts_engine: "drama3",
      timing_mode: "strict",
      emo_ref_on: false,
      emo_ref_clean: true,
      smart_ref_trim: false,
    }),
    ["tts_engine", "timing_mode", "emo_ref_on", "emo_ref_clean", "smart_ref_trim"],
  );
});
