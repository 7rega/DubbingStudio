import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { planSegmentLanes } from "../src/lib/timelineUtils.ts";

describe("planSegmentLanes", () => {
  it("keeps alternating speakers on lane 0 when there is no overlap", () => {
    const lanes = planSegmentLanes([
      { id: "a", start: 0, end: 1, speaker: "0" },
      { id: "b", start: 1.1, end: 2, speaker: "1" },
      { id: "c", start: 2.1, end: 3, speaker: "0" },
    ]);
    assert.deepEqual(lanes, { a: 0, b: 0, c: 0 });
  });

  it("puts a genuinely overlapping different speaker on lane 1", () => {
    const lanes = planSegmentLanes([
      { id: "a", start: 0, end: 3, speaker: "0" },
      { id: "b", start: 1, end: 2, speaker: "1" },
      { id: "c", start: 4, end: 5, speaker: "0" },
    ]);
    assert.deepEqual(lanes, { a: 0, b: 1, c: 0 });
  });

  it("respects an explicit lane", () => {
    const lanes = planSegmentLanes([
      { id: "a", start: 0, end: 1, speaker: "0", extra: { lane: 1 } },
      { id: "b", start: 1.1, end: 2, speaker: "1" },
    ]);
    assert.deepEqual(lanes, { a: 1, b: 0 });
  });

  it("does not push sequential phrases to lane 1 on overflow-length sources", () => {
    const lanes = planSegmentLanes([
      { id: "a", start: 0, end: 1, speaker: "0" },
      { id: "b", start: 1.05, end: 2, speaker: "0" },
    ]);
    assert.deepEqual(lanes, { a: 0, b: 0 });
  });
});
