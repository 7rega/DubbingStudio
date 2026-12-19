export type EditableSegment = {
  id: string;
  start: number;
  end: number;
  src_text?: string | null;
  tgt_text?: string | null;
};

export type SplitPayload = {
  op: "split_segment";
  id: string;
  split_at: number;
  new_id: string;
  src_text_1: string;
  src_text_2: string;
  tgt_text_1: string;
  tgt_text_2: string;
};

export type MergePayload = {
  op: "merge_segments";
  ids: [string, string];
};

const MIN_SPLIT_DURATION = 0.12;
const SPLIT_EDGE_PAD = 0.1;

export function splitWordsByRatio(text: string | null | undefined, ratio: number): [string, string] {
  const trimmed = (text || "").trim();
  if (!trimmed) return ["", ""];
  const words = trimmed.split(/\s+/);
  if (words.length <= 1) return [words[0], ""];
  const clampedRatio = Number.isFinite(ratio) ? Math.max(0, Math.min(1, ratio)) : 0.5;
  const idx = Math.max(1, Math.min(words.length - 1, Math.round(words.length * clampedRatio)));
  return [words.slice(0, idx).join(" "), words.slice(idx).join(" ")];
}

export function buildSplitPayload(
  seg: EditableSegment,
  splitT: number,
  options?: {
    newId?: string;
    ratioOverride?: number;
    tgtTextOverride?: [string, string];
  },
): SplitPayload | null {
  const dur = seg.end - seg.start;
  if (!Number.isFinite(dur) || dur <= MIN_SPLIT_DURATION + 1e-6) return null;

  const rounded = Math.round(splitT * 100) / 100;
  const rawPad = dur > SPLIT_EDGE_PAD * 2 + 0.02 ? SPLIT_EDGE_PAD : dur / 2;
  const minT = seg.start + rawPad;
  const maxT = seg.end - rawPad;
  const splitAt =
    minT >= maxT
      ? Math.round(((seg.start + seg.end) / 2) * 100) / 100
      : Math.max(minT, Math.min(maxT, rounded));

  // Ensure strict backend invariant: split_at > start + 0.05 && split_at < end - 0.05
  if (splitAt <= seg.start + 0.05 || splitAt >= seg.end - 0.05) return null;

  const ratio =
    options?.ratioOverride !== undefined
      ? Math.max(0, Math.min(1, options.ratioOverride))
      : (splitAt - seg.start) / Math.max(0.1, dur);

  const [src1, src2] = splitWordsByRatio(seg.src_text, ratio);
  const [tgt1, tgt2] = options?.tgtTextOverride ?? splitWordsByRatio(seg.tgt_text, ratio);

  return {
    op: "split_segment",
    id: seg.id,
    split_at: splitAt,
    new_id: options?.newId ?? `u${Date.now().toString(36)}`,
    src_text_1: src1,
    src_text_2: src2,
    tgt_text_1: tgt1,
    tgt_text_2: tgt2,
  };
}

export function buildMergePayload(
  segments: readonly EditableSegment[],
  segId: string,
  direction: "prev" | "next",
): MergePayload | null {
  const idx = segments.findIndex((s) => s.id === segId);
  if (idx < 0) return null;
  if (direction === "prev") {
    if (idx <= 0) return null;
    return { op: "merge_segments", ids: [segments[idx - 1].id, segments[idx].id] };
  }
  if (idx >= segments.length - 1) return null;
  return { op: "merge_segments", ids: [segments[idx].id, segments[idx + 1].id] };
}
