/**
 * Waveform and Timeline utility functions.
 * Optimized for high performance and viewport virtualization.
 */

export function clampTime(time: number, duration: number): number {
  if (!Number.isFinite(time)) return 0;
  const dur = Math.max(0, Number.isFinite(duration) ? duration : 0);
  return Math.max(0, Math.min(time, dur));
}

export function decimatePeaks(peaks: number[], maxBars: number): number[] {
  if (!peaks || peaks.length === 0) return [];
  if (peaks.length <= maxBars) return peaks;
  const out = new Array<number>(maxBars);
  const n = peaks.length;
  for (let i = 0; i < maxBars; i++) {
    const a = Math.floor((i * n) / maxBars);
    const b = Math.max(a + 1, Math.floor(((i + 1) * n) / maxBars));
    let max = 0;
    for (let j = a; j < b; j++) {
      const p = peaks[j];
      if (p != null && p > max) max = p;
    }
    out[i] = max;
  }
  return out;
}

export function mergeIntervals(
  intervals: Array<{ start: number; end: number }>
): Array<{ start: number; end: number }> {
  if (!intervals || intervals.length === 0) return [];
  const valid = intervals
    .filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end >= s.start)
    .sort((a, b) => a.start - b.start);
  if (valid.length === 0) return [];

  const merged: Array<{ start: number; end: number }> = [
    { start: valid[0].start, end: valid[0].end },
  ];
  for (let i = 1; i < valid.length; i++) {
    const prev = merged[merged.length - 1];
    const curr = valid[i];
    if (curr.start <= prev.end) {
      prev.end = Math.max(prev.end, curr.end);
    } else {
      merged.push({ start: curr.start, end: curr.end });
    }
  }
  return merged;
}

export function computeFallbackPeaks(
  basePeaks: number[],
  segments: Array<{ start: number; end: number }>,
  totalDuration: number,
  kind: "dub" | "bgm"
): number[] {
  const n = basePeaks.length;
  if (n === 0) return [];
  const safeTotal = Math.max(0.001, totalDuration || 1);
  const step = safeTotal / n;
  const merged = mergeIntervals(segments);

  const out = new Array<number>(n);
  let intervalIdx = 0;

  for (let i = 0; i < n; i++) {
    const t = i * step;
    while (intervalIdx < merged.length && merged[intervalIdx].end < t) {
      intervalIdx++;
    }
    const insideSeg =
      intervalIdx < merged.length &&
      t >= merged[intervalIdx].start &&
      t <= merged[intervalIdx].end;

    const val = basePeaks[i] || 0;
    if (kind === "dub") {
      out[i] = insideSeg ? Math.min(1.0, val * 1.15 + 0.06) : 0.015;
    } else {
      // bgm
      out[i] = insideSeg ? Math.max(0.04, val * 0.4) : Math.min(1.0, val * 0.95 + 0.08);
    }
  }
  return out;
}

export type VisibleTileRange = {
  startTile: number;
  endTile: number;
  totalTiles: number;
};

export function computeVisibleTileRange(
  scrollLeft: number,
  clientWidth: number,
  totalPx: number,
  tileWidth: number,
  bufferTiles = 1
): VisibleTileRange {
  if (!Number.isFinite(totalPx) || totalPx <= 0 || !Number.isFinite(tileWidth) || tileWidth <= 0) {
    return { startTile: 0, endTile: 0, totalTiles: 0 };
  }
  const totalTiles = Math.ceil(totalPx / tileWidth);
  const safeScroll = Math.max(0, Number.isFinite(scrollLeft) ? scrollLeft : 0);
  const safeWidth = Math.max(0, Number.isFinite(clientWidth) ? clientWidth : 0);

  const minVisibleX = safeScroll - bufferTiles * tileWidth;
  const maxVisibleX = safeScroll + safeWidth + bufferTiles * tileWidth;

  const rawStart = Math.floor(minVisibleX / tileWidth);
  const rawEnd = Math.floor(maxVisibleX / tileWidth);

  const startTile = Math.max(0, Math.min(totalTiles - 1, rawStart));
  const endTile = Math.max(startTile, Math.min(totalTiles - 1, rawEnd));

  return { startTile, endTile, totalTiles };
}

export type TimeSegmentBounds = {
  id: string;
  start: number;
  end: number;
};

/**
 * Fast O(1)-amortized lookup of the active segment at timestamp `t` using the previous index hint.
 * Falls back to binary search on sorted non-decreasing `start` times and linear scan when needed.
 */
export function findActiveSegmentIndex(
  segments: ReadonlyArray<TimeSegmentBounds>,
  t: number,
  hintIdx = 0
): number {
  const n = segments.length;
  if (n === 0 || !Number.isFinite(t)) return -1;

  const matches = (idx: number) => {
    const s = segments[idx];
    return s !== undefined && t >= s.start && t < s.end;
  };

  if (hintIdx >= 0 && hintIdx < n) {
    if (matches(hintIdx)) return hintIdx;
    if (hintIdx + 1 < n && matches(hintIdx + 1)) return hintIdx + 1;
    if (hintIdx - 1 >= 0 && matches(hintIdx - 1)) return hintIdx - 1;
  }

  let lo = 0;
  let hi = n - 1;
  let cand = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (segments[mid].start <= t) {
      cand = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }

  if (cand >= 0) {
    if (matches(cand)) return cand;
    for (let i = cand - 1; i >= Math.max(0, cand - 8); i--) {
      if (matches(i)) return i;
    }
  }

  for (let i = 0; i < n; i++) {
    if (matches(i)) return i;
  }
  return -1;
}

/**
 * Returns the next segment in chronological order relative to the current time / active segment.
 * If the playhead is inside a segment, advances to the very next segment in sorted order
 * (so overlapping phrases never stall navigation).
 */
export function findNextSegment<T extends TimeSegmentBounds>(
  segments: ReadonlyArray<T>,
  cur: number,
  activeSegId?: string | null
): T | null {
  if (segments.length === 0) return null;
  const sorted = [...segments].sort((a, b) => a.start - b.start || a.end - b.end);
  const safeCur = Number.isFinite(cur) ? cur : 0;

  let currentIdx = -1;
  if (activeSegId) {
    const idx = sorted.findIndex((s) => s.id === activeSegId);
    if (idx >= 0) {
      const s = sorted[idx];
      if (safeCur >= s.start - 0.05 && safeCur < s.end + 0.05) {
        currentIdx = idx;
      }
    }
  }
  if (currentIdx < 0) {
    currentIdx = sorted.findIndex((s) => safeCur >= s.start && safeCur < s.end);
  }

  if (currentIdx >= 0) {
    return currentIdx + 1 < sorted.length ? sorted[currentIdx + 1] : null;
  }

  return sorted.find((s) => s.start > safeCur + 0.05) ?? null;
}

/**
 * Returns the previous segment in chronological order relative to the current time / active segment.
 * Pressing Previous anywhere inside segment `i` always jumps directly to segment `i - 1`
 * (or stays on `sorted[0]` if already on the first segment).
 */
export function findPrevSegment<T extends TimeSegmentBounds>(
  segments: ReadonlyArray<T>,
  cur: number,
  activeSegId?: string | null
): T | null {
  if (segments.length === 0) return null;
  const sorted = [...segments].sort((a, b) => a.start - b.start || a.end - b.end);
  const safeCur = Number.isFinite(cur) ? cur : 0;

  let currentIdx = -1;
  if (activeSegId) {
    const idx = sorted.findIndex((s) => s.id === activeSegId);
    if (idx >= 0) {
      const s = sorted[idx];
      if (safeCur >= s.start - 0.05 && safeCur < s.end + 0.05) {
        currentIdx = idx;
      }
    }
  }
  if (currentIdx < 0) {
    currentIdx = sorted.findIndex((s) => safeCur >= s.start && safeCur < s.end);
  }

  if (currentIdx >= 0) {
    return currentIdx > 0 ? sorted[currentIdx - 1] : sorted[0];
  }

  let prev: T | null = null;
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].start < safeCur - 0.05) {
      prev = sorted[i];
    } else {
      break;
    }
  }
  return prev ?? sorted[0];
}

/**
 * Computes visible ruler tick timestamps (in seconds) within the current scroll viewport + overscan.
 */
export function computeVisibleTimeTicks(
  scrollLeft: number,
  clientWidth: number,
  zoom: number,
  totalDuration: number,
  stepSec = 5,
  overscanPx = 400
): number[] {
  if (!Number.isFinite(totalDuration) || totalDuration < 0 || !Number.isFinite(zoom) || zoom <= 0 || stepSec <= 0) {
    return [];
  }
  const safeScroll = Math.max(0, Number.isFinite(scrollLeft) ? scrollLeft : 0);
  const safeWidth = Math.max(0, Number.isFinite(clientWidth) ? clientWidth : 0);
  const minSec = Math.max(0, (safeScroll - overscanPx) / zoom);
  const maxSec = Math.min(totalDuration, (safeScroll + safeWidth + overscanPx) / zoom);

  const startStep = Math.floor(minSec / stepSec);
  const endStep = Math.floor(maxSec / stepSec);
  const ticks: number[] = [];
  for (let k = startStep; k <= endStep; k++) {
    const sec = k * stepSec;
    if (sec >= 0 && sec <= totalDuration) ticks.push(sec);
  }
  return ticks;
}

export type LanePlanSegment = {
  id: string;
  start: number;
  end: number;
  speaker?: string | null;
  lane?: number;
  extra?: Record<string, unknown> | null;
};

const OVERLAP_EPS_SECS = 0.15;

/**
 * Mirrors the backend slot planner: sequential speech stays on lane 0 even when speakers alternate;
 * lane 1 is used only for an explicit lane or a genuine overlap of different speakers from the source.
 */
export function planSegmentLanes<T extends LanePlanSegment>(segments: ReadonlyArray<T>): Record<string, number> {
  const map: Record<string, number> = {};
  const sorted = [...segments].sort((a, b) => a.start - b.start);
  const lastEnd: [number, number] = [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY];
  const speakerKey = (s: T) => s.speaker ?? "0";

  for (let i = 0; i < sorted.length; i++) {
    const s = sorted[i];
    const explicit = typeof s.lane === "number"
      ? s.lane
      : (s.extra && typeof s.extra.lane === "number" ? (s.extra.lane as number) : undefined);
    let lane = 0;
    if (typeof explicit === "number") {
      lane = Math.abs(explicit) % 2;
    } else {
      let overlapsOther = false;
      for (let j = 0; j < i; j++) {
        const p = sorted[j];
        if (p.end > s.start + OVERLAP_EPS_SECS && speakerKey(p) !== speakerKey(s)) {
          overlapsOther = true;
          break;
        }
      }
      if (overlapsOther && lastEnd[1] <= s.start + OVERLAP_EPS_SECS) {
        lane = 1;
      }
    }
    map[s.id] = lane;
    lastEnd[lane] = Math.max(lastEnd[lane], s.end);
  }
  return map;
}

