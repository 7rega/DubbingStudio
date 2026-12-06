import { create } from "zustand";
import { findActiveSegmentIndex, type TimeSegmentBounds } from "./timelineUtils";

type PlaybackState = {
  scrub: number;
  activeSegId: string | null;
  activeSegIdx: number;
  setScrub: (t: number, segments?: ReadonlyArray<TimeSegmentBounds>) => void;
  syncActiveSegment: (segments: ReadonlyArray<TimeSegmentBounds>) => void;
  reset: (t?: number) => void;
};

export const usePlaybackStore = create<PlaybackState>((set, get) => ({
  scrub: 0,
  activeSegId: null,
  activeSegIdx: -1,
  setScrub: (t, segments) => {
    const prev = get();
    if (!segments) {
      if (prev.scrub === t) return;
      set({ scrub: t });
      return;
    }
    const idx = findActiveSegmentIndex(segments, t, prev.activeSegIdx);
    const id = idx >= 0 ? segments[idx].id : null;
    if (prev.scrub === t && prev.activeSegId === id && prev.activeSegIdx === idx) return;
    set({ scrub: t, activeSegId: id, activeSegIdx: idx });
  },
  syncActiveSegment: (segments) => {
    const prev = get();
    const idx = findActiveSegmentIndex(segments, prev.scrub, prev.activeSegIdx);
    const id = idx >= 0 ? segments[idx].id : null;
    if (prev.activeSegId === id && prev.activeSegIdx === idx) return;
    set({ activeSegId: id, activeSegIdx: idx });
  },
  reset: (t = 0) => set({ scrub: t, activeSegId: null, activeSegIdx: -1 }),
}));
