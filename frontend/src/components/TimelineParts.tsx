import { memo, useEffect, useMemo, useRef } from "react";
import { Check, Play } from "lucide-react";
import type { Segment } from "../lib/api";
import { usePlaybackStore } from "../lib/playbackStore";
import { computeVisibleTileRange } from "../lib/timelineUtils";

const TILE_WIDTH = 2000;

interface TiledWaveformTileProps {
  peaks: number[];
  startIdx: number;
  endIdx: number;
  tileLeft: number;
  tileWidth: number;
  totalPx: number;
  height: number;
  color: string;
  gain: number;
}

const WaveformTile = memo(function WaveformTile({
  peaks,
  startIdx,
  endIdx,
  tileLeft,
  tileWidth,
  totalPx,
  height,
  color,
  gain,
}: TiledWaveformTileProps) {
  const pathData = useMemo(() => {
    const n = peaks.length;
    if (!n || totalPx <= 0 || tileWidth <= 0 || endIdx <= startIdx) return "";
    const bw = totalPx / n;
    const step = bw < 1.5 ? Math.max(1, Math.round(1.5 / bw)) : 1;
    const effectiveBw = bw * step;
    const barW = Math.max(1.0, effectiveBw > 2 ? effectiveBw - 0.7 : effectiveBw);
    const alignedStart = Math.floor(startIdx / step) * step;

    let d = "";
    for (let i = alignedStart; i < endIdx; i += step) {
      const pk = peaks[i];
      if (pk == null || pk < 0.005) continue;
      const boosted = Math.pow(Math.max(0, pk), 0.72) * gain;
      const bh = Math.max(2, Math.min(height - 2, boosted * (height - 4)));
      const x = (i / n) * totalPx - tileLeft;
      if (x + barW < 0 || x > tileWidth) continue;
      const y = (height - bh) / 2;
      d += `M${x.toFixed(1)},${y.toFixed(1)}h${barW.toFixed(1)}v${bh.toFixed(1)}h-${barW.toFixed(1)}Z `;
    }
    return d;
  }, [peaks, startIdx, endIdx, tileLeft, tileWidth, totalPx, height, gain]);

  if (!pathData) return null;

  return (
    <svg
      width={tileWidth}
      height={height}
      style={{ position: "absolute", left: `${tileLeft}px`, top: 0 }}
      className="block pointer-events-none"
    >
      <path d={pathData} fill={color} opacity={0.88} />
    </svg>
  );
});

export const TiledWaveformTrack = memo(function TiledWaveformTrack({
  peaks,
  totalPx,
  height,
  color,
  scrollLeft,
  clientWidth,
  gain = 1,
}: {
  peaks: number[];
  totalPx: number;
  height: number;
  color: string;
  scrollLeft: number;
  clientWidth: number;
  gain?: number;
}) {
  const n = peaks.length;
  const { startTile, endTile, totalTiles } = useMemo(
    () => computeVisibleTileRange(scrollLeft, clientWidth, totalPx, TILE_WIDTH, 1),
    [scrollLeft, clientWidth, totalPx]
  );

  if (!n || totalPx <= 0 || totalTiles === 0) return null;

  const tiles = [];
  for (let t = startTile; t <= endTile; t++) {
    const tileLeft = t * TILE_WIDTH;
    const tileW = Math.min(TILE_WIDTH, totalPx - tileLeft);
    if (tileW <= 0) continue;
    const startIdx = Math.max(0, Math.floor((tileLeft / totalPx) * n) - 1);
    const endIdx = Math.min(n, Math.ceil(((tileLeft + tileW) / totalPx) * n) + 1);
    tiles.push(
      <WaveformTile
        key={t}
        peaks={peaks}
        startIdx={startIdx}
        endIdx={endIdx}
        tileLeft={tileLeft}
        tileWidth={tileW}
        totalPx={totalPx}
        height={height}
        color={color}
        gain={gain}
      />
    );
  }

  return <div className="relative w-full h-full pointer-events-none">{tiles}</div>;
});

/**
 * Playhead line updated directly via DOM transform from playbackStore subscription (0 React re-renders at 60/120 FPS).
 * Also handles smooth auto-scroll without triggering React re-renders on every pixel.
 */
export const TimelinePlayhead = memo(function TimelinePlayhead({
  zoom,
  playing,
  scrollContainerRef,
}: {
  zoom: number;
  playing: boolean;
  scrollContainerRef: React.RefObject<HTMLDivElement | null>;
}) {
  const lineRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const update = (scrub: number) => {
      const px = scrub * zoom;
      if (lineRef.current) {
        lineRef.current.style.transform = `translate3d(${px}px, 0, 0)`;
      }
      if (playing && scrollContainerRef.current) {
        const container = scrollContainerRef.current;
        const halfWidth = container.clientWidth / 2;
        const targetScroll = Math.max(0, px - halfWidth);
        if (Math.abs(container.scrollLeft - targetScroll) > 1.5) {
          container.scrollLeft = targetScroll;
        }
      }
    };

    update(usePlaybackStore.getState().scrub);
    return usePlaybackStore.subscribe((state, prevState) => {
      if (state.scrub !== prevState.scrub) {
        update(state.scrub);
      }
    });
  }, [zoom, playing, scrollContainerRef]);

  return (
    <div
      ref={lineRef}
      className="absolute top-0 bottom-0 w-0.5 bg-amber-300 z-30 pointer-events-none shadow-[0_0_10px_rgba(251,191,36,0.9)] will-change-transform"
      style={{ transform: `translate3d(${usePlaybackStore.getState().scrub * zoom}px, 0, 0)` }}
    >
      <div className="w-3 h-3 -ml-1.25 -top-0 bg-amber-400 rounded-b-sm shadow-md" />
    </div>
  );
});

export const TimelineVocalDelimiter = memo(function TimelineVocalDelimiter({
  leftPx,
  widthPx,
  isActive,
}: {
  leftPx: number;
  widthPx: number;
  isActive: boolean;
}) {
  return (
    <div
      className="absolute top-0 bottom-0 pointer-events-none"
      style={{ left: `${leftPx}px`, width: `${widthPx}px` }}
    >
      <div
        className="absolute inset-0"
        style={{
          backgroundColor: "#06b6d4",
          opacity: isActive ? 0.22 : 0.08,
        }}
      />
      <div className="absolute left-0 top-0 bottom-0 border-l border-dashed border-cyan-400/70">
        <div className="w-[3px] h-[5px] -ml-[1px] bg-cyan-400/95" />
      </div>
      <div className="absolute right-0 top-0 bottom-0 border-r border-dashed border-cyan-400/70">
        <div className="w-[3px] h-[5px] -mr-[1px] absolute bottom-0 bg-cyan-400/95" />
      </div>
    </div>
  );
});

export const TimelineSegmentBlock = memo(function TimelineSegmentBlock({
  seg,
  phraseNum,
  donorNum,
  leftPx,
  widthPx,
  topPx,
  lane,
  isActive,
  spkClass,
  onPointerDownSeg,
  onPointerMoveSeg,
  onPointerUpSeg,
  onContextMenuSeg,
  onPlaySeg,
}: {
  seg: Segment;
  phraseNum: number | string;
  donorNum: string | number | null;
  leftPx: number;
  widthPx: number;
  topPx: number;
  lane: number;
  isActive: boolean;
  spkClass: string;
  onPointerDownSeg: (
    e: React.PointerEvent,
    seg: Segment,
    type: "move" | "resize-left" | "resize-right",
    lane: number
  ) => void;
  onPointerMoveSeg: (e: React.PointerEvent) => void;
  onPointerUpSeg: (e: React.PointerEvent) => void;
  onContextMenuSeg: (e: React.MouseEvent, seg: Segment) => void;
  onPlaySeg: (seg: Segment) => void;
}) {
  const isCompact = widthPx < 55;
  const isTiny = widthPx < 30;
  const isRegen = Boolean(seg.extra?.regenerated);

  const segTemp =
    typeof seg.temp === "number"
      ? seg.temp
      : seg.extra && typeof seg.extra.temp === "number"
      ? seg.extra.temp
      : undefined;
  const hasCustomTemp = segTemp !== undefined;
  const segVol =
    typeof seg.volume === "number"
      ? seg.volume
      : seg.extra && typeof seg.extra.volume === "number"
      ? seg.extra.volume
      : 100;
  const hasCustomVol = segVol !== 100;
  const hasCustomAudio = hasCustomTemp || hasCustomVol;

  const isDonor = Boolean(
    seg.voice && (seg.voice.startsWith("donor:") || seg.voice.startsWith("clone:"))
  );
  const hasCustomVoice = Boolean(seg.voice && seg.voice.trim() !== "");

  let borderStyleClass = "border border-white/20";
  let shadowStyleClass = "";

  if (hasCustomVoice && hasCustomAudio) {
    borderStyleClass = "border-2 border-purple-400 border-t-[3px] border-t-amber-400";
    shadowStyleClass =
      "shadow-[inset_0_3px_6px_rgba(245,158,11,0.5),inset_0_0_8px_rgba(168,85,247,0.35)]";
  } else if (hasCustomVoice) {
    borderStyleClass = "border-2 border-purple-400";
    shadowStyleClass = "shadow-[inset_0_0_8px_rgba(168,85,247,0.45)]";
  } else if (hasCustomAudio) {
    borderStyleClass = "border-2 border-amber-400";
    shadowStyleClass = "shadow-[inset_0_0_8px_rgba(245,158,11,0.45)]";
  } else if (isRegen) {
    borderStyleClass = "border-t-[3px] border-t-emerald-400";
    shadowStyleClass = "shadow-[inset_0_3px_8px_rgba(52,211,153,0.35)]";
  }

  if (isRegen && (hasCustomVoice || hasCustomAudio)) {
    borderStyleClass += " border-b-[3px] border-b-emerald-400";
  }

  const tooltipParts: string[] = [`Фраза #${phraseNum}`];
  if (seg.speaker != null) tooltipParts.push(`Спикер: ${seg.speaker}`);
  if (isDonor && donorNum != null) {
    tooltipParts.push(`🧬 Донор: #${donorNum}`);
  } else if (hasCustomVoice) {
    tooltipParts.push(`🎙️ Голос: ${seg.voice}`);
  }
  if (hasCustomTemp) {
    tooltipParts.push(`🔥 Температура: ${segTemp}`);
  }
  if (hasCustomVol) {
    tooltipParts.push(`🔊 Громкость: ${segVol}%`);
  }
  if (isRegen) {
    tooltipParts.push(`✨ Перегенерирована`);
  }
  if (seg.tgt_text) {
    tooltipParts.push(`«${seg.tgt_text}»`);
  }
  const blockTitle = tooltipParts.join(" | ");

  return (
    <div
      data-seg-block="true"
      data-timeline-seg={seg.id}
      style={{ left: `${leftPx}px`, width: `${widthPx}px`, top: `${topPx}px` }}
      onPointerDown={(e) => onPointerDownSeg(e, seg, "move", lane)}
      onPointerMove={onPointerMoveSeg}
      onPointerUp={onPointerUpSeg}
      onContextMenu={(e) => onContextMenuSeg(e, seg)}
      title={blockTitle}
      className={`group/seg absolute h-[36px] rounded-md flex items-center justify-between text-[11px] cursor-grab active:cursor-grabbing overflow-hidden ${spkClass} ${borderStyleClass} ${shadowStyleClass} ${
        isActive ? "ring-2 ring-[var(--color-accent)] brightness-125 z-10" : ""
      }`}
    >
      <div
        onPointerDown={(e) => onPointerDownSeg(e, seg, "resize-left", lane)}
        className="w-1.5 h-full hover:w-2.5 bg-white/10 hover:bg-[var(--color-accent)] cursor-col-resize shrink-0 z-10"
        title="Изменить начало (Drag to Trim)"
      />

      <div className="flex items-center gap-1 min-w-0 flex-1 px-1 overflow-hidden pointer-events-none">
        {!isTiny && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onPlaySeg(seg);
            }}
            title="Прослушать фразу"
            className="p-1 rounded bg-[var(--color-accent)] text-[var(--color-on-accent)] shrink-0 hover:scale-105 pointer-events-auto"
          >
            <Play size={9} fill="currentColor" />
          </button>
        )}
        {seg.speaker != null && (
          <span
            title={`Спикер: ${seg.speaker}`}
            className={`mono px-1 py-0.5 rounded bg-black/50 text-white font-bold shrink-0 shadow-sm ${
              isCompact ? "text-[8px] px-0.5" : "text-[8.5px]"
            }`}
          >
            {isCompact ? `S${seg.speaker}` : `SPK ${seg.speaker}`}
          </span>
        )}
        {!seg.dirty && Boolean(seg.ckpt) && (
          <span
            title="Озвучено"
            className={`mono rounded bg-emerald-950/90 text-emerald-300 border border-emerald-500/50 font-bold shrink-0 shadow-sm flex items-center justify-center ${
              isCompact ? "p-0.5" : "px-1 py-0.5"
            }`}
          >
            <Check size={8} strokeWidth={3} className="text-emerald-400" />
          </span>
        )}
        {isDonor && (
          <span
            title={`Донорский голос: #${donorNum ?? ""}`}
            className="mono text-[8px] px-1 py-0.2 rounded bg-purple-950/90 text-purple-200 border border-purple-400/60 font-bold shrink-0 shadow-sm"
          >
            🧬{donorNum ? `#${donorNum}` : ""}
          </span>
        )}
        {hasCustomTemp && (
          <span
            title={`Температура / экспрессия: ${segTemp}`}
            className="mono text-[8px] px-1 py-0.2 rounded bg-amber-950/90 text-amber-200 border border-amber-400/60 font-bold shrink-0 shadow-sm"
          >
            🔥{segTemp}
          </span>
        )}
        {hasCustomVol && (
          <span
            title={`Громкость фразы: ${segVol}%`}
            className={`mono text-[8px] px-1 py-0.2 rounded font-bold shrink-0 shadow-sm ${
              segVol < 100
                ? "bg-amber-950/90 text-amber-300 border border-amber-500/50"
                : "bg-emerald-950/90 text-emerald-300 border border-emerald-500/50"
            }`}
          >
            {segVol}%
          </span>
        )}
        {!isTiny && (
          <span className="font-medium truncate text-[11px] flex-1 leading-snug text-white drop-shadow-sm">
            {seg.tgt_text || seg.src_text}
          </span>
        )}
      </div>

      <div
        onPointerDown={(e) => onPointerDownSeg(e, seg, "resize-right", lane)}
        className="w-1.5 h-full hover:w-2.5 bg-white/10 hover:bg-[var(--color-accent)] cursor-col-resize shrink-0 z-10"
        title="Изменить конец (Drag to Trim)"
      />
    </div>
  );
});
