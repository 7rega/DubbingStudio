// PreviewCanvas — the editing heart with Pure HTML5 Video & Unified WYSIWYG Subtitle Overlay:
// 1. Аппаратный видеоплеер (<video>) работает непрерывно (и на плее, и на паузе, и при скраббинге) с 60 FPS
//    и нулевыми задержками.
// 2. Единый оверлей субтитров (DOM Overlay) со всеми 26 пресетами, пословным караоке и динамическим блюром
//    отображается в любом состоянии плеера (0% мерцания, 100% стабильность шрифтов).
// 3. На паузе поверх субтитров отображаются направляющая линия высоты и рамки масок блюра/титров (Konva).
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { Stage, Layer, Rect, Line, Transformer } from "react-konva";
import type Konva from "konva";
import { api, type Project, type SubStyle } from "../lib/api";
import { useStore } from "../store";
import { usePlaybackStore } from "../lib/playbackStore";
import { stripHiggsTags } from "./HiggsTagMenu";
import { useVideoLifecycle, type SeekRequest } from "../hooks/useVideoLifecycle";

type Lane = "subs" | "blur" | "titles";
type Props = {
  pid: string;
  project: Project;
  scrub?: number;
  rendered: boolean;
  lane: Lane;
  playing?: boolean;
  vol?: number;
  audioMuted?: boolean;
  playbackRate?: number;
  seekRequest?: SeekRequest | null;
  onTimeUpdate?: (currentTime: number) => void;
  onSeeked?: (currentTime: number, seekId?: number | null) => void;
  onEnded?: () => void;
  onMediaError?: () => void;
  onChanged: (fresh: Project) => void;
};

// Каталог 26 пресетов субтитров (синхронизирован с backend dub-captions / look.rs)
const PRESET_LOOKS: Record<
  string,
  {
    font: string;
    color: string;
    plate: "box" | "pill" | "rounded" | "card" | "glow" | "blob" | "soft" | "none";
    plate_c: string;
    accent?: string;
    bold?: boolean;
    uppercase?: boolean;
    reveal?: "highlight" | "pop" | "karaoke" | "word" | "whole";
  }
> = {
  clean: { font: "Montserrat", color: "#FFFFFF", plate: "pill", plate_c: "#1A1A1A", reveal: "whole" },
  minimal: { font: "Roboto", color: "#FFFFFF", plate: "rounded", plate_c: "#181818", reveal: "whole" },
  boxed: { font: "Montserrat", color: "#FFFFFF", plate: "box", plate_c: "#101010", reveal: "whole" },
  headline: { font: "Oswald", color: "#FFFFFF", plate: "box", plate_c: "#0C0C0C", uppercase: true, reveal: "whole" },
  serif: { font: "Playfair Display", color: "#FFFFFF", plate: "card", plate_c: "#16110D", reveal: "whole" },
  card: { font: "Montserrat", color: "#FFFFFF", plate: "card", plate_c: "#16110D", reveal: "whole" },
  hormozi: { font: "Russo One", color: "#FFFFFF", plate: "box", plate_c: "#0C0C0C", accent: "#FFD400", bold: true, uppercase: true, reveal: "highlight" },
  hormozi_green: { font: "Russo One", color: "#FFFFFF", plate: "box", plate_c: "#0C0C0C", accent: "#28E0A8", bold: true, uppercase: true, reveal: "highlight" },
  mrbeast: { font: "Russo One", color: "#FFFFFF", plate: "box", plate_c: "#0C0C0C", accent: "#FFE000", bold: true, uppercase: true, reveal: "highlight" },
  impact: { font: "Russo One", color: "#FFFFFF", plate: "box", plate_c: "#101010", accent: "#FF3B30", bold: true, uppercase: true, reveal: "highlight" },
  pop: { font: "Oswald", color: "#FFFFFF", plate: "pill", plate_c: "#141414", accent: "#FFE000", bold: true, uppercase: true, reveal: "pop" },
  karaoke: { font: "Oswald", color: "#FFFFFF", plate: "pill", plate_c: "#181818", accent: "#28E0A8", bold: true, reveal: "karaoke" },
  karaoke_gold: { font: "Montserrat", color: "#FFFFFF", plate: "box", plate_c: "#101010", accent: "#FFD400", bold: true, reveal: "karaoke" },
  karaoke_neon: { font: "Montserrat", color: "#FFFFFF", plate: "glow", plate_c: "#0A0A14", accent: "#00E5FF", bold: true, reveal: "karaoke" },
  bubble: { font: "Caveat", color: "#201018", plate: "blob", plate_c: "#FF5DA2", bold: true, reveal: "whole" },
  bubble_pop: { font: "Pacifico", color: "#201018", plate: "blob", plate_c: "#FFC857", accent: "#FFC857", reveal: "pop" },
  candy: { font: "Pacifico", color: "#2A0E1E", plate: "pill", plate_c: "#FF6FB5", accent: "#00E5FF", reveal: "word" },
  neon: { font: "Montserrat", color: "#00E5FF", plate: "glow", plate_c: "#0A0A14", accent: "#00E5FF", bold: true, reveal: "whole" },
  neon_pink: { font: "Oswald", color: "#FF54C8", plate: "glow", plate_c: "#100A14", accent: "#FF54C8", bold: true, reveal: "whole" },
  cyber: { font: "Oswald", color: "#7DF9FF", plate: "glow", plate_c: "#07101A", accent: "#00E5FF", bold: true, reveal: "word" },
  fresh: { font: "Montserrat", color: "#FFFFFF", plate: "none", plate_c: "transparent", reveal: "whole" },
  fresh_bold: { font: "Russo One", color: "#FFFFFF", plate: "none", plate_c: "transparent", accent: "#FFE000", bold: true, reveal: "pop" },
  fresh_pop: { font: "Montserrat", color: "#FFFFFF", plate: "none", plate_c: "transparent", accent: "#FFE000", bold: true, reveal: "pop" },
  fresh_karaoke: { font: "Oswald", color: "#FFFFFF", plate: "none", plate_c: "transparent", accent: "#FFD400", bold: true, reveal: "karaoke" },
  fresh_hormozi: { font: "Russo One", color: "#FFFFFF", plate: "none", plate_c: "transparent", accent: "#FFD400", bold: true, uppercase: true, reveal: "highlight" },
  fresh_soft: { font: "Montserrat", color: "#FFFFFF", plate: "soft", plate_c: "transparent", reveal: "whole" },
};

// Пер-шрифтовой визуальный множитель размера (синхронизирован с backend dub-captions / look.rs _FONT_SCALE)
const FONT_SCALE: Record<string, number> = {
  Montserrat: 1.0,
  Oswald: 1.06,
  Roboto: 1.0,
  "Russo One": 0.92,
  Pacifico: 1.42,
  "Playfair Display": 1.06,
  Caveat: 1.55,
  "Noto Sans": 1.0,
  "Fira Sans": 1.0,
  Rubik: 1.02,
  Comfortaa: 1.15,
  "Exo 2": 1.04,
  Philosopher: 1.06,
  Prata: 1.06,
  "Yeseva One": 1.08,
  Pangolin: 1.25,
  "Marck Script": 1.45,
};

interface WordTiming {
  word: string;
  start: number;
  end: number;
}

interface PreviewPage {
  words: WordTiming[];
  start: number;
  end: number;
  lineCount: number;
}

const getWordsWithTimings = (seg: Project["segments"][number], customText?: string): WordTiming[] => {
  const rawText = stripHiggsTags(customText ?? seg.tgt_text ?? seg.src_text ?? "");
  if (!rawText) return [];
  const tokens = rawText.split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return [];

  const extraWords = (seg as unknown as { extra?: { words?: Array<{ word: string; start: number; end: number }> } }).extra?.words;
  if (!customText && extraWords && extraWords.length === tokens.length) {
    return tokens.map((w, i) => ({
      word: w,
      start: extraWords[i].start,
      end: extraWords[i].end,
    }));
  }

  const segDur = Math.max(0.1, seg.end - seg.start);
  const totalChars = tokens.reduce((sum, t) => sum + t.length, 0) || 1;
  let curTime = seg.start;
  return tokens.map((w) => {
    const wDur = (w.length / totalChars) * segDur;
    const st = curTime;
    const en = curTime + wDur;
    curTime = en;
    return { word: w, start: st, end: en };
  });
};

/**
 * Раскладка субтитров на экраны (страницы) в точности по pages::plan (Netflix Timed Text):
 * до 42 символов в строке, до 2 строк на экран, максимум 7.0 с на экран.
 */
function planPages(
  words: WordTiming[],
  segStart: number,
  segEnd: number,
  maxChars = 42,
  maxLines = 2
): PreviewPage[] {
  if (words.length === 0) return [];

  // 1. Жадный перенос по числу символов в строке (wrap_chars)
  const lines: WordTiming[][] = [];
  let curLine: WordTiming[] = [];
  let curLen = 0;

  for (const w of words) {
    const wLen = w.word.length;
    if (curLen + wLen + (curLine.length > 0 ? 1 : 0) <= maxChars || curLine.length === 0) {
      curLine.push(w);
      curLen += wLen + (curLine.length > 1 ? 1 : 0);
    } else {
      lines.push(curLine);
      curLine = [w];
      curLen = wLen;
    }
  }
  if (curLine.length > 0) {
    lines.push(curLine);
  }

  // 2. Группировка строк по экранам (до maxLines строк на экран)
  const perPage = Math.max(1, maxLines);
  const rawPages: { words: WordTiming[]; lineCount: number }[] = [];
  for (let i = 0; i < lines.length; i += perPage) {
    const pageLines = lines.slice(i, i + perPage);
    rawPages.push({ words: pageLines.flat(), lineCount: pageLines.length });
  }

  // 3. Вычисление временных границ каждого экрана
  const count = rawPages.length;
  const per = (segEnd - segStart) / count;
  const initialPages: PreviewPage[] = rawPages.map((p, idx) => {
    const pageStart = idx === 0 ? segStart : (p.words[0]?.start ?? (segStart + idx * per));
    const pageEnd = idx === count - 1 ? segEnd : (rawPages[idx + 1]?.words[0]?.start ?? (segStart + (idx + 1) * per));
    return {
      words: p.words,
      start: pageStart,
      end: Math.max(pageStart, pageEnd),
      lineCount: p.lineCount,
    };
  });

  // 4. Дробление слишком длинных экранов (> 7 с) ближе к середине
  const MAX_EVENT_SECS = 7.0;
  const MIN_EVENT_SECS = 5.0 / 6.0;
  const result: PreviewPage[] = [];

  function splitLong(p: PreviewPage) {
    if (p.end - p.start <= MAX_EVENT_SECS || p.words.length < 2) {
      result.push(p);
      return;
    }
    const mid = (p.start + p.end) / 2;
    let bestK = -1;
    let minDiff = Infinity;
    for (let k = 1; k < p.words.length; k++) {
      const splitTime = p.words[k].start;
      if (splitTime - p.start >= MIN_EVENT_SECS && p.end - splitTime >= MIN_EVENT_SECS) {
        const diff = Math.abs(splitTime - mid);
        if (diff < minDiff) {
          minDiff = diff;
          bestK = k;
        }
      }
    }
    if (bestK === -1) {
      result.push(p);
      return;
    }
    const leftWords = p.words.slice(0, bestK);
    const rightWords = p.words.slice(bestK);
    const splitTime = p.words[bestK].start;
    splitLong({
      words: leftWords,
      start: p.start,
      end: splitTime,
      lineCount: Math.min(2, Math.ceil(leftWords.length / 5)),
    });
    splitLong({
      words: rightWords,
      start: splitTime,
      end: p.end,
      lineCount: Math.min(2, Math.ceil(rightWords.length / 5)),
    });
  }

  for (const page of initialPages) {
    splitLong(page);
  }

  return result;
}

export default function PreviewCanvas({
  pid,
  project,
  scrub: scrubProp,
  rendered,
  lane,
  playing = false,
  vol = 1,
  audioMuted = true,
  seekRequest = null,
  onTimeUpdate,
  onSeeked,
  onEnded,
  onMediaError,
  onChanged,
}: Props) {
  const bump = useStore((s) => s.bump);
  const sel = useStore((s) => s.selBlur);
  const setSel = useStore((s) => s.setSelBlur);
  const selT = useStore((s) => s.selTitle);
  const setSelT = useStore((s) => s.setSelTitle);
  const wrap = useRef<HTMLDivElement>(null);
  const trRef = useRef<Konva.Transformer>(null);
  const boxRefs = useRef<Record<number, Konva.Rect>>({});
  const titleRefs = useRef<Record<number, Konva.Rect>>({});
  const [disp, setDisp] = useState({ w: 0, h: 0 });
  const [guide, setGuide] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);

  const vw = project.meta.width || 1, vh = project.meta.height || 1;
  const sx = disp.w / vw, sy = disp.h / vh;
  // One real media resource: edits/rev must not recreate or seek the decoder.
  const previewSrc = rendered ? api.outputUrl(pid) : api.sourceVideoUrl(pid);
  const [initialRequestedTime] = useState<number>(() => scrubProp ?? usePlaybackStore.getState().scrub);
  const requestedTime = scrubProp ?? initialRequestedTime;

  const { videoRef, mediaReady, error: mediaError, retry } = useVideoLifecycle({
    src: previewSrc,
    playing,
    requestedTime,
    seekRequest,
    muted: audioMuted,
    volume: vol,
    onClock: onTimeUpdate,
    onSeeked,
    onEnded,
    onError: onMediaError,
  });

  useEffect(() => {
    const el = wrap.current; if (!el) return;
    const measure = () => {
      const cw = el.clientWidth, ch = el.clientHeight;
      if (cw <= 0 || ch <= 0) return;
      const fitScale = Math.min(cw / vw, ch / vh);
      const nw = Math.round(vw * fitScale);
      const nh = Math.round(vh * fitScale);
      setDisp((prev) => (prev.w === nw && prev.h === nh ? prev : { w: nw, h: nh }));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);

    const onResize = () => {
      measure();
      requestAnimationFrame(measure);
      setTimeout(measure, 50);
      setTimeout(measure, 150);
      setTimeout(measure, 300);
    };

    window.addEventListener("resize", onResize);
    document.addEventListener("fullscreenchange", onResize);

    return () => {
      ro.disconnect();
      window.removeEventListener("resize", onResize);
      document.removeEventListener("fullscreenchange", onResize);
    };
  }, [vw, vh]);

  useEffect(() => {
    let node: Konva.Rect | null = null;
    if (lane === "blur" && sel != null) {
      const hidden = (project.captions.blur_boxes || [])[sel]?.hidden;
      if (!hidden) node = boxRefs.current[sel] ?? null;
    } else if (lane === "titles" && selT != null) {
      node = titleRefs.current[selT] ?? null;
    }
    if (node && node.getLayer() && trRef.current) {
      trRef.current.nodes([node]); trRef.current.getLayer()?.batchDraw();
    } else trRef.current?.nodes([]);
  }, [sel, selT, lane, disp, project]);

  async function patch(edit: Record<string, unknown>) {
    setBusy(true);
    try { const fresh = await api.patch(pid, edit); onChanged(fresh); bump(); } finally { setBusy(false); }
  }

  const blurs = project.captions.blur_boxes || [];
  const titles = project.captions.titles || [];
  const subY = project.captions.sub_y != null && project.captions.sub_y > 0
    ? project.captions.sub_y
    : (project.captions.sub_style?.shadow_dir != null ? vh - 100 : Math.round(vh * 0.84));
  const ss: Partial<SubStyle> = project.captions.sub_style || {};
  const rawPresetName = String((project.captions.preset as { name?: string })?.name || "").trim();
  const isOriginalPreset = !rawPresetName || rawPresetName === "original" || rawPresetName === "match";
  const preset = !isOriginalPreset && PRESET_LOOKS[rawPresetName] ? PRESET_LOOKS[rawPresetName] : null;

  const centerGuide = (nx: number, wPx: number) =>
    setGuide(Math.abs(nx + wPx / 2 - disp.w / 2) < 8 ? disp.w / 2 : null);

  const readRect = (n: Konva.Node): { x: number; y: number; w: number; h: number } | null => {
    if (!sx || !sy) { n.scaleX(1); n.scaleY(1); return null; }
    const w = Math.round((n.width() * n.scaleX()) / sx);
    const h = Math.round((n.height() * n.scaleY()) / sy);
    n.scaleX(1); n.scaleY(1);
    return { x: Math.round(n.x() / sx), y: Math.round(n.y() / sy), w, h };
  };

  return (
    <div ref={wrap} className="fs-canvas-wrap relative w-full h-full min-h-0 overflow-hidden grid place-items-center bg-black/40 rounded-xl">
      <div className="relative overflow-hidden rounded-lg" style={{ width: disp.w, height: disp.h }}>
        <>
          <video ref={videoRef} playsInline muted={audioMuted} preload="auto" className="absolute inset-0 w-full h-full rounded-lg object-contain bg-black" />
          {!mediaReady && (
            <div className="absolute inset-0 z-30 grid place-items-center bg-black/80 pointer-events-none">
              <span className="text-xs text-white/70">{mediaError ? "Видео не загрузилось" : "Загрузка видео…"}</span>
            </div>
          )}
          {mediaError && (
            <button type="button" className="absolute z-40 bottom-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded bg-white/10 text-xs text-white" onClick={retry}>Повторить</button>
          )}
          {!rendered && disp.w > 0 && (
            <PreviewDomOverlay
              project={project}
              scrubProp={scrubProp}
              disp={disp}
              vw={vw}
              vh={vh}
              sx={sx}
              sy={sy}
              subY={subY}
              ss={ss}
              isOriginalPreset={isOriginalPreset}
              preset={preset}
            />
          )}
          {disp.w > 0 && (
            <div className={playing ? "hidden" : "absolute inset-0 z-20"}>
              <PreviewKonvaStage
                disp={disp}
                vw={vw}
                vh={vh}
                sx={sx}
                sy={sy}
                subY={subY}
                lane={lane}
                playing={playing}
                scrubProp={scrubProp}
                blurs={blurs}
                titles={titles}
                sel={sel}
                setSel={setSel}
                selT={selT}
                setSelT={setSelT}
                guide={guide}
                setGuide={setGuide}
                centerGuide={centerGuide}
                readRect={readRect}
                patch={patch}
                trRef={trRef}
                boxRefs={boxRefs}
                titleRefs={titleRefs}
              />
            </div>
          )}
        </>
        {busy && (
          <div className="absolute top-2 right-2 text-[11px] text-[var(--color-accent-2)] bg-black/60 px-2 py-0.5 rounded">
            updating…
          </div>
        )}
      </div>
    </div>
  );
}

const PreviewDomOverlay = memo(function PreviewDomOverlay({
  project,
  scrubProp,
  disp,
  vw,
  vh,
  sx,
  sy,
  subY,
  ss,
  isOriginalPreset,
  preset,
}: {
  project: Project;
  scrubProp?: number;
  disp: { w: number; h: number };
  vw: number;
  vh: number;
  sx: number;
  sy: number;
  subY: number;
  ss: Partial<SubStyle>;
  isOriginalPreset: boolean;
  preset: (typeof PRESET_LOOKS)[string] | null;
}) {
  const storeScrub = usePlaybackStore((s) => s.scrub);
  const scrub = scrubProp ?? storeScrub;

  const subsBurnOn = project.subs.burn !== false;
  const subsMode = project.subs.mode || "translate";
  const segments = project.segments || [];

  const activeRawSeg = useMemo(() => {
    const n = segments.length;
    if (n === 0) return undefined;
    let lo = 0;
    let hi = n - 1;
    let cand = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (segments[mid].start <= scrub) {
        cand = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (cand >= 0) {
      const c = segments[cand];
      if (!c.hidden && scrub >= c.start && scrub <= c.end) return c;
      for (let i = cand - 1; i >= Math.max(0, cand - 8); i--) {
        const prev = segments[i];
        if (!prev.hidden && scrub >= prev.start && scrub <= prev.end) return prev;
      }
    }
    return segments.find((s) => !s.hidden && scrub >= s.start && scrub <= s.end);
  }, [segments, scrub]);

  const activeSegText = useMemo(() => {
    if (!subsBurnOn || subsMode === "none" || !activeRawSeg) return null;
    if (subsMode === "transcribe") return stripHiggsTags(activeRawSeg.src_text || "");
    return stripHiggsTags(activeRawSeg.tgt_text || activeRawSeg.src_text || "");
  }, [subsBurnOn, subsMode, activeRawSeg]);

  const activeTitles = (project.captions.titles || []).filter((ti) => scrub >= ti.start && scrub <= ti.end);
  const activeBlurs = project.render.blur
    ? (project.captions.blur_boxes || []).filter((b) => !b.hidden && scrub >= Math.max(0, b.t0 - 0.6) && scrub <= b.t1 + 0.4)
    : [];

  const effectiveFont = preset?.font || ss.font || "Montserrat";
  const effectiveColor = preset?.color || ss.color || "#FFFFFF";
  const effectiveBold = preset ? (preset.bold ?? false) : (ss.bold ?? true);
  const effectiveUppercase = Boolean(preset?.uppercase || ss.uppercase);
  const hasPlate = preset ? preset.plate !== "none" : !!ss.plate;
  const plateColor = preset?.plate_c || ss.plate_color || "rgba(0,0,0,0.75)";
  const plateType = preset?.plate || (ss.plate ? "box" : "none");

  const explicitSize = ss.size_px && ss.size_px > 0 ? ss.size_px : null;
  const baseFs = explicitSize ? Math.max(16, Math.min(explicitSize, Math.round(vh / 5))) : Math.max(34, Math.round(vh / 22.0));
  const fontMultiplier = FONT_SCALE[effectiveFont] || 1.0;
  const fsFont = Math.max(14, Math.round(baseFs * fontMultiplier));
  const subFontSize = Math.max(10, Math.round(fsFont * sy));

  const padX = Math.max(6, Math.round(subFontSize * 0.55));
  const padY = Math.max(2, Math.round(subFontSize * 0.30));

  const activePages = useMemo(() => {
    if (!activeSegText || !activeRawSeg) return [];
    return planPages(getWordsWithTimings(activeRawSeg, activeSegText), activeRawSeg.start, activeRawSeg.end);
  }, [activeRawSeg, activeSegText]);
  const activePage = activePages.find((p, i) => scrub >= p.start && (scrub < p.end || i === activePages.length - 1)) || activePages[0];

  const lineCount = activePage ? activePage.lineCount : 1;
  const autoBlurH = Math.max(subFontSize * 1.85, lineCount * subFontSize * 1.35 + 12 * sy);

  const shouldRenderAutoSubBlur = project.render.blur && isOriginalPreset && !!activeSegText;
  const blurAlpha =
    (project.render as { blur_alpha?: number }).blur_alpha ??
    (project.render.extra?.blur_alpha as number | undefined) ??
    0.55;
  const blurSigma = project.render.blur_sigma || 60;

  const outlineWidth = (() => {
    const isFreshOrNone = plateType === "none" || plateType === "soft";
    if (isFreshOrNone) return Math.max(1.6, subFontSize * 0.08);
    return Math.max(1.2, (ss.outline_w ?? 2) * sy * 0.85);
  })();
  const outlineColor = ss.outline || "#000000";

  const strokeCSS: React.CSSProperties = plateType === "glow" ? {} : {
    WebkitTextStroke: `${outlineWidth}px ${outlineColor}`,
    paintOrder: "stroke fill",
  };

  const textShadowCSS = (() => {
    if (plateType === "glow" && (preset?.accent || effectiveColor)) {
      const acc = preset?.accent || effectiveColor;
      return `0 0 8px ${acc}, 0 0 18px ${acc}, 0 0 30px ${acc}`;
    }
    const isFreshOrNone = plateType === "none" || plateType === "soft";
    if (isFreshOrNone || ss.shadow_dir != null) {
      const sd = isFreshOrNone ? Math.max(1.2, subFontSize * 0.05) : Math.max(2, 2.5 * sy);
      return `${sd}px ${sd}px 3px rgba(0,0,0,0.85)`;
    }
    return undefined;
  })();

  const plateBorderRadius = (() => {
    if (plateType === "pill") return "9999px";
    if (plateType === "rounded" || plateType === "card") return `${Math.round(subFontSize * 0.35)}px`;
    if (plateType === "box") return `${Math.max(2, Math.round(subFontSize * 0.08))}px`;
    if (plateType === "blob") return `${Math.round(subFontSize * 0.45)}px`;
    if (plateType === "glow") return `${Math.round(subFontSize * 0.25)}px`;
    if (plateType === "soft") return `${Math.round(subFontSize * 0.30)}px`;
    return `${Math.max(2, Math.round(subFontSize * 0.1))}px`;
  })();

  return (
    <div className="absolute inset-0 pointer-events-none overflow-hidden z-10">
      {shouldRenderAutoSubBlur && (
        <div
          style={{
            position: "absolute",
            left: `${disp.w * 0.05}px`,
            top: `${Math.max(0, subY * sy - autoBlurH * 0.5)}px`,
            width: `${disp.w * 0.9}px`,
            height: `${autoBlurH}px`,
            backdropFilter: `blur(${Math.max(4, blurSigma * 0.35 * sy)}px) brightness(${Math.max(0.2, 1.0 - blurAlpha * 0.45)})`,
            backgroundColor: `rgba(0, 0, 0, ${blurAlpha})`,
            borderRadius: `${8 * sy}px`,
            boxShadow: blurAlpha > 0.1 ? `0 4px 20px rgba(0,0,0,${blurAlpha * 0.8})` : undefined,
          }}
        />
      )}
      {activeBlurs.map((b, i) => {
        const bx0 = Math.max(0, b.x - 2);
        const by0 = Math.max(0, b.y - 2);
        const bw = Math.min(vw - bx0, b.w + 4);
        const bh = Math.min(vh - by0, b.h + 4);
        return (
          <div key={`live-blur-${i}`} style={{ position: "absolute", left: `${bx0 * sx}px`, top: `${by0 * sy}px`, width: `${bw * sx}px`, height: `${bh * sy}px`, backgroundColor: b.fill || "rgba(0,0,0,0.40)", backdropFilter: b.fill ? undefined : `blur(${Math.max(8, blurSigma * 0.35 * sy)}px)`, borderRadius: `${3 * sx}px` }} />
        );
      })}
      {activeTitles.map((ti, i) => {
        const [bx, by, bw, bh] = (ti.bbox || [0, 0, vw, 60]) as number[];
        const tiFnt = ti.font || effectiveFont;
        const tiScale = FONT_SCALE[tiFnt] || 1.0;
        const tSize = (ti.size_px || Math.round(vh / 18)) * tiScale * sy;
        return (
          <div key={`live-title-${i}`} style={{ position: "absolute", left: `${bx * sx}px`, top: `${by * sy}px`, width: `${bw * sx}px`, height: `${bh * sy}px`, display: "flex", alignItems: "center", justifyContent: ti.align === "left" ? "flex-start" : ti.align === "right" ? "flex-end" : "center", textAlign: (ti.align || "center") as React.CSSProperties["textAlign"], fontSize: `${tSize}px`, fontFamily: `"${tiFnt}", "Montserrat", sans-serif`, fontWeight: ti.bold ? "bold" : "normal", fontStyle: ti.italic ? "italic" : "normal", textTransform: ti.uppercase ? "uppercase" : "none", color: ti.color || "#FFFFFF", textShadow: ti.outline ? `0 0 ${Math.max(1, (ti.outline_w || 2) * sy)}px ${ti.outline}` : undefined, lineHeight: 1.15, padding: `0 ${4 * sx}px` }}>
            {ti.tgt || ti.text}
          </div>
        );
      })}
      {activePage && activePage.words.length > 0 && (() => {
        const revealType = preset?.reveal || "whole";
        const accentColor = preset?.accent || (
          revealType === "highlight" ? "#FFD400" :
          revealType === "pop" ? "#FFE000" :
          revealType === "karaoke" ? "#28E0A8" :
          revealType === "word" ? "#00E5FF" :
          "#FFD400"
        );
        return (
          <div style={{ position: "absolute", left: 0, top: `${subY * sy}px`, transform: "translateY(-50%)", width: `${disp.w}px`, display: "flex", justifyContent: "center", alignItems: "center", textAlign: (ss.align || "center") as React.CSSProperties["textAlign"], fontSize: `${subFontSize}px`, fontFamily: `"${effectiveFont}", "Montserrat", sans-serif`, fontWeight: effectiveBold ? 800 : 700, fontStyle: ss.italic ? "italic" : "normal", textTransform: effectiveUppercase ? "uppercase" : "none", color: effectiveColor, letterSpacing: "-0.015em", lineHeight: 1.15, padding: `0 ${16 * sx}px` }}>
            <span style={{ backgroundColor: hasPlate ? plateColor : undefined, padding: hasPlate ? `${padY}px ${padX}px` : undefined, borderRadius: hasPlate ? plateBorderRadius : undefined, boxDecorationBreak: "clone", WebkitBoxDecorationBreak: "clone", display: "inline-flex", flexWrap: "wrap", justifyContent: "center", alignItems: "center", maxWidth: "92%", backdropFilter: hasPlate && plateType === "soft" ? "blur(8px)" : undefined, boxShadow: hasPlate && plateType === "glow" && (preset?.accent || effectiveColor) ? `0 0 15px ${preset?.accent || effectiveColor}, 0 0 30px ${preset?.accent || effectiveColor}` : hasPlate && plateColor !== "transparent" ? "0 2px 10px rgba(0,0,0,0.35)" : undefined }}>
              {activePage.words.map((w, idx) => {
                const nextW = idx < activePage.words.length - 1 ? activePage.words[idx + 1] : null;
                const isCurrent = scrub >= w.start && (
                  nextW != null ? scrub < nextW.start : scrub <= activePage.end
                );
                const isPast = scrub >= (nextW != null ? nextW.start : activePage.end);
                const isFuture = scrub < w.start;
                let wordColor = effectiveColor;
                let wordTransform = "none";
                let wordOpacity = 1;
                let wordTextShadow = textShadowCSS;
                if (revealType === "highlight") {
                  if (isCurrent) { wordColor = accentColor; wordTransform = "scale(1.08)"; wordTextShadow = `0 0 14px ${accentColor}, ${textShadowCSS || ""}`; }
                } else if (revealType === "pop") {
                  if (isCurrent) { wordColor = accentColor; wordTransform = "scale(1.10)"; }
                } else if (revealType === "karaoke") {
                  if (isCurrent || isPast) wordColor = accentColor; else wordOpacity = 0.6;
                } else if (revealType === "word") {
                  if (isFuture) wordOpacity = 0; else if (isCurrent) wordColor = accentColor;
                }
                return (
                  <span key={idx} style={{ display: "inline-block", color: wordColor, transform: wordTransform, opacity: wordOpacity, ...strokeCSS, textShadow: wordTextShadow, transition: "transform 0.08s ease-out, color 0.08s ease-out, opacity 0.08s ease-out", marginRight: idx < activePage.words.length - 1 ? "0.24em" : 0 }}>
                    {w.word}
                  </span>
                );
              })}
            </span>
          </div>
        );
      })()}
    </div>
  );
});

const PreviewKonvaStage = memo(function PreviewKonvaStage({
  disp,
  vw,
  sx,
  sy,
  subY,
  lane,
  playing,
  scrubProp,
  blurs,
  titles,
  sel,
  setSel,
  selT,
  setSelT,
  guide,
  setGuide,
  centerGuide,
  readRect,
  patch,
  trRef,
  boxRefs,
  titleRefs,
}: {
  disp: { w: number; h: number };
  vw: number;
  vh: number;
  sx: number;
  sy: number;
  subY: number;
  lane: Lane;
  playing: boolean;
  scrubProp?: number;
  blurs: Project["captions"]["blur_boxes"];
  titles: Project["captions"]["titles"];
  sel: number | null;
  setSel: (i: number | null) => void;
  selT: number | null;
  setSelT: (i: number | null) => void;
  guide: number | null;
  setGuide: (v: number | null) => void;
  centerGuide: (nx: number, wPx: number) => void;
  readRect: (n: Konva.Node) => { x: number; y: number; w: number; h: number } | null;
  patch: (edit: Record<string, unknown>) => Promise<void>;
  trRef: React.RefObject<Konva.Transformer | null>;
  boxRefs: React.MutableRefObject<Record<number, Konva.Rect>>;
  titleRefs: React.MutableRefObject<Record<number, Konva.Rect>>;
}) {
  const storeScrub = usePlaybackStore((s) => (playing || lane === "subs" ? 0 : s.scrub));
  const scrub = scrubProp ?? storeScrub;

  return (
    <Stage
      width={disp.w}
      height={disp.h}
      onMouseDown={(e) => {
        if (e.target === e.target.getStage()) {
          setSel(null);
          setSelT(null);
        }
      }}
    >
      <Layer>
        {lane === "subs" && (
          <Rect
            x={0}
            y={subY * sy - 14}
            width={disp.w}
            height={28}
            fill="rgba(198,242,78,0.05)"
            stroke="rgba(198,242,78,0.32)"
            dash={[6, 4]}
            draggable
            dragBoundFunc={(p) => ({ x: 0, y: p.y })}
            onDragEnd={(e) => {
              if (!sy) return;
              patch({ op: "subpos", sub_y: Math.round((e.target.y() + 14) / sy) });
            }}
          />
        )}

        {guide != null && (
          <Line points={[guide, 0, guide, disp.h]} stroke="#c6f24e" strokeWidth={1} dash={[4, 4]} />
        )}

        {lane === "blur" &&
          blurs.map((b, i) => {
            if (b.hidden) return null;
            const inRange = scrub >= b.t0 && scrub <= b.t1;
            const active = sel === i;
            return (
              <Rect
                key={`blur-${i}`}
                ref={(n) => { if (n) boxRefs.current[i] = n; }}
                x={b.x * sx}
                y={b.y * sy}
                width={b.w * sx}
                height={b.h * sy}
                fill={b.fill || (active ? "rgba(198,242,78,0.18)" : "rgba(255,255,255,0.12)")}
                stroke={active ? "#c6f24e" : inRange ? "rgba(255,255,255,0.7)" : "rgba(255,255,255,0.25)"}
                strokeWidth={active ? 2 : 1}
                dash={inRange ? undefined : [4, 4]}
                draggable={active}
                onClick={() => setSel(i)}
                onTap={() => setSel(i)}
                onDragMove={(e) => centerGuide(e.target.x(), e.target.width() * e.target.scaleX())}
                onDragEnd={(e) => {
                  setGuide(null);
                  const r = readRect(e.target);
                  if (r) patch({ op: "blur_update", index: i, ...r });
                }}
                onTransformEnd={(e) => {
                  const r = readRect(e.target);
                  if (r) patch({ op: "blur_update", index: i, ...r });
                }}
              />
            );
          })}

        {lane === "titles" &&
          titles.map((ti, i) => {
            const inRange = scrub >= ti.start && scrub <= ti.end;
            const active = selT === i;
            const [bx, by, bw, bh] = (ti.bbox || [0, 0, vw, 60]) as number[];
            return (
              <Rect
                key={`title-${i}`}
                ref={(n) => { if (n) titleRefs.current[i] = n; }}
                x={bx * sx}
                y={by * sy}
                width={bw * sx}
                height={bh * sy}
                fill={active ? "rgba(198,242,78,0.15)" : inRange ? "rgba(255,255,255,0.08)" : "rgba(255,255,255,0.03)"}
                stroke={active ? "#c6f24e" : inRange ? "rgba(255,255,255,0.7)" : "rgba(255,255,255,0.25)"}
                strokeWidth={active ? 2 : 1}
                dash={inRange ? undefined : [4, 4]}
                draggable={active}
                onClick={() => setSelT(i)}
                onTap={() => setSelT(i)}
                onDragMove={(e) => centerGuide(e.target.x(), e.target.width() * e.target.scaleX())}
                onDragEnd={(e) => {
                  setGuide(null);
                  const r = readRect(e.target);
                  if (r) patch({ op: "title_update", index: i, bbox: [r.x, r.y, r.w, r.h] });
                }}
                onTransformEnd={(e) => {
                  const r = readRect(e.target);
                  if (r) patch({ op: "title_update", index: i, bbox: [r.x, r.y, r.w, r.h] });
                }}
              />
            );
          })}

        <Transformer
          ref={trRef}
          rotateEnabled={false}
          borderStroke="#c6f24e"
          anchorStroke="#c6f24e"
          anchorFill="#101014"
          anchorSize={8}
          borderDash={[3, 3]}
          boundBoxFunc={(_, b) => ({ ...b, width: Math.max(20, b.width), height: Math.max(12, b.height) })}
        />
      </Layer>
    </Stage>
  );
});
