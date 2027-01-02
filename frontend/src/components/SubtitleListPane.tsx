import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Eye,
  EyeOff,
  Headphones,
  Loader2,
  Music,
  Play,
  Plus,
  RotateCw,
  Save,
  Trash2,
  Upload,
  Users,
  X,
} from "lucide-react";
import type { Segment } from "../lib/api";
import { usePlaybackStore } from "../lib/playbackStore";
import { useHotkeysStore } from "../lib/hotkeys";
import { HiggsContextMenu, type HiggsContextMenuState } from "./HiggsTagMenu";

const HAS_FIELD_SIZING =
  typeof CSS !== "undefined" &&
  typeof CSS.supports === "function" &&
  CSS.supports("field-sizing", "content");

export function AutoGrowTextarea(
  props: React.TextareaHTMLAttributes<HTMLTextAreaElement> & {
    onSplit?: (el: HTMLTextAreaElement) => void;
  }
) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const [menuState, setMenuState] = useState<HiggsContextMenuState | null>(null);
  const lastMeasuredValueRef = useRef<unknown>(undefined);

  useLayoutEffect(() => {
    if (HAS_FIELD_SIZING) return;
    if (lastMeasuredValueRef.current === props.value) return;
    lastMeasuredValueRef.current = props.value;
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight + 2}px`;
  }, [props.value]);

  const handleContextMenu = (e: React.MouseEvent<HTMLTextAreaElement>) => {
    e.preventDefault();
    e.stopPropagation();
    const el = e.currentTarget;
    const pos = el.selectionStart ?? el.value.length;
    setMenuState({
      x: e.clientX,
      y: e.clientY,
      targetInput: el,
      cursorPos: pos,
      onInsert: (newText) => {
        if (props.onChange) {
          const nativeSetter = Object.getOwnPropertyDescriptor(
            window.HTMLTextAreaElement.prototype,
            "value"
          )?.set;
          if (nativeSetter) {
            nativeSetter.call(el, newText);
          } else {
            el.value = newText;
          }
          const event = new Event("input", { bubbles: true });
          el.dispatchEvent(event);
        }
      },
      onSplit: () => {
        if (props.onSplit) {
          props.onSplit(el);
        }
      },
    });
  };

  const { onSplit, ...textareaProps } = props;
  void onSplit;

  return (
    <>
      <textarea
        ref={ref}
        rows={1}
        {...textareaProps}
        style={{
          ...(HAS_FIELD_SIZING ? ({ fieldSizing: "content" } as React.CSSProperties) : {}),
          ...textareaProps.style,
        }}
        onContextMenu={(e) => {
          handleContextMenu(e);
          if (props.onContextMenu) props.onContextMenu(e);
        }}
      />
      {menuState && (
        <HiggsContextMenu state={menuState} onClose={() => setMenuState(null)} />
      )}
    </>
  );
}

interface SubtitleCardProps {
  seg: Segment;
  idx: number;
  totalSegs: number;
  on: boolean;
  isRegen: boolean;
  isSelected: boolean;
  isRegenerating: boolean;
  isSolo: boolean;
  isAnyRegen: boolean;
  speakers: string[];
  donorDisplayNum: string | number | null;
  fmtT: (s: number) => string;
  t: TFunction<"t">;
  onScrub: (start: number) => void;
  onMove: (segId: string, dir: "up" | "down") => void;
  onToggleSelect: (segId: string) => void;
  onVoiceMenu: (segId: string, rect: DOMRect) => void;
  onPlay: (seg: Segment) => void;
  onPlaySolo: (segId: string) => void;
  onRegen: (segId: string) => void;
  onKeep: (segId: string) => void;
  onHide: (segId: string) => void;
  onDel: (segId: string) => void;
  onPatchText: (segId: string, val: string) => void;
  onPersistText: (segId: string, val: string) => void;
  onSplitAtTextCursor: (seg: Segment, textarea: HTMLTextAreaElement) => void;
  onTimingBlur: (segId: string, field: "start" | "end", val: number) => void;
  onSpeakerChange: (segId: string, val: string) => void;
}

interface QcAsrBadWindow {
  start?: number;
  end?: number;
  lang?: string;
  prob?: number;
}

interface QcAsrDetail {
  code?: string;
  reason?: string;
  heard?: string;
  detected_lang?: string;
  lang_prob?: number;
  wer?: number;
  omission_rate?: number;
  extra_rate?: number;
  foreign_words?: string[];
  bad_window?: QcAsrBadWindow;
}

function formatQcAsrTooltip(baseTip: string, rawDetail: unknown): string {
  if (!rawDetail || typeof rawDetail !== "object") return baseTip;
  const d = rawDetail as QcAsrDetail;
  const lines = [baseTip];

  if (typeof d.detected_lang === "string" && d.detected_lang.trim()) {
    const probTxt =
      typeof d.lang_prob === "number" && Number.isFinite(d.lang_prob)
        ? ` (${Math.round(d.lang_prob * 100)}%)`
        : "";
    lines.push(`Язык: ${d.detected_lang.trim()}${probTxt}`);
  }

  if (d.bad_window && typeof d.bad_window === "object") {
    const bw = d.bad_window;
    if (
      typeof bw.start === "number" && Number.isFinite(bw.start) &&
      typeof bw.end === "number" && Number.isFinite(bw.end)
    ) {
      const wLang = typeof bw.lang === "string" && bw.lang.trim() ? bw.lang.trim() : "?";
      const wProb =
        typeof bw.prob === "number" && Number.isFinite(bw.prob)
          ? `, ${Math.round(bw.prob * 100)}%`
          : "";
      lines.push(`Окно: ${bw.start.toFixed(1)}–${bw.end.toFixed(1)} с (${wLang}${wProb})`);
    }
  }

  if (Array.isArray(d.foreign_words)) {
    const words = d.foreign_words.filter((w): w is string => typeof w === "string" && w.trim().length > 0);
    if (words.length > 0) {
      lines.push(`Слова: ${words.slice(0, 8).join(", ")}${words.length > 8 ? "…" : ""}`);
    }
  }

  const metrics: string[] = [];
  if (typeof d.wer === "number" && Number.isFinite(d.wer)) {
    metrics.push(`WER: ${Math.round(d.wer * 100)}%`);
  }
  if (typeof d.omission_rate === "number" && Number.isFinite(d.omission_rate) && d.omission_rate > 0) {
    metrics.push(`пропуск: ${Math.round(d.omission_rate * 100)}%`);
  }
  if (typeof d.extra_rate === "number" && Number.isFinite(d.extra_rate) && d.extra_rate > 0) {
    metrics.push(`лишнее: ${Math.round(d.extra_rate * 100)}%`);
  }
  if (metrics.length > 0) {
    lines.push(metrics.join(" · "));
  }

  if (typeof d.heard === "string" && d.heard.trim()) {
    const cleanHeard = d.heard.trim();
    const shortHeard = cleanHeard.length > 160 ? `${cleanHeard.slice(0, 160)}…` : cleanHeard;
    lines.push(`ASR услышал: «${shortHeard}»`);
  }

  return lines.join("\n");
}

const SubtitleCard = memo(function SubtitleCard({
  seg,
  idx,
  totalSegs,
  on,
  isRegen,
  isSelected,
  isRegenerating,
  isSolo,
  isAnyRegen,
  speakers,
  donorDisplayNum,
  fmtT,
  t,
  onScrub,
  onMove,
  onToggleSelect,
  onVoiceMenu,
  onPlay,
  onPlaySolo,
  onRegen,
  onKeep,
  onHide,
  onDel,
  onPatchText,
  onPersistText,
  onSplitAtTextCursor,
  onTimingBlur,
  onSpeakerChange,
}: SubtitleCardProps) {
  const initialText = seg.tgt_text ?? "";
  const [draftText, setDraftText] = useState(initialText);
  const lastPushedRef = useRef(initialText);
  const focusStartTextRef = useRef(initialText);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    const incoming = seg.tgt_text ?? "";
    if (incoming !== lastPushedRef.current) {
      if (debounceRef.current) {
        clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      lastPushedRef.current = incoming;
      setDraftText(incoming);
    }
  }, [seg.tgt_text]);

  useEffect(() => {
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, []);

  const handleTextChange = (val: string) => {
    setDraftText(val);
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      debounceRef.current = null;
      lastPushedRef.current = val;
      onPatchText(seg.id, val);
    }, 180);
  };

  const handleTextBlur = (val: string) => {
    const hadPending = debounceRef.current !== null;
    if (debounceRef.current) {
      clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    if (hadPending || val !== lastPushedRef.current) {
      lastPushedRef.current = val;
      onPatchText(seg.id, val);
    }
    if (hadPending || val !== focusStartTextRef.current) {
      onPersistText(seg.id, val);
    }
  };

  const handleSplit = (textarea: HTMLTextAreaElement) => {
    if (debounceRef.current) {
      clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    const val = textarea.value;
    if (val !== lastPushedRef.current) {
      lastPushedRef.current = val;
      onPatchText(seg.id, val);
    }
    onSplitAtTextCursor(seg, textarea);
  };

  const qcAsrWarn = typeof seg.extra?.qc_asr_warn === "string" && seg.extra.qc_asr_warn.trim() ? seg.extra.qc_asr_warn.trim() : null;
  const fitEmergencyWarn =
    typeof seg.extra?.fit_emergency === "string" && seg.extra.fit_emergency.trim()
      ? seg.extra.fit_emergency.trim()
      : null;
  const fitEmergencyTooltip = fitEmergencyWarn
    ? t("qc.fitEmergencyTip", {
        reason: fitEmergencyWarn,
        defaultValue: `${fitEmergencyWarn} — рекомендуется сократить текст`,
      })
    : undefined;
  const qcAsrTooltip = qcAsrWarn
    ? formatQcAsrTooltip(
        t("qc.asrWarnTip", {
          reason: qcAsrWarn,
          defaultValue: `ASR QC не подтвердил озвучку (${qcAsrWarn}) — проверьте фразу`,
        }),
        seg.extra?.qc_asr_detail,
      )
    : undefined;
  return (
    <div
      data-seg-id={seg.id}
      onClick={() => onScrub(seg.start)}
      title={isRegen ? "Фраза перегенерирована вручную" : undefined}
      className={`rounded-xl p-2 border-l-[3px] cursor-pointer ${seg.hidden ? "opacity-50" : ""} ${isSelected ? "ring-1 ring-[var(--color-accent)]/60" : ""} ${
        on
          ? `bg-[var(--color-surface-2)] ${isRegen ? "border-emerald-400 ring-1 ring-emerald-400/40" : "border-[var(--color-accent)]"}`
          : isRegen
          ? "bg-emerald-500/10 border-emerald-400 hover:bg-emerald-500/15"
          : "bg-[var(--color-surface-2)]/40 border-transparent hover:bg-[var(--color-surface-2)]/70"
      }`}
    >
      <div className="flex items-center justify-between gap-1">
        <div className="flex items-center gap-1 flex-1 min-w-0">
          <span
            className={`mono px-1.5 py-0.5 rounded text-[9px] font-bold border shrink-0 ${
              isRegen
                ? "bg-emerald-500/25 text-emerald-300 border-emerald-400 font-extrabold shadow-sm"
                : "bg-[var(--color-surface)] text-[var(--color-muted)] border-[var(--color-border)] opacity-70"
            }`}
            title={`Фраза #${idx + 1}\nID: ${seg.id}${isRegen ? "\n✨ Перегенерирована вручную" : ""}`}
          >
            #{idx + 1}
          </span>
          {qcAsrWarn && (
            <span
              className="inline-flex items-center gap-0.5 px-1 py-0.5 rounded text-[9px] font-semibold bg-amber-500/20 text-amber-300 border border-amber-400/50 shrink-0"
              title={qcAsrTooltip}
            >
              <AlertTriangle size={10} className="shrink-0" />
              <span>ASR</span>
            </span>
          )}
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onMove(seg.id, "up");
            }}
            disabled={idx === 0}
            title="Переместить вверх"
            className="p-0.5 text-[var(--color-muted)] hover:text-[var(--color-accent)] disabled:opacity-20 shrink-0"
          >
            <ChevronUp size={13} />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onMove(seg.id, "down");
            }}
            disabled={idx === totalSegs - 1}
            title="Переместить вниз"
            className="p-0.5 text-[var(--color-muted)] hover:text-[var(--color-accent)] disabled:opacity-20 shrink-0"
          >
            <ChevronDown size={13} />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onToggleSelect(seg.id);
            }}
            className={`grid place-items-center w-3.5 h-3.5 rounded shrink-0 border ${
              isSelected
                ? "bg-[var(--color-accent)] border-[var(--color-accent)] text-[var(--color-on-accent)]"
                : "border-[var(--color-border)] hover:border-[var(--color-accent)]"
            }`}
          >
            {isSelected && <Check size={10} />}
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onVoiceMenu(seg.id, e.currentTarget.getBoundingClientRect());
            }}
            title="Сменить спикера или индивидуальный голос фразы"
            className={`mono px-1.5 py-0.5 rounded text-[9px] font-semibold flex items-center gap-1 border shrink-0 ${
              seg.voice
                ? "bg-purple-500/20 text-purple-300 border-purple-500/50 shadow-sm"
                : "bg-[var(--color-overlay)] text-[var(--color-muted)] hover:text-white border-transparent hover:border-[var(--color-border)]"
            }`}
          >
            {seg.voice ? (
              <>
                <span>SPK {seg.speaker ?? "0"}</span>
                <span className="opacity-50">·</span>
                {donorDisplayNum != null ? (
                  <span className="text-cyan-300 font-bold" title={`Донор: фраза #${donorDisplayNum}`}>
                    🧬 #{donorDisplayNum}
                  </span>
                ) : (
                  <span className="text-purple-300 font-bold">🎙️ {seg.voice}</span>
                )}
              </>
            ) : (
              <span>SPK {seg.speaker ?? "0"}</span>
            )}
          </button>
          <span
            className={`mono text-[9.5px] px-1 py-0.5 rounded tabnum shrink-0 ${
              on
                ? "bg-[var(--color-accent)] text-[var(--color-on-accent)] font-semibold"
                : "bg-[var(--color-overlay)] text-[var(--color-muted)]"
            }`}
          >
            {fmtT(seg.start)} → {fmtT(seg.end)}
          </span>
        </div>
        <div className="flex items-center gap-0.5 shrink-0 bg-[var(--color-surface)] px-1 py-0.5 rounded-md border border-[var(--color-border)]/60">
          {!seg.dirty && Boolean(seg.ckpt) && (
            <span title="Озвучено" className="inline-flex items-center">
              <Check size={12} className="text-emerald-400 shrink-0 mx-0.5" strokeWidth={2.5} />
            </span>
          )}
          {fitEmergencyWarn && (
            <span title={fitEmergencyTooltip} className="inline-flex items-center">
              <Clock size={11} className="text-orange-400 shrink-0 mx-0.5" strokeWidth={2.3} />
            </span>
          )}
          {seg.dirty && (
            <span className="text-[var(--color-accent)] text-[10px] mx-0.5" title="edited">
              ●
            </span>
          )}
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onPlay(seg);
            }}
            title={t("seg.play")}
            className="p-0.5 text-[var(--color-muted)] hover:text-[var(--color-accent)]"
          >
            <Play size={13} />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onPlaySolo(seg.id);
            }}
            title={t("voice.playSolo")}
            className={`p-0.5 ${isSolo ? "text-amber-400 font-bold" : "text-[var(--color-muted)] hover:text-amber-400"}`}
          >
            <Headphones size={13} />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onRegen(seg.id);
            }}
            disabled={isAnyRegen}
            title={t("seg.regen")}
            className="p-0.5 text-[var(--color-muted)] hover:text-[var(--color-accent)] disabled:opacity-40"
          >
            {isRegenerating ? <Loader2 size={13} className="animate-spin" /> : <RotateCw size={13} />}
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onKeep(seg.id);
            }}
            disabled={isAnyRegen}
            title={seg.keep_original ? t("seg.unkeep") : t("seg.keep")}
            className={`p-0.5 disabled:opacity-40 ${
              seg.keep_original ? "text-[var(--color-accent)]" : "text-[var(--color-muted)] hover:text-[var(--color-accent)]"
            }`}
          >
            <Music size={13} />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onHide(seg.id);
            }}
            disabled={isAnyRegen}
            title={seg.hidden ? t("seg.show") : t("seg.hide")}
            className="p-0.5 text-[var(--color-muted)] hover:text-[var(--color-accent)] disabled:opacity-40"
          >
            {seg.hidden ? <EyeOff size={13} /> : <Eye size={13} />}
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onDel(seg.id);
            }}
            disabled={isAnyRegen}
            title={t("seg.del")}
            className="p-0.5 text-[var(--color-muted)] hover:text-[#ef4444] disabled:opacity-40"
          >
            <Trash2 size={13} />
          </button>
        </div>
      </div>
      <div className="text-[11px] text-[var(--color-muted)]/80 mt-1.5 leading-snug">{seg.src_text}</div>
      <AutoGrowTextarea
        id={`seg-txt-${seg.id}`}
        value={draftText}
        onFocus={(e) => {
          focusStartTextRef.current = e.target.value;
        }}
        onChange={(e) => handleTextChange(e.target.value)}
        onSplit={handleSplit}
        onKeyDown={(e) => {
          if (useHotkeysStore.getState().matchesAction(e, "timeline.splitSegment")) {
            e.preventDefault();
            handleSplit(e.currentTarget);
          } else if (useHotkeysStore.getState().matchesAction(e, "project.export")) {
            e.preventDefault();
            window.dispatchEvent(new CustomEvent("dub:trigger-export"));
          }
        }}
        onClick={(e) => e.stopPropagation()}
        onBlur={(e) => handleTextBlur(e.target.value)}
        title="ПКМ — теги эмоций и эффектов, Ctrl+K — разрезать фразу"
        className="w-full mt-1.5 bg-[var(--color-bg)]/60 border border-[var(--color-border)] rounded-lg p-1.5 text-[13px] leading-snug resize-none overflow-hidden focus:border-[var(--color-accent)] focus:outline-none"
      />
      {on && (
        <div
          className="flex items-center gap-1.5 mt-1.5"
          onClick={(e) => e.stopPropagation()}
          title={t("seg.timingHint")}
        >
          <Clock size={11} className="text-[var(--color-muted)] shrink-0" />
          <input
            type="number"
            step={0.1}
            min={0}
            defaultValue={seg.start.toFixed(2)}
            key={`st${seg.id}-${seg.start}`}
            onBlur={(e) => {
              const v = parseFloat(e.target.value);
              if (!isNaN(v) && Math.abs(v - seg.start) > 0.001) onTimingBlur(seg.id, "start", v);
            }}
            className="w-[62px] bg-[var(--color-surface-2)] border border-[var(--color-border)] rounded px-1.5 py-0.5 text-[11px] mono tabnum focus:border-[var(--color-accent)] focus:outline-none"
          />
          <ArrowRight size={11} className="text-[var(--color-muted)] shrink-0" />
          <input
            type="number"
            step={0.1}
            min={0}
            defaultValue={seg.end.toFixed(2)}
            key={`en${seg.id}-${seg.end}`}
            onBlur={(e) => {
              const v = parseFloat(e.target.value);
              if (!isNaN(v) && Math.abs(v - seg.end) > 0.001) onTimingBlur(seg.id, "end", v);
            }}
            className="w-[62px] bg-[var(--color-surface-2)] border border-[var(--color-border)] rounded px-1.5 py-0.5 text-[11px] mono tabnum focus:border-[var(--color-accent)] focus:outline-none"
          />
          <span className="text-[10px] text-[var(--color-muted)]">{t("seg.seconds")}</span>
        </div>
      )}
      {(on || isSelected) && !seg.keep_original && (
        <div
          className="flex items-center gap-1.5 mt-1.5"
          onClick={(e) => e.stopPropagation()}
          title={t("seg.speakerHint")}
        >
          <Users size={11} className="text-[var(--color-muted)] shrink-0" />
          <select
            value={seg.speaker ?? ""}
            onChange={(e) => onSpeakerChange(seg.id, e.target.value)}
            className="flex-1 min-w-0 bg-[var(--color-surface-2)] border border-[var(--color-border)] rounded px-1.5 py-0.5 text-[11px] focus:border-[var(--color-accent)] focus:outline-none"
          >
            {seg.speaker == null && <option value="">—</option>}
            {speakers.map((s) => (
              <option key={s} value={s}>
                SPK {s}
              </option>
            ))}
            <option value="__new__">＋ {t("seg.newSpeaker")}</option>
          </select>
        </div>
      )}
    </div>
  );
});

interface SubtitleTableRowProps {
  seg: Segment;
  idx: number;
  isSelected: boolean;
  isCurrent: boolean;
  fmtT: (s: number) => string;
  noActorLabel: string;
  onRowMouseDown: (idx: number, segId: string, e: React.MouseEvent) => void;
  onRowMouseEnter: (idx: number) => void;
  onScrub: (start: number) => void;
  onPatchText: (segId: string, val: string) => void;
  onPersistText: (segId: string, val: string) => void;
  onActorPicker: (segId: string, rect: DOMRect) => void;
  t: TFunction;
}

const SubtitleTableRow = memo(function SubtitleTableRow({
  seg,
  idx,
  isSelected,
  isCurrent,
  fmtT,
  noActorLabel,
  onRowMouseDown,
  onRowMouseEnter,
  onScrub,
  onPatchText,
  onPersistText,
  onActorPicker,
  t,
}: SubtitleTableRowProps) {
  const actorName = seg.speaker && seg.speaker !== "0" ? seg.speaker : "";
  const initialVal = seg.tgt_text ?? seg.src_text ?? "";
  const [draftText, setDraftText] = useState(initialVal);
  const lastPushedRef = useRef(initialVal);
  const focusStartTextRef = useRef(initialVal);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    const incoming = seg.tgt_text ?? seg.src_text ?? "";
    if (incoming !== lastPushedRef.current) {
      if (debounceRef.current) {
        clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      lastPushedRef.current = incoming;
      setDraftText(incoming);
    }
  }, [seg.tgt_text, seg.src_text]);

  useEffect(() => {
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, []);

  const handleChange = (val: string) => {
    setDraftText(val);
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      debounceRef.current = null;
      lastPushedRef.current = val;
      onPatchText(seg.id, val);
    }, 180);
  };

  const handleBlur = (val: string) => {
    const hadPending = debounceRef.current !== null;
    if (debounceRef.current) {
      clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    if (hadPending || val !== lastPushedRef.current) {
      lastPushedRef.current = val;
      onPatchText(seg.id, val);
    }
    if (hadPending || val !== focusStartTextRef.current) {
      onPersistText(seg.id, val);
    }
  };

  return (
    <div
      data-seg-id={seg.id}
      onMouseDown={(e) => onRowMouseDown(idx, seg.id, e)}
      onMouseEnter={() => onRowMouseEnter(idx)}
      onDoubleClick={() => onScrub(seg.start)}
      className={`flex items-center gap-2 px-2.5 h-[30px] text-[11px] cursor-pointer border-b border-[var(--color-border)]/40 ${
        isSelected
          ? "bg-[var(--color-accent)]/20 text-[var(--color-text)] ring-1 ring-inset ring-[var(--color-accent)]/50"
          : isCurrent
          ? "bg-[var(--color-surface-2)] text-[var(--color-text)]"
          : "hover:bg-[var(--color-surface-2)]/60 text-[var(--color-muted)] hover:text-[var(--color-text)]"
      }`}
    >
      <span className="mono text-[10px] w-6 shrink-0 opacity-50 font-bold">#{idx + 1}</span>
      {!seg.dirty && Boolean(seg.ckpt) && (
        <span title="Озвучено" className="inline-flex items-center">
          <Check size={11} className="text-emerald-400 shrink-0" strokeWidth={2.5} />
        </span>
      )}
      {typeof seg.extra?.qc_asr_warn === "string" && seg.extra.qc_asr_warn.trim() && (
        <span
          className="inline-flex items-center shrink-0 text-amber-300"
          title={formatQcAsrTooltip(`ASR QC: ${seg.extra.qc_asr_warn.trim()}`, seg.extra?.qc_asr_detail)}
        >
          <AlertTriangle size={11} strokeWidth={2.2} />
        </span>
      )}
      {typeof seg.extra?.fit_emergency === "string" && seg.extra.fit_emergency.trim() && (
        <span
          className="inline-flex items-center shrink-0 text-orange-400"
          title={t("qc.fitEmergencyTip", {
            reason: seg.extra.fit_emergency.trim(),
            defaultValue: `${seg.extra.fit_emergency.trim()} — рекомендуется сократить текст`,
          })}
        >
          <Clock size={11} strokeWidth={2.3} />
        </span>
      )}
      <span className="mono text-[9.5px] shrink-0 opacity-60 w-11 tabnum">{fmtT(seg.start)}</span>
      <input
        type="text"
        value={draftText}
        onFocus={(e) => {
          focusStartTextRef.current = e.target.value;
        }}
        onChange={(e) => handleChange(e.target.value)}
        onBlur={(e) => handleBlur(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            (e.target as HTMLInputElement).blur();
          }
        }}
        onMouseDown={(e) => e.stopPropagation()}
        title={`${draftText}\n\n(Двойной клик по строке — перейти к видео)`}
        placeholder="Текст перевода…"
        className="flex-1 min-w-0 bg-transparent border border-transparent hover:border-[var(--color-border)] focus:border-[var(--color-accent)] focus:bg-[var(--color-surface)] rounded px-1.5 py-0.5 text-[11.5px] text-[var(--color-text)] focus:outline-none truncate"
      />
      <div className="shrink-0" onMouseDown={(e) => e.stopPropagation()}>
        <button
          type="button"
          onMouseDown={(e) => e.stopPropagation()}
          onClick={(e) => {
            e.stopPropagation();
            onActorPicker(seg.id, e.currentTarget.getBoundingClientRect());
          }}
          className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium border max-w-[110px] truncate ${
            actorName
              ? "bg-[var(--color-surface-2)] text-emerald-400 border-emerald-500/30 hover:border-emerald-500/60 font-semibold"
              : "bg-transparent text-[var(--color-muted)] border-dashed border-[var(--color-border)] hover:border-[var(--color-muted)] hover:text-[var(--color-text)]"
          }`}
          title={actorName ? `Актёр: ${actorName}` : "Назначить актёра"}
        >
          <span className="truncate">{actorName || noActorLabel}</span>
          <ChevronDown size={10} className="opacity-50 shrink-0" />
        </button>
      </div>
    </div>
  );
});

export interface SubtitleListPaneProps {
  visible: boolean;
  segments: Segment[];
  speakers: string[];
  subsViewMode: "cards" | "table";
  play: boolean;
  selSegs: Set<string>;
  setSelSegs: React.Dispatch<React.SetStateAction<Set<string>>>;
  regenId: string | null;
  soloPlayingId: string | null;
  fmtT: (s: number) => string;
  onSeek: (t: number) => void;
  onSaveSubtitles: () => void;
  onSaveAss: () => void;
  onImportSubtitles: (file: File) => void;
  onBulkSetSpeaker: (spk: string) => void;
  onBulkKeep: () => void;
  onBulkHide: () => void;
  onBulkRegen: () => void;
  onBulkDel: () => void;
  onRowMouseDown: (idx: number, segId: string, e: React.MouseEvent) => void;
  onRowMouseEnter: (idx: number) => void;
  onActorPicker: (segId: string, rect: DOMRect) => void;
  onMove: (segId: string, dir: "up" | "down") => void;
  onVoiceMenu: (segId: string, rect: DOMRect) => void;
  onPlay: (seg: Segment) => void;
  onPlaySolo: (segId: string) => void;
  onRegen: (segId: string) => void;
  onKeep: (segId: string) => void;
  onHide: (segId: string) => void;
  onDel: (segId: string) => void;
  onPatchText: (segId: string, val: string) => void;
  onPersistText: (segId: string, val: string) => void;
  onSplitAtTextCursor: (seg: Segment, textarea: HTMLTextAreaElement) => void;
  onTimingBlur: (segId: string, field: "start" | "end", val: number) => void;
  onSpeakerChange: (segId: string, val: string) => void;
  onAddSeg: () => void;
}

export const SubtitleListPane = memo(function SubtitleListPane({
  visible,
  segments,
  speakers,
  subsViewMode,
  play,
  selSegs,
  setSelSegs,
  regenId,
  soloPlayingId,
  fmtT,
  onSeek,
  onSaveSubtitles,
  onSaveAss,
  onImportSubtitles,
  onBulkSetSpeaker,
  onBulkKeep,
  onBulkHide,
  onBulkRegen,
  onBulkDel,
  onRowMouseDown,
  onRowMouseEnter,
  onActorPicker,
  onMove,
  onVoiceMenu,
  onPlay,
  onPlaySolo,
  onRegen,
  onKeep,
  onHide,
  onDel,
  onPatchText,
  onPersistText,
  onSplitAtTextCursor,
  onTimingBlur,
  onSpeakerChange,
  onAddSeg,
}: SubtitleListPaneProps) {
  const { t } = useTranslation();
  const activeId = usePlaybackStore((s) => s.activeSegId);

  const subsContainerRef = useRef<HTMLDivElement>(null);
  const prevActiveIdRef = useRef<string | null>(null);
  const prevViewModeRef = useRef<string | null>(null);
  const userScrolledAtRef = useRef<number>(0);

  const { spks, spkIdsMap, allIds, segmentIndexMap } = useMemo(() => {
    const spkSet = new Set<string>();
    const bySpk = new Map<string, string[]>();
    const all: string[] = [];
    const idxMap = new Map<string, number>();

    for (let i = 0; i < segments.length; i++) {
      const s = segments[i];
      const spk = s.speaker ?? "0";
      spkSet.add(spk);
      all.push(s.id);
      idxMap.set(s.id, i + 1);
      let arr = bySpk.get(spk);
      if (!arr) {
        arr = [];
        bySpk.set(spk, arr);
      }
      arr.push(s.id);
    }

    return {
      spks: [...spkSet].sort(),
      spkIdsMap: bySpk,
      allIds: all,
      segmentIndexMap: idxMap,
    };
  }, [segments]);

  const virtualizer = useVirtualizer({
    count: segments.length,
    getScrollElement: () => subsContainerRef.current,
    estimateSize: () => (subsViewMode === "table" ? 30 : 142),
    overscan: subsViewMode === "table" ? 14 : 6,
    getItemKey: (idx) => segments[idx].id,
  });

  useEffect(() => {
    if (visible) {
      virtualizer.measure();
    }
  }, [visible, subsViewMode, virtualizer]);

  useEffect(() => {
    if (!visible) return;
    const viewModeChanged = prevViewModeRef.current !== subsViewMode;
    prevViewModeRef.current = subsViewMode;

    if (!activeId) return;
    if (activeId === prevActiveIdRef.current && !viewModeChanged) return;
    prevActiveIdRef.current = activeId;

    if (play && Date.now() - userScrolledAtRef.current < 4000 && !viewModeChanged) {
      return;
    }

    const container = subsContainerRef.current;
    if (!container) return;

    const activeDomEl = container.querySelector<HTMLElement>(
      `[data-seg-id="${CSS.escape(activeId)}"]`
    );

    if (activeDomEl) {
      const containerRect = container.getBoundingClientRect();
      const elRect = activeDomEl.getBoundingClientRect();

      if (elRect.height > 0 || elRect.width > 0) {
        const elRelativeTop = elRect.top - containerRect.top;
        const elRelativeBottom = elRect.bottom - containerRect.top;

        if (!viewModeChanged && elRelativeTop >= 8 && elRelativeBottom <= container.clientHeight - 8) {
          return;
        }
      }
    }

    const oneBased = segmentIndexMap.get(activeId);
    if (oneBased !== undefined) {
      virtualizer.scrollToIndex(oneBased - 1, { align: "start", behavior: "auto" });
    }
  }, [visible, activeId, subsViewMode, play, segmentIndexMap, virtualizer]);

  const toggleMany = useCallback(
    (ids: string[]) => {
      setSelSegs((prev) => {
        const next = new Set(prev);
        const all = ids.length > 0 && ids.every((i) => next.has(i));
        ids.forEach((i) => (all ? next.delete(i) : next.add(i)));
        return next;
      });
    },
    [setSelSegs]
  );

  const handleToggleSelect = useCallback(
    (segId: string) => {
      setSelSegs((prev) => {
        const n = new Set(prev);
        if (n.has(segId)) n.delete(segId);
        else n.add(segId);
        return n;
      });
    },
    [setSelSegs]
  );

  const handleScrub = useCallback(
    (start: number) => {
      userScrolledAtRef.current = 0;
      prevActiveIdRef.current = null;
      onSeek(start);
    },
    [onSeek]
  );

  const chip =
    "px-2 py-0.5 rounded-md text-[11px] border border-[var(--color-border)] bg-[var(--color-surface-2)] text-[var(--color-muted)] hover:text-[var(--color-text)] hover:border-[var(--color-accent)] transition-colors";
  const noActorLabel = t("voice.noActor", "+ Актёр");
  const virtualItems = virtualizer.getVirtualItems();

  return (
    <div className={visible ? "flex-1 min-h-0 flex flex-col" : "hidden"}>
      {/* Панель инструментов списка субтитров (вне скролл-тела для точной виртуализации) */}
      <div className="shrink-0 px-3 pt-1.5 pb-2 space-y-1.5 bg-[var(--color-surface)] border-b border-[var(--color-border)]">
        <div className="flex flex-wrap items-center gap-1">
          <span className="text-[10px] uppercase tracking-wider text-[var(--color-muted)] mr-0.5">
            {t("sel.pick")}
          </span>
          <button onClick={() => toggleMany(allIds)} className={chip}>
            {t("sel.all")}
          </button>
          {spks.length > 1 &&
            spks.map((spk) => (
              <button
                key={spk}
                onClick={() => toggleMany(spkIdsMap.get(spk) || [])}
                className={chip}
              >
                {spk !== "0" ? spk : "SPK 0"}
              </button>
            ))}

          <div className="ml-auto inline-flex items-center gap-1.5 shrink-0">
            <button
              onClick={onSaveSubtitles}
              title="Сохранить субтитры в файл (.srt)"
              className="inline-flex items-center justify-center gap-1 p-1 px-1.5 rounded-md bg-[var(--color-surface-2)] border border-[var(--color-border)] text-[var(--color-text)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)] transition-colors shrink-0"
            >
              <Save size={13} />
              <span className="text-[10px] font-bold">SRT</span>
            </button>
            <button
              onClick={onSaveAss}
              title="Сохранить субтитры в файл (.ass)"
              className="inline-flex items-center justify-center gap-1 p-1 px-1.5 rounded-md bg-[var(--color-surface-2)] border border-[var(--color-border)] text-[var(--color-text)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)] transition-colors shrink-0"
            >
              <Save size={13} />
              <span className="text-[10px] font-bold">ASS</span>
            </button>
            <label
              title="Импортировать файл субтитров (.srt, .ass, .vtt)"
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] bg-[var(--color-accent)] text-[var(--color-on-accent)] font-semibold cursor-pointer hover:brightness-110 transition shrink-0"
            >
              <Upload size={12} />
              <span>{t("import.importShort")}</span>
              <input
                type="file"
                accept=".srt,.ass,.vtt,.sub,.txt"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onImportSubtitles(f);
                  e.target.value = "";
                }}
                className="hidden"
              />
            </label>
          </div>
        </div>
        {subsViewMode === "cards" && selSegs.size > 0 && (
          <div className="flex flex-col gap-1.5 rounded-lg border border-[var(--color-accent)]/50 bg-[color-mix(in_oklab,var(--color-accent)_8%,transparent)] px-2 py-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-medium">
                {selSegs.size} {t("sel.count")}
              </span>
              <button
                onClick={() => setSelSegs(new Set())}
                className="text-[var(--color-muted)] hover:text-[var(--color-text)] transition-colors"
              >
                <X size={14} />
              </button>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <select
                value=""
                onChange={(e) => {
                  if (e.target.value) {
                    onBulkSetSpeaker(e.target.value);
                    e.target.value = "";
                  }
                }}
                disabled={regenId !== null}
                title={t("sel.spkHint")}
                className="bg-[var(--color-surface-2)] border border-[var(--color-border)] text-[12px] rounded-md px-1.5 py-1 text-[var(--color-text)] focus:border-[var(--color-accent)] outline-none transition-colors cursor-pointer disabled:opacity-40"
              >
                <option value="">{t("sel.spkPlaceholder")}</option>
                {speakers.map((spk) => (
                  <option key={spk} value={spk}>
                    SPK {spk}
                  </option>
                ))}
                <option value="__new__">{t("sel.spkNew")}</option>
              </select>
              <button
                onClick={onBulkKeep}
                disabled={regenId !== null}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[var(--color-surface-2)] text-[12px] hover:text-[var(--color-accent)] disabled:opacity-40 transition-colors"
              >
                <Music size={13} />
                {t("sel.keep")}
              </button>
              <button
                onClick={onBulkHide}
                disabled={regenId !== null}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[var(--color-surface-2)] text-[12px] hover:text-[var(--color-accent)] disabled:opacity-40 transition-colors"
              >
                <EyeOff size={13} />
                {t("sel.hide")}
              </button>
              <button
                onClick={onBulkRegen}
                disabled={regenId !== null}
                title={t("sel.regenHint")}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[var(--color-surface-2)] text-[12px] hover:text-[var(--color-accent)] disabled:opacity-40 transition-colors"
              >
                {regenId === "__bulk__" ? (
                  <Loader2 size={13} className="animate-spin" />
                ) : (
                  <RotateCw size={13} />
                )}
                <span>{t("sel.regen")}</span>
              </button>
              <button
                onClick={onBulkDel}
                disabled={regenId !== null}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[var(--color-surface-2)] text-[12px] hover:text-[#ef4444] disabled:opacity-40 transition-colors"
              >
                <Trash2 size={13} />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Виртуализированный скролл-контейнер */}
      <div
        ref={subsContainerRef}
        data-kb-scroll
        onWheel={() => {
          userScrolledAtRef.current = Date.now();
        }}
        onPointerDown={() => {
          userScrolledAtRef.current = Date.now();
        }}
        onTouchStart={() => {
          userScrolledAtRef.current = Date.now();
        }}
        className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden px-3 pt-2 pb-4"
      >
        <div
          className={
            subsViewMode === "table"
              ? "rounded-lg border border-[var(--color-border)] overflow-hidden bg-[var(--color-surface)] select-none"
              : ""
          }
        >
          <div
            style={{
              height: `${virtualizer.getTotalSize()}px`,
              width: "100%",
              position: "relative",
            }}
          >
            {virtualItems.map((vItem) => {
              const idx = vItem.index;
              const seg = segments[idx];
              const isCurrent = seg.id === activeId;
              const isSelected = selSegs.has(seg.id);

              if (subsViewMode === "table") {
                return (
                  <div
                    key={seg.id}
                    style={{
                      position: "absolute",
                      top: 0,
                      left: 0,
                      width: "100%",
                      transform: `translateY(${vItem.start}px)`,
                    }}
                  >
                    <SubtitleTableRow
                      seg={seg}
                      idx={idx}
                      isSelected={isSelected}
                      isCurrent={isCurrent}
                      fmtT={fmtT}
                      noActorLabel={noActorLabel}
                      onRowMouseDown={onRowMouseDown}
                      onRowMouseEnter={onRowMouseEnter}
                      onScrub={handleScrub}
                      onPatchText={onPatchText}
                      onPersistText={onPersistText}
                      onActorPicker={onActorPicker}
                      t={t}
                    />
                  </div>
                );
              }

              const isRegen = Boolean(seg.extra?.regenerated);
              let donorDisplayNum: string | number | null = null;
              if (seg.voice && (seg.voice.startsWith("donor:") || seg.voice.startsWith("clone:"))) {
                const donorKey = seg.voice.replace(/^(donor|clone):/, "");
                donorDisplayNum = segmentIndexMap.get(donorKey) ?? donorKey;
              }

              return (
                <div
                  key={seg.id}
                  data-index={idx}
                  ref={virtualizer.measureElement}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    transform: `translateY(${vItem.start}px)`,
                  }}
                  className="pb-2"
                >
                  <SubtitleCard
                    seg={seg}
                    idx={idx}
                    totalSegs={segments.length}
                    on={isCurrent}
                    isRegen={isRegen}
                    isSelected={isSelected}
                    isRegenerating={regenId === seg.id}
                    isSolo={soloPlayingId === seg.id}
                    isAnyRegen={regenId !== null}
                    speakers={speakers}
                    donorDisplayNum={donorDisplayNum}
                    fmtT={fmtT}
                    t={t}
                    onScrub={handleScrub}
                    onMove={onMove}
                    onToggleSelect={handleToggleSelect}
                    onVoiceMenu={onVoiceMenu}
                    onPlay={onPlay}
                    onPlaySolo={onPlaySolo}
                    onRegen={onRegen}
                    onKeep={onKeep}
                    onHide={onHide}
                    onDel={onDel}
                    onPatchText={onPatchText}
                    onPersistText={onPersistText}
                    onSplitAtTextCursor={onSplitAtTextCursor}
                    onTimingBlur={onTimingBlur}
                    onSpeakerChange={onSpeakerChange}
                  />
                </div>
              );
            })}
          </div>
        </div>

        <button
          onClick={onAddSeg}
          disabled={regenId !== null}
          title={t("seg.addHint")}
          className="w-full mt-2 inline-flex items-center justify-center gap-1.5 py-2 rounded-xl border border-dashed border-[var(--color-border)] text-[12px] text-[var(--color-muted)] hover:text-[var(--color-accent)] hover:border-[var(--color-accent)] disabled:opacity-40 transition-colors"
        >
          <Plus size={14} />
          {t("seg.add")}
        </button>
        <label
          title="Загрузить готовые субтитры из файла (.srt, .ass)"
          className="w-full mt-1.5 inline-flex items-center justify-center gap-1.5 py-2 rounded-xl border border-dashed border-[var(--color-border)] text-[12px] text-[var(--color-muted)] hover:text-[var(--color-accent)] hover:border-[var(--color-accent)] cursor-pointer transition-colors"
        >
          <Upload size={14} /> Импортировать субтитры (.srt, .ass)
          <input
            id="subtitles-file-input"
            type="file"
            accept=".srt,.ass,.vtt,.sub,.txt"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onImportSubtitles(f);
              e.target.value = "";
            }}
            className="hidden"
          />
        </label>
      </div>
    </div>
  );
});
