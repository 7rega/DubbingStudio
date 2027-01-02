export type TimingMode = "natural" | "strict" | "free";

export type SynthSettingsSnapshot = {
  tts_engine?: string;
  timing_mode?: TimingMode | string;
  emo_ref_on?: boolean;
  emo_ref_clean?: boolean;
  smart_ref_trim?: boolean;
};

export type SynthSettingKey = keyof SynthSettingsSnapshot;

/**
 * Compare the last synthesized settings snapshot saved in `project.meta.last_synth_settings`
 * against the active settings from Settings (`active.json`).
 * Note: `pause_squeeze_on` is intentionally excluded because it is re-applied during fit/mix
 * over cached raw WAVs without requiring TTS re-synthesis.
 */
export function diffSynthSettings(
  snapshot: SynthSettingsSnapshot | null | undefined,
  current: SynthSettingsSnapshot,
): SynthSettingKey[] {
  if (!snapshot || typeof snapshot !== "object") {
    return [];
  }
  const changed: SynthSettingKey[] = [];
  if (
    typeof snapshot.tts_engine === "string" &&
    typeof current.tts_engine === "string" &&
    snapshot.tts_engine !== current.tts_engine
  ) {
    changed.push("tts_engine");
  }
  if (
    typeof snapshot.timing_mode === "string" &&
    typeof current.timing_mode === "string" &&
    snapshot.timing_mode !== current.timing_mode
  ) {
    changed.push("timing_mode");
  }
  for (const key of ["emo_ref_on", "emo_ref_clean", "smart_ref_trim"] as const) {
    if (
      typeof snapshot[key] === "boolean" &&
      typeof current[key] === "boolean" &&
      snapshot[key] !== current[key]
    ) {
      changed.push(key);
    }
  }
  return changed;
}
