//! Явные назначения голосов по speaker_id для режима voice.
//!
//! Источник истины — `audio.voice.by_speaker` (speaker_id -> Pack{voice} | Clone).
//! Позиционный CSV `audio.voice.name` остаётся legacy-форматом: читаем старые проекты,
//! пишем его для совместимости, но никогда не используем позиции как основное хранилище.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dub_core::{Project, VoiceAssignment};
use serde_json::Value;

/// Сентинел клона в legacy-CSV.
pub const CLONE_SLOT: &str = crate::voice_slots::CLONE_SLOT;

/// Канонический ID спикера: trim, пустой/отсутствующий -> "0".
pub fn speaker_key(raw: Option<&str>) -> String {
    let t = raw.map(str::trim).unwrap_or("");
    if t.is_empty() {
        "0".to_string()
    } else {
        t.to_string()
    }
}

/// Уникальные ID спикеров в лексикографическом порядке (как исторический CSV).
pub fn sorted_speakers(proj: &Project) -> Vec<String> {
    proj.segments
        .iter()
        .map(|s| speaker_key(s.speaker.as_deref()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Восстановить эффективные назначения из старого CSV ровно по старым правилам render.rs:
/// пустой слот -> первое непустое имя; если непустых имён нет — все клоны; "-" -> клон.
pub fn legacy_assignments(proj: &Project, csv: Option<&str>) -> BTreeMap<String, VoiceAssignment> {
    let speakers = sorted_speakers(proj);
    let names: Vec<&str> = csv.unwrap_or("").split(',').map(|s| s.trim()).collect();
    let first_named = names
        .iter()
        .copied()
        .find(|n| !n.is_empty() && *n != CLONE_SLOT);
    let mut out = BTreeMap::new();
    for (i, spk) in speakers.iter().enumerate() {
        let nm = match first_named {
            None => CLONE_SLOT,
            Some(first) => names
                .get(i)
                .copied()
                .filter(|s| !s.is_empty())
                .unwrap_or(first),
        };
        let a = if nm == CLONE_SLOT {
            VoiceAssignment::Clone
        } else {
            VoiceAssignment::Pack { voice: nm.to_string() }
        };
        out.insert(spk.clone(), a);
    }
    out
}

/// Эффективная карта назначений без мутации проекта (для рендера/чтения).
pub fn effective_assignments(proj: &Project) -> BTreeMap<String, VoiceAssignment> {
    let speakers = sorted_speakers(proj);
    if !proj.audio.voice.by_speaker.is_empty() {
        let mut out = BTreeMap::new();
        for spk in speakers {
            let a = proj
                .audio
                .voice
                .by_speaker
                .get(&spk)
                .cloned()
                .unwrap_or(VoiceAssignment::Clone);
            out.insert(spk, a);
        }
        return out;
    }
    if proj.audio.voice.mode == "voice" {
        legacy_assignments(proj, proj.audio.voice.name.as_deref())
    } else {
        BTreeMap::new()
    }
}

/// Legacy-CSV из эффективной карты: всегда явные имена или "-", без пустых слотов.
pub fn legacy_csv(proj: &Project, map: &BTreeMap<String, VoiceAssignment>) -> String {
    sorted_speakers(proj)
        .iter()
        .map(|spk| match map.get(spk) {
            Some(VoiceAssignment::Pack { voice }) if !voice.trim().is_empty() => voice.trim().to_string(),
            _ => CLONE_SLOT.to_string(),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Записать карту в проект и синхронизировать legacy-CSV. Новые спикеры -> Clone.
pub fn write_assignments(proj: &mut Project, mut map: BTreeMap<String, VoiceAssignment>) {
    let speakers = sorted_speakers(proj);
    let mut clean = BTreeMap::new();
    for spk in &speakers {
        let a = map.remove(spk).unwrap_or(VoiceAssignment::Clone);
        clean.insert(spk.clone(), a);
    }
    // Если сегментов нет (например, временный проект) — не теряем переданную карту.
    if speakers.is_empty() && !map.is_empty() {
        clean = map;
    }
    proj.audio.voice.by_speaker = clean;
    let csv = legacy_csv(proj, &proj.audio.voice.by_speaker);
    proj.audio.voice.name = Some(csv);
}

/// Миграция/нормализация при загрузке проекта: старый CSV -> карта; новые спикеры -> Clone.
pub fn migrate_in_memory(proj: &mut Project) {
    if proj.audio.voice.mode != "voice" {
        return;
    }
    let speakers = sorted_speakers(proj);
    if proj.audio.voice.by_speaker.is_empty() {
        if speakers.is_empty() {
            return;
        }
        let map = legacy_assignments(proj, proj.audio.voice.name.as_deref());
        proj.audio.voice.by_speaker = map;
    } else {
        if speakers.is_empty() {
            return;
        }
        let mut old = std::mem::take(&mut proj.audio.voice.by_speaker);
        let mut clean = BTreeMap::new();
        for spk in &speakers {
            let a = old.remove(spk).unwrap_or(VoiceAssignment::Clone);
            clean.insert(spk.clone(), a);
        }
        proj.audio.voice.by_speaker = clean;
    }
    let csv = legacy_csv(proj, &proj.audio.voice.by_speaker);
    proj.audio.voice.name = Some(csv);
}

/// Изменить назначение одного спикера. None/""/"-"/"clone" => Clone.
/// Возвращает true, если назначение реально изменилось.
pub fn set_assignment(proj: &mut Project, speaker: &str, voice: Option<String>) -> bool {
    migrate_in_memory(proj);
    let key = speaker_key(Some(speaker));
    let new_a = match voice.map(|v| v.trim().to_string()) {
        None => VoiceAssignment::Clone,
        Some(v) if v.is_empty() || v == CLONE_SLOT || v.eq_ignore_ascii_case("clone") => VoiceAssignment::Clone,
        Some(v) => VoiceAssignment::Pack { voice: v },
    };
    let old = proj.audio.voice.by_speaker.get(&key).cloned();
    let mut map = proj.audio.voice.by_speaker.clone();
    map.insert(key, new_a.clone());
    write_assignments(proj, map);
    old.as_ref() != Some(&new_a)
}

/// Разобрать JSON-карту назначений (поле by_speaker в PATCH).
pub fn parse_map(v: &Value) -> Result<BTreeMap<String, VoiceAssignment>, String> {
    serde_json::from_value::<BTreeMap<String, VoiceAssignment>>(v.clone())
        .map_err(|e| format!("bad by_speaker: {e}"))
}

/// Канонизировать имена голосов в карте (stem/имя -> относительный ключ файла).
/// Облачные/неизвестные имена не трогаем: их резолвит соответствующий TTS-бэкенд.
pub fn canonicalize_assignments(proj: &mut Project, voices_dir: &Path) {
    migrate_in_memory(proj);
    let mut changed = false;
    let keys: Vec<String> = proj.audio.voice.by_speaker.keys().cloned().collect();
    for spk in keys {
        let Some(VoiceAssignment::Pack { voice }) = proj.audio.voice.by_speaker.get(&spk).cloned() else {
            continue;
        };
        if let Some(key) = crate::voice_library::canonical_voice_key(voices_dir, &voice, None) {
            if key != voice {
                proj.audio.voice.by_speaker.insert(spk, VoiceAssignment::Pack { voice: key });
                changed = true;
            }
        }
    }
    if changed || proj.audio.voice.name.is_none() {
        let map = proj.audio.voice.by_speaker.clone();
        write_assignments(proj, map);
    }
}

/// Синхронизировать dub_voice у персонажей casting.json с назначениями проекта.
pub fn sync_casting(proj: &Project, project_dir: &Path) {
    let path = project_dir.join("casting.json");
    let Some(mut casting) = dub_faces::load_casting(&path) else { return };
    let map = effective_assignments(proj);
    let mut changed = false;
    for ch in &mut casting.characters {
        for spk in &ch.speaker_ids {
            if let Some(a) = map.get(&speaker_key(Some(spk.as_str()))) {
                let want = match a {
                    VoiceAssignment::Clone => "clone".to_string(),
                    VoiceAssignment::Pack { voice } => voice.clone(),
                };
                if ch.dub_voice != want {
                    ch.dub_voice = want;
                    changed = true;
                }
            }
        }
    }
    if changed {
        let _ = dub_faces::save_casting(&path, &casting);
    }
}

/// Применить ручное назначение из PATCH {op:"voice_assign", speaker, voice?, pack?}.
pub fn apply_manual_patch(
    proj: &mut Project,
    edit: &Value,
    voices_dir: &Path,
    project_dir: &Path,
    canonicalize: bool,
) -> Result<(), (u16, String)> {
    let speaker = edit
        .get("speaker")
        .and_then(|v| v.as_str())
        .map(|s| speaker_key(Some(s)))
        .ok_or((400, "missing speaker".to_string()))?;
    let raw = edit.get("voice").and_then(|v| v.as_str()).map(str::trim).unwrap_or("");
    let pack = edit.get("pack").and_then(|v| v.as_str());
    let voice = if raw.is_empty() || raw == CLONE_SLOT || raw.eq_ignore_ascii_case("clone") {
        None
    } else if canonicalize {
        Some(
            crate::voice_library::canonical_voice_key(voices_dir, raw, pack)
                .unwrap_or_else(|| raw.to_string()),
        )
    } else {
        Some(raw.to_string())
    };
    let was_voice = proj.audio.voice.mode == "voice";
    let changed = set_assignment(proj, &speaker, voice) || !was_voice;
    proj.audio.voice.mode = "voice".to_string();
    proj.audio.mix_dirty = true;
    if changed {
        for seg in &mut proj.segments {
            if !was_voice || speaker_key(seg.speaker.as_deref()) == speaker {
                crate::segment_cache::invalidate_audio(seg);
            }
        }
    }
    sync_casting(proj, project_dir);
    Ok(())
}

/// После PATCH recast: нормализовать карту/CSV, при необходимости синхронизировать кастинг.
pub fn after_recast(proj: &mut Project, voices_dir: &Path, project_dir: &Path, canonicalize: bool) {
    if proj.audio.voice.mode == "voice" {
        migrate_in_memory(proj);
        if canonicalize {
            canonicalize_assignments(proj, voices_dir);
        }
        let map = proj.audio.voice.by_speaker.clone();
        write_assignments(proj, map);
        sync_casting(proj, project_dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dub_core::Segment;

    fn seg(id: &str, spk: &str) -> Segment {
        Segment { id: id.into(), speaker: Some(spk.into()), ..Default::default() }
    }

    #[test]
    fn legacy_empty_slot_keeps_old_first_named_fallback() {
        let mut p = Project::default();
        p.audio.voice.mode = "voice".into();
        p.audio.voice.name = Some("A,,C".into());
        p.segments = vec![seg("s0", "0"), seg("s1", "1"), seg("s2", "2")];
        let map = effective_assignments(&p);
        assert_eq!(map["0"], VoiceAssignment::Pack { voice: "A".into() });
        assert_eq!(map["1"], VoiceAssignment::Pack { voice: "A".into() });
        assert_eq!(map["2"], VoiceAssignment::Pack { voice: "C".into() });
    }

    #[test]
    fn explicit_clone_slot_is_clone_not_fallback() {
        let mut p = Project::default();
        p.audio.voice.mode = "voice".into();
        p.audio.voice.name = Some("A,-,C".into());
        p.segments = vec![seg("s0", "0"), seg("s1", "1"), seg("s2", "2")];
        let map = effective_assignments(&p);
        assert_eq!(map["1"], VoiceAssignment::Clone);
    }

    #[test]
    fn adding_speaker_does_not_shift_existing_assignments() {
        let mut p = Project::default();
        p.audio.voice.mode = "voice".into();
        p.audio.voice.by_speaker.insert("0".into(), VoiceAssignment::Pack { voice: "A".into() });
        p.audio.voice.by_speaker.insert("1".into(), VoiceAssignment::Clone);
        p.segments = vec![seg("s0", "0"), seg("s1", "1")];
        migrate_in_memory(&mut p);
        // Добавили спикера "10" (лексикографически между 1 и 2) и "2".
        p.segments.push(seg("s2", "10"));
        p.segments.push(seg("s3", "2"));
        let map = effective_assignments(&p);
        assert_eq!(map["0"], VoiceAssignment::Pack { voice: "A".into() });
        assert_eq!(map["1"], VoiceAssignment::Clone);
        assert_eq!(map["10"], VoiceAssignment::Clone);
        assert_eq!(map["2"], VoiceAssignment::Clone);
    }

    #[test]
    fn write_assignments_emits_explicit_clone_csv() {
        let mut p = Project::default();
        p.audio.voice.mode = "voice".into();
        p.segments = vec![seg("s0", "0"), seg("s1", "1")];
        let mut m = BTreeMap::new();
        m.insert("0".into(), VoiceAssignment::Pack { voice: "PackA/Bob".into() });
        m.insert("1".into(), VoiceAssignment::Clone);
        write_assignments(&mut p, m);
        assert_eq!(p.audio.voice.name.as_deref(), Some("PackA/Bob,-"));
        assert_eq!(p.audio.voice.by_speaker["1"], VoiceAssignment::Clone);
    }
}
