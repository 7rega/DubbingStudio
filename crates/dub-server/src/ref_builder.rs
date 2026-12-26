//! Планировщик и сборщик референсов голоса (identity-ref + alt-ref) для клонирования.
//!
//! Ключевые принципы:
//! - Целевая длина и все пороги масштабируются от настройки `higgs_ref_secs` (`target = 4/6/8/12` с).
//! - Приоритет у цельного чистого фрагмента в зоне `ideal_lo..=target`; склейка нескольких фраз
//!   выполняется только если цельного нужной длины нет.
//! - Оверлапы проверяются по ВСЕМ не-hidden сегментам проекта (включая фразы без перевода и с `seg.voice`).
//! - Акустическая фильтрация (F0 относительно медианы спикера + WeSpeaker-центроид) отсеивает выкрики,
//!   ошибки диаризации и мисклики при ручной разметке актёров.
//! - `alt_ref` собирается из непересекающихся с `main_ref` чистых сегментов и проверяется на совпадение
//!   голоса с `main_ref`; если чистого остатка меньше `min_alt`, `alt_ref` не создаётся (`None`).
//! - Кэш `ref_spk{stag}.wav` снабжается манифестом `ref_spk{stag}.meta.json` для автоматической
//!   инвалидации при правках актёров/таймингов или смене `ref_secs` / `ref_sr` / `smart_ref_trim`.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use dub_core::Segment;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::f0;
use crate::media;
use crate::render::{count_speech_chars, Progress};
use crate::voice_qc::{self, VoiceQc, VoiceRefSig};
use crate::wavio;

/// Версия алгоритма сборки рефов (инкремент автоматически сбрасывает устаревшие кэши).
pub const REF_ALGO_VERSION: u32 = 2;
/// Пауза между склеенными фразами одного спикера (мс).
pub const REF_PAUSE_MS: u32 = 250;
pub const REF_PAUSE_SECS: f64 = REF_PAUSE_MS as f64 / 1000.0;
/// Защитный буфер до речи другого спикера (сек) для высшей категории чистоты.
pub const REF_OVERLAP_BUFFER_SECS: f64 = 0.12;
/// Предпочтительная минимальная длина одного фрагмента при склейке (сек).
const REF_MIN_PIECE_SECS: f64 = 1.0;
/// Аварийный нижний порог фрагмента, если у спикера совсем мало речи (сек).
const REF_EMERGENCY_MIN_PIECE_SECS: f64 = 0.7;
/// Коридор адекватной плотности произносимых символов/сек (без тегов и пунктуации).
const REF_MIN_CPS: f64 = 6.0;
const REF_MAX_CPS: f64 = 26.0;
const REF_IDEAL_CPS: f64 = 14.0;
/// Минимальный косинус WeSpeaker для принадлежности куска к центроиду спикера и совместимости `alt_ref`.
const REF_MIN_TIMBRE_COS: f32 = 0.30;
/// Порог разницы F0 (Гц) при противоположном уверенном поле для браковки `alt_ref`.
const REF_ALT_GENDER_DELTA_HZ: f64 = 35.0;
/// Порог количества реплик, начиная с которого самая первая реплика слегка штрафуется.
const REF_SOFT_PENALIZE_FIRST_ABOVE: usize = 4;

/// Масштабируемая конфигурация длин относительно `ref_secs`.
#[derive(Clone, Copy, Debug)]
pub struct RefPlanConfig {
    pub target_secs: f64,
    pub ideal_lo: f64,
    pub min_alt: f64,
    pub pause_secs: f64,
}

impl RefPlanConfig {
    pub fn from_ref_secs(ref_secs: f64) -> Self {
        let target_secs = ref_secs.clamp(2.0, 60.0);
        let ideal_lo = (target_secs * 0.70).max(2.5_f64.min(target_secs));
        let min_alt = if target_secs >= 8.0 {
            (target_secs * 0.50).max(4.0)
        } else {
            target_secs * 0.50
        };
        Self {
            target_secs,
            ideal_lo,
            min_alt,
            pause_secs: REF_PAUSE_SECS,
        }
    }
}

/// Один кандидат-фрагмент речи спикера.
#[derive(Clone, Debug)]
pub struct RefPiece {
    pub seg_idx: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// true = `text` точно соответствует интервалу `[start, end]` (без слепого обрезания без `words`).
    pub exact_text: bool,
    /// 2 = чистый с буфером >= 120 мс; 1 = без прямого оверлапа; 0 = есть оверлап (аварийный фолбэк).
    pub cleanliness: u8,
    pub cps: f64,
    pub score: f64,
    pub sig: Option<VoiceRefSig>,
}

impl RefPiece {
    pub fn dur(&self) -> f64 {
        (self.end - self.start).max(0.0)
    }
}

/// Итоговый план одного референса (цельного или склеенного).
#[derive(Clone, Debug)]
pub struct PlannedRef {
    pub pieces: Vec<RefPiece>,
    pub total_dur: f64,
    pub stitched: bool,
}

impl PlannedRef {
    pub fn spans(&self) -> Vec<(f64, f64)> {
        self.pieces.iter().map(|p| (p.start, p.end)).collect()
    }

    pub fn exact_joined_text(&self) -> Option<String> {
        if self.pieces.is_empty() || self.pieces.iter().any(|p| !p.exact_text) {
            return None;
        }
        let joined = self
            .pieces
            .iter()
            .map(|p| p.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if joined.is_empty() {
            None
        } else {
            Some(joined)
        }
    }
}

/// План пары референсов спикера (`main` + опциональный независимый `alt`).
#[derive(Clone, Debug)]
pub struct SpeakerRefPlan {
    pub main: PlannedRef,
    pub alt: Option<PlannedRef>,
}

/// Метаданные кэша референса спикера (`ref_spk{stag}.meta.json`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RefCacheMeta {
    pub algo_version: u32,
    pub ref_secs_key: String,
    pub ref_sr: u32,
    pub smart_ref_trim: bool,
    pub fingerprint: String,
    pub has_alt: bool,
}

/// Готовый набор референсов спикеров для `render.rs`.
pub type SpkRefs = (
    BTreeMap<String, PathBuf>,
    BTreeMap<String, String>,
    BTreeMap<String, (PathBuf, Option<String>)>,
);

/// Нормализованный ключ спикера/актёра (`trim`, пусто -> `"0"`, регистронезависимо).
pub fn normalize_speaker_key(raw: Option<&str>) -> String {
    let t = raw.map(str::trim).unwrap_or("");
    if t.is_empty() {
        "0".to_string()
    } else {
        t.to_lowercase()
    }
}

/// Безопасный ASCII-тег для имени файла референса (с нормализацией имени актёра).
/// Защищает C++ движок (Higgs/audiocpp_engine.dll) под Windows от кириллицы в путях.
pub fn safe_spk_tag(spk: &str) -> String {
    let norm = normalize_speaker_key(Some(spk));
    if norm.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') && !norm.is_empty() {
        norm
    } else {
        format!("u{}", &blake3::hash(norm.as_bytes()).to_hex()[..12])
    }
}

/// Сегмент скрыт пользователем (не должен участвовать в рефах и оверлапах).
fn seg_hidden(s: &Segment) -> bool {
    s.extra.get("hidden").and_then(|v| v.as_bool()).unwrap_or(false)
}

/// Форматированный строковый ключ настройки `ref_secs`.
fn ref_secs_key(ref_secs: f64) -> String {
    format!("{:.2}", ref_secs.clamp(2.0, 60.0))
}

/// Отпечаток всех сегментов спикера и соседних/перекрывающихся реплик других спикеров.
/// Любое добавление/удаление/переназначение реплики актёра, правка текста/таймингов или появление
/// нового оверлапа автоматически инвалидируют кэш именно этого спикера.
pub fn compute_speaker_fingerprint(spk_key: &str, all_segs: &[Segment]) -> String {
    let norm_spk = normalize_speaker_key(Some(spk_key));
    let mut mine: Vec<(String, i64, i64, &str)> = Vec::new();
    let mut mine_ranges: Vec<(f64, f64)> = Vec::new();

    for s in all_segs {
        if seg_hidden(s) {
            continue;
        }
        if normalize_speaker_key(s.speaker.as_deref()) == norm_spk {
            mine.push((
                s.id.clone(),
                (s.start * 1000.0).round() as i64,
                (s.end * 1000.0).round() as i64,
                s.src_text.trim(),
            ));
            mine_ranges.push((s.start, s.end));
        }
    }
    mine.sort_by(|a, b| (a.1, a.2, &a.0).cmp(&(b.1, b.2, &b.0)));

    let mut nearby_others: Vec<(i64, i64, String)> = Vec::new();
    let buf = REF_OVERLAP_BUFFER_SECS;
    for s in all_segs {
        if seg_hidden(s) {
            continue;
        }
        let okey = normalize_speaker_key(s.speaker.as_deref());
        if okey == norm_spk {
            continue;
        }
        let near = mine_ranges
            .iter()
            .any(|&(ms, me)| s.start < me + buf && s.end > ms - buf);
        if near {
            nearby_others.push((
                (s.start * 1000.0).round() as i64,
                (s.end * 1000.0).round() as i64,
                okey,
            ));
        }
    }
    nearby_others.sort();

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"ref-fp-v2|");
    hasher.update(norm_spk.as_bytes());
    hasher.update(b"|mine|");
    for (id, st, en, txt) in mine {
        hasher.update(id.as_bytes());
        hasher.update(b":");
        hasher.update(st.to_string().as_bytes());
        hasher.update(b"-");
        hasher.update(en.to_string().as_bytes());
        hasher.update(b":");
        hasher.update(txt.as_bytes());
        hasher.update(b";");
    }
    hasher.update(b"|other|");
    for (st, en, okey) in nearby_others {
        hasher.update(okey.as_bytes());
        hasher.update(b":");
        hasher.update(st.to_string().as_bytes());
        hasher.update(b"-");
        hasher.update(en.to_string().as_bytes());
        hasher.update(b";");
    }
    hasher.finalize().to_hex().to_string()
}

/// Проверить, что WAV-файл непустой и совпадает с ожидаемой частотой дискретизации `expected_sr`.
fn wav_matches_sr(path: &Path, expected_sr: u32) -> bool {
    if !path.is_file() {
        return false;
    }
    if path.metadata().map(|m| m.len()).unwrap_or(0) == 0 {
        return false;
    }
    match wavio::read_mono_f32(path) {
        Ok((samples, sr)) => !samples.is_empty() && sr == expected_sr,
        Err(_) => false,
    }
}

/// Загрузить кэш референсов спикеров с полной проверкой манифеста (`ref_secs`, `ref_sr`,
/// `smart_ref_trim`, версия алгоритма и отпечаток сегментов/оверлапов).
/// Возвращает `((refs, texts, alts), missing_speakers)`.
pub fn load_cached_speaker_refs_verified(
    wd: &Path,
    speakers: &[String],
    all_segs: &[Segment],
    ref_secs: f64,
    ref_sr: u32,
    smart_ref_on: bool,
) -> (SpkRefs, Vec<String>) {
    let mut refs: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut texts: BTreeMap<String, String> = BTreeMap::new();
    let mut alts: BTreeMap<String, (PathBuf, Option<String>)> = BTreeMap::new();
    let mut missing = Vec::new();
    let want_secs_key = ref_secs_key(ref_secs);

    for spk in speakers {
        let key = normalize_speaker_key(Some(spk));
        let stag = safe_spk_tag(&key);
        let ref_wav = wd.join(format!("ref_spk{stag}.wav"));
        let ref_txt = wd.join(format!("ref_spk{stag}.txt"));
        let meta_path = wd.join(format!("ref_spk{stag}.meta.json"));

        let meta_ok = std::fs::read_to_string(&meta_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<RefCacheMeta>(&raw).ok())
            .filter(|m| {
                m.algo_version == REF_ALGO_VERSION
                    && m.ref_secs_key == want_secs_key
                    && m.ref_sr == ref_sr
                    && m.smart_ref_trim == smart_ref_on
                    && m.fingerprint == compute_speaker_fingerprint(&key, all_segs)
            });

        let Some(meta) = meta_ok else {
            missing.push(key);
            continue;
        };

        if !wav_matches_sr(&ref_wav, ref_sr) || !ref_txt.is_file() {
            missing.push(key);
            continue;
        }

        let alt_wav = wd.join(format!("ref_alt_spk{stag}.wav"));
        let alt_txt = wd.join(format!("ref_alt_spk{stag}.txt"));
        if meta.has_alt {
            if !wav_matches_sr(&alt_wav, ref_sr) {
                missing.push(key);
                continue;
            }
            let at = std::fs::read_to_string(&alt_txt)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            alts.insert(key.clone(), (alt_wav, at));
        }

        let t = std::fs::read_to_string(&ref_txt)
            .unwrap_or_default()
            .trim()
            .to_string();
        refs.insert(key.clone(), ref_wav);
        if !t.is_empty() {
            texts.insert(key, t);
        }
    }

    ((refs, texts, alts), missing)
}

/// Поджать границы сегмента по пословным таймстемпам `words`, если они присутствуют.
fn segment_active_bounds(s: &Segment) -> Option<(f64, f64)> {
    let maybe_words = s
        .extra
        .get("words")
        .and_then(|v| v.as_array())
        .filter(|w| !w.is_empty());
    if let Some(words) = maybe_words {
        if let (Some(first_start), Some(last_end)) = (
            words.first().and_then(|w| w.get("start")).and_then(|v| v.as_f64()),
            words.last().and_then(|w| w.get("end")).and_then(|v| v.as_f64()),
        ) {
            if last_end > first_start && first_start >= 0.0 {
                let start = (first_start - 0.020).max(s.start).max(0.0);
                let end = (last_end + 0.030).min(s.end);
                if end > start + 0.05 {
                    return Some((start, end));
                }
            }
        }
    }
    let start = s.start.max(0.0);
    let end = s.end;
    if end > start + 0.05 {
        Some((start, end))
    } else {
        None
    }
}

/// Подрезать интервал сегмента сверху до `max_dur` с синхронизацией текста по `words`.
fn trim_piece_to_cap(s: &Segment, start: f64, end: f64, max_dur: f64) -> (f64, f64, String, bool) {
    let raw_text = s.src_text.trim();
    if end - start <= max_dur + 0.05 {
        return (start, end, raw_text.to_string(), !raw_text.is_empty());
    }

    let maybe_words = s
        .extra
        .get("words")
        .and_then(|v| v.as_array())
        .filter(|w| !w.is_empty());
    if let Some(words) = maybe_words {
        let mut fitting_words: Vec<&str> = Vec::new();
        let mut last_end = start;
        for w in words {
            let Some(we) = w.get("end").and_then(|v| v.as_f64()) else {
                continue;
            };
            if we <= start + max_dur + 0.03 {
                if let Some(wt) = w
                    .get("word")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                {
                    fitting_words.push(wt);
                    last_end = we;
                }
            } else {
                break;
            }
        }
        let trim_end = (last_end + 0.030).min(start + max_dur).min(end);
        if !fitting_words.is_empty() && trim_end - start >= 0.5 {
            return (start, trim_end, fitting_words.join(" "), true);
        }
    }

    (start, (start + max_dur).min(end), String::new(), false)
}

/// Уровень чистоты интервала относительно ВСЕХ не-hidden сегментов других спикеров.
/// - `2`: нет перекрытия и буфер >= `REF_OVERLAP_BUFFER_SECS` до чужой речи.
/// - `1`: нет прямого перекрытия.
/// - `0`: есть прямое перекрытие с чужим спикером.
pub fn other_speaker_cleanliness(start: f64, end: f64, spk_key: &str, all_segs: &[Segment]) -> u8 {
    let buf = REF_OVERLAP_BUFFER_SECS;
    let mut level = 2u8;
    for o in all_segs {
        if seg_hidden(o) {
            continue;
        }
        if normalize_speaker_key(o.speaker.as_deref()) == spk_key {
            continue;
        }
        if o.start < end && o.end > start {
            return 0;
        }
        if o.start < end + buf && o.end > start - buf {
            level = 1;
        }
    }
    level
}

/// Оценка качества одного кандидата (монотонно поощряет приближение к `target_secs`, без штрафа > 9с).
pub fn score_candidate(
    dur: f64,
    cps: f64,
    cleanliness: u8,
    is_first_of_many: bool,
    cfg: &RefPlanConfig,
) -> f64 {
    let cps_score = if cps < REF_MIN_CPS || cps > REF_MAX_CPS {
        0.20
    } else {
        (1.0 - (cps - REF_IDEAL_CPS).abs() / REF_IDEAL_CPS).clamp(0.30, 1.0)
    };

    let dur_score = if dur >= cfg.ideal_lo && dur <= cfg.target_secs + 0.05 {
        let span = (cfg.target_secs - cfg.ideal_lo).max(0.1);
        0.85 + 0.15 * ((dur - cfg.ideal_lo) / span).clamp(0.0, 1.0)
    } else if dur > cfg.target_secs + 0.05 {
        0.92
    } else {
        (dur / cfg.ideal_lo.max(0.1)).clamp(0.15, 0.99) * 0.80
    };

    let clean_bonus = match cleanliness {
        2 => 1.0,
        1 => 0.82,
        _ => 0.25,
    };
    let first_pen = if is_first_of_many { 0.90 } else { 1.0 };
    cps_score * dur_score * clean_bonus * first_pen
}

/// Собрать все кандидаты конкретного спикера из полного списка `all_segs`.
pub fn gather_speaker_candidates(
    spk_key: &str,
    all_segs: &[Segment],
    cfg: &RefPlanConfig,
) -> Vec<RefPiece> {
    let norm_spk = normalize_speaker_key(Some(spk_key));
    let mine: Vec<(usize, &Segment)> = all_segs
        .iter()
        .enumerate()
        .filter(|(_, s)| !seg_hidden(s) && normalize_speaker_key(s.speaker.as_deref()) == norm_spk)
        .collect();
    if mine.is_empty() {
        return Vec::new();
    }

    let penalize_first = mine.len() > REF_SOFT_PENALIZE_FIRST_ABOVE;
    let first_seg_idx = mine[0].0;

    let mut out = Vec::with_capacity(mine.len());
    for (seg_idx, s) in mine {
        let Some((raw_st, raw_en)) = segment_active_bounds(s) else {
            continue;
        };
        let cleanliness = other_speaker_cleanliness(raw_st, raw_en, &norm_spk, all_segs);
        let (start, end, text, exact_text) = trim_piece_to_cap(s, raw_st, raw_en, cfg.target_secs);
        let dur = (end - start).max(0.0);
        if dur < 0.05 {
            continue;
        }
        let speech_chars = if !text.is_empty() {
            count_speech_chars(&text)
        } else {
            count_speech_chars(&s.src_text)
        };
        let src_dur = if !text.is_empty() {
            dur
        } else {
            (raw_en - raw_st).max(0.1)
        };
        let cps = speech_chars as f64 / src_dur.max(0.1);
        let score = score_candidate(dur, cps, cleanliness, penalize_first && seg_idx == first_seg_idx, cfg);
        out.push(RefPiece {
            seg_idx,
            start,
            end,
            text,
            exact_text,
            cleanliness,
            cps,
            score,
            sig: None,
        });
    }
    out
}

fn median_f0_of(pieces: &[RefPiece]) -> Option<f64> {
    let mut vals: Vec<f64> = pieces
        .iter()
        .filter_map(|p| p.sig.as_ref()?.f0)
        .filter(|&f| (60.0..=400.0).contains(&f))
        .collect();
    if vals.len() < 3 {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(vals[vals.len() / 2])
}

fn centroid_embedding_of(pieces: &[RefPiece]) -> Option<Vec<f32>> {
    // Предпочитаем более длинные чистые куски для расчёта устойчивого центроида.
    let eligible: Vec<&RefPiece> = {
        let strong: Vec<&RefPiece> = pieces
            .iter()
            .filter(|p| p.cleanliness >= 1 && p.dur() >= 1.8 && p.sig.as_ref().and_then(|s| s.embedding.as_ref()).is_some())
            .collect();
        if strong.len() >= 2 {
            strong
        } else {
            pieces
                .iter()
                .filter(|p| p.sig.as_ref().and_then(|s| s.embedding.as_ref()).is_some())
                .collect()
        }
    };
    if eligible.len() < 3 {
        return None;
    }
    let dim = eligible[0].sig.as_ref()?.embedding.as_ref()?.len();
    if dim == 0 {
        return None;
    }
    let mut acc = vec![0.0_f64; dim];
    let mut total_w = 0.0_f64;
    for p in eligible {
        let Some(emb) = p.sig.as_ref().and_then(|s| s.embedding.as_deref()) else {
            continue;
        };
        if emb.len() != dim {
            continue;
        }
        let w = p.dur().clamp(0.5, 10.0) * if p.cleanliness >= 2 { 1.2 } else { 1.0 };
        for (a, &e) in acc.iter_mut().zip(emb.iter()) {
            *a += (e as f64) * w;
        }
        total_w += w;
    }
    if total_w <= 0.0 {
        return None;
    }
    let norm = acc.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-8 {
        return None;
    }
    Some(acc.into_iter().map(|v| (v / norm) as f32).collect())
}

/// Отфильтровать выбросы по собственному диапазону F0 спикера (защита от криков/фальцета
/// без отсечения естественно высоких женских/детских голосов) и по косинусу к WeSpeaker-центроиду.
pub fn filter_acoustic_outliers(pieces: Vec<RefPiece>, min_cos: f32) -> Vec<RefPiece> {
    if pieces.len() < 3 {
        return pieces;
    }
    let med_f0 = median_f0_of(&pieces);
    let centroid = centroid_embedding_of(&pieces);
    if med_f0.is_none() && centroid.is_none() {
        return pieces;
    }

    let kept: Vec<RefPiece> = pieces
        .iter()
        .filter(|p| {
            if let (Some(med), Some(f)) = (med_f0, p.sig.as_ref().and_then(|s| s.f0)) {
                if f > med * 1.55 || f < med * 0.60 {
                    return false;
                }
            }
            if let (Some(ref c), Some(emb)) = (&centroid, p.sig.as_ref().and_then(|s| s.embedding.as_deref())) {
                if wavio::cosine_similarity(emb, c) < min_cos {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    let kept_dur: f64 = kept.iter().map(RefPiece::dur).sum();
    if !kept.is_empty() && kept_dur >= REF_MIN_PIECE_SECS {
        kept
    } else {
        pieces
    }
}

/// Проверить совместимость пола и тембра между двумя сигнатурами (`alt_ref` vs `main_ref`).
pub fn signatures_compatible(main_sig: &VoiceRefSig, alt_sig: &VoiceRefSig, min_cos: f32) -> bool {
    if let (Some(mg), Some(ag), Some(mf0), Some(af0)) =
        (main_sig.gender, alt_sig.gender, main_sig.f0, alt_sig.f0)
    {
        if mg != ag && (af0 - mf0).abs() > REF_ALT_GENDER_DELTA_HZ {
            return false;
        }
    }
    if let (Some(me), Some(ae)) = (main_sig.embedding.as_deref(), alt_sig.embedding.as_deref()) {
        if wavio::cosine_similarity(me, ae) < min_cos {
            return false;
        }
    }
    true
}

fn acoustic_affinity(anchor: &RefPiece, cand: &RefPiece) -> f64 {
    let mut bonus = 0.0;
    if let (Some(asig), Some(csig)) = (&anchor.sig, &cand.sig) {
        if let (Some(af0), Some(cf0)) = (asig.f0, csig.f0) {
            if af0 > 0.0 {
                let rel = (cf0 - af0).abs() / af0;
                bonus += (1.0 - (rel / 0.35)).clamp(0.0, 1.0) * 0.25;
            }
        }
        if let (Some(ae), Some(ce)) = (asig.embedding.as_deref(), csig.embedding.as_deref()) {
            let cos = wavio::cosine_similarity(ae, ce) as f64;
            bonus += cos.clamp(0.0, 1.0) * 0.35;
        }
    }
    bonus
}

fn ranges_overlap(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 < b.1 && a.1 > b.0
}

fn choose_effective_pool(pool: &[RefPiece], min_piece: f64, prefer_target: f64) -> Vec<RefPiece> {
    let tier2: Vec<RefPiece> = pool
        .iter()
        .filter(|p| p.cleanliness >= 2 && p.dur() >= min_piece)
        .cloned()
        .collect();
    let tier2_dur: f64 = tier2.iter().map(RefPiece::dur).sum();
    if tier2_dur >= prefer_target {
        return tier2;
    }

    let clean_no_overlap: Vec<RefPiece> = pool
        .iter()
        .filter(|p| p.cleanliness >= 1 && p.dur() >= min_piece)
        .cloned()
        .collect();
    if !clean_no_overlap.is_empty() {
        return clean_no_overlap;
    }

    pool.iter().filter(|p| p.dur() >= min_piece).cloned().collect()
}

fn pick_best_plan(
    raw_pool: &[RefPiece],
    cfg: &RefPlanConfig,
    min_required_dur: f64,
    allow_overlap: bool,
) -> Option<PlannedRef> {
    if raw_pool.is_empty() {
        return None;
    }

    let filtered: Vec<RefPiece> = if allow_overlap {
        raw_pool.to_vec()
    } else {
        raw_pool.iter().filter(|p| p.cleanliness >= 1).cloned().collect()
    };
    if filtered.is_empty() {
        return None;
    }

    // Сначала нормальные куски >= 1.0 с; при нехватке — >= 0.7 с; в крайнем случае любые >= 0.05 с.
    let mut pool = choose_effective_pool(&filtered, REF_MIN_PIECE_SECS, cfg.ideal_lo);
    let pool_dur: f64 = pool.iter().map(RefPiece::dur).sum();
    if pool_dur < cfg.ideal_lo {
        let wider = choose_effective_pool(&filtered, REF_EMERGENCY_MIN_PIECE_SECS, cfg.ideal_lo);
        if wider.iter().map(RefPiece::dur).sum::<f64>() > pool_dur + 0.2 {
            pool = wider;
        }
    }
    if pool.is_empty() {
        if allow_overlap {
            pool = filtered;
        } else {
            return None;
        }
    }

    // 1. ПРИОРИТЕТ: один цельный фрагмент в целевой зоне ideal_lo..=target_secs (предпочтительно с нормальным CPS).
    if let Some(best_single) = pool
        .iter()
        .filter(|p| p.dur() >= cfg.ideal_lo && p.dur() <= cfg.target_secs + 0.05)
        .max_by(|a, b| {
            (a.cleanliness, a.cps >= REF_MIN_CPS && a.cps <= REF_MAX_CPS)
                .cmp(&(b.cleanliness, b.cps >= REF_MIN_CPS && b.cps <= REF_MAX_CPS))
                .then_with(|| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal))
        })
    {
        let dur = best_single.dur();
        return Some(PlannedRef {
            pieces: vec![best_single.clone()],
            total_dur: dur,
            stitched: false,
        });
    }

    // 2. Склейка нескольких чистых фрагментов, чтобы добрать до target_secs с учётом пауз.
    let mut ordered = pool;
    ordered.sort_by(|a, b| {
        (b.cleanliness, b.cps >= REF_MIN_CPS && b.cps <= REF_MAX_CPS)
            .cmp(&(a.cleanliness, a.cps >= REF_MIN_CPS && a.cps <= REF_MAX_CPS))
            .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| b.dur().partial_cmp(&a.dur()).unwrap_or(std::cmp::Ordering::Equal))
    });

    let anchor = ordered.remove(0);
    let mut chosen = vec![anchor.clone()];
    let mut used_idx: HashSet<usize> = HashSet::new();
    used_idx.insert(anchor.seg_idx);
    let mut used_ranges: Vec<(f64, f64)> = vec![(anchor.start, anchor.end)];
    let mut total_dur = anchor.dur();

    while total_dur < cfg.target_secs - 0.5 && !ordered.is_empty() {
        let budget = cfg.target_secs - total_dur - cfg.pause_secs;
        if budget < REF_EMERGENCY_MIN_PIECE_SECS {
            break;
        }
        let next_pos = ordered
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                !used_idx.contains(&c.seg_idx)
                    && c.dur() <= budget + 0.05
                    && !used_ranges.iter().any(|&r| ranges_overlap(r, (c.start, c.end)))
            })
            .max_by(|(_, a), (_, b)| {
                // Предпочитаем близкие по тембру/F0 и более длинные куски (меньше склеек).
                let ra = a.score + acoustic_affinity(&anchor, a) + (a.dur() / cfg.target_secs) * 0.25;
                let rb = b.score + acoustic_affinity(&anchor, b) + (b.dur() / cfg.target_secs) * 0.25;
                (a.cleanliness >= 1)
                    .cmp(&(b.cleanliness >= 1))
                    .then_with(|| ra.partial_cmp(&rb).unwrap_or(std::cmp::Ordering::Equal))
            })
            .map(|(idx, _)| idx);

        let Some(pos) = next_pos else {
            break;
        };
        let picked = ordered.remove(pos);
        total_dur += cfg.pause_secs + picked.dur();
        used_idx.insert(picked.seg_idx);
        used_ranges.push((picked.start, picked.end));
        chosen.push(picked);
    }

    if total_dur < min_required_dur {
        return None;
    }

    // Хронологический порядок внутри склейки снижает перепады акустики комнаты.
    chosen.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));
    let stitched = chosen.len() > 1;
    Some(PlannedRef {
        pieces: chosen,
        total_dur,
        stitched,
    })
}

/// Спланировать пару `(main_ref, alt_ref)` для одного спикера из его кандидатов.
pub fn plan_speaker_refs(
    candidates: &[RefPiece],
    cfg: &RefPlanConfig,
    want_alt: bool,
) -> Option<SpeakerRefPlan> {
    if candidates.is_empty() {
        return None;
    }

    // Сначала пытаемся собрать основной реф только из неперекрывающихся фрагментов;
    // при полном отсутствии чистых — аварийный фолбэк с разрешением оверлапов.
    let main = pick_best_plan(candidates, cfg, 0.05, false)
        .or_else(|| pick_best_plan(candidates, cfg, 0.05, true))?;

    let alt = if !want_alt {
        None
    } else {
        let used_segs: HashSet<usize> = main.pieces.iter().map(|p| p.seg_idx).collect();
        let used_ranges: Vec<(f64, f64)> = main.pieces.iter().map(|p| (p.start, p.end)).collect();
        let rest: Vec<RefPiece> = candidates
            .iter()
            .filter(|p| {
                p.cleanliness >= 1
                    && !used_segs.contains(&p.seg_idx)
                    && !used_ranges.iter().any(|&r| ranges_overlap(r, (p.start, p.end)))
            })
            .cloned()
            .collect();
        pick_best_plan(&rest, cfg, cfg.min_alt, false)
    };

    Some(SpeakerRefPlan { main, alt })
}

/// Вычислить акустические сигнатуры для кандидатов прямо по предзагруженному mono-буферу вокала.
fn annotate_piece_signatures(
    pieces: &mut [RefPiece],
    vocals: &[f32],
    sr: u32,
    voice_qc: &mut Option<&mut VoiceQc>,
) {
    if vocals.is_empty() || sr == 0 {
        return;
    }
    for p in pieces.iter_mut() {
        let i0 = ((p.start.max(0.0) * sr as f64).round() as usize).min(vocals.len());
        let i1 = ((p.end.max(0.0) * sr as f64).round() as usize).min(vocals.len());
        if i1 <= i0 + (sr as usize / 10) {
            continue;
        }
        let slice = &vocals[i0..i1];
        let sig = if let Some(qc) = voice_qc.as_deref_mut() {
            qc.signature_from_samples(slice, sr)
        } else {
            let f0_val = f0::median_f0(slice, sr);
            let gender = f0_val.and_then(voice_qc::confident_gender);
            VoiceRefSig {
                f0: f0_val,
                gender,
                embedding: None,
            }
        };
        p.sig = Some(sig);
    }
}

/// Материализовать один `PlannedRef` (один или несколько фрагментов) в PCM16 mono WAV на `ref_sr`.
/// Возвращает `true`, если текст кусков остался точным относительно аудио.
fn materialize_planned_ref(
    plan: &PlannedRef,
    vocals_src: &Path,
    out_wav: &Path,
    cfg: &RefPlanConfig,
    ref_sr: u32,
    smart_ref_on: bool,
) -> Result<bool, String> {
    if !plan.stitched && plan.pieces.len() == 1 {
        let p = &plan.pieces[0];
        // Если цельный фрагмент был слепо подрезан без `words` (exact_text == false),
        // ищем естественную паузу внутри [ideal_lo..=target_secs], а не режем посреди слова.
        if smart_ref_on && !p.exact_text && p.dur() >= cfg.ideal_lo {
            if media::trim_smart_ref_sr_with_min(
                vocals_src,
                out_wav,
                p.start,
                cfg.target_secs,
                cfg.ideal_lo,
                ref_sr,
            )
            .is_ok()
            {
                return Ok(false);
            }
        }
    }
    media::concat_reference_spans_sr(vocals_src, &plan.spans(), out_wav, ref_sr, REF_PAUSE_MS)?;
    Ok(plan.exact_joined_text().is_some())
}

fn emit(progress: &Progress, stage: &str, msg: &str) {
    progress(json!({ "stage": stage, "msg": msg }));
}

/// Построить качественные `ref_spk{stag}.wav` (+ `ref_alt_spk{stag}.wav`, `.txt`, `.meta.json`)
/// для списка `target_speakers`, используя полный `all_segs` для проверки оверлапов и добора фраз.
#[allow(clippy::too_many_arguments)]
pub fn build_speaker_refs(
    target_speakers: &[String],
    all_segs: &[Segment],
    vocals_src: &Path,
    ref_sr: u32,
    wd: &Path,
    ref_secs: f64,
    smart_ref_on: bool,
    asr: &mut dyn dub_asr::AsrEngine,
    mut voice_qc: Option<&mut VoiceQc>,
    progress: &Progress,
) -> Result<SpkRefs, String> {
    let mut refs: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut texts: BTreeMap<String, String> = BTreeMap::new();
    let mut alts: BTreeMap<String, (PathBuf, Option<String>)> = BTreeMap::new();

    let mut speakers: Vec<String> = target_speakers
        .iter()
        .map(|s| normalize_speaker_key(Some(s)))
        .collect();
    speakers.sort();
    speakers.dedup();
    if speakers.is_empty() {
        return Ok((refs, texts, alts));
    }

    let cfg = RefPlanConfig::from_ref_secs(ref_secs);
    let vocals_pcm = media::read_mono_at_sr(vocals_src, ref_sr).unwrap_or_default();

    struct BuiltEntry {
        spk: String,
        stag: String,
        main_wav: PathBuf,
        main_plan: PlannedRef,
        main_exact_text: Option<String>,
        alt_wav: Option<PathBuf>,
        alt_plan: Option<PlannedRef>,
        alt_exact_text: Option<String>,
        batch_main_idx: usize,
        batch_alt_idx: Option<usize>,
    }

    let mut entries: Vec<BuiltEntry> = Vec::with_capacity(speakers.len());
    let mut asr_batch: Vec<PathBuf> = Vec::new();

    for spk in speakers {
        let mut cands = gather_speaker_candidates(&spk, all_segs, &cfg);
        if cands.is_empty() {
            continue;
        }
        annotate_piece_signatures(&mut cands, &vocals_pcm, ref_sr, &mut voice_qc);
        let filtered = filter_acoustic_outliers(cands, REF_MIN_TIMBRE_COS);
        let Some(plan) = plan_speaker_refs(&filtered, &cfg, true) else {
            continue;
        };

        let stag = safe_spk_tag(&spk);
        let main_wav = wd.join(format!("ref_spk{stag}.wav"));
        let main_exact_ok = materialize_planned_ref(&plan.main, vocals_src, &main_wav, &cfg, ref_sr, smart_ref_on)?;
        let main_exact_text = if main_exact_ok {
            plan.main.exact_joined_text()
        } else {
            None
        };

        if plan.main.pieces.iter().all(|p| p.cleanliness == 0) {
            emit(
                progress,
                "tts",
                &format!("⚠ спикер {spk}: нет чистых реплик без оверлапа — использован лучший доступный фрагмент"),
            );
        }

        let (alt_wav, alt_plan, alt_exact_text) = if let Some(ap) = plan.alt {
            let aw = wd.join(format!("ref_alt_spk{stag}.wav"));
            match materialize_planned_ref(&ap, vocals_src, &aw, &cfg, ref_sr, smart_ref_on) {
                Ok(alt_exact_ok) => {
                    let compat = if let Some(qc) = voice_qc.as_deref_mut() {
                        let msig = qc.signature_for(&main_wav);
                        let asig = qc.signature_for(&aw);
                        signatures_compatible(&msig, &asig, REF_MIN_TIMBRE_COS)
                    } else {
                        true
                    };
                    if compat {
                        let at = if alt_exact_ok { ap.exact_joined_text() } else { None };
                        (Some(aw), Some(ap), at)
                    } else {
                        let _ = std::fs::remove_file(&aw);
                        let _ = std::fs::remove_file(wd.join(format!("ref_alt_spk{stag}.txt")));
                        emit(
                            progress,
                            "tts",
                            &format!("спикер {spk}: alt-реф отброшен (расхождение пола/тембра с main-рефом)"),
                        );
                        (None, None, None)
                    }
                }
                Err(_) => (None, None, None),
            }
        } else {
            let _ = std::fs::remove_file(wd.join(format!("ref_alt_spk{stag}.wav")));
            let _ = std::fs::remove_file(wd.join(format!("ref_alt_spk{stag}.txt")));
            (None, None, None)
        };

        let batch_main_idx = asr_batch.len();
        asr_batch.push(main_wav.clone());
        let batch_alt_idx = alt_wav.as_ref().map(|p| {
            let idx = asr_batch.len();
            asr_batch.push(p.clone());
            idx
        });

        entries.push(BuiltEntry {
            spk,
            stag,
            main_wav,
            main_plan: plan.main,
            main_exact_text,
            alt_wav,
            alt_plan,
            alt_exact_text,
            batch_main_idx,
            batch_alt_idx,
        });
    }

    // Одна пакетная ASR-транскрипция по уже финальным (цельным или склеенным) WAV.
    let heard: Vec<Option<String>> = if asr_batch.is_empty() {
        Vec::new()
    } else {
        let batch = asr.transcribe_many(&asr_batch, "auto");
        if let Some(err) = batch.error.as_deref() {
            eprintln!("[ref_builder] ASR-пакет: не распознано {}/{}: {err}", batch.failed, asr_batch.len());
            emit(
                progress,
                "tts",
                &format!(
                    "⚠ референсы: ASR не распознал {}/{} файлов — {}",
                    batch.failed,
                    asr_batch.len(),
                    err
                ),
            );
        }
        batch.items
    };

    let want_secs_key = ref_secs_key(ref_secs);
    for e in entries {
        let main_heard = heard
            .get(e.batch_main_idx)
            .and_then(|o| o.as_deref())
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string);
        let final_main_text = main_heard.or(e.main_exact_text).unwrap_or_default();
        let _ = std::fs::write(wd.join(format!("ref_spk{}.txt", e.stag)), &final_main_text);
        if !final_main_text.is_empty() {
            texts.insert(e.spk.clone(), final_main_text.clone());
        }
        refs.insert(e.spk.clone(), e.main_wav);

        let has_alt = if let (Some(aw), Some(ai)) = (e.alt_wav, e.batch_alt_idx) {
            let alt_heard = heard
                .get(ai)
                .and_then(|o| o.as_deref())
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string);
            let final_alt_text = alt_heard.or(e.alt_exact_text);
            if let Some(ref t) = final_alt_text {
                let _ = std::fs::write(wd.join(format!("ref_alt_spk{}.txt", e.stag)), t);
            } else {
                let _ = std::fs::remove_file(wd.join(format!("ref_alt_spk{}.txt", e.stag)));
            }
            alts.insert(e.spk.clone(), (aw, final_alt_text));
            true
        } else {
            false
        };

        let meta = RefCacheMeta {
            algo_version: REF_ALGO_VERSION,
            ref_secs_key: want_secs_key.clone(),
            ref_sr,
            smart_ref_trim: smart_ref_on,
            fingerprint: compute_speaker_fingerprint(&e.spk, all_segs),
            has_alt,
        };
        if let Ok(json_str) = serde_json::to_string(&meta) {
            let _ = std::fs::write(wd.join(format!("ref_spk{}.meta.json", e.stag)), json_str);
        }

        let mode = if e.main_plan.stitched {
            format!("склейка {} фраз", e.main_plan.pieces.len())
        } else {
            "цельный".to_string()
        };
        let alt_desc = match e.alt_plan {
            Some(ref ap) => format!(
                ", alt={:.1}с ({})",
                ap.total_dur,
                if ap.stitched { "склейка" } else { "цельный" }
            ),
            None => ", alt=нет".to_string(),
        };
        emit(
            progress,
            "tts",
            &format!(
                "реф спикера {}: {:.1}с ({}{}), «{}»",
                e.spk,
                e.main_plan.total_dur,
                mode,
                alt_desc,
                final_main_text.chars().take(50).collect::<String>(),
            ),
        );
    }

    Ok((refs, texts, alts))
}

/// Подобрать лучший план одного референса (для кнопки «Голос из спикера:» в `lib.rs`).
pub fn plan_single_speaker_ref(
    spk: &str,
    all_segs: &[Segment],
    vocals_src: Option<&Path>,
    ref_secs: f64,
    mut voice_qc: Option<&mut VoiceQc>,
) -> Option<PlannedRef> {
    let spk_key = normalize_speaker_key(Some(spk));
    let cfg = RefPlanConfig::from_ref_secs(ref_secs);
    let mut cands = gather_speaker_candidates(&spk_key, all_segs, &cfg);
    if cands.is_empty() {
        return None;
    }
    if let Some(vp) = vocals_src.filter(|p| p.is_file()) {
        if let Ok(pcm) = media::read_mono_at_sr(vp, 16_000) {
            annotate_piece_signatures(&mut cands, &pcm, 16_000, &mut voice_qc);
        }
    }
    let filtered = filter_acoustic_outliers(cands, REF_MIN_TIMBRE_COS);
    plan_speaker_refs(&filtered, &cfg, false).map(|p| p.main)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_seg(id: &str, start: f64, end: f64, speaker: &str, src_text: &str) -> Segment {
        Segment {
            id: id.into(),
            start,
            end,
            speaker: Some(speaker.into()),
            src_text: src_text.into(),
            ..Default::default()
        }
    }

    #[test]
    fn test_ref_plan_config_scaling() {
        let c12 = RefPlanConfig::from_ref_secs(12.0);
        assert!((c12.ideal_lo - 8.4).abs() < 1e-6);
        assert!((c12.min_alt - 6.0).abs() < 1e-6);

        let c8 = RefPlanConfig::from_ref_secs(8.0);
        assert!((c8.ideal_lo - 5.6).abs() < 1e-6);
        assert!((c8.min_alt - 4.0).abs() < 1e-6);

        let c6 = RefPlanConfig::from_ref_secs(6.0);
        assert!((c6.ideal_lo - 4.2).abs() < 1e-6);
        assert!((c6.min_alt - 3.0).abs() < 1e-6);

        let c4 = RefPlanConfig::from_ref_secs(4.0);
        assert!((c4.ideal_lo - 2.8).abs() < 1e-6);
        assert!((c4.min_alt - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_single_whole_segment_beats_short_and_skips_stitching() {
        let cfg = RefPlanConfig::from_ref_secs(12.0);
        let segs = vec![
            // Короткая плотная фраза 2.8с (раньше побеждала длинную 10.5с!)
            mk_seg("s1", 0.0, 2.8, "Иван", "Привет как твои дела все отлично супер"),
            mk_seg("s2", 5.0, 7.8, "Иван", "Ну давай быстрее пора выходить уже сейчас"),
            // Цельная чистая фраза 10.5с с естественным темпом ~10 симв/с
            mk_seg(
                "s3",
                20.0,
                30.5,
                "Иван",
                "Мы долго готовились к этой поездке, и наконец сегодня утром все вещи были собраны в дорогу.",
            ),
        ];
        let cands = gather_speaker_candidates("иван", &segs, &cfg);
        assert_eq!(cands.len(), 3);
        let plan = plan_speaker_refs(&cands, &cfg, true).unwrap();
        assert!(!plan.main.stitched, "should pick single whole clip in ideal_lo..=target");
        assert_eq!(plan.main.pieces.len(), 1);
        assert_eq!(plan.main.pieces[0].seg_idx, 2);
        // Остаток: 2.8 + 0.25 + 2.8 = 5.85с < min_alt (6.0с) -> alt_ref не создаётся!
        assert!(plan.alt.is_none(), "short leftover should yield alt=None");
    }

    #[test]
    fn test_stitches_short_phrases_to_target_and_builds_disjoint_alt() {
        let cfg = RefPlanConfig::from_ref_secs(12.0);
        let mut segs = Vec::new();
        // 10 чистых коротких фраз по 2.2с (каждая короче старого порога 2.5с!)
        for i in 0..10 {
            let st = i as f64 * 10.0;
            segs.push(mk_seg(
                &format!("s{i}"),
                st,
                st + 2.2,
                "Анна",
                "Сегодня хорошая погода на улице.",
            ));
        }
        let cands = gather_speaker_candidates("анна", &segs, &cfg);
        let plan = plan_speaker_refs(&cands, &cfg, true).unwrap();
        assert!(plan.main.stitched);
        assert!(plan.main.total_dur >= 8.0 && plan.main.total_dur <= 12.05, "main={}", plan.main.total_dur);
        let alt = plan.alt.expect("remaining clean phrases should build alt_ref");
        assert!(alt.total_dur >= cfg.min_alt && alt.total_dur <= 12.05, "alt={}", alt.total_dur);

        // Полная независимость main и alt
        let main_ids: HashSet<usize> = plan.main.pieces.iter().map(|p| p.seg_idx).collect();
        for p in &alt.pieces {
            assert!(!main_ids.contains(&p.seg_idx));
        }
    }

    #[test]
    fn test_overlap_uses_full_segment_list_even_without_tgt_text() {
        let cfg = RefPlanConfig::from_ref_secs(12.0);
        let segs = vec![
            mk_seg("a1", 0.0, 10.0, "Иван", "Очень длинная фраза героя с перекрытием от другого персонажа рядом."),
            // Нет tgt_text, но реальная речь другого спикера в vocals!
            mk_seg("b1", 4.0, 6.0, "Пётр", "Перебиваю!"),
            mk_seg("a2", 20.0, 29.0, "Иван", "А вот это уже совершенно чистая фраза героя без какого либо шума вокруг."),
        ];
        let cands = gather_speaker_candidates("Иван", &segs, &cfg);
        assert_eq!(cands[0].cleanliness, 0);
        assert_eq!(cands[1].cleanliness, 2);
        let plan = plan_speaker_refs(&cands, &cfg, false).unwrap();
        assert_eq!(plan.main.pieces[0].seg_idx, 2);
    }

    #[test]
    fn test_acoustic_outlier_filter_preserves_high_voice_and_drops_wrong_speaker() {
        let mk_piece = |idx: usize, f0: f64, emb: Vec<f32>| RefPiece {
            seg_idx: idx,
            start: idx as f64 * 10.0,
            end: idx as f64 * 10.0 + 3.0,
            text: "Нормальная чистая речь персонажа".into(),
            exact_text: true,
            cleanliness: 2,
            cps: 11.0,
            score: 0.7,
            sig: Some(VoiceRefSig {
                f0: Some(f0),
                gender: voice_qc::confident_gender(f0),
                embedding: Some(emb),
            }),
        };
        let pieces = vec![
            mk_piece(0, 235.0, vec![0.95, 0.31, 0.0]),
            mk_piece(1, 245.0, vec![0.97, 0.24, 0.0]),
            mk_piece(2, 230.0, vec![0.96, 0.28, 0.0]),
            // Ошибочно размеченный мужской спикер с другим тембром и низким F0
            mk_piece(3, 110.0, vec![0.0, 0.0, 1.0]),
        ];
        let kept = filter_acoustic_outliers(pieces, REF_MIN_TIMBRE_COS);
        assert_eq!(kept.len(), 3);
        assert!(kept.iter().all(|p| p.seg_idx != 3));
    }

    #[test]
    fn test_cache_manifest_hit_and_invalidation() {
        let tmp = std::env::temp_dir().join(format!("test_ref_meta_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let segs_v1 = vec![mk_seg("s1", 0.0, 5.0, "Иван", "Привет мир")];
        let stag = safe_spk_tag("Иван");
        assert_eq!(stag, safe_spk_tag("иван "));

        let wav = tmp.join(format!("ref_spk{stag}.wav"));
        let txt = tmp.join(format!("ref_spk{stag}.txt"));
        let meta_path = tmp.join(format!("ref_spk{stag}.meta.json"));
        let samples = vec![0.1_f32; 16_000];
        media::write_pcm16_mono_wav(&wav, &samples, 16_000).unwrap();
        std::fs::write(&txt, "Привет мир").unwrap();

        let meta = RefCacheMeta {
            algo_version: REF_ALGO_VERSION,
            ref_secs_key: ref_secs_key(12.0),
            ref_sr: 16_000,
            smart_ref_trim: true,
            fingerprint: compute_speaker_fingerprint("Иван", &segs_v1),
            has_alt: false,
        };
        std::fs::write(&meta_path, serde_json::to_string(&meta).unwrap()).unwrap();

        let needed = vec!["иван".to_string()];
        // 1. Точное совпадение -> cache hit
        let ((refs, texts, _), missing) =
            load_cached_speaker_refs_verified(&tmp, &needed, &segs_v1, 12.0, 16_000, true);
        assert!(missing.is_empty());
        assert_eq!(refs.get("иван"), Some(&wav));
        assert_eq!(texts.get("иван").map(String::as_str), Some("Привет мир"));

        // 2. Смена ref_secs -> miss
        let (_, missing_secs) =
            load_cached_speaker_refs_verified(&tmp, &needed, &segs_v1, 8.0, 16_000, true);
        assert_eq!(missing_secs, vec!["иван".to_string()]);

        // 3. Смена ref_sr -> miss
        let (_, missing_sr) =
            load_cached_speaker_refs_verified(&tmp, &needed, &segs_v1, 12.0, 44_100, true);
        assert_eq!(missing_sr, vec!["иван".to_string()]);

        // 4. Добавили новую фразу актёру -> miss
        let mut segs_v2 = segs_v1.clone();
        segs_v2.push(mk_seg("s2", 10.0, 14.0, "Иван", "Ещё одна фраза"));
        let (_, missing_seg) =
            load_cached_speaker_refs_verified(&tmp, &needed, &segs_v2, 12.0, 16_000, true);
        assert_eq!(missing_seg, vec!["иван".to_string()]);

        // 5. Появился оверлап другого спикера -> miss
        let mut segs_v3 = segs_v1.clone();
        segs_v3.push(mk_seg("s3", 3.0, 6.0, "Пётр", "Перебивание"));
        let (_, missing_ov) =
            load_cached_speaker_refs_verified(&tmp, &needed, &segs_v3, 12.0, 16_000, true);
        assert_eq!(missing_ov, vec!["иван".to_string()]);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
