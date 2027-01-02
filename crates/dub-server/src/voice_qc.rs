//! Пост-контроль тембра/пола (WeSpeaker + F0) и нарезка длинных многопредложных фраз на чанки.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use dub_core::Segment;
use dub_faces::{wespeaker_path, VoiceEmbedder};

use crate::f0::{self, Gender};
use crate::media;
use crate::wavio;

/// Порог косинусного сходства WeSpeaker по умолчанию для кросс-язычного клонирования.
const DEFAULT_VOICE_COS_THRESHOLD: f32 = 0.30;
/// Порог косинусного сходства WeSpeaker при подборе длинного якоря к Emo-Ref (один язык оригинала).
const DEFAULT_ANCHOR_MIN_COS: f32 = 0.32;
/// При высоком косинусе WeSpeaker допускаем выход разницы F0 за 35 Гц в серой зоне (150..=170 Гц) на эмоциях.
const GRAY_F0_OVERRIDE_MIN_COS: f32 = 0.38;
/// Порог длительности Emo-Ref (сек), ниже которого для Drama 3 подклеивается длинный якорь.
pub const COMPOSITE_EMO_REF_MAX_SECS: f64 = 3.6;
/// Пауза между длинным якорем и Emo-Ref в композитном референсе (мс).
pub const COMPOSITE_EMO_REF_GAP_MS: u32 = 250;
/// Максимальная медиана F0 (Гц) для спокойного якоря тембра (отсекает выкрики/фальцет).
const MAX_ANCHOR_F0_HZ: f64 = 265.0;
const ANCHOR_MIN_SECS: f64 = 3.0;
const ANCHOR_MAX_SECS: f64 = 7.0;
const ANCHOR_COMPACT_SPLIT_SECS: f64 = 4.5;
const ANCHOR_POOL_LIMIT: usize = 48;
/// Ширина пограничной зоны cos: при совпадении высоты F0 снижаем порог на эту величину.
const TIMBRE_BAND_WIDTH: f32 = 0.04;
/// Максимальное относительное отклонение F0 для допуска в пограничной зоне при одном уверенном поле (~±2.5 полутона).
const F0_BAND_MAX_REL_DIFF: f64 = 0.16;
/// Более строгий относительный допуск F0, когда хотя бы один сигнал попал в серую зону (150..=170 Гц).
const F0_BAND_GRAY_MAX_REL_DIFF: f64 = 0.10;
/// Нижняя и верхняя границы «серой зоны» F0 (Гц), внутри которой пол не считается уверенным.
const CONFIDENT_MALE_MAX_HZ: f64 = 150.0;
const CONFIDENT_FEMALE_MIN_HZ: f64 = 170.0;
const GENDER_FLIP_MIN_DELTA_HZ: f64 = 35.0;
/// Минимальная длительность синтеза (сек), начиная с которой проверяется эмбеддинг WeSpeaker.
const MIN_EMBED_EVAL_SECS: f64 = 0.70;

/// Акустическая сигнатура аудио-фрагмента (основной тон, уверенный пол, 256-d WeSpeaker).
#[derive(Clone, Debug, Default)]
pub struct VoiceRefSig {
    pub f0: Option<f64>,
    pub gender: Option<Gender>,
    pub embedding: Option<Vec<f32>>,
}

/// Причина браковки дубля по голосу.
#[derive(Clone, Debug, PartialEq)]
pub enum VoiceMismatch {
    GenderFlip { ref_f0: f64, synth_f0: f64 },
    TimbreDrift { cos: f32, threshold: f32 },
}

/// Результат проверки дубля относительно референса.
#[derive(Clone, Debug)]
pub struct VoiceEval {
    pub cos: Option<f32>,
    pub ref_f0: Option<f64>,
    pub synth_f0: Option<f64>,
    pub mismatch: Option<VoiceMismatch>,
}

/// Уверенный пол по F0 вне серой зоны 150..=170 Гц.
pub fn confident_gender(f0_hz: f64) -> Option<Gender> {
    if f0_hz < CONFIDENT_MALE_MAX_HZ {
        Some(Gender::Male)
    } else if f0_hz > CONFIDENT_FEMALE_MIN_HZ {
        Some(Gender::Female)
    } else {
        None
    }
}

/// Перевести mono-сэмплы произвольного SR в 16 кГц в памяти с антиалиасинговым ФНЧ для WeSpeaker.
fn to_16k(samples: &[f32], sr: u32) -> Vec<f32> {
    if sr == 16_000 {
        samples.to_vec()
    } else {
        wavio::resample_antialiased(samples, sr, 16_000)
    }
}

/// Посчитать сигнатуру из сэмплов произвольного SR: F0 берём с исходного `sr`, а эмбеддинг — с 16 кГц.
fn sig_from_samples(samples: &[f32], sr: u32, embedder: &mut Option<VoiceEmbedder>) -> VoiceRefSig {
    let f0_val = f0::median_f0(samples, sr);
    let gender = f0_val.and_then(confident_gender);
    let embedding = embedder.as_mut().and_then(|emb| {
        let s16 = to_16k(samples, sr);
        let max_len = 16_000 * 12;
        let slice = if s16.len() > max_len { &s16[..max_len] } else { &s16 };
        if slice.len() >= 400 {
            emb.embed_samples(slice).ok()
        } else {
            None
        }
    });
    VoiceRefSig {
        f0: f0_val,
        gender,
        embedding,
    }
}

/// Проверка, достаточно ли близки F0 рефа и синтеза для допуска в пограничной зоне косинуса.
fn is_f0_close(ref_sig: &VoiceRefSig, synth_sig: &VoiceRefSig) -> bool {
    let (Some(rf0), Some(sf0)) = (ref_sig.f0, synth_sig.f0) else {
        return false;
    };
    if rf0 <= 0.0 || sf0 <= 0.0 {
        return false;
    }
    let rel_diff = (sf0 - rf0).abs() / rf0;
    match (ref_sig.gender, synth_sig.gender) {
        (Some(rg), Some(sg)) if rg != sg => false,
        (Some(_), Some(_)) => rel_diff <= F0_BAND_MAX_REL_DIFF,
        _ => rel_diff <= F0_BAND_GRAY_MAX_REL_DIFF,
    }
}

/// Чистая проверка совпадения двух сигнатур (обёртка для детерминированных юнит-тестов).
/// Если `cos_threshold <= 0.0`, проверяется только смена пола по F0 (`TimbreDrift` отключён).
#[cfg(test)]
pub fn eval_signatures(
    ref_sig: &VoiceRefSig,
    synth_sig: &VoiceRefSig,
    synth_dur_s: f64,
    cos_threshold: f32,
) -> VoiceEval {
    let cos_lo = if cos_threshold > 0.0 {
        (cos_threshold - TIMBRE_BAND_WIDTH).max(0.15)
    } else {
        0.0
    };
    eval_signatures_split(ref_sig, ref_sig, synth_sig, synth_dur_s, cos_threshold, cos_lo)
}

/// Проверка дубля с разделением эталона пола (`gender_sig`, исходный реф) и эталона тембра (`timbre_sig`, активный/альт-реф).
/// В пограничной зоне `[cos_lo, cos_hi)` дубль допускается, если высота тона `F0` осталась близкой (`is_f0_close`).
pub fn eval_signatures_split(
    gender_sig: &VoiceRefSig,
    timbre_sig: &VoiceRefSig,
    synth_sig: &VoiceRefSig,
    synth_dur_s: f64,
    cos_hi: f32,
    cos_lo: f32,
) -> VoiceEval {
    let cos = match (&timbre_sig.embedding, &synth_sig.embedding) {
        (Some(a), Some(b)) => Some(wavio::cosine_similarity(a, b)),
        _ => None,
    };

    let mut mismatch = None;
    let active_gender_sig = if gender_sig.f0.is_some() { gender_sig } else { timbre_sig };
    if let (Some(rg), Some(sg), Some(rf0), Some(sf0)) = (
        active_gender_sig.gender,
        synth_sig.gender,
        active_gender_sig.f0,
        synth_sig.f0,
    ) {
        if rg != sg && (sf0 - rf0).abs() > GENDER_FLIP_MIN_DELTA_HZ {
            mismatch = Some(VoiceMismatch::GenderFlip {
                ref_f0: rf0,
                synth_f0: sf0,
            });
        }
    }

    if mismatch.is_none() && cos_hi > 0.0 && synth_dur_s >= MIN_EMBED_EVAL_SECS {
        if let Some(c) = cos {
            let lo = cos_lo.clamp(0.0, cos_hi);
            let effective_thr = if is_f0_close(active_gender_sig, synth_sig) {
                lo
            } else {
                cos_hi
            };
            if c < effective_thr {
                mismatch = Some(VoiceMismatch::TimbreDrift {
                    cos: c,
                    threshold: effective_thr,
                });
            }
        }
    }

    VoiceEval {
        cos,
        ref_f0: active_gender_sig.f0,
        synth_f0: synth_sig.f0,
        mismatch,
    }
}

/// Единый числовой скор дубля (принятые дубли без mismatch всегда выше дрейфа; смена пола резко штрафуется).
pub fn voice_rank_score(eval: &VoiceEval) -> f32 {
    match eval.mismatch {
        Some(VoiceMismatch::GenderFlip { .. }) => -10.0 + eval.cos.unwrap_or(0.0),
        Some(VoiceMismatch::TimbreDrift { .. }) => eval.cos.unwrap_or(0.0),
        None => 1.0 + eval.cos.unwrap_or(0.5),
    }
}

/// Верификатор тембра и пола с кэшем эталонных референсов.
pub struct VoiceQc {
    embedder: Option<VoiceEmbedder>,
    ref_cache: HashMap<PathBuf, VoiceRefSig>,
    cos_threshold: f32,
    cos_min_threshold: f32,
    check_timbre: bool,
}

impl VoiceQc {
    pub fn load(models_root: &Path) -> Self {
        let onnx_path = std::env::var("DUB_FACES_WESPEAKER")
            .map(PathBuf::from)
            .unwrap_or_else(|_| wespeaker_path(models_root));
        let embedder = if onnx_path.is_file() {
            VoiceEmbedder::load(&onnx_path).ok()
        } else {
            None
        };
        let cos_threshold = std::env::var("DUB_TTS_VOICE_COS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|v| v.clamp(0.15, 0.85))
            .unwrap_or(DEFAULT_VOICE_COS_THRESHOLD);
        let cos_min_threshold = std::env::var("DUB_TTS_VOICE_COS_MIN")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|v| v.clamp(0.15, cos_threshold))
            .unwrap_or_else(|| (cos_threshold - TIMBRE_BAND_WIDTH).max(0.15));
        Self {
            embedder,
            ref_cache: HashMap::new(),
            cos_threshold,
            cos_min_threshold,
            check_timbre: true,
        }
    }

    pub fn set_check_timbre(&mut self, check_timbre: bool) {
        self.check_timbre = check_timbre;
    }

    pub fn has_embedder(&self) -> bool {
        self.embedder.is_some()
    }

    /// Вычислить сигнатуру напрямую из mono-сэмплов произвольного SR (без записи временного WAV).
    pub fn signature_from_samples(&mut self, samples: &[f32], sr: u32) -> VoiceRefSig {
        if samples.is_empty() || sr == 0 {
            return VoiceRefSig::default();
        }
        sig_from_samples(samples, sr, &mut self.embedder)
    }

    /// Сигнатура референсного WAV (кэшируется по пути).
    pub fn signature_for(&mut self, wav: &Path) -> VoiceRefSig {
        if let Some(cached) = self.ref_cache.get(wav) {
            return cached.clone();
        }
        let sig = match wavio::read_mono_f32(wav) {
            Ok((samples, sr)) if !samples.is_empty() && sr > 0 => {
                sig_from_samples(&samples, sr, &mut self.embedder)
            }
            _ => VoiceRefSig::default(),
        };
        self.ref_cache.insert(wav.to_path_buf(), sig.clone());
        sig
    }

    /// Оценить дубль: пол сверяется с исходным `primary_ref_wav`, тембр — с `active_ref_wav`.
    pub fn evaluate_against(
        &mut self,
        primary_ref_wav: &Path,
        active_ref_wav: &Path,
        synth_samples: &[f32],
        synth_sr: u32,
    ) -> VoiceEval {
        if synth_samples.is_empty() || synth_sr == 0 {
            return VoiceEval {
                cos: None,
                ref_f0: None,
                synth_f0: None,
                mismatch: None,
            };
        }
        let primary_sig = self.signature_for(primary_ref_wav);
        let active_sig = if active_ref_wav == primary_ref_wav {
            primary_sig.clone()
        } else {
            self.signature_for(active_ref_wav)
        };
        let dur_s = synth_samples.len() as f64 / synth_sr as f64;
        let synth_sig = sig_from_samples(synth_samples, synth_sr, &mut self.embedder);
        let (hi, lo) = if self.check_timbre {
            (self.cos_threshold, self.cos_min_threshold)
        } else {
            (0.0, 0.0)
        };
        eval_signatures_split(&primary_sig, &active_sig, &synth_sig, dur_s, hi, lo)
    }
}

/// Опции сэмплинга Drama 3: при ретрае по срыву тембра/пола снижаем `temperature` и `top_p`,
/// а при аппаратном/дефектном ретрае (тишина/обрыв) слегка варьируем температуру и сид.
pub fn drama_attempt_opts(
    base_temp: f64,
    base_seed: Option<u64>,
    fallback_seed: u64,
    attempt: usize,
    tok_part: &str,
    timbre_retry: bool,
) -> String {
    let (temp, top_p) = if attempt == 0 {
        (base_temp.clamp(0.10, 1.50), 0.85_f64)
    } else if timbre_retry {
        match attempt {
            1 => ((base_temp * 0.85).clamp(0.50, 0.70), 0.80),
            2 => ((base_temp * 0.75).clamp(0.48, 0.65), 0.78),
            _ => ((base_temp * 0.70).clamp(0.48, 0.60), 0.78),
        }
    } else {
        let bumped = (base_temp * (1.0 + 0.05 * (attempt as f64).min(4.0))).clamp(0.10, 1.50);
        (bumped, 0.85)
    };
    let d_seed = base_seed
        .map(|s| s.wrapping_add(attempt as u64))
        .unwrap_or(fallback_seed);
    format!("{{\"temperature\":{temp:.2},\"top_p\":{top_p:.2},\"top_k\":4097{tok_part},\"seed\":{d_seed}}}")
}

/// Разбить длинную многопредложную фразу на чанки для Drama 3 (если длина > `max_chars`
/// и есть хотя бы 2 законченных предложения). Ведущие `[теги]` переносятся на каждый чанк.
pub fn split_drama_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.chars().count() <= max_chars {
        return vec![trimmed.to_string()];
    }

    // Выделяем ведущие стилевые теги вида `[whisper] [happy]` для повтора на каждом чанке.
    let mut rest = trimmed;
    let mut prefix_tags = String::new();
    while rest.starts_with('[') {
        if let Some(close) = rest.find(']') {
            let tag = &rest[..=close];
            if !prefix_tags.is_empty() {
                prefix_tags.push(' ');
            }
            prefix_tags.push_str(tag);
            rest = rest[close + 1..].trim_start();
        } else {
            break;
        }
    }

    if rest.is_empty() {
        return vec![trimmed.to_string()];
    }

    // Делим по границам предложений (`.`, `!`, `?`, `…`), не разрывая многоточия `...` и десятичные числа `3.5`.
    let chars: Vec<char> = rest.chars().collect();
    let mut sentences: Vec<String> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let is_term = c == '!' || c == '?' || c == '…' || c == '.';
        if is_term {
            let next = chars.get(i + 1).copied();
            let prev = if i > 0 { chars.get(i - 1).copied() } else { None };
            // Пропускаем повторяющуюся пунктуацию (`...`, `?!`, `!!`) и десятичные числа (`3.5`).
            let is_decimal = c == '.'
                && prev.is_some_and(|p| p.is_ascii_digit())
                && next.is_some_and(|n| n.is_ascii_digit());
            let next_is_term = next.is_some_and(|n| n == '.' || n == '!' || n == '?' || n == '…');
            if !is_decimal && !next_is_term {
                // Захватываем закрывающую кавычку/скобку сразу после точки, если за ней пробел/конец.
                let mut end_idx = i + 1;
                while end_idx < chars.len()
                    && matches!(chars[end_idx], '"' | '»' | ')' | '\'')
                {
                    end_idx += 1;
                }
                let at_boundary = end_idx >= chars.len() || chars[end_idx].is_whitespace();
                if at_boundary {
                    let s: String = chars[start..end_idx].iter().collect();
                    let s = s.trim().to_string();
                    if !s.is_empty() {
                        sentences.push(s);
                    }
                    start = end_idx;
                    while start < chars.len() && chars[start].is_whitespace() {
                        start += 1;
                    }
                    i = start;
                    continue;
                }
            }
        }
        i += 1;
    }
    if start < chars.len() {
        let tail: String = chars[start..].iter().collect();
        let tail = tail.trim().to_string();
        if !tail.is_empty() {
            sentences.push(tail);
        }
    }

    if sentences.len() < 2 {
        return vec![trimmed.to_string()];
    }

    // Сливаем слишком короткие соседние предложения в один чанк, пока не превышен `max_chars`.
    let mut merged: Vec<String> = Vec::new();
    let mut cur = String::new();
    for sent in sentences {
        let cur_len = cur.chars().count();
        let sent_len = sent.chars().count();
        if cur.is_empty() {
            cur = sent;
        } else if cur_len + 1 + sent_len <= max_chars || cur_len < 40 {
            cur.push(' ');
            cur.push_str(&sent);
        } else {
            merged.push(cur);
            cur = sent;
        }
    }
    if !cur.is_empty() {
        merged.push(cur);
    }

    if merged.len() < 2 {
        return vec![trimmed.to_string()];
    }

    merged
        .into_iter()
        .map(|body| {
            if prefix_tags.is_empty() {
                body
            } else {
                format!("{prefix_tags} {body}")
            }
        })
        .collect()
}

/// Склеить сэмплы чанков с мягкими микро-фейдами (8 мс) и естественной паузой `gap_ms`.
pub fn concat_drama_chunks(chunks: &[Vec<f32>], sr: u32, gap_ms: u32) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    if chunks.len() == 1 {
        return chunks[0].clone();
    }
    let gap_samples = ((sr as f64) * (gap_ms as f64) / 1000.0).round() as usize;
    let fade_len = ((sr as f64) * 0.008).round() as usize;
    let total_len: usize = chunks.iter().map(|c| c.len()).sum::<usize>()
        + gap_samples * chunks.len().saturating_sub(1);
    let mut out = Vec::with_capacity(total_len);

    for (idx, chunk) in chunks.iter().enumerate() {
        let mut buf = chunk.clone();
        if !buf.is_empty() && fade_len > 1 {
            let fi = fade_len.min(buf.len() / 2);
            for i in 0..fi {
                let g = (i as f32) / (fi as f32);
                buf[i] *= g;
            }
            let fo = fade_len.min(buf.len() / 2);
            let n = buf.len();
            for i in 0..fo {
                let g = (i as f32) / (fo as f32);
                buf[n - 1 - i] *= g;
            }
        }
        out.extend_from_slice(&buf);
        if idx + 1 < chunks.len() && gap_samples > 0 {
            out.resize(out.len() + gap_samples, 0.0);
        }
    }
    out
}

/// Порог косинуса WeSpeaker при подборе якоря к Emo-Ref (env `DUB_DRAMA_ANCHOR_COS`, дефолт `0.32`).
pub fn anchor_min_cos() -> f32 {
    std::env::var("DUB_DRAMA_ANCHOR_COS")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .map(|v| v.clamp(0.15, 0.90))
        .unwrap_or(DEFAULT_ANCHOR_MIN_COS)
}

/// Признак вручную назначенного имени актёра (непустая строка, не состоящая целиком из ASCII-цифр).
pub fn is_manual_actor_name(raw: Option<&str>) -> bool {
    let t = raw.map(str::trim).unwrap_or("");
    !t.is_empty() && !t.chars().all(|c| c.is_ascii_digit())
}

/// Один чистый длинный якорь голоса для стабилизации тембра короткого Emo-Ref в Drama 3.
#[derive(Clone, Debug)]
pub struct DramaAnchor {
    pub wav_path: PathBuf,
    pub ref_text: String,
    pub speaker: String,
    pub seg_start: f64,
    pub seg_end: f64,
    pub dur: f64,
    pub sig: VoiceRefSig,
}

/// Извлекает границы и синхронный текст для якоря длиной `[min_dur, max_dur]`.
/// Для сегментов длиннее `max_dur` использует пословные таймстемпы `words`, чтобы не терять соответствие `ref_text`.
fn extract_anchor_bounds_and_text(s: &Segment, min_dur: f64, max_dur: f64) -> Option<(f64, f64, String)> {
    let maybe_words = s.extra.get("words").and_then(|v| v.as_array()).filter(|w| !w.is_empty());
    if let Some(words) = maybe_words {
        let first_start = words.first().and_then(|w| w.get("start")).and_then(|v| v.as_f64())?;
        if first_start < 0.0 {
            return None;
        }
        let mut last_end = first_start;
        let mut fitting_words: Vec<&str> = Vec::new();
        for w in words {
            let Some(end_t) = w.get("end").and_then(|v| v.as_f64()) else {
                continue;
            };
            if end_t <= first_start + max_dur + 0.05 {
                if let Some(word_txt) = w.get("word").and_then(|v| v.as_str()).map(str::trim).filter(|t| !t.is_empty()) {
                    fitting_words.push(word_txt);
                    last_end = end_t;
                }
            } else {
                break;
            }
        }
        if fitting_words.len() >= 3 && last_end > first_start {
            let ws = (first_start - 0.020).max(s.start).max(0.0);
            let we = (last_end + 0.030).min(s.end);
            let dur = we - ws;
            if dur >= min_dur && dur <= max_dur + 0.15 {
                return Some((ws, we, fitting_words.join(" ")));
            }
        }
    }

    let dur = s.end - s.start;
    if dur >= min_dur && dur <= max_dur + 0.05 {
        let t = s.src_text.trim();
        if !t.is_empty() {
            return Some((s.start.max(0.0), s.end, t.to_string()));
        }
    }
    None
}

/// Результат подбора длинного якоря к Emo-Ref (с причиной отказа для диагностики).
#[derive(Debug)]
pub enum AnchorMatchResult<'a> {
    Matched { anchor: &'a DramaAnchor, cos: f32 },
    EmptyPool,
    NoEmbedding,
    OverBudget { max_anchor_dur: f64, min_candidate_dur: f64, best_cos: f32 },
    GenderOrF0 { emo_f0: f64, anchor_f0: f64, best_cos: f32 },
    BelowThreshold { best_cos: f32, threshold: f32 },
}

#[derive(Clone, Debug)]
struct AnchorCandidate {
    fi: usize,
    ws: f64,
    we: f64,
    ref_text: String,
    speaker: String,
    score: f64,
}

/// Отбор чистых кандидатов в `[min_dur, max_dur]` в один проход (без обрыва на 4.0 с)
/// с балансировкой по спикерам и наличием как компактных (`< 4.5` с), так и длинных (`>= 4.5` с) якорей.
/// Проверка оверлапов ведётся по полному списку `all_segs` (включая `hidden` и непереведённые реплики).
fn select_anchor_candidates(
    segs: &[(usize, &Segment)],
    all_segs: &[Segment],
    min_dur: f64,
    max_dur: f64,
    limit: usize,
) -> Vec<AnchorCandidate> {
    let mut all: Vec<AnchorCandidate> = Vec::new();
    for &(fi, s) in segs {
        let Some((ws, we, txt)) = extract_anchor_bounds_and_text(s, min_dur, max_dur) else {
            continue;
        };
        let dur = we - ws;
        let cps = txt.chars().count() as f64 / dur.max(0.1);
        if cps < 6.0 {
            continue;
        }
        let spk = crate::ref_builder::normalize_speaker_key(s.speaker.as_deref());
        let overlapped = all_segs.iter().any(|o| {
            o.id != s.id
                && crate::ref_builder::normalize_speaker_key(o.speaker.as_deref()) != spk
                && o.start < we
                && o.end > ws
        });
        if overlapped {
            continue;
        }
        let cps_score = (1.0 - (cps - 14.0).abs() / 14.0).clamp(0.2, 1.0);
        let dur_score = (dur / max_dur).clamp(0.4, 1.0);
        all.push(AnchorCandidate {
            fi,
            ws,
            we,
            ref_text: txt,
            speaker: spk,
            score: cps_score * dur_score,
        });
    }

    if all.len() <= limit {
        all.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        return all;
    }

    let mut by_spk: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, c) in all.iter().enumerate() {
        by_spk.entry(c.speaker.clone()).or_default().push(idx);
    }
    for list in by_spk.values_mut() {
        list.sort_by(|&a, &b| {
            all[b]
                .score
                .partial_cmp(&all[a].score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let mut chosen: Vec<usize> = Vec::with_capacity(limit);
    let mut used: HashSet<usize> = HashSet::new();

    // 1. Сначала гарантируем каждому спикеру до 2 компактных (< 4.5с) и до 2 длинных (>= 4.5с) якорей.
    for indices in by_spk.values() {
        let mut compact_left = 2usize;
        let mut long_left = 2usize;
        for &idx in indices {
            if chosen.len() >= limit {
                break;
            }
            let dur = all[idx].we - all[idx].ws;
            if dur < ANCHOR_COMPACT_SPLIT_SECS && compact_left > 0 {
                compact_left -= 1;
                if used.insert(idx) {
                    chosen.push(idx);
                }
            } else if dur >= ANCHOR_COMPACT_SPLIT_SECS && long_left > 0 {
                long_left -= 1;
                if used.insert(idx) {
                    chosen.push(idx);
                }
            }
            if compact_left == 0 && long_left == 0 {
                break;
            }
        }
    }

    // 2. Оставшиеся слоты добираем по общему скору.
    if chosen.len() < limit {
        let mut rest: Vec<usize> = (0..all.len()).filter(|i| !used.contains(i)).collect();
        rest.sort_by(|&a, &b| {
            all[b]
                .score
                .partial_cmp(&all[a].score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for idx in rest {
            if chosen.len() >= limit {
                break;
            }
            chosen.push(idx);
        }
    }

    chosen.into_iter().map(|i| all[i].clone()).collect()
}

/// Пул чистых длинных якорей оригинального вокала (44.1 кГц) для композитного Emo-Ref.
#[derive(Clone, Debug, Default)]
pub struct DramaAnchorPool {
    anchors: Vec<DramaAnchor>,
}

impl DramaAnchorPool {
    /// Собрать пул чистых длинных фрагментов (`3.0–7.0` с) из оригинального вокала `vocals`.
    /// `all_segs` — полный список `proj.segments` для проверки оверлапов (включая `hidden` и пустые `tgt_text`).
    pub fn build(
        segs: &[(usize, &Segment)],
        all_segs: &[Segment],
        vocals: &Path,
        wd: &Path,
        smart_ref_on: bool,
        qc: &mut VoiceQc,
    ) -> Self {
        let mut pool = Self::default();
        if !vocals.is_file() || segs.is_empty() || !qc.has_embedder() {
            return pool;
        }

        let cands = select_anchor_candidates(segs, all_segs, ANCHOR_MIN_SECS, ANCHOR_MAX_SECS, ANCHOR_POOL_LIMIT);

        for c in cands {
            let wav_path = wd.join(format!("drama_anchor_{}.wav", c.fi));
            if media::trim(vocals, &wav_path, c.ws, c.we.max(c.ws + 0.05), 44_100).is_err() || !wav_path.is_file() {
                continue;
            }
            if smart_ref_on {
                let _ = media::clean_and_align_reference_wav_sr(&wav_path, 44_100);
            }
            let sig = qc.signature_for(&wav_path);
            if sig.embedding.is_none() || sig.f0.is_some_and(|f| f > MAX_ANCHOR_F0_HZ) {
                continue;
            }
            pool.anchors.push(DramaAnchor {
                wav_path,
                ref_text: c.ref_text,
                speaker: crate::ref_builder::normalize_speaker_key(Some(&c.speaker)),
                seg_start: c.ws,
                seg_end: c.we,
                dur: c.we - c.ws,
                sig,
            });
        }

        pool
    }

    pub fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }

    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    /// Подобрать ближайший по голосу WeSpeaker + F0 якорь для `emo_sig` (игнорируя метку спикера диаризации).
    #[allow(dead_code)]
    pub fn best_match_for_emo_ref(
        &self,
        emo_sig: &VoiceRefSig,
        seg_start: f64,
        seg_end: f64,
        max_anchor_dur: f64,
    ) -> AnchorMatchResult<'_> {
        self.best_match_filtered(emo_sig, seg_start, seg_end, max_anchor_dur, anchor_min_cos(), None)
    }

    /// Подобрать якорь для `emo_sig`: если `target_speaker` — вручную назначенное имя актёра,
    /// сначала ищем среди якорей этого же актёра (с проверкой WeSpeaker + F0), и только при неудаче
    /// откатываемся к глобальному пулу. Для числовых ID авто-диаризации — сразу глобальный поиск.
    pub fn best_match_for_emo_ref_with_speaker(
        &self,
        emo_sig: &VoiceRefSig,
        seg_start: f64,
        seg_end: f64,
        max_anchor_dur: f64,
        target_speaker: Option<&str>,
    ) -> AnchorMatchResult<'_> {
        let min_cos = anchor_min_cos();
        if is_manual_actor_name(target_speaker) {
            let norm = crate::ref_builder::normalize_speaker_key(target_speaker);
            let same_actor = self.best_match_filtered(
                emo_sig,
                seg_start,
                seg_end,
                max_anchor_dur,
                min_cos,
                Some(&norm),
            );
            if matches!(same_actor, AnchorMatchResult::Matched { .. }) {
                return same_actor;
            }
        }
        self.best_match_filtered(emo_sig, seg_start, seg_end, max_anchor_dur, min_cos, None)
    }

    #[cfg(test)]
    fn best_match_with_threshold(
        &self,
        emo_sig: &VoiceRefSig,
        seg_start: f64,
        seg_end: f64,
        max_anchor_dur: f64,
        min_cos: f32,
    ) -> AnchorMatchResult<'_> {
        self.best_match_filtered(emo_sig, seg_start, seg_end, max_anchor_dur, min_cos, None)
    }

    fn best_match_filtered(
        &self,
        emo_sig: &VoiceRefSig,
        seg_start: f64,
        seg_end: f64,
        max_anchor_dur: f64,
        min_cos: f32,
        only_speaker: Option<&str>,
    ) -> AnchorMatchResult<'_> {
        if self.anchors.is_empty() {
            return AnchorMatchResult::EmptyPool;
        }
        let Some(emo_emb) = emo_sig.embedding.as_deref() else {
            return AnchorMatchResult::NoEmbedding;
        };

        let mut best: Option<(&DramaAnchor, f32, f32)> = None;
        let mut rejected_budget: Option<(f64, f32)> = None;
        let mut rejected_f0: Option<(f64, f64, f32)> = None;
        let mut best_low_cos: Option<f32> = None;

        for anchor in &self.anchors {
            if let Some(want_spk) = only_speaker {
                if anchor.speaker != want_spk {
                    continue;
                }
            }
            // Не склеиваем фразу саму с собой.
            if anchor.seg_start < seg_end && anchor.seg_end > seg_start {
                continue;
            }
            if anchor.sig.f0.is_some_and(|f| f > MAX_ANCHOR_F0_HZ) {
                continue;
            }
            let Some(anchor_emb) = anchor.sig.embedding.as_deref() else {
                continue;
            };
            let cos = wavio::cosine_similarity(emo_emb, anchor_emb);

            if let (Some(ef0), Some(af0)) = (emo_sig.f0, anchor.sig.f0) {
                let opposite_gender =
                    matches!((emo_sig.gender, anchor.sig.gender), (Some(eg), Some(ag)) if eg != ag);
                let gray_zone_mismatch = (ef0 - af0).abs() > GENDER_FLIP_MIN_DELTA_HZ
                    && (emo_sig.gender.is_none() || anchor.sig.gender.is_none())
                    && cos < GRAY_F0_OVERRIDE_MIN_COS;
                if opposite_gender || gray_zone_mismatch {
                    if cos >= min_cos && rejected_f0.map_or(true, |(_, _, c)| cos > c) {
                        rejected_f0 = Some((ef0, af0, cos));
                    }
                    continue;
                }
            }

            if cos < min_cos {
                if best_low_cos.map_or(true, |c| cos > c) {
                    best_low_cos = Some(cos);
                }
                continue;
            }

            if anchor.dur > max_anchor_dur {
                if rejected_budget.map_or(true, |(d, c)| anchor.dur < d || ((anchor.dur - d).abs() < 1e-3 && cos > c)) {
                    rejected_budget = Some((anchor.dur, cos));
                }
                continue;
            }

            // Лёгкий приоритет более длинного якоря при близком косинусе.
            let rank = cos + (anchor.dur.min(ANCHOR_MAX_SECS) as f32) * 0.005;
            if best.map_or(true, |(_, _, br)| rank > br) {
                best = Some((anchor, cos, rank));
            }
        }

        if let Some((anchor, cos, _)) = best {
            AnchorMatchResult::Matched { anchor, cos }
        } else if let Some((min_candidate_dur, best_cos)) = rejected_budget {
            AnchorMatchResult::OverBudget {
                max_anchor_dur,
                min_candidate_dur,
                best_cos,
            }
        } else if let Some((emo_f0, anchor_f0, best_cos)) = rejected_f0 {
            AnchorMatchResult::GenderOrF0 {
                emo_f0,
                anchor_f0,
                best_cos,
            }
        } else {
            AnchorMatchResult::BelowThreshold {
                best_cos: best_low_cos.unwrap_or(0.0),
                threshold: min_cos,
            }
        }
    }
}

/// Собрать композитный WAV `[anchor] + [pause_ms тишины] + [emo]` на `target_sr`
/// с мягким выравниванием громкости якоря под `emo` (±6 дБ) и косинусными фейдами.
pub fn build_composite_emo_ref(
    anchor_wav: &Path,
    emo_wav: &Path,
    out_wav: &Path,
    pause_ms: u32,
    target_sr: u32,
) -> Result<(), String> {
    let mut anchor = media::read_mono_at_sr(anchor_wav, target_sr)?;
    let mut emo = media::read_mono_at_sr(emo_wav, target_sr)?;
    if anchor.is_empty() || emo.is_empty() {
        return Err("composite emo_ref: empty input audio".into());
    }

    let rms_a = media::active_rms(&anchor);
    let rms_e = media::active_rms(&emo);
    if rms_a > 1e-4 && rms_e > 1e-4 {
        let mut gain = (rms_e / rms_a).clamp(0.5, 2.0);
        let peak_a = anchor.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        if peak_a > 1e-4 && peak_a * gain > 0.95 {
            gain = 0.95 / peak_a;
        }
        if (gain - 1.0).abs() > 0.03 {
            for s in &mut anchor {
                *s *= gain;
            }
        }
    }

    media::remove_dc_offset(&mut anchor);
    media::remove_dc_offset(&mut emo);
    media::apply_smooth_cosine_fades(&mut anchor, target_sr, 0.015, 0.015);
    media::apply_smooth_cosine_fades(&mut emo, target_sr, 0.015, 0.015);

    let gap_samples = ((target_sr as f64) * (pause_ms as f64) / 1000.0).round() as usize;
    let mut out = Vec::with_capacity(anchor.len() + gap_samples + emo.len());
    out.extend_from_slice(&anchor);
    out.resize(out.len() + gap_samples, 0.0);
    out.extend_from_slice(&emo);
    if let Some(last) = out.last_mut() {
        *last = 0.0;
    }

    media::write_pcm16_mono_wav(out_wav, &out, target_sr)
}

/// Объединить текст якоря и Emo-Ref. Если текст Emo-Ref отсутствует/пуст, возвращает `None`,
/// чтобы не подавать текст только первой половины композитного аудио.
pub fn combine_composite_ref_text(anchor_text: &str, emo_text: Option<&str>) -> Option<String> {
    let a = anchor_text.trim();
    let e = emo_text.map(str::trim).filter(|t| !t.is_empty())?;
    if a.is_empty() {
        None
    } else {
        Some(format!("{a} {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eval_signatures_gender_flip_and_timbre() {
        let male_ref = VoiceRefSig {
            f0: Some(115.0),
            gender: Some(Gender::Male),
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };
        // Случай 1: переключение на женский голос (F0 = 220 Гц)
        let fem_synth = VoiceRefSig {
            f0: Some(220.0),
            gender: Some(Gender::Female),
            embedding: Some(vec![0.8, 0.6, 0.0]),
        };
        let ev_flip = eval_signatures(&male_ref, &fem_synth, 1.5, 0.42);
        assert!(matches!(ev_flip.mismatch, Some(VoiceMismatch::GenderFlip { .. })));
        assert!(voice_rank_score(&ev_flip) < 0.0);

        // Случай 2: тот же пол, но чужой тембр (cos = 0.25 < 0.42)
        let drift_synth = VoiceRefSig {
            f0: Some(122.0),
            gender: Some(Gender::Male),
            embedding: Some(vec![0.25, 0.968, 0.0]),
        };
        let ev_drift = eval_signatures(&male_ref, &drift_synth, 1.2, 0.30);
        assert!(matches!(ev_drift.mismatch, Some(VoiceMismatch::TimbreDrift { .. })));

        // Случай 2б: при выключенной проверке тембра (cos_threshold = 0.0) низкий cos пропускается
        let ev_gender_only = eval_signatures(&male_ref, &drift_synth, 1.2, 0.0);
        assert!(ev_gender_only.mismatch.is_none());
        let ev_flip_only = eval_signatures(&male_ref, &fem_synth, 1.5, 0.0);
        assert!(matches!(ev_flip_only.mismatch, Some(VoiceMismatch::GenderFlip { .. })));

        // Случай 3: корректный голос
        let ok_synth = VoiceRefSig {
            f0: Some(120.0),
            gender: Some(Gender::Male),
            embedding: Some(vec![0.75, 0.66, 0.0]),
        };
        let ev_ok = eval_signatures(&male_ref, &ok_synth, 1.2, 0.30);
        assert!(ev_ok.mismatch.is_none());
        assert!(voice_rank_score(&ev_ok) > 1.7);
    }

    #[test]
    fn test_eval_signatures_cos_f0_band() {
        let male_ref = VoiceRefSig {
            f0: Some(110.0),
            gender: Some(Gender::Male),
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };
        let emb_027 = Some(vec![0.27, 0.96286, 0.0]);
        let emb_021 = Some(vec![0.21, 0.9777, 0.0]);
        let emb_032 = Some(vec![0.32, 0.9474, 0.0]);

        // 1) cos=0.27 при совпавшем F0 (110 -> 107 Гц, diff=2.7% <= 16%) -> пропускается
        let close_synth = VoiceRefSig {
            f0: Some(107.0),
            gender: Some(Gender::Male),
            embedding: emb_027.clone(),
        };
        let ev_pass = eval_signatures_split(&male_ref, &male_ref, &close_synth, 1.5, 0.30, 0.26);
        assert!(ev_pass.mismatch.is_none());

        // 2) cos=0.21 даже при близком F0 ниже нижней границы 0.26 -> брак с порогом 0.26
        let low_cos_synth = VoiceRefSig {
            f0: Some(107.0),
            gender: Some(Gender::Male),
            embedding: emb_021,
        };
        let ev_low = eval_signatures_split(&male_ref, &male_ref, &low_cos_synth, 1.5, 0.30, 0.26);
        assert!(matches!(
            ev_low.mismatch,
            Some(VoiceMismatch::TimbreDrift { threshold, .. }) if (threshold - 0.26).abs() < 1e-5
        ));

        // 3) cos=0.27, но F0 заметно уехал (110 -> 142 Гц, diff=29% > 16%) -> брак с порогом 0.30
        let shifted_f0_synth = VoiceRefSig {
            f0: Some(142.0),
            gender: Some(Gender::Male),
            embedding: emb_027.clone(),
        };
        let ev_shift = eval_signatures_split(&male_ref, &male_ref, &shifted_f0_synth, 1.5, 0.30, 0.26);
        assert!(matches!(
            ev_shift.mismatch,
            Some(VoiceMismatch::TimbreDrift { threshold, .. }) if (threshold - 0.30).abs() < 1e-5
        ));
        assert!(voice_rank_score(&ev_pass) > voice_rank_score(&ev_shift));

        // 4) cos=0.27 без подтверждения F0 -> брак с порогом 0.30
        let no_f0_synth = VoiceRefSig {
            f0: None,
            gender: None,
            embedding: emb_027.clone(),
        };
        let ev_no_f0 = eval_signatures_split(&male_ref, &male_ref, &no_f0_synth, 1.5, 0.30, 0.26);
        assert!(matches!(
            ev_no_f0.mismatch,
            Some(VoiceMismatch::TimbreDrift { threshold, .. }) if (threshold - 0.30).abs() < 1e-5
        ));

        // 5) Серая зона (155 -> 163 Гц, diff=5.2% <= 10%) при cos=0.27 -> проходит; 155 -> 180 Гц -> брак
        let gray_ref = VoiceRefSig {
            f0: Some(155.0),
            gender: None,
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };
        let gray_close = VoiceRefSig {
            f0: Some(163.0),
            gender: None,
            embedding: emb_027.clone(),
        };
        assert!(eval_signatures_split(&gray_ref, &gray_ref, &gray_close, 1.5, 0.30, 0.26).mismatch.is_none());
        let gray_far = VoiceRefSig {
            f0: Some(180.0),
            gender: Some(Gender::Female),
            embedding: emb_027,
        };
        assert!(matches!(
            eval_signatures_split(&gray_ref, &gray_ref, &gray_far, 1.5, 0.30, 0.26).mismatch,
            Some(VoiceMismatch::TimbreDrift { threshold, .. }) if (threshold - 0.30).abs() < 1e-5
        ));

        // 6) cos=0.32 >= 0.30 при F0 110 -> 142 (оба Male) -> проходит по верхнему порогу
        let high_cos = VoiceRefSig {
            f0: Some(142.0),
            gender: Some(Gender::Male),
            embedding: emb_032,
        };
        assert!(eval_signatures_split(&male_ref, &male_ref, &high_cos, 1.5, 0.30, 0.26).mismatch.is_none());
    }

    #[test]
    fn test_drama_attempt_opts_reduces_temp_on_timbre_retry() {
        let o0 = drama_attempt_opts(0.80, Some(100), 999, 0, "", true);
        let o1 = drama_attempt_opts(0.80, Some(100), 999, 1, "", true);
        let o2 = drama_attempt_opts(0.80, Some(100), 999, 2, "", true);
        let v0: serde_json::Value = serde_json::from_str(&o0).unwrap();
        let v1: serde_json::Value = serde_json::from_str(&o1).unwrap();
        let v2: serde_json::Value = serde_json::from_str(&o2).unwrap();
        assert!((v0["temperature"].as_f64().unwrap() - 0.80).abs() < 1e-6);
        assert!((v0["top_p"].as_f64().unwrap() - 0.85).abs() < 1e-6);
        assert!(v1["temperature"].as_f64().unwrap() < v0["temperature"].as_f64().unwrap());
        assert!(v2["temperature"].as_f64().unwrap() <= v1["temperature"].as_f64().unwrap());
        assert!(v1["top_p"].as_f64().unwrap() < v0["top_p"].as_f64().unwrap());
        assert_eq!(v1["seed"].as_u64(), Some(101));
    }

    #[test]
    fn test_split_drama_chunks() {
        let short = "Привет! Как дела?";
        assert_eq!(split_drama_chunks(short, 200), vec![short.to_string()]);

        let long = "[whisper] Это довольно длинное первое предложение, которое описывает всю обстановку в комнате и задаёт контекст происходящего. Вот второе не менее длинное предложение про то, как герой открывает тяжёлую дверь. И третье предложение с финальной реакцией на увиденное!";
        let chunks = split_drama_chunks(long, 120);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.starts_with("[whisper] ")));
    }

    #[test]
    fn test_concat_drama_chunks() {
        let c1 = vec![0.5_f32; 1000];
        let c2 = vec![0.5_f32; 1000];
        let out = concat_drama_chunks(&[c1, c2], 10_000, 50);
        // 1000 + 500 gap + 1000 = 2500 samples
        assert_eq!(out.len(), 2500);
        assert_eq!(out[1200], 0.0);
    }

    #[test]
    fn test_select_anchor_candidates_includes_3_to_4s_and_balances_speakers() {
        let segs_owned = vec![
            Segment {
                id: "s0".into(),
                start: 0.0,
                end: 5.5,
                speaker: Some("0".into()),
                src_text: "This is a fairly long clean sentence spoken by speaker zero.".into(),
                ..Default::default()
            },
            Segment {
                id: "s1".into(),
                start: 6.0,
                end: 9.7,
                speaker: Some("3".into()),
                src_text: "Speaker three only has a three point seven second line here.".into(),
                ..Default::default()
            },
            Segment {
                id: "s2".into(),
                start: 10.0,
                end: 13.3,
                speaker: Some("0".into()),
                src_text: "Compact three point three second line from speaker zero.".into(),
                ..Default::default()
            },
        ];
        let seg_refs: Vec<(usize, &Segment)> = segs_owned.iter().enumerate().collect();
        let cands = select_anchor_candidates(&seg_refs, &segs_owned, ANCHOR_MIN_SECS, ANCHOR_MAX_SECS, 10);
        let fis: Vec<usize> = cands.iter().map(|c| c.fi).collect();
        assert!(fis.contains(&0));
        assert!(fis.contains(&1), "3.7s line from speaker 3 must not be skipped");
        assert!(fis.contains(&2), "3.3s compact line must also enter pool");
    }

    #[test]
    fn test_select_anchor_candidates_rejects_overlap_with_untranslated_other_speaker() {
        let segs_owned = vec![
            Segment {
                id: "s0".into(),
                start: 0.0,
                end: 4.5,
                speaker: Some("Alice".into()),
                src_text: "This is a clean looking line in the filtered subset only.".into(),
                tgt_text: "Переведённая реплика".into(),
                ..Default::default()
            },
            Segment {
                id: "s1_untranslated".into(),
                start: 2.0,
                end: 3.5,
                speaker: Some("bob".into()),
                src_text: "Background overlap without translation".into(),
                tgt_text: String::new(),
                ..Default::default()
            },
        ];
        // Active list contains only s0, but all_segs includes s1_untranslated.
        let active_refs: Vec<(usize, &Segment)> = vec![(0, &segs_owned[0])];
        let cands = select_anchor_candidates(&active_refs, &segs_owned, ANCHOR_MIN_SECS, ANCHOR_MAX_SECS, 10);
        assert!(cands.is_empty(), "anchor overlapping untranslated speaker must be rejected");
    }

    #[test]
    fn test_drama_anchor_pool_ignores_speaker_label_and_reports_reasons() {
        let pool = DramaAnchorPool {
            anchors: vec![
                DramaAnchor {
                    wav_path: PathBuf::from("female_wrong_label.wav"),
                    ref_text: "Female line".into(),
                    speaker: "0".into(),
                    seg_start: 10.0,
                    seg_end: 15.0,
                    dur: 5.0,
                    sig: VoiceRefSig {
                        f0: Some(225.0),
                        gender: Some(Gender::Female),
                        embedding: Some(vec![0.99, 0.14, 0.0]),
                    },
                },
                DramaAnchor {
                    wav_path: PathBuf::from("male_true_match.wav"),
                    ref_text: "Clean male anchor".into(),
                    speaker: "1".into(),
                    seg_start: 20.0,
                    seg_end: 26.0,
                    dur: 6.0,
                    sig: VoiceRefSig {
                        f0: Some(115.0),
                        gender: Some(Gender::Male),
                        embedding: Some(vec![0.85, 0.526, 0.0]),
                    },
                },
                DramaAnchor {
                    wav_path: PathBuf::from("male_current_seg.wav"),
                    ref_text: "Self".into(),
                    speaker: "0".into(),
                    seg_start: 1.0,
                    seg_end: 3.0,
                    dur: 2.0,
                    sig: VoiceRefSig {
                        f0: Some(115.0),
                        gender: Some(Gender::Male),
                        embedding: Some(vec![1.0, 0.0, 0.0]),
                    },
                },
            ],
        };

        let emo_sig = VoiceRefSig {
            f0: Some(118.0),
            gender: Some(Gender::Male),
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };

        // Текущий сегмент [1.0, 3.0] и женский голос отсекаются; выбирается male_true_match.
        match pool.best_match_with_threshold(&emo_sig, 1.0, 3.0, 8.0, 0.32) {
            AnchorMatchResult::Matched { anchor, cos } => {
                assert_eq!(anchor.wav_path, PathBuf::from("male_true_match.wav"));
                assert!((cos - 0.85).abs() < 1e-4);
            }
            other => panic!("expected Matched, got {other:?}"),
        }

        // В серой зоне F0 (160 Гц, delta = 45 > 35) при высоком WeSpeaker (0.85 >= 0.38) якорь допускается.
        let gray_emo = VoiceRefSig {
            f0: Some(160.0),
            gender: None,
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };
        assert!(matches!(
            pool.best_match_with_threshold(&gray_emo, 1.0, 3.0, 8.0, 0.32),
            AnchorMatchResult::Matched { .. }
        ));

        // При бюджете 4.0 с 6-секундный якорь даёт причину OverBudget.
        assert!(matches!(
            pool.best_match_with_threshold(&emo_sig, 1.0, 3.0, 4.0, 0.32),
            AnchorMatchResult::OverBudget { .. }
        ));

        // Женский кандидат с cos=0.99 при пороге 0.90 отсекается по полу/F0 (GenderOrF0).
        assert!(matches!(
            pool.best_match_with_threshold(&emo_sig, 1.0, 3.0, 8.0, 0.90),
            AnchorMatchResult::GenderOrF0 { .. }
        ));

        // Порог выше всех кандидатов (0.995) даёт BelowThreshold с best_cos от мужского кандидата (0.85).
        assert!(matches!(
            pool.best_match_with_threshold(&emo_sig, 1.0, 3.0, 8.0, 0.995),
            AnchorMatchResult::BelowThreshold { best_cos, .. } if (best_cos - 0.85).abs() < 1e-4
        ));
    }

    #[test]
    fn test_build_composite_emo_ref_and_text() {
        assert_eq!(
            combine_composite_ref_text("First sentence.", Some("Second!")).as_deref(),
            Some("First sentence. Second!")
        );
        assert_eq!(combine_composite_ref_text("First sentence.", None), None);
        assert_eq!(combine_composite_ref_text("First sentence.", Some("   ")), None);

        let dir = std::env::temp_dir().join(format!("dub-comp-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let a_path = dir.join("anchor.wav");
        let e_path = dir.join("emo.wav");
        let out_path = dir.join("comp.wav");

        let sr = 44_100u32;
        let anchor_s: Vec<f32> = (0..(sr as usize * 2))
            .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin())
            .collect();
        let emo_s: Vec<f32> = (0..(sr as usize))
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin())
            .collect();

        media::write_pcm16_mono_wav(&a_path, &anchor_s, sr).unwrap();
        media::write_pcm16_mono_wav(&e_path, &emo_s, sr).unwrap();
        build_composite_emo_ref(&a_path, &e_path, &out_path, 250, sr).unwrap();

        let (merged, merged_sr) = wavio::read_mono_f32(&out_path).unwrap();
        assert_eq!(merged_sr, sr);
        let expected_gap = ((sr as f64) * 0.25).round() as usize;
        assert_eq!(merged.len(), anchor_s.len() + expected_gap + emo_s.len());
        assert_eq!(merged[0], 0.0);
        assert_eq!(merged[anchor_s.len() + expected_gap / 2], 0.0);
        assert_eq!(merged[merged.len() - 1], 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_drama_anchor_pool_prefers_manual_actor_name() {
        assert!(!is_manual_actor_name(None));
        assert!(!is_manual_actor_name(Some("")));
        assert!(!is_manual_actor_name(Some("0")));
        assert!(!is_manual_actor_name(Some("12")));
        assert!(is_manual_actor_name(Some("Иван")));
        assert!(is_manual_actor_name(Some("Anna")));

        let pool = DramaAnchorPool {
            anchors: vec![
                DramaAnchor {
                    wav_path: PathBuf::from("other_higher_cos.wav"),
                    ref_text: "Other actor".into(),
                    speaker: crate::ref_builder::normalize_speaker_key(Some("Пётр")),
                    seg_start: 10.0,
                    seg_end: 16.0,
                    dur: 6.0,
                    sig: VoiceRefSig {
                        f0: Some(118.0),
                        gender: Some(Gender::Male),
                        embedding: Some(vec![0.90, 0.435, 0.0]),
                    },
                },
                DramaAnchor {
                    wav_path: PathBuf::from("ivan_anchor.wav"),
                    ref_text: "Ivan anchor".into(),
                    speaker: crate::ref_builder::normalize_speaker_key(Some("Иван")),
                    seg_start: 20.0,
                    seg_end: 26.0,
                    dur: 6.0,
                    sig: VoiceRefSig {
                        f0: Some(122.0),
                        gender: Some(Gender::Male),
                        embedding: Some(vec![0.75, 0.661, 0.0]),
                    },
                },
            ],
        };
        let emo_sig = VoiceRefSig {
            f0: Some(120.0),
            gender: Some(Gender::Male),
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };

        // Для вручную назначенного актёра «Иван» приоритет у его якоря (даже при меньшем cos).
        match pool.best_match_for_emo_ref_with_speaker(&emo_sig, 1.0, 3.0, 8.0, Some("иван ")) {
            AnchorMatchResult::Matched { anchor, .. } => {
                assert_eq!(anchor.wav_path, PathBuf::from("ivan_anchor.wav"));
            }
            other => panic!("expected Ivan anchor, got {other:?}"),
        }

        // Для числового ID авто-диаризации «0» работает глобальный поиск по максимальному cos.
        match pool.best_match_for_emo_ref_with_speaker(&emo_sig, 1.0, 3.0, 8.0, Some("0")) {
            AnchorMatchResult::Matched { anchor, .. } => {
                assert_eq!(anchor.wav_path, PathBuf::from("other_higher_cos.wav"));
            }
            other => panic!("expected global anchor, got {other:?}"),
        }

        // Если у ручного актёра «Сергей» нет своего якоря — откат на глобальный пул.
        match pool.best_match_for_emo_ref_with_speaker(&emo_sig, 1.0, 3.0, 8.0, Some("Сергей")) {
            AnchorMatchResult::Matched { anchor, .. } => {
                assert_eq!(anchor.wav_path, PathBuf::from("other_higher_cos.wav"));
            }
            other => panic!("expected fallback anchor, got {other:?}"),
        }
    }
}
