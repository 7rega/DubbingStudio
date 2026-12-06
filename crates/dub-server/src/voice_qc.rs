//! Пост-контроль тембра/пола (WeSpeaker + F0) и нарезка длинных многопредложных фраз на чанки.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use dub_faces::{wespeaker_path, VoiceEmbedder};

use crate::f0::{self, Gender};
use crate::wavio;

/// Порог косинусного сходства WeSpeaker по умолчанию для кросс-язычного клонирования.
const DEFAULT_VOICE_COS_THRESHOLD: f32 = 0.30;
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
}
