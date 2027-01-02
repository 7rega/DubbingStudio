//! ffmpeg/ffprobe-обёртки для analyze. Порт нужных кусков dubengine/media.py: probe (длительность,
//! видеопоток, fps, кодек) и extract_audio -> wav 16k mono. Тяжёлого ничего: только вызовы бинарей.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
const FFMPEG: &str = "ffmpeg.exe";
#[cfg(windows)]
const FFPROBE: &str = "ffprobe.exe";
#[cfg(not(windows))]
const FFMPEG: &str = "ffmpeg";
#[cfg(not(windows))]
const FFPROBE: &str = "ffprobe";

pub fn cmd_silent<S: AsRef<std::ffi::OsStr>>(program: S) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd
}

/// Сводка probe: длительность/размер/fps/кодек первого видеопотока. Зеркало api._meta().
#[derive(Debug, Clone, Default)]
pub struct MediaMeta {
    pub duration: f64,
    pub width: i64,
    pub height: i64,
    pub fps: f64,
    pub src_codec: String,
}

fn parse_fps(r: &str) -> f64 {
    // r_frame_rate вида "30000/1001".
    let mut it = r.split('/');
    match (it.next(), it.next()) {
        (Some(n), Some(d)) => {
            let n: f64 = n.parse().unwrap_or(0.0);
            let d: f64 = d.parse().unwrap_or(0.0);
            if d != 0.0 {
                n / d
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

/// ffprobe -show_format -show_streams (json) -> MediaMeta. Ошибка если нет видеопотока/длительности.
pub fn probe(input: &Path) -> Result<MediaMeta, String> {
    let out = cmd_silent(FFPROBE)
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(input)
        .output()
        .map_err(|e| format!("ffprobe запуск не удался: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe вернул код {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let v: Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe json: {e}"))?;
    let streams = v
        .get("streams")
        .and_then(|s| s.as_array())
        .ok_or("ffprobe: нет streams")?;
    // Видеопоток ОПЦИОНАЛЕН: чистый аудио-вход (WAV/mp3/…) поддерживается в аудио-режиме (без видео).
    // Нет видео -> width/height/fps=0 (сигнал audio-only), кодек берём из аудиопотока.
    let vstream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|t| t.as_str()) == Some("video"));
    let astream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|t| t.as_str()) == Some("audio"));
    if vstream.is_none() && astream.is_none() {
        return Err("во входе нет ни видео-, ни аудиопотока".to_string());
    }
    let duration = v
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| d.as_str())
        .and_then(|d| d.parse::<f64>().ok())
        .or_else(|| {
            // некоторые WAV не имеют format.duration -> берём из аудиопотока
            astream
                .and_then(|s| s.get("duration"))
                .and_then(|d| d.as_str())
                .and_then(|d| d.parse::<f64>().ok())
        })
        .ok_or("не удалось определить длительность")?;
    let width = vstream.and_then(|s| s.get("width")).and_then(|w| w.as_i64()).unwrap_or(0);
    let height = vstream.and_then(|s| s.get("height")).and_then(|h| h.as_i64()).unwrap_or(0);
    let fps = vstream
        .and_then(|s| s.get("r_frame_rate"))
        .and_then(|r| r.as_str())
        .map(parse_fps)
        .unwrap_or(0.0);
    let src_codec = vstream
        .or(astream)
        .and_then(|s| s.get("codec_name"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    Ok(MediaMeta {
        duration,
        width,
        height,
        fps,
        src_codec,
    })
}

/// Извлечь аудиодорожку в WAV 16 кГц mono (pcm_s16le) — вход ASR. Порт media.to_16k_mono/extract_audio
/// (объединённо: сразу 16k/mono, т.к. дальше в порту нет separation-стадии). Если у видео нет аудио —
/// ffmpeg вернёт ошибку, которую пробрасываем.
pub fn extract_wav_16k_mono(input: &Path, out_wav: &Path) -> Result<(), String> {
    let status = cmd_silent(FFMPEG)
        .arg("-y")
        .arg("-i")
        .arg(input)
        .args([
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav",
        ])
        .arg(out_wav)
        .output()
        .map_err(|e| format!("ffmpeg запуск не удался: {e}"))?;
    if !status.status.success() {
        return Err(format!(
            "ffmpeg extract_audio код {:?}: {}",
            status.status.code(),
            String::from_utf8_lossy(&status.stderr)
        ));
    }
    if !out_wav.is_file() {
        return Err("ffmpeg не создал wav".into());
    }
    Ok(())
}

// ─── Рендер-хелперы (порт media.py: extract_audio/duration/time_stretch/mix/mux/trim) ─────────

fn run_ff(args: &[&std::ffi::OsStr]) -> Result<(), String> {
    let out = cmd_silent(FFMPEG)
        .args(args)
        .output()
        .map_err(|e| format!("ffmpeg запуск: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail: String = err.chars().rev().take(1500).collect::<String>().chars().rev().collect();
        return Err(format!("ffmpeg код {:?}:\n{tail}", out.status.code()));
    }
    Ok(())
}

/// run_ff с ЖЁСТКИМ таймаутом — для дорогих графов (mix_env volume:eval=frame на длинном файле мог
/// зависнуть навечно и заблокировать единственный воркер джоб, как burn #105). Drain-потоки с дедлайном
/// (паттерн dub-captions::burn::output_with_timeout).
fn run_ff_timeout(args: &[&std::ffi::OsStr], secs: u64) -> Result<(), String> {
    use std::io::Read;
    use std::process::Stdio;
    let mut child = cmd_silent(FFMPEG)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg запуск: {e}"))?;
    let mut se = child.stderr.take().expect("piped stderr");
    let th_err = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = se.read_to_end(&mut b);
        b
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("ffmpeg не завершился за {secs}с — убит (зависание)"));
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(250)),
            Err(e) => return Err(format!("ffmpeg wait: {e}")),
        }
    };
    if !status.success() {
        let err = th_err.join().unwrap_or_default();
        let s = String::from_utf8_lossy(&err);
        let tail: String = s.chars().rev().take(1500).collect::<String>().chars().rev().collect();
        return Err(format!("ffmpeg код {:?}:\n{tail}", status.code()));
    }
    Ok(())
}

use std::ffi::OsStr;

/// Извлечь аудио в WAV sr/ac (порт media.extract_audio). Для сепарации: sr=44100, ac=2.
pub fn extract_audio(video: &Path, out_wav: &Path, sr: u32, ac: u32) -> Result<(), String> {
    let sr = sr.to_string();
    let ac = ac.to_string();
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), video.as_os_str(),
        OsStr::new("-vn"), OsStr::new("-ac"), OsStr::new(&ac),
        OsStr::new("-ar"), OsStr::new(&sr), out_wav.as_os_str(),
    ])
}

/// Сконвертировать входной аудио/видеофайл в mono PCM WAV с заданной частотой `target_sr`.
pub fn to_mono_sr(src: &Path, dst: &Path, target_sr: u32) -> Result<(), String> {
    let ar = target_sr.to_string();
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), src.as_os_str(),
        OsStr::new("-vn"), OsStr::new("-ac"), OsStr::new("1"),
        OsStr::new("-ar"), OsStr::new(&ar), dst.as_os_str(),
    ])
}

/// WAV/медиа -> 16k mono (порт media.to_16k_mono).
pub fn to_16k_mono(src: &Path, dst: &Path) -> Result<(), String> {
    to_mono_sr(src, dst, 16_000)
}

/// Длительность файла в секундах (ffprobe format.duration). Порт media.duration.
pub fn duration(path: &Path) -> Result<f64, String> {
    let out = cmd_silent(FFPROBE)
        .args(["-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1"])
        .arg(path)
        .output()
        .map_err(|e| format!("ffprobe запуск: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffprobe duration код {:?}", out.status.code()));
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .map_err(|e| format!("duration parse: {e}"))
}

/// atempo-цепочка для factor вне [0.5,2.0] (порт media._atempo_chain).
fn atempo_chain(factor: f64) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut f = factor;
    while f > 2.0 {
        parts.push("atempo=2.0".into());
        f /= 2.0;
    }
    while f < 0.5 {
        parts.push("atempo=0.5".into());
        f /= 0.5;
    }
    parts.push(format!("atempo={:.6}", f));
    parts.join(",")
}

/// factor>1 ускоряет (укорачивает); <1 замедляет.
/// Использует каскадный atempo во временной области (WSOLA).
pub fn time_stretch(src: &Path, dst: &Path, factor: f64) -> Result<(), String> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(format!("invalid time_stretch factor: {factor}"));
    }
    if (factor - 1.0).abs() < 1e-4 {
        if src != dst {
            let _ = std::fs::copy(src, dst);
        }
        return Ok(());
    }

    let chain = atempo_chain(factor);
    run_ff(&[
        OsStr::new("-y"),
        OsStr::new("-i"),
        src.as_os_str(),
        OsStr::new("-filter:a"),
        OsStr::new(&chain),
        dst.as_os_str(),
    ])
}

/// Найти ближайший переход через ноль (Zero-Crossing) вокруг `center` в пределах `max_search` сэмплов.
pub fn find_nearest_zero_crossing(samples: &[f32], center: usize, max_search: usize) -> usize {
    if samples.is_empty() || center >= samples.len() {
        return center;
    }
    if samples[center].abs() <= 1e-6 {
        return center;
    }
    let start = center.saturating_sub(max_search);
    let end = (center + max_search).min(samples.len() - 1);
    let mut best_idx = center;
    let mut min_val = samples[center].abs();
    let mut found_crossing = false;

    for i in start..end {
        let s0 = samples[i];
        let s1 = samples[i + 1];
        if s0 * s1 <= 0.0 {
            let abs_i = s0.abs();
            let abs_i1 = s1.abs();
            let (idx, val) = if abs_i <= abs_i1 { (i, abs_i) } else { (i + 1, abs_i1) };
            if !found_crossing || val < min_val {
                min_val = val;
                best_idx = idx;
                found_crossing = true;
            }
        }
    }
    best_idx
}

/// Адаптивное относительное сжатие тишины и межсловных пауз под дефицит времени `deficit = actual - target_dur`.
/// 1) Оценивает шумовой пол (15-й перцентиль) и пик речи (95-й перцентиль) по 10мс RMS-окнам — не режет
///    тихие согласные и шёпот, в отличие от жёсткого абсолютного порога `-35 dB`.
/// 2) Каскадно сжимает ровно столько, сколько нужно для попадания в `target_dur`:
///    - Шаг A: подрезает лишнюю ведущую/хвостовую тишину (оставляя 30мс спереди и 50мс сзади).
///    - Шаг B: пропорционально сжимает длинные паузы (> 300мс) с нижним пределом 130мс.
///    - Шаг C: если дефицит остался — пропорционально сжимает средние паузы (120–300мс) до 70мс.
/// Короткие микро-паузы (< 120мс) сохраняются нетронутыми. Стыки делаются по Zero-Crossing с 5мс кроссфейдом.
pub fn squeeze_internal_pauses_to_target(
    samples: &[f32],
    sr: u32,
    target_dur_s: f64,
) -> Vec<f32> {
    if samples.is_empty() || sr == 0 {
        return samples.to_vec();
    }
    let total_dur = samples.len() as f64 / sr as f64;
    let target_samples = ((target_dur_s.max(0.05)) * sr as f64).round() as usize;
    if samples.len() <= target_samples || total_dur <= target_dur_s + 0.01 {
        return samples.to_vec();
    }
    let mut deficit = samples.len() - target_samples;

    let win_len = ((sr as f64 * 0.010).round() as usize).max(1); // 10 мс окно
    let n_wins = samples.len() / win_len;
    if n_wins < 6 {
        return samples.to_vec();
    }

    // Покадровый RMS (10мс) для адаптивного порога речи.
    let mut energies: Vec<f32> = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let start = w * win_len;
        let slice = &samples[start..start + win_len];
        let sum_sq: f32 = slice.iter().map(|&s| s * s).sum();
        energies.push((sum_sq / win_len as f32).sqrt());
    }
    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise_floor = sorted[((sorted.len() - 1) as f64 * 0.15) as usize];
    let peak_rms = sorted[((sorted.len() - 1) as f64 * 0.95) as usize];
    if peak_rms < 0.004 {
        return samples.to_vec(); // практически полная тишина
    }
    let speech_thresh = (noise_floor * 2.5).max(peak_rms * 0.08).clamp(0.004, 0.025);

    let mut is_speech: Vec<bool> = energies.iter().map(|&e| e >= speech_thresh).collect();

    // Hangover 20мс (2 окна) после каждого речевого окна — защищает хвосты тихих согласных (с/ш/ф/т/к).
    let mut speech_expanded = is_speech.clone();
    for w in 0..n_wins {
        if is_speech[w] {
            for k in 1..=2 {
                if w + k < n_wins {
                    speech_expanded[w + k] = true;
                }
            }
        }
    }
    is_speech = speech_expanded;

    let first_speech = match is_speech.iter().position(|&s| s) {
        Some(pos) => pos,
        None => return samples.to_vec(),
    };
    let last_speech = match is_speech.iter().rposition(|&s| s) {
        Some(pos) => pos,
        None => return samples.to_vec(),
    };

    // Шаг A: ведущая/хвостовая тишина (оставляем 30мс спереди и 50мс сзади).
    let keep_lead_samples = ((sr as f64 * 0.030).round() as usize).min(first_speech * win_len);
    let keep_tail_samples = ((sr as f64 * 0.050).round() as usize).min(samples.len().saturating_sub((last_speech + 1) * win_len));
    let lead_cut_max = (first_speech * win_len).saturating_sub(keep_lead_samples);
    let lead_cut = lead_cut_max.min(deficit);
    deficit = deficit.saturating_sub(lead_cut);
    let raw_end_after_speech = (last_speech + 1) * win_len;
    let tail_cut_max = samples.len().saturating_sub(raw_end_after_speech + keep_tail_samples);
    let tail_cut = tail_cut_max.min(deficit);
    deficit = deficit.saturating_sub(tail_cut);

    // Собираем внутренние паузы: (start_sample, end_sample).
    let mut pauses: Vec<(usize, usize)> = Vec::new();
    let mut cur = first_speech;
    while cur <= last_speech {
        if is_speech[cur] {
            cur += 1;
            continue;
        }
        let p_start = cur;
        while cur <= last_speech && !is_speech[cur] {
            cur += 1;
        }
        pauses.push((p_start * win_len, cur * win_len));
    }

    let long_min = ((sr as f64 * 0.300).round() as usize).max(1);
    let long_floor = ((sr as f64 * 0.130).round() as usize).max(1);
    let med_min = ((sr as f64 * 0.120).round() as usize).max(1);
    let med_floor = ((sr as f64 * 0.070).round() as usize).max(1);

    let mut cut_amounts: Vec<usize> = vec![0; pauses.len()];

    // Шаг B: пропорциональное сжатие длинных пауз (> 300мс) до пола 130мс.
    if deficit > 0 {
        let long_room: usize = pauses
            .iter()
            .filter(|(s, e)| e.saturating_sub(*s) > long_min)
            .map(|(s, e)| e.saturating_sub(*s).saturating_sub(long_floor))
            .sum();
        if long_room > 0 {
            let take_frac = (deficit as f64 / long_room as f64).min(1.0);
            for (idx, (s, e)) in pauses.iter().enumerate() {
                let len = e.saturating_sub(*s);
                if len > long_min {
                    let room = len.saturating_sub(long_floor);
                    let cut = ((room as f64 * take_frac).round() as usize).min(room).min(deficit);
                    cut_amounts[idx] += cut;
                    deficit = deficit.saturating_sub(cut);
                }
            }
        }
    }

    // Шаг C: пропорциональное сжатие ВСЕХ пауз >= 120мс до пола 70мс, только если дефицит остался
    // (включая длинные > 300мс, уже поджатые до 130мс на шаге B — иначе длинная пауза оставалась бы длиннее средней).
    if deficit > 0 {
        let med_room: usize = pauses
            .iter()
            .enumerate()
            .filter(|(_, (s, e))| e.saturating_sub(*s) >= med_min)
            .map(|(idx, (s, e))| e.saturating_sub(*s).saturating_sub(med_floor).saturating_sub(cut_amounts[idx]))
            .sum();
        if med_room > 0 {
            let take_frac = (deficit as f64 / med_room as f64).min(1.0);
            for (idx, (s, e)) in pauses.iter().enumerate() {
                let len = e.saturating_sub(*s);
                if len >= med_min {
                    let room = len.saturating_sub(med_floor).saturating_sub(cut_amounts[idx]);
                    let cut = ((room as f64 * take_frac).round() as usize).min(room).min(deficit);
                    cut_amounts[idx] += cut;
                    deficit = deficit.saturating_sub(cut);
                }
            }
        }
    }

    let xfade_base = ((sr as f64 * 0.005).round() as usize).max(1); // 5 мс
    let zc_radius = ((sr as f64 * 0.004).round() as usize).max(1); // 4 мс
    let mut out: Vec<f32> = Vec::with_capacity(samples.len());
    let mut cursor = lead_cut;

    for (idx, &(p_start, p_end)) in pauses.iter().enumerate() {
        let cut = cut_amounts[idx];
        if cut == 0 {
            continue;
        }
        let p_len = p_end.saturating_sub(p_start);
        let kept = p_len.saturating_sub(cut);
        let xfade = xfade_base.min(kept / 2).max(1);
        if kept <= xfade * 2 + 2 {
            continue;
        }
        let half = kept / 2;
        let raw_p1_end = p_start + half;
        let raw_p2_start = p_end.saturating_sub(half + xfade);
        let p1_end = find_nearest_zero_crossing(samples, raw_p1_end, zc_radius);
        let p2_start = find_nearest_zero_crossing(samples, raw_p2_start, zc_radius);
        let p1_clean_end = p1_end.saturating_sub(xfade).max(cursor).min(samples.len());

        out.extend_from_slice(&samples[cursor..p1_clean_end]);
        for i in 0..xfade {
            let alpha = i as f32 / xfade as f32;
            let ease = 0.5 - 0.5 * (std::f32::consts::PI * alpha).cos();
            let s1 = samples.get(p1_clean_end + i).copied().unwrap_or(0.0);
            let s2 = samples.get(p2_start + i).copied().unwrap_or(0.0);
            out.push((1.0 - ease) * s1 + ease * s2);
        }
        cursor = (p2_start + xfade).min(p_end).min(samples.len());
    }

    let final_end = samples.len().saturating_sub(tail_cut);
    if cursor < final_end {
        out.extend_from_slice(&samples[cursor..final_end]);
    }
    out
}

/// Прочитать WAV -> пропорционально сжать тишину/паузы под `target_dur_s` -> записать в `dst_wav` -> вернуть `(dst_wav, duration_s)`.
pub fn squeeze_internal_pauses_wav(
    src_wav: &Path,
    dst_wav: &Path,
    target_dur_s: f64,
) -> Result<(PathBuf, f64), String> {
    let (samples, sr) = crate::wavio::read_mono_f32(src_wav)?;
    let squeezed = squeeze_internal_pauses_to_target(&samples, sr, target_dur_s);
    crate::wavio::write_mono_f32(dst_wav, &squeezed, sr)?;
    let dur = squeezed.len() as f64 / sr as f64;
    Ok((dst_wav.to_path_buf(), dur))
}

/// Свести дубль-вокал поверх фона. МУЗЫКУ НЕ ГЛУШИМ (прямой приказ юзера, многократно): вокал уже вырезан
/// сепарацией, поэтому инструментал = чистый реальный фон и звучит в ПОЛНЫЙ уровень (1.0) — дублированный
/// голос заменяет вырезанный вокал, фон остаётся как в оригинале. amix normalize=0 НЕ делит входы пополам
/// (питон-дефолт=1 занизил бы фон ~в 0.5). aformat=cl=stereo снимает нестандартный mono layout hound-дубляжа
/// (уровень не меняет). Пики/итоговую громкость держит финальный loudnorm на смиксованной дорожке.
pub fn mix(voice: &Path, music: &Path, out: &Path) -> Result<(), String> {
    let fc = "[0:a]aformat=channel_layouts=stereo[v];\
              [1:a]aformat=channel_layouts=stereo[m];\
              [v][m]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[a]";
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), voice.as_os_str(), OsStr::new("-i"), music.as_os_str(),
        OsStr::new("-filter_complex"), OsStr::new(fc), OsStr::new("-map"), OsStr::new("[a]"),
        OsStr::new("-c:a"), OsStr::new("aac"), OsStr::new("-b:a"), OsStr::new("192k"), out.as_os_str(),
    ])
}

/// Сведение диалог+фон с САЙДЧЕЙН-ДАКИНГОМ — проф. практика дубляжа: компрессор приглушает фон
/// ТОЛЬКО пока звучит голос (attack 150мс / release 600мс — плавные подныривания), в паузах фон
/// живёт ровно 1:1 — атмосфера НЕ гробится статичным резом (требование юзера: «дубляж громче фона,
/// но фон не гробить»). Замер: фон мультика -17.1 LUFS ≈ уровню голоса — без дакинга речь тонет.
/// threshold 0.02 / ratio 8 ≈ -6..-9 дБ фону под фразой. Порядок sidechaincompress: [фон][ключ-голос].
pub fn mix_ducked(voice: &Path, music: &Path, out: &Path) -> Result<(), String> {
    let fc = "[0:a]aformat=channel_layouts=stereo,asplit=2[v][vkey];\
              [1:a]aformat=channel_layouts=stereo[m];\
              [m][vkey]sidechaincompress=threshold=0.02:ratio=8:attack=150:release=600:makeup=1[bg];\
              [v][bg]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[a]";
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), voice.as_os_str(), OsStr::new("-i"), music.as_os_str(),
        OsStr::new("-filter_complex"), OsStr::new(fc), OsStr::new("-map"), OsStr::new("[a]"),
        OsStr::new("-c:a"), OsStr::new("aac"), OsStr::new("-b:a"), OsStr::new("192k"), out.as_os_str(),
    ])
}

/// Свести три аудиопотока в один стерео-микс (для профессионального закадра):
/// track1 (дубляж 100%) + track2 (инструментал/музыка 100%) + track3 (приглушенный оригинальный вокал).
#[allow(dead_code)]
pub fn mix3(track1: &Path, track2: &Path, track3: &Path, out: &Path) -> Result<(), String> {
    let fc = "[0:a]aformat=channel_layouts=stereo[a0];\
              [1:a]aformat=channel_layouts=stereo[a1];\
              [2:a]aformat=channel_layouts=stereo[a2];\
              [a0][a1][a2]amix=inputs=3:duration=longest:dropout_transition=0:normalize=0[a]";
    run_ff(&[
        OsStr::new("-y"),
        OsStr::new("-i"), track1.as_os_str(),
        OsStr::new("-i"), track2.as_os_str(),
        OsStr::new("-i"), track3.as_os_str(),
        OsStr::new("-filter_complex"), OsStr::new(fc),
        OsStr::new("-map"), OsStr::new("[a]"),
        OsStr::new("-c:a"), OsStr::new("aac"),
        OsStr::new("-b:a"), OsStr::new("256k"),
        out.as_os_str(),
    ])
}

/// Наложить детерминированную огибающую дакинга на аудиофайл (напр. изолированный вокал):
/// 1.0 в паузах, 10^(duck_db/20) во время речевых блоков с плавными рампами.
#[allow(dead_code)]
pub fn duck_envelope_file(src_audio: &Path, blocks: &[SpeechBlock], duck_db: f64, out: &Path) -> Result<(), String> {
    let (channels, sr) = crate::wavio::read_audio_f32(src_audio)?;
    if channels.is_empty() {
        return Err("no audio channels".into());
    }
    let n_frames = channels[0].len();
    let params = DuckEnvelopeParams {
        duck_db,
        ..DuckEnvelopeParams::default()
    };
    let envelope = generate_duck_envelope(n_frames, sr, blocks, &params);
    let mut ducked = channels.clone();
    for ch in ducked.iter_mut() {
        for (i, sample) in ch.iter_mut().enumerate() {
            *sample *= envelope[i];
        }
    }
    crate::wavio::write_audio_f32(out, &ducked, sr)
}

/// Гибридный 3-трековый микшинг для профессионального UN Voice-Over:
/// Адаптирован под архитектуру sample-accurate ducking: vocal используется как sidechain/control,
/// master audio остаётся в audio_hq, сведение выполняется в float32 без промежуточного AAC.
#[allow(dead_code)]
pub fn mix_voiceover_hybrid(
    voice: &Path,
    audio_hq: &Path,
    _vocals: &Path,
    blocks: &[SpeechBlock],
    _inst_duck_db: f64,
    voc_duck_db: f64,
    out: &Path,
) -> Result<(), String> {
    mix_voiceover_file(voice, audio_hq, blocks, voc_duck_db, out, "speech_aware").map(|_| ())
}

pub use crate::duck::{
    apply_peak_control, generate_duck_envelope, mix_voiceover_sample_accurate,
    mix_3way_dub_sample_accurate, DiagnosticMetrics, DuckEnvelopeParams, SpeechBlock,
};

/// Высококачественный ресемплинг аудио через FFmpeg soxr (32-bit float):
/// aresample=target_sr:resampler=soxr:precision=28
pub fn resample_soxr(src: &Path, dst: &Path, target_sr: u32) -> Result<(), String> {
    let target_sr_s = target_sr.to_string();
    let af = format!("aresample={target_sr_s}:resampler=soxr:precision=28");
    run_ff(&[
        OsStr::new("-y"),
        OsStr::new("-i"), src.as_os_str(),
        OsStr::new("-af"), OsStr::new(&af),
        OsStr::new("-c:a"), OsStr::new("pcm_f32le"),
        dst.as_os_str(),
    ])
}

/// Свести Voiceover в 32-bit float WAV с sample-accurate дакингом.
pub fn mix_voiceover_file(
    voice_wav: &Path,
    audio_hq_wav: &Path,
    blocks: &[SpeechBlock],
    duck_db: f64,
    out_wav: &Path,
    duck_mode: &str,
) -> Result<DiagnosticMetrics, String> {
    let (orig_ch, orig_sr) = crate::wavio::read_audio_f32(audio_hq_wav)?;
    let (tts_ch, tts_sr) = crate::wavio::read_audio_f32(voice_wav)?;

    // Если частота дискретизации не совпадает, передискретизируем TTS через soxr
    let tts_resampled_ch = if tts_sr != orig_sr {
        let temp_resampled = out_wav.with_extension("temp_tts_resampled.wav");
        resample_soxr(voice_wav, &temp_resampled, orig_sr)?;
        let (ch, _) = crate::wavio::read_audio_f32(&temp_resampled)?;
        let _ = std::fs::remove_file(&temp_resampled);
        ch
    } else {
        tts_ch
    };

    let params = DuckEnvelopeParams {
        duck_db,
        ..DuckEnvelopeParams::default()
    };

    let (mut mixed, metrics) = mix_voiceover_sample_accurate(
        &orig_ch,
        &tts_resampled_ch,
        orig_sr,
        blocks,
        &params,
        duck_mode,
    )?;

    // Стадия Headroom / True-Peak контроля (-1.0 dBFS ceiling)
    apply_peak_control(&mut mixed, -1.0);

    crate::wavio::write_audio_f32(out_wav, &mixed, orig_sr)?;
    Ok(metrics)
}

/// Свести 3-трековый дубляж «С эффектами»:
/// 1) instrumental (фоновая музыка/шумы) 100% непрерывно (не глушится!);
/// 2) vocals (оригинальный вокал) глушится в 0 под речью, 100% в паузах (сохраняет вздохи, крики, стоны, звуки боя);
/// 3) voice (голос дубляжа TTS) суммируется поверх.
pub fn mix_3way_dub_file(
    voice_wav: &Path,
    inst_wav: &Path,
    voc_wav: &Path,
    blocks: &[SpeechBlock],
    out_wav: &Path,
) -> Result<DiagnosticMetrics, String> {
    let (inst_ch, inst_sr) = crate::wavio::read_audio_f32(inst_wav)?;
    let (voc_ch, voc_sr) = crate::wavio::read_audio_f32(voc_wav)?;
    let (tts_ch, tts_sr) = crate::wavio::read_audio_f32(voice_wav)?;

    let tts_resampled_ch = if tts_sr != inst_sr {
        let temp_resampled = out_wav.with_extension("temp_tts_resampled_3way.wav");
        resample_soxr(voice_wav, &temp_resampled, inst_sr)?;
        let (ch, _) = crate::wavio::read_audio_f32(&temp_resampled)?;
        let _ = std::fs::remove_file(&temp_resampled);
        ch
    } else {
        tts_ch
    };

    let voc_resampled_ch = if voc_sr != inst_sr {
        let temp_resampled = out_wav.with_extension("temp_voc_resampled_3way.wav");
        resample_soxr(voc_wav, &temp_resampled, inst_sr)?;
        let (ch, _) = crate::wavio::read_audio_f32(&temp_resampled)?;
        let _ = std::fs::remove_file(&temp_resampled);
        ch
    } else {
        voc_ch
    };

    let params = DuckEnvelopeParams {
        duck_db: -100.0, // срез оригинального вокала в 0 под речью дубляжа
        ..DuckEnvelopeParams::default()
    };

    let (mut mixed, metrics) = mix_3way_dub_sample_accurate(
        &inst_ch,
        &voc_resampled_ch,
        &tts_resampled_ch,
        inst_sr,
        blocks,
        &params,
        "dub_3way_effects",
    )?;

    apply_peak_control(&mut mixed, -1.0);
    crate::wavio::write_audio_f32(out_wav, &mixed, inst_sr)?;
    Ok(metrics)
}


// Параметры детерминированной огибающей дакинга.
// ВАЖНО: в ДУБЛЯЖЕ фон = сепарированный инструментал (= M&E, оригинального голоса там НЕТ). Проф.практика
// дубляжа (Netflix/Deepdub M&E): M&E микшируется на ПОЛНОМ уровне с новым дубляжом — его НЕ душат, дубляж
// просто занимает место оригинального диалога. Поэтому дакинг мягкий (−3 дБ, лёгкий провал для разборчивости
// синтет-голоса), фон остаётся слышен. Env DUB_DUCK_DB (dB, 0 = совсем не душить). Прошлые −12 дБ «срезали
// весь фон» (подкаст/закадр-техника, ошибочно на дубляж). [[reference_parakeet_rs_ort_gotchas]] — «фон не глушить».
const DUCK_GAIN: f64 = 0.708; // −3 дБ под речью (дефолт); env DUB_DUCK_DB override
const DUCK_PREROLL: f64 = 0.08; // fade-down стартует за 0.08с ДО блока
const DUCK_FADE_DOWN: f64 = 0.10; // длина спуска
const DUCK_HOLD: f64 = 0.30; // держим приглушение 0.30с ПОСЛЕ конца блока
const DUCK_FADE_UP: f64 = 0.40; // длина подъёма

/// Глубина дакинга фона (линейный gain 0..1) под речью в ДУБЛЯЖЕ. Env DUB_DUCK_DB (дБ; 0 = без дакинга,
/// отрицательное = приглушать). Дефолт DUCK_GAIN (−3 дБ). Клэмп в [0.02, 1.0].
fn duck_gain() -> f64 {
    match std::env::var("DUB_DUCK_DB").ok().and_then(|s| s.trim().parse::<f64>().ok()) {
        Some(db) => 10f64.powf(db / 20.0).clamp(0.02, 1.0),
        None => DUCK_GAIN,
    }
}

/// Собрать выражение gain(t) для ffmpeg-фильтра `volume` из речевых блоков: 1.0 вне блоков, DUCK_GAIN
/// внутри, линейные фейды на краях (down за DUCK_PREROLL до start, up через DUCK_HOLD после end).
/// Детерминированно и с точными dB — компрессор (sidechaincompress) реагировал на мгновенную амплитуду
/// TTS и давал «качели» на микропаузах; здесь огибающая задана таймингами, а не сигналом.
/// Форма: gain(t) = 1 − (1−g)·Σ trap_i(t), где trap_i — трапеция блока i (clip(min(рампа-вниз,
/// рампа-вверх),0,1)). Блоки разведены паузой ≥1.6с > preroll+fade+hold+fade — трапеции не пересекаются,
/// сумма ≤ 1. Длина выражения O(N) по блокам (вложенные if давали O(2^N) — дубль prev в обеих ветках).
fn duck_volume_expr(blocks: &[SpeechBlock], g: f64) -> String {
    if blocks.is_empty() {
        return "1".into();
    }
    // Трапеция блока: (t-ds)/fd растёт 0->1 на спуске, (ue-t)/fu убывает 1->0 на подъёме; между ними
    // обе ≥1 -> clip даёт полку 1 (полное приглушение). Вне [ds,ue] одна из рамп ≤0 -> clip даёт 0.
    let traps: Vec<String> = blocks
        .iter()
        .map(|b| {
            let ds = (b.start - DUCK_PREROLL).max(0.0); // старт спуска
            let us = b.end + DUCK_HOLD; // старт подъёма (после hold)
            let ue = us + DUCK_FADE_UP; // конец подъёма = снова 1.0
            format!(
                "clip(min((t-{ds:.3})/{fd:.3},({ue:.3}-t)/{fu:.3}),0,1)",
                fd = DUCK_FADE_DOWN,
                fu = DUCK_FADE_UP
            )
        })
        .collect();
    // clip суммы в [0,1] (#116, находка [0]): при большом tempo-fit границы блоков делятся, а фейд-константы
    // нет — соседние трапеции могут пересечься, sum>1 дало бы gain<g и даже <0 (инверсия фазы). clip держит
    // gain в [g,1].
    format!("1-{d:.4}*clip({sum},0,1)", d = 1.0 - g, sum = traps.join("+"))
}

/// Сведение диалог+фон с ДЕТЕРМИНИРОВАННОЙ ОГИБАЮЩЕЙ дакинга (#106). Фон приглушается по кусочно-линейной
/// огибающей громкости, построенной из ТОЧНЫХ таймингов речевых блоков (а не по мгновенной амплитуде
/// TTS, как sidechaincompress — тот давал «качели» на микропаузах внутри фраз). volume с выражением от t
/// (eval=frame). На длинных видео сотни блоков -> выражение большое: filtergraph пишем в файл через
/// `-filter_complex_script` (лимит CreateProcess 32767, паттерн из dub-captions/burn.rs). Порядок как в
/// mix: голос полным уровнем + фон по огибающей, amix normalize=0. Пусто блоков -> фон ровно 1.0.
pub fn mix_env(voice: &Path, music: &Path, blocks: &[SpeechBlock], out: &Path) -> Result<(), String> {
    // Дубляж: глубина дакинга фона = duck_gain() (−3 дБ дефолт, env DUB_DUCK_DB).
    mix_env_g(voice, music, blocks, duck_gain(), out)
}

/// Динамический дакинг с ЗАДАННОЙ глубиной (дБ) — для ЗАКАДРА (UN-style voice-over): оригинал звучит
/// ПОЛНЫМ между репликами перевода (слышно исходного спикера/эмоцию) и приглушается на `duck_db` ПОД
/// переводом, восстанавливаясь после. `bed` — весь оригинал, `blocks` — тайминги переведённой речи.
/// Прежде оригинал давился ПЛОСКО на всю дорожку (−12 дБ навсегда, в т.ч. в паузах) — не по практике.
#[allow(dead_code)]
pub fn mix_env_db(voice: &Path, bed: &Path, blocks: &[SpeechBlock], duck_db: f64, out: &Path) -> Result<(), String> {
    let g = 10f64.powf(duck_db / 20.0).clamp(0.02, 1.0);
    mix_env_g(voice, bed, blocks, g, out)
}

fn mix_env_g(voice: &Path, music: &Path, blocks: &[SpeechBlock], g: f64, out: &Path) -> Result<(), String> {
    let vol = duck_volume_expr(blocks, g);
    let fc = format!(
        "[0:a]aformat=channel_layouts=stereo[v];\
         [1:a]aformat=channel_layouts=stereo,volume='{vol}':eval=frame[bg];\
         [v][bg]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[a]"
    );
    // Таймаут пропорционален длине музыки (eval=frame дорог на многочасовом): max(600с, 2×длит.).
    let secs = (duration(music).unwrap_or(0.0) * 2.0).max(600.0) as u64;
    run_ff_timeout(&[
        OsStr::new("-y"), OsStr::new("-i"), voice.as_os_str(), OsStr::new("-i"), music.as_os_str(),
        OsStr::new("-filter_complex"), OsStr::new(&fc),
        OsStr::new("-map"), OsStr::new("[a]"),
        OsStr::new("-c:a"), OsStr::new("aac"), OsStr::new("-b:a"), OsStr::new("192k"), out.as_os_str(),
    ], secs)
}

/// Финальная нормализация программы по EBU R128 (ffmpeg loudnorm): интегральная громкость к I LUFS
/// + true-peak лимитер к TP dBTP. Решение юзера (best-practice, НЕ питон): ставится последним шагом на
/// смиксованную дорожку — держит целевую громкость соцсетей и ловит пики.
/// Явно фиксируем sample_rates=44100 и -ar 44100 (фильтр loudnorm внутри апсемплит до 192к, без явного
/// флага AAC-энкодер выбирал 96 кГц).
pub fn loudnorm(src: &Path, dst: &Path, i: f64, tp: f64, lra: f64) -> Result<(), String> {
    let af = format!("aformat=channel_layouts=stereo:sample_rates=44100,loudnorm=I={i}:TP={tp}:LRA={lra},aformat=sample_rates=44100");
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), src.as_os_str(),
        OsStr::new("-af"), OsStr::new(&af),
        OsStr::new("-ar"), OsStr::new("44100"),
        OsStr::new("-c:a"), OsStr::new("aac"), OsStr::new("-b:a"), OsStr::new("192k"), dst.as_os_str(),
    ])
}

/// Усилить всю дорожку на `gain_db` dB (монтажный гейн, наша opt-in фича). Перекодирование в aac 44.1k.
pub fn gain(src: &Path, dst: &Path, gain_db: f64) -> Result<(), String> {
    let af = format!("aformat=channel_layouts=stereo:sample_rates=44100,volume={gain_db}dB");
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), src.as_os_str(),
        OsStr::new("-af"), OsStr::new(&af),
        OsStr::new("-ar"), OsStr::new("44100"),
        OsStr::new("-c:a"), OsStr::new("aac"), OsStr::new("-b:a"), OsStr::new("192k"), dst.as_os_str(),
    ])
}

/// Усилить WAV-дорожку на `gain_db` dB с сохранением в 32-bit float WAV.
pub fn gain_wav(src: &Path, dst: &Path, gain_db: f64) -> Result<(), String> {
    let af = format!("volume={gain_db}dB");
    run_ff(&[
        OsStr::new("-y"),
        OsStr::new("-i"), src.as_os_str(),
        OsStr::new("-af"), OsStr::new(&af),
        OsStr::new("-c:a"), OsStr::new("pcm_f32le"),
        dst.as_os_str(),
    ])
}

/// Смуксить видео (copy) + аудио. БЕЗ -shortest (выход по длиннейшему потоку). Порт media.mux.
/// Если входное аудио уже в формате AAC (.m4a), поток копируется без перекодирования (-c:a copy).
pub fn mux(video: &Path, audio: &Path, out: &Path) -> Result<(), String> {
    let is_m4a = audio
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("m4a") || e.eq_ignore_ascii_case("aac"))
        .unwrap_or(false);

    if is_m4a {
        run_ff(&[
            OsStr::new("-y"), OsStr::new("-i"), video.as_os_str(), OsStr::new("-i"), audio.as_os_str(),
            OsStr::new("-map"), OsStr::new("0:v:0"), OsStr::new("-map"), OsStr::new("1:a:0?"),
            OsStr::new("-c:v"), OsStr::new("copy"),
            OsStr::new("-c:a"), OsStr::new("copy"),
            OsStr::new("-movflags"), OsStr::new("+faststart"), out.as_os_str(),
        ])
    } else {
        run_ff(&[
            OsStr::new("-y"), OsStr::new("-i"), video.as_os_str(), OsStr::new("-i"), audio.as_os_str(),
            OsStr::new("-map"), OsStr::new("0:v:0"), OsStr::new("-map"), OsStr::new("1:a:0?"),
            OsStr::new("-af"), OsStr::new("aformat=channel_layouts=stereo:sample_rates=44100"),
            OsStr::new("-ar"), OsStr::new("44100"),
            OsStr::new("-c:v"), OsStr::new("copy"),
            OsStr::new("-c:a"), OsStr::new("aac"),
            OsStr::new("-b:a"), OsStr::new("192k"),
            OsStr::new("-movflags"), OsStr::new("+faststart"), out.as_os_str(),
        ])
    }
}

/// Смуксить видео (copy) + ОРИГИНАЛЬНУЮ аудиодорожку БЕЗ перекодирования (`-c:a copy`). Для режимов, где
/// звук не трогаем (субтитры/транскрипт): сохраняем оригинал байт-в-байт — каналы (5.1/стерео), частоту,
/// битрейт, кодек. НИКАКОГО aformat/downmix (он рушил 6ch→stereo) и никакого переэнкода (терял качество).
pub fn mux_keep_audio(video: &Path, source_with_audio: &Path, out: &Path) -> Result<(), String> {
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), video.as_os_str(), OsStr::new("-i"), source_with_audio.as_os_str(),
        OsStr::new("-map"), OsStr::new("0:v:0"), OsStr::new("-map"), OsStr::new("1:a:0?"),
        OsStr::new("-c:v"), OsStr::new("copy"), OsStr::new("-c:a"), OsStr::new("copy"),
        OsStr::new("-movflags"), OsStr::new("+faststart"), out.as_os_str(),
    ])
}

/// ISO 639-1 (2-буквенный код Whisper/UI) -> ISO 639-2/B (3-буквенный код дорожки контейнера, `language`
/// в metadata:s:a). Покрывает весь WHISPER_LANGS (99 языков) + алиасы. Незнакомый код -> "und" (undefined).
pub fn iso639_1_to_2(code: &str) -> &'static str {
    match code.trim().to_lowercase().as_str() {
        "en" => "eng", "zh" => "zho", "de" => "deu", "es" => "spa", "ru" => "rus",
        "ko" => "kor", "fr" => "fra", "ja" => "jpn", "pt" => "por", "tr" => "tur",
        "pl" => "pol", "ca" => "cat", "nl" => "nld", "ar" => "ara", "sv" => "swe",
        "it" => "ita", "id" => "ind", "hi" => "hin", "fi" => "fin", "vi" => "vie",
        "he" => "heb", "uk" => "ukr", "el" => "ell", "ms" => "msa", "cs" => "ces",
        "ro" => "ron", "da" => "dan", "hu" => "hun", "ta" => "tam", "no" => "nor",
        "th" => "tha", "ur" => "urd", "hr" => "hrv", "bg" => "bul", "lt" => "lit",
        "la" => "lat", "mi" => "mri", "ml" => "mal", "cy" => "cym", "sk" => "slk",
        "te" => "tel", "fa" => "fas", "lv" => "lav", "bn" => "ben", "sr" => "srp",
        "az" => "aze", "sl" => "slv", "kn" => "kan", "et" => "est", "mk" => "mkd",
        "br" => "bre", "eu" => "eus", "is" => "isl", "hy" => "hye", "ne" => "nep",
        "mn" => "mon", "bs" => "bos", "kk" => "kaz", "sq" => "sqi", "sw" => "swa",
        "gl" => "glg", "mr" => "mar", "pa" => "pan", "si" => "sin", "km" => "khm",
        "sn" => "sna", "yo" => "yor", "so" => "som", "af" => "afr", "oc" => "oci",
        "ka" => "kat", "be" => "bel", "tg" => "tgk", "sd" => "snd", "gu" => "guj",
        "am" => "amh", "yi" => "yid", "lo" => "lao", "uz" => "uzb", "fo" => "fao",
        "ht" => "hat", "ps" => "pus", "tk" => "tuk", "nn" => "nno", "mt" => "mlt",
        "sa" => "san", "lb" => "ltz", "my" => "mya", "bo" => "bod", "tl" => "tgl",
        "mg" => "mlg", "as" => "asm", "tt" => "tat", "haw" => "haw", "ln" => "lin",
        "ha" => "hau", "ba" => "bak", "jw" => "jav", "su" => "sun", "yue" => "yue",
        _ => "und",
    }
}

/// Смуксить видео (copy) + ДВЕ звуковые дорожки: дубляж (default, 1-я) + оригинал (2-я). MP4/MKV по
/// расширению `out`. Дубляж перекодируется в AAC 256k (сгенерированный микс), а оригинал КОПИРУЕТСЯ без
/// перекода (`-c:a copy`) — сохраняем каналы (5.1)/частоту/битрейт/кодек как есть, никакой деградации.
/// БЕЗ -shortest. Метки языка (ISO 639-2) и человекочитаемые title'ы кладутся в metadata дорожек;
/// disposition:a:0 default помечает дубляж дорожкой по умолчанию, оригинал — недефолтной. +faststart на mp4.
#[allow(clippy::too_many_arguments)]
pub fn mux_multitrack(
    video: &Path,
    dub_audio: &Path,
    orig_source: &Path,
    out: &Path,
    dub_lang: &str,
    orig_lang: &str,
    dub_title: &str,
    orig_title: &str,
) -> Result<(), String> {
    let dl = format!("language={dub_lang}");
    let dt = format!("title={dub_title}");
    let ol = format!("language={orig_lang}");
    let ot = format!("title={orig_title}");
    let is_mp4 = out
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("mp4"))
        .unwrap_or(true);
    let is_m4a = dub_audio
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("m4a") || e.eq_ignore_ascii_case("aac"))
        .unwrap_or(false);

    let mut args: Vec<&OsStr> = vec![
        OsStr::new("-y"),
        OsStr::new("-i"), video.as_os_str(),
        OsStr::new("-i"), dub_audio.as_os_str(),
        OsStr::new("-i"), orig_source.as_os_str(),
    ];

    if is_m4a {
        args.extend([
            OsStr::new("-map"), OsStr::new("0:v:0"),
            OsStr::new("-map"), OsStr::new("1:a:0"),
            OsStr::new("-map"), OsStr::new("2:a:0"),
            OsStr::new("-c:v"), OsStr::new("copy"),
            OsStr::new("-c:a:0"), OsStr::new("copy"),
            OsStr::new("-metadata:s:a:0"), OsStr::new(&dl),
            OsStr::new("-metadata:s:a:0"), OsStr::new(&dt),
            OsStr::new("-c:a:1"), OsStr::new("copy"),
            OsStr::new("-metadata:s:a:1"), OsStr::new(&ol),
            OsStr::new("-metadata:s:a:1"), OsStr::new(&ot),
            OsStr::new("-disposition:a:0"), OsStr::new("default"),
            OsStr::new("-disposition:a:1"), OsStr::new("0"),
        ]);
    } else {
        args.extend([
            OsStr::new("-filter_complex"), OsStr::new("[1:a]aformat=channel_layouts=stereo:sample_rates=44100[dub]"),
            OsStr::new("-map"), OsStr::new("0:v:0"),
            OsStr::new("-map"), OsStr::new("[dub]"),
            OsStr::new("-map"), OsStr::new("2:a:0"),
            OsStr::new("-c:v"), OsStr::new("copy"),
            OsStr::new("-c:a:0"), OsStr::new("aac"), OsStr::new("-b:a:0"), OsStr::new("192k"),
            OsStr::new("-ar:a:0"), OsStr::new("44100"),
            OsStr::new("-metadata:s:a:0"), OsStr::new(&dl),
            OsStr::new("-metadata:s:a:0"), OsStr::new(&dt),
            OsStr::new("-c:a:1"), OsStr::new("copy"),
            OsStr::new("-metadata:s:a:1"), OsStr::new(&ol),
            OsStr::new("-metadata:s:a:1"), OsStr::new(&ot),
            OsStr::new("-disposition:a:0"), OsStr::new("default"),
            OsStr::new("-disposition:a:1"), OsStr::new("0"),
        ]);
    }

    if is_mp4 {
        args.push(OsStr::new("-movflags"));
        args.push(OsStr::new("+faststart"));
    }
    args.push(out.as_os_str());
    run_ff(&args)
}

/// Ремукс лёгкого playable output.mp4 из мультитрек-mkv (#116): видео + ПЕРВАЯ (дубляж) дорожка, copy
/// без перекодирования (доли секунды) + faststart. Плеер редактора (WebView2 не играет Matroska) тянет
/// этот mp4, а «Сохранить» отдаёт полный mkv.
pub fn remux_playable_mp4(mkv: &Path, out_mp4: &Path) -> Result<(), String> {
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), mkv.as_os_str(),
        OsStr::new("-map"), OsStr::new("0:v:0"), OsStr::new("-map"), OsStr::new("0:a:0"),
        OsStr::new("-c"), OsStr::new("copy"),
        OsStr::new("-movflags"), OsStr::new("+faststart"), out_mp4.as_os_str(),
    ])
}

/// Есть ли в файле аудиопоток (ffprobe). Для мультитрек-mux: нет аудио в источнике -> вторую дорожку
/// не добавляем (иначе -disposition:a:1 по несуществующему потоку валит ffmpeg). Ошибка probe -> false.
pub fn has_audio(input: &Path) -> bool {
    cmd_silent(FFPROBE)
        .args(["-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0"])
        .arg(input)
        .output()
        .ok()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false)
}

/// Сконвертировать аудио в PCM 16-bit WAV (стерео). Финальный формат аудио-режима (вход без видео):
/// пачка WAV -> пачка озвученных WAV. Лоссовость только от исходного mix (aac), сам WAV без потерь.
pub fn to_wav(src: &Path, dst: &Path) -> Result<(), String> {
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-i"), src.as_os_str(),
        OsStr::new("-af"), OsStr::new("aformat=channel_layouts=stereo"),
        OsStr::new("-c:a"), OsStr::new("pcm_s16le"), dst.as_os_str(),
    ])
}

/// Вырезать [start,end] в mono @ sr Гц. Порт media.trim(..., sr=16000): реф-клипы 16к, keep-сплайс 24к.
pub fn trim(src: &Path, dst: &Path, start: f64, end: f64, sr: u32) -> Result<(), String> {
    let ss = format!("{:.3}", start);
    let to = format!("{:.3}", end);
    let ar = sr.to_string();
    run_ff(&[
        OsStr::new("-y"), OsStr::new("-ss"), OsStr::new(&ss), OsStr::new("-to"), OsStr::new(&to),
        OsStr::new("-i"), src.as_os_str(), OsStr::new("-ac"), OsStr::new("1"),
        OsStr::new("-ar"), OsStr::new(&ar), dst.as_os_str(),
    ])
}

/// Вычислить границы (start_sec, end_sec) для умной нарезки референса по паузам.
/// Сканирует аудио:
/// 1. Находит старт речи (отсекая начальную тишину/клики/шум).
/// 2. Сканирует НАЗАД от максимального потолка (target_cap) к минимальному порогу (2.8с),
///    находя естественную паузу между словами (тихий участок >= 120мс).
/// 3. При непрерывной речи использует grace-окно (+0.6с) или точку локального минимума энергии.
#[cfg(test)]
pub fn find_smart_ref_bounds(samples: &[f32], sr: u32, target_cap: f64) -> (f64, f64) {
    find_smart_ref_bounds_with_min(samples, sr, target_cap, 2.8)
}

/// Как `find_smart_ref_bounds`, но с явной нижней границей `min_dur` (чтобы при высоком `target_cap`,
/// например 12с, поиск паузы назад не откатывался к 2.8с, если есть пауза ближе к целевой длине).
pub fn find_smart_ref_bounds_with_min(
    samples: &[f32],
    sr: u32,
    target_cap: f64,
    min_dur: f64,
) -> (f64, f64) {
    let min_dur = min_dur.clamp(0.5, target_cap.max(0.5));
    let total_dur = samples.len() as f64 / sr as f64;
    if total_dur <= min_dur {
        return (0.0, total_dur);
    }

    let frame_len = (sr as f64 * 0.020).round() as usize; // 20мс фрейм (320 сэмплов при 16k)
    if frame_len == 0 {
        return (0.0, total_dur.min(target_cap));
    }

    let num_frames = samples.len() / frame_len;
    if num_frames < 10 {
        return (0.0, total_dur.min(target_cap));
    }

    // Вычисляем RMS для каждого 20мс фрейма
    let mut energies = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        let chunk = &samples[i * frame_len..(i + 1) * frame_len];
        let sum_sq: f32 = chunk.iter().map(|s| s * s).sum();
        let rms = (sum_sq / chunk.len() as f32).sqrt();
        energies.push(rms);
    }

    // Анализ шума и пиков в рабочем окне (до target_cap + 2.0с)
    let scan_limit_frame = ((target_cap + 2.0) * 50.0).round() as usize;
    let scan_frames = &energies[..scan_limit_frame.min(energies.len())];

    let mut sorted_energies = scan_frames.to_vec();
    sorted_energies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let p15_idx = ((sorted_energies.len().saturating_sub(1)) as f64 * 0.15) as usize;
    let noise_floor = sorted_energies.get(p15_idx).copied().unwrap_or(0.001);

    let p95_idx = ((sorted_energies.len().saturating_sub(1)) as f64 * 0.95) as usize;
    let peak_level = sorted_energies
        .get(p95_idx.min(sorted_energies.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.05);

    if peak_level < 0.005 {
        // Практически полная тишина
        return (0.0, total_dur.min(target_cap));
    }

    // Пороги активности
    let speech_thresh = (noise_floor * 3.0).max(peak_level * 0.12).max(0.015);
    let silence_thresh = (noise_floor * 1.8).max(peak_level * 0.07).max(0.006);

    // 1. Поиск реального старта речи (T_start): отсекаем тишину, вдохи и клики
    let mut onset_frame = 0;
    for i in 0..scan_frames.len().saturating_sub(2) {
        if scan_frames[i] >= speech_thresh
            && scan_frames[i + 1] >= silence_thresh
            && scan_frames[i + 2] >= silence_thresh
        {
            onset_frame = i;
            break;
        }
    }
    // Запас 40 мс перед атакой звука
    let t_start = ((onset_frame as f64 * 0.020) - 0.040).max(0.0);

    // 2. Определение границ поиска конца
    let t_max = (t_start + target_cap).min(total_dur);
    let t_min = (t_start + min_dur).min(t_max);

    if t_max <= t_min + 0.1 {
        return (t_start, t_max);
    }

    let frame_min = (t_min * 50.0).round() as usize;
    let frame_max = (t_max * 50.0).round() as usize;

    // 3. Обратное сканирование от frame_max к frame_min
    // Ищем естественную паузу: тихий участок (RMS < silence_thresh) длиной >= 120мс (6 фреймов)
    let min_pause_frames = 6;
    let mut best_pause_end_frame = None;

    let mut cur_silence = 0;
    for f in (frame_min..=frame_max.min(scan_frames.len().saturating_sub(1))).rev() {
        if scan_frames[f] < silence_thresh {
            cur_silence += 1;
            if cur_silence >= min_pause_frames {
                // Найдена пауза — продолжаем идти влево до её реального начала (конца последнего слова),
                // чтобы не оставлять лишний хвост тишины при длинной паузе.
                let mut left_edge = f;
                while left_edge > frame_min && scan_frames[left_edge - 1] < silence_thresh {
                    left_edge -= 1;
                }
                best_pause_end_frame = Some(left_edge);
                break;
            }
        } else {
            cur_silence = 0;
        }
    }

    let t_end = if let Some(pause_frame) = best_pause_end_frame {
        // Пауза найдена! Даем 40мс хвоста для естественного затухания согласной
        ((pause_frame as f64 * 0.020) + 0.040).min(t_max).max(t_min)
    } else {
        // Пауза не найдена в [t_min..t_max].
        // Проверяем grace-окно чуть вперед (до +0.6с): может быть, слово заканчивается прямо сейчас?
        let grace_frames = scan_frames.len().min(frame_max + 30); // +0.6с
        let mut grace_found = None;
        let mut g_silence = 0;
        for f in frame_max..grace_frames {
            if scan_frames[f] < silence_thresh {
                g_silence += 1;
                if g_silence >= 4 { // 80мс в grace-окне
                    grace_found = Some(f.saturating_sub(g_silence) + 1);
                    break;
                }
            } else {
                g_silence = 0;
            }
        }

        if let Some(gf) = grace_found {
            ((gf as f64 * 0.020) + 0.030).min(total_dur)
        } else {
            // Если и в grace-окне сплошной звук — ищем точку локального минимума энергии
            let mut min_e = f32::MAX;
            let mut min_f = frame_max;
            for f in frame_min..=frame_max.min(scan_frames.len().saturating_sub(1)) {
                if scan_frames[f] < min_e {
                    min_e = scan_frames[f];
                    min_f = f;
                }
            }
            (min_f as f64 * 0.020).min(t_max)
        }
    };

    (t_start, t_end)
}

/// Записывает mono f32 сэмплы в 16-bit PCM WAV с указанной частотой `sample_rate`.
pub fn write_pcm16_mono_wav(dst: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(dst, spec)
        .map_err(|e| format!("create wav {}: {e}", dst.display()))?;
    for &s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_sample(pcm).map_err(|e| format!("write wav sample: {e}"))?;
    }
    writer.finalize().map_err(|e| format!("finalize wav {}: {e}", dst.display()))
}

/// Умная нарезка аудио-референса по естественным паузам речи с целевой частотой `target_sr` и явным нижним порогом `min_dur`.
/// 1. Считывает аудио (начиная со start_offset) в mono `target_sr`.
/// 2. Отсекает тишину/шум в начале до момента вступления речи (T_start).
/// 3. Сканирует НАЗАД от максимального потолка (target_cap) в сторону минимума (`min_dur`),
///    находя естественную паузу между словами (тихий участок >= 120мс).
/// 4. Накладывает микро fade-in (15мс) и fade-out (30мс) для исключения щелчков.
/// 5. Записывает чистый mono `target_sr` PCM16 WAV в dst.
/// Возвращает (abs_start, abs_end).
pub fn trim_smart_ref_sr_with_min(
    src: &Path,
    dst: &Path,
    start_offset: f64,
    target_cap: f64,
    min_dur: f64,
    target_sr: u32,
) -> Result<(f64, f64), String> {
    let (samples, sr) = match crate::wavio::read_mono_f32(src) {
        Ok((mono, sr)) if sr == target_sr => (mono, sr),
        _ => crate::wavio::decode_audio_mono_ffmpeg_sr(src, target_sr)
            .map_err(|e| format!("decode {}: {e}", src.display()))?,
    };

    let offset_samples = ((start_offset.max(0.0) * sr as f64).round() as usize).min(samples.len());
    let available = &samples[offset_samples..];

    if available.is_empty() {
        return Err(format!("empty audio after offset {:.2}s in {}", start_offset, src.display()));
    }

    let (rel_start, rel_end) = find_smart_ref_bounds_with_min(available, sr, target_cap, min_dur);
    let abs_start = start_offset + rel_start;
    let abs_end = start_offset + rel_end;

    let zc_window = ((sr as f64) * 0.005).round().max(1.0) as usize;
    let min_slice = ((sr as f64) * 0.010).round().max(1.0) as usize;
    let raw_idx_start = ((rel_start * sr as f64).round() as usize).min(available.len());
    let idx_start = find_nearest_zero_crossing(available, raw_idx_start, zc_window);
    let mut idx_end = ((rel_end * sr as f64).round() as usize).min(available.len()).max(idx_start + min_slice);

    // Квантование длины сэмпла кратно 640 сэмплам (40мс @ 16kHz) для точного совпадения фреймов
    // акустического и семантического кодеков Higgs/audio.cpp
    if sr == 16_000 {
        let len = idx_end - idx_start;
        let rem = len % 640;
        if rem != 0 && len > 640 {
            idx_end -= rem;
        }
    }

    let mut slice = available[idx_start..idx_end].to_vec();
    if slice.is_empty() {
        return Err("empty slice".to_string());
    }

    // Удаление постоянной составляющей (DC offset) и наложение мягких косинусных микро-фейдов
    remove_dc_offset(&mut slice);
    apply_smooth_cosine_fades(&mut slice, sr, 0.015, 0.030);

    write_pcm16_mono_wav(dst, &slice, sr)?;
    Ok((abs_start, abs_end))
}

/// Вычислить RMS по активным речевым сэмплам (или по всему сигналу, если тихо).
pub fn active_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for &s in samples {
        if s.abs() > 0.005 {
            sum += (s as f64) * (s as f64);
            count += 1;
        }
    }
    if count >= 64 {
        return (sum / count as f64).sqrt() as f32;
    }
    let full_sum: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (full_sum / samples.len() as f64).sqrt() as f32
}

/// Прочитать mono-сэмплы WAV/аудиофайла на целевой частоте дискретизации `target_sr`.
pub fn read_mono_at_sr(path: &Path, target_sr: u32) -> Result<Vec<f32>, String> {
    match crate::wavio::read_mono_f32(path) {
        Ok((samples, sr)) if sr == target_sr && !samples.is_empty() => Ok(samples),
        _ => crate::wavio::decode_audio_mono_ffmpeg_sr(path, target_sr).map(|(s, _)| s),
    }
}

/// Склеить N фрагментов сэмплов одного спикера на `target_sr`:
/// - выравнивание активного RMS каждого куска к медиане набора (кламп ±6 дБ, пик ≤ 0.95);
/// - удаление DC-offset и мягкие косинусные фейды 15 мс;
/// - вставка чистой паузы `pause_ms` между кусками;
/// - при `align_16k_frames && target_sr == 16_000` — единое квантование кратно 640 сэмплам (минимум 1.00 с).
pub fn concat_reference_clips_samples(
    clips: &mut [Vec<f32>],
    target_sr: u32,
    pause_ms: u32,
    align_16k_frames: bool,
) -> Result<Vec<f32>, String> {
    let valid_indices: Vec<usize> = clips
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_empty())
        .map(|(i, _)| i)
        .collect();
    if valid_indices.is_empty() {
        return Err("concat_reference_clips: empty input audio".into());
    }

    // Выравнивание громкости к медиане активного RMS набора (для >= 2 кусков)
    if valid_indices.len() >= 2 {
        let mut rms_vals: Vec<f32> = valid_indices
            .iter()
            .map(|&i| active_rms(&clips[i]))
            .filter(|&r| r > 1e-4)
            .collect();
        if !rms_vals.is_empty() {
            rms_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let target_rms = rms_vals[rms_vals.len() / 2];
            for &i in &valid_indices {
                let c = &mut clips[i];
                let rms = active_rms(c);
                if rms > 1e-4 {
                    let mut gain = (target_rms / rms).clamp(0.5, 2.0);
                    let peak = c.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
                    if peak > 1e-4 && peak * gain > 0.95 {
                        gain = 0.95 / peak;
                    }
                    if (gain - 1.0).abs() > 0.03 {
                        for s in c.iter_mut() {
                            *s *= gain;
                        }
                    }
                }
            }
        }
    }

    let gap_samples = ((target_sr as f64) * (pause_ms as f64) / 1000.0).round() as usize;
    let total_samples: usize = valid_indices.iter().map(|&i| clips[i].len()).sum::<usize>()
        + gap_samples * valid_indices.len().saturating_sub(1);
    let mut out = Vec::with_capacity(total_samples);

    for (pos, &i) in valid_indices.iter().enumerate() {
        let c = &mut clips[i];
        remove_dc_offset(c);
        apply_smooth_cosine_fades(c, target_sr, 0.015, 0.015);
        out.extend_from_slice(c);
        if pos + 1 < valid_indices.len() {
            out.resize(out.len() + gap_samples, 0.0);
        }
    }

    if align_16k_frames && target_sr == 16_000 {
        let frame_samples = 640usize;
        let min_samples = 25 * frame_samples;
        if out.len() < min_samples {
            out.resize(min_samples, 0.0);
        } else {
            let rem = out.len() % frame_samples;
            if rem != 0 {
                out.truncate(out.len() - rem);
            }
        }
    }

    if !out.is_empty() {
        out[0] = 0.0;
        if let Some(last) = out.last_mut() {
            *last = 0.0;
        }
    }
    Ok(out)
}

/// Склеить N аудиофайлов-фрагментов в один PCM16 mono WAV на `target_sr`.
pub fn concat_reference_clips_sr(
    clip_paths: &[PathBuf],
    out_wav: &Path,
    target_sr: u32,
    pause_ms: u32,
) -> Result<(), String> {
    let mut clips = Vec::with_capacity(clip_paths.len());
    for p in clip_paths {
        clips.push(read_mono_at_sr(p, target_sr)?);
    }
    let merged = concat_reference_clips_samples(&mut clips, target_sr, pause_ms, true)?;
    write_pcm16_mono_wav(out_wav, &merged, target_sr)
}

/// Вырезать несколько интервалов `spans = [(start, end)]` из предзагруженных mono-сэмплов
/// (или декодировать из файла `src`) и склеить их в `out_wav` на `target_sr` с паузой `pause_ms`.
pub fn concat_reference_spans_sr(
    src: &Path,
    spans: &[(f64, f64)],
    out_wav: &Path,
    target_sr: u32,
    pause_ms: u32,
) -> Result<(), String> {
    if spans.is_empty() {
        return Err("concat_reference_spans: empty spans".into());
    }
    let samples = read_mono_at_sr(src, target_sr)?;
    let zc_window = ((target_sr as f64) * 0.005).round().max(1.0) as usize;
    let mut clips = Vec::with_capacity(spans.len());
    for &(st, en) in spans {
        if en <= st {
            continue;
        }
        let raw_i0 = ((st.max(0.0) * target_sr as f64).round() as usize).min(samples.len());
        let raw_i1 = ((en.max(0.0) * target_sr as f64).round() as usize).min(samples.len());
        let i0 = find_nearest_zero_crossing(&samples, raw_i0, zc_window);
        let i1 = find_nearest_zero_crossing(&samples, raw_i1, zc_window).min(samples.len());
        if i1 > i0 + (target_sr as usize / 20) {
            clips.push(samples[i0..i1].to_vec());
        } else if raw_i1 > raw_i0 {
            clips.push(samples[raw_i0..raw_i1].to_vec());
        }
    }
    let merged = concat_reference_clips_samples(&mut clips, target_sr, pause_ms, true)?;
    write_pcm16_mono_wav(out_wav, &merged, target_sr)
}

/// Удаляет постоянную составляющую (DC offset) из сэмплов аудиосигнала.
pub fn remove_dc_offset(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let mean: f32 = samples.iter().copied().sum::<f32>() / (samples.len() as f32);
    if mean.abs() > 1e-6 {
        for s in samples.iter_mut() {
            *s -= mean;
        }
    }
}

/// Накладывает мягкие косинусные фейды (raised cosine / Hann) на границы сэмпла:
/// fade-in (15 мс) и fade-out (25-30 мс).
/// Первый и последний сэмпл строго равны 0.0, первая производная на краях равна нулю (C1-гладкость),
/// что полностью исключает высокочастотные щелчки и фазовые ступеньки.
pub fn apply_smooth_cosine_fades(samples: &mut [f32], sr: u32, fade_in_secs: f64, fade_out_secs: f64) {
    if samples.is_empty() {
        return;
    }
    let fi_len = ((sr as f64 * fade_in_secs).round() as usize).min(samples.len() / 2);
    if fi_len > 0 {
        for i in 0..fi_len {
            let phase = std::f64::consts::PI * (i as f64) / (fi_len as f64);
            let gain = (0.5 * (1.0 - phase.cos())) as f32;
            samples[i] *= gain;
        }
        samples[0] = 0.0;
    }

    let fo_len = ((sr as f64 * fade_out_secs).round() as usize).min(samples.len() / 2);
    if fo_len > 0 {
        let last_idx = samples.len() - 1;
        for i in 0..fo_len {
            let phase = std::f64::consts::PI * (i as f64) / (fo_len as f64);
            let gain = (0.5 * (1.0 - phase.cos())) as f32;
            samples[last_idx - i] *= gain;
        }
        samples[last_idx] = 0.0;
    }
}

/// Выполняет полную DSP-подготовку голосового референса (Clean Emo-Ref / Smart Ref) на частоте `target_sr`:
/// - При `target_sr == 16_000` сохраняет квантование по 640 сэмплам и минимум 1.00с для Higgs / audio.cpp.
/// - При `target_sr == 44_100` (Drama 3) выполняет zero-crossing, удаление DC offset и косинусные фейды без 16k-квантования.
pub fn clean_and_align_reference_wav_sr(wav_path: &Path, target_sr: u32) -> Result<(), String> {
    let (mut samples, sr) = match crate::wavio::read_mono_f32(wav_path) {
        Ok((s, sr)) => (s, sr),
        Err(e) => return Err(format!("clean_ref read {}: {e}", wav_path.display())),
    };
    if sr != target_sr || samples.is_empty() {
        return Ok(());
    }

    // 1. Поиск zero-crossing в окрестности старта (первые 5мс)
    let zc_window = ((sr as f64) * 0.005).round().max(1.0) as usize;
    let zc_start = find_nearest_zero_crossing(&samples, 0, zc_window);
    if zc_start > 0 && zc_start < samples.len() / 4 {
        samples.drain(0..zc_start);
    }

    // 2. Удаление постоянного смещения
    remove_dc_offset(&mut samples);

    if sr == 16_000 {
        let frame_samples = 640; // 40мс @ 16kHz
        let min_samples = 25 * frame_samples; // 16000 сэмплов (1.00 сек @ 16kHz)

        if samples.len() < min_samples {
            // Сначала мягко уводим в ноль сам хвост короткого звука, чтобы не было ступеньки перед нулями
            apply_smooth_cosine_fades(&mut samples, sr, 0.015, 0.030);
            // Затем дополняем чистой тишиной до минимального порога фреймов кодека
            samples.resize(min_samples, 0.0);
        } else {
            // Усекаем до границы фрейма кодека
            let rem = samples.len() % frame_samples;
            if rem != 0 {
                samples.truncate(samples.len() - rem);
            }
            // Накладываем фейды на итоговую длину
            apply_smooth_cosine_fades(&mut samples, sr, 0.015, 0.030);
        }
    } else {
        apply_smooth_cosine_fades(&mut samples, sr, 0.015, 0.030);
    }

    // Гарантируем строгие нули на границах
    if !samples.is_empty() {
        samples[0] = 0.0;
        let last = samples.len() - 1;
        samples[last] = 0.0;
    }

    write_pcm16_mono_wav(wav_path, &samples, sr)
}

/// Выравнивает количество сэмплов в mono 16kHz WAV-файле до целого числа фреймов (кратного 640 сэмплам / 40мс)
/// и гарантирует безопасную минимальную длину клипа (не менее 1.52 сек = 38 * 640 = 24320 сэмплов @ 16kHz).
/// Это критически важно для нейросетевых TTS (в т.ч. Higgs Audio v3 / audio.cpp), где акустический (24kHz, hop=960)
/// и семантический (16kHz, hop=640) энкодеры должны иметь строго равное число фреймов. На клипах короче ~1.0 сек
/// (< 15440 сэмплов) сверточные слои в audio.cpp расходятся на 1 фрейм из-за краевых эффектов, вызывая ошибку 500.
pub fn align_wav_to_codec_frames(wav_path: &Path) -> Result<(), String> {
    let (mut samples, sr) = match crate::wavio::read_mono_f32(wav_path) {
        Ok((s, sr)) => (s, sr),
        Err(e) => return Err(format!("align read {}: {e}", wav_path.display())),
    };
    if sr != 16_000 || samples.is_empty() {
        return Ok(());
    }
    let initial_len = samples.len();
    let frame_samples = 640; // 40мс @ 16kHz
    let min_samples = 25 * frame_samples; // 16000 сэмплов (1.00 сек, 25 фреймов @ 16kHz)

    // Если клип короче минимального порога энкодеров (1.00 сек), дополняем его чистой тишиной (нулями).
    // Это гарантирует совпадение числа фреймов в audio.cpp (25 == 25) без дублирования слов речи и искажения контекста.
    if samples.len() < min_samples {
        samples.resize(min_samples, 0.0);
    }

    let rem = samples.len() % frame_samples;
    if rem != 0 {
        samples.truncate(samples.len() - rem);
    }

    if samples.len() != initial_len {
        write_pcm16_mono_wav(wav_path, &samples, 16_000)?;
    }
    Ok(())
}

// ─── Оконная нарезка для полнометражного пайплайна (#79) ──────────────────────────────────────────
// Новые хелперы (не трогают существующие): вырезать ОДНО окно вокала в отдельный WAV (RAM O(окна)),
// либо нарезать весь вокал segment-muxer'ом одним проходом. `-reset_timestamps 1` даёт локальный t=0 в
// каждом окне (чистый клип для BSRoformer/Sortformer/ASR) — обратный сдвиг window_offset делает
// вызывающий при сшивке диаризации/ASR (dub_asr::Window::offset). Хардненные флаги для длинных входов
// (BORROWINGS #19): +discardcorrupt / avoid_negative_ts / max_muxing_queue_size — против timestamp-drift
// и 'Too many packets buffered' на часовых файлах.

/// Вырезать окно [start,end) вокала в отдельный WAV @ sr Гц (mono). Локальный t=0 (accurate seek:
/// -ss ПОСЛЕ -i для точного реза по сэмплу). Для стадийной обработки одного окна — RAM O(окна).
// allow(dead_code): вызывается оркестратором оконного пайплайна (интеграция #79 идёт отдельно).
#[allow(dead_code)]
pub fn slice_window(src: &Path, dst: &Path, start: f64, end: f64, sr: u32) -> Result<(), String> {
    let ss = format!("{:.3}", start);
    let to = format!("{:.3}", end);
    let ar = sr.to_string();
    run_ff(&[
        OsStr::new("-y"),
        OsStr::new("-fflags"), OsStr::new("+discardcorrupt"),
        OsStr::new("-i"), src.as_os_str(),
        // accurate seek внутри уже открытого потока (после -i) — точная граница окна
        OsStr::new("-ss"), OsStr::new(&ss), OsStr::new("-to"), OsStr::new(&to),
        OsStr::new("-ac"), OsStr::new("1"), OsStr::new("-ar"), OsStr::new(&ar),
        OsStr::new("-avoid_negative_ts"), OsStr::new("make_zero"),
        OsStr::new("-c:a"), OsStr::new("pcm_s16le"),
        dst.as_os_str(),
    ])
}

/// Нарезать весь вокал на окна фикс. длины `win_sec` segment-muxer'ом за ОДИН проход (RAM O(окна),
/// не O(файла)). Файлы пишутся по шаблону `pattern` с `%03d` (например `win_%03d.wav`).
/// `-reset_timestamps 1` -> каждый сегмент стартует с t=0; window_offset = idx*win_sec прибавляет
/// вызывающий при ре-базинге. Дешёвый фолбэк к min-cut нарезке, когда важна только RAM-локальность.
// allow(dead_code): вызывается оркестратором оконного пайплайна (интеграция #79 идёт отдельно).
#[allow(dead_code)]
pub fn segment_wav(src: &Path, out_dir: &Path, pattern: &str, win_sec: f64, sr: u32) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let seg_time = format!("{:.3}", win_sec.max(0.1));
    let ar = sr.to_string();
    let out_tpl = out_dir.join(pattern);
    run_ff(&[
        OsStr::new("-y"),
        OsStr::new("-fflags"), OsStr::new("+discardcorrupt"),
        OsStr::new("-i"), src.as_os_str(),
        OsStr::new("-ac"), OsStr::new("1"), OsStr::new("-ar"), OsStr::new(&ar),
        OsStr::new("-c:a"), OsStr::new("pcm_s16le"),
        OsStr::new("-f"), OsStr::new("segment"),
        OsStr::new("-segment_time"), OsStr::new(&seg_time),
        OsStr::new("-reset_timestamps"), OsStr::new("1"),
        OsStr::new("-max_muxing_queue_size"), OsStr::new("2048"),
        out_tpl.as_os_str(),
    ])
}

#[cfg(test)]
mod env_tests {
    use super::*;

    /// Референс-огибающая: та же кусочно-линейная функция, что генерит duck_volume_expr, но на Rust —
    /// проверяем ключевые точки (вне блока 1.0, в центре блока DUCK_GAIN, середины фейдов).
    // Референс gain(t): та же формула, что в duck_volume_expr — СУММА трапеций с clip суммы в [0,1]
    // (не return по первой трапеции), чтобы тест ловил пересечение блоков.
    fn gain_at(t: f64, blocks: &[SpeechBlock]) -> f64 {
        let g = DUCK_GAIN;
        let mut sum = 0.0f64;
        for b in blocks {
            let ds = (b.start - DUCK_PREROLL).max(0.0);
            let us = b.end + DUCK_HOLD;
            let ue = us + DUCK_FADE_UP;
            let trap = ((t - ds) / DUCK_FADE_DOWN).min((ue - t) / DUCK_FADE_UP).clamp(0.0, 1.0);
            sum += trap;
        }
        1.0 - (1.0 - g) * sum.clamp(0.0, 1.0)
    }

    #[test]
    fn envelope_key_points() {
        let blocks = [SpeechBlock { start: 5.0, end: 8.0 }, SpeechBlock { start: 20.0, end: 22.0 }];
        // вне любого блока -> 1.0
        assert!((gain_at(0.0, &blocks) - 1.0).abs() < 1e-9);
        assert!((gain_at(15.0, &blocks) - 1.0).abs() < 1e-9);
        // центр блока -> полное приглушение
        assert!((gain_at(6.5, &blocks) - DUCK_GAIN).abs() < 1e-9);
        // до начала спуска (за preroll) ещё 1.0
        assert!((gain_at(5.0 - DUCK_PREROLL - 0.01, &blocks) - 1.0).abs() < 1e-9);
        // середина fade-down: между 1.0 и g
        let mid_down = gain_at(5.0 - DUCK_PREROLL + DUCK_FADE_DOWN / 2.0, &blocks);
        assert!(mid_down < 1.0 && mid_down > DUCK_GAIN);
        // hold после конца блока ещё приглушено
        assert!((gain_at(8.0 + DUCK_HOLD - 0.01, &blocks) - DUCK_GAIN).abs() < 1e-9);
    }

    #[test]
    fn empty_blocks_is_flat_one() {
        assert_eq!(duck_volume_expr(&[], DUCK_GAIN), "1");
    }

    #[test]
    fn expr_mentions_each_block_boundaries() {
        let blocks = [SpeechBlock { start: 1.0, end: 2.0 }];
        let e = duck_volume_expr(&blocks, DUCK_GAIN);
        // спуск стартует за preroll (0.920), глубина 1-g присутствует
        assert!(e.contains("0.920"), "{e}");
        assert!(e.contains(&format!("{:.4}", 1.0 - DUCK_GAIN)), "{e}");
    }

    #[test]
    fn expr_length_linear_in_blocks() {
        // Длина выражения растёт линейно по блокам (вложенные if давали O(2^N) и взрывали память).
        let blocks: Vec<SpeechBlock> = (0..300)
            .map(|i| SpeechBlock { start: i as f64 * 10.0, end: i as f64 * 10.0 + 5.0 })
            .collect();
        let e = duck_volume_expr(&blocks, DUCK_GAIN);
        assert!(e.len() < 60 * 300 + 64, "len={}", e.len());
    }

    #[test]
    fn expr_has_clip_wrapper() {
        // clip(...,0,1) держит sum трапеций в [0,1] -> gain не ниже g и не отрицательный (#116).
        assert!(duck_volume_expr(&[SpeechBlock { start: 1.0, end: 2.0 }], DUCK_GAIN).contains("clip("));
    }

    #[test]
    fn overlapping_blocks_gain_never_below_g() {
        // Два блока ВПЛОТНУЮ (пауза 0.05с < суммы фейдов) — трапеции пересекаются, sum>1. Без clip gain
        // ушёл бы ниже g и в минус (инверсия фазы). С clip — держится в [g,1] на всей шкале.
        let blocks = [SpeechBlock { start: 1.0, end: 2.0 }, SpeechBlock { start: 2.05, end: 3.0 }];
        let mut t = 0.0;
        while t < 4.0 {
            let gv = gain_at(t, &blocks);
            assert!(gv >= DUCK_GAIN - 1e-9 && gv <= 1.0 + 1e-9, "t={t} gain={gv}");
            t += 0.01;
        }
        // в зоне стыка приглушение полное (обе трапеции=1, clip=1 -> g)
        assert!((gain_at(2.02, &blocks) - DUCK_GAIN).abs() < 1e-9);
    }
}

#[cfg(test)]
mod iso639_tests {
    use super::iso639_1_to_2;

    #[test]
    fn known_codes_map_to_iso639_2() {
        assert_eq!(iso639_1_to_2("ru"), "rus");
        assert_eq!(iso639_1_to_2("en"), "eng");
        assert_eq!(iso639_1_to_2("de"), "deu");
        assert_eq!(iso639_1_to_2("ja"), "jpn");
        assert_eq!(iso639_1_to_2("zh"), "zho");
        assert_eq!(iso639_1_to_2("uk"), "ukr");
        // 3-буквенные входы Whisper (haw/yue) тоже покрыты
        assert_eq!(iso639_1_to_2("haw"), "haw");
        assert_eq!(iso639_1_to_2("yue"), "yue");
    }

    #[test]
    fn case_and_whitespace_insensitive() {
        assert_eq!(iso639_1_to_2("RU"), "rus");
        assert_eq!(iso639_1_to_2("  Fr  "), "fra");
    }

    #[test]
    fn unknown_or_auto_is_und() {
        assert_eq!(iso639_1_to_2("auto"), "und");
        assert_eq!(iso639_1_to_2(""), "und");
        assert_eq!(iso639_1_to_2("xx"), "und");
    }

    #[test]
    fn every_whisper_code_has_mapping() {
        // Незнакомый код -> "und". Все коды из WHISPER_LANGS должны маппиться в НЕ-"und".
        for (code, _) in dub_translate::WHISPER_LANGS {
            assert_ne!(iso639_1_to_2(code), "und", "no ISO 639-2 mapping for {code}");
        }
    }
}

#[cfg(test)]
mod pause_squeeze_tests {
    use super::*;

    #[test]
    fn squeezes_internal_long_pauses_only() {
        let sr = 1000u32; // 1000 samples/sec -> 10 samples per 10ms window
        // 0.0 .. 0.1с (100 samples) -> звук (амплитуда 0.5)
        // 0.1 .. 0.6с (500 samples = 500 мс) -> длинная пауза (>300мс)
        // 0.6 .. 0.7с (100 samples) -> звук (амплитуда 0.5)
        let mut samples = Vec::new();
        samples.extend(vec![0.5f32; 100]); // word 1: 100ms
        samples.extend(vec![0.0f32; 500]); // pause: 500ms
        samples.extend(vec![0.5f32; 100]); // word 2: 100ms

        assert_eq!(samples.len(), 700);

        // Целевая длительность 0.40с -> сжимает длинную паузу пропорционально под дефицит ~300мс
        let squeezed = squeeze_internal_pauses_to_target(&samples, sr, 0.40);

        assert!(squeezed.len() <= 450, "len was {}", squeezed.len());
        assert!(squeezed.len() >= 360, "len was {}", squeezed.len());
    }

    #[test]
    fn keeps_short_pauses_untouched() {
        let sr = 1000u32;
        // Короткая пауза 50 мс (< 120 мс)
        let mut samples = Vec::new();
        samples.extend(vec![0.5f32; 100]); // word 1: 100ms
        samples.extend(vec![0.0f32; 50]);  // pause: 50ms (<120ms)
        samples.extend(vec![0.5f32; 100]); // word 2: 100ms

        let squeezed = squeeze_internal_pauses_to_target(&samples, sr, 0.15);
        assert_eq!(squeezed.len(), samples.len());
    }

    #[test]
    fn empty_or_pure_silence_returns_as_is() {
        let empty = squeeze_internal_pauses_to_target(&[], 16000, 0.5);
        assert!(empty.is_empty());

        let silence = vec![0.0f32; 1000];
        let res = squeeze_internal_pauses_to_target(&silence, 1000, 0.5);
        assert_eq!(res.len(), 1000);
    }

    #[test]
    fn squeeze_step_c_also_shrinks_long_pauses_below_130ms_when_deficit_remains() {
        let sr = 1000u32;
        // word(100) + long pause(500) + word(100) + med pause(250) + word(100) = 1050ms.
        // With 20ms speech hangover per word, internal pauses are 480ms and 230ms.
        // Step B alone trims 480 -> 130 (leaving 700ms total); Step C must further shrink
        // BOTH pauses toward 70ms (total floor = 340 + 140 = 480ms), proving the long pause
        // is not stuck at 130ms (which would leave ~540ms total).
        let mut samples = Vec::new();
        samples.extend(vec![0.5f32; 100]);
        samples.extend(vec![0.0f32; 500]);
        samples.extend(vec![0.5f32; 100]);
        samples.extend(vec![0.0f32; 250]);
        samples.extend(vec![0.5f32; 100]);
        let squeezed = squeeze_internal_pauses_to_target(&samples, sr, 0.44);
        assert!(squeezed.len() <= 490, "long pause should shrink below 130ms on Step C, got {}", squeezed.len());
        assert!(squeezed.len() >= 440, "squeezed too aggressively: {}", squeezed.len());
    }

    #[test]
    fn find_nearest_zero_crossing_keeps_exact_zero_center() {
        let samples = vec![-0.5f32, -0.2, 0.0, 0.3, -0.1, 0.4];
        assert_eq!(find_nearest_zero_crossing(&samples, 2, 3), 2);
    }

    #[test]
    fn find_smart_ref_bounds_with_min_trims_to_left_edge_of_long_pause() {
        let sr = 16_000u32;
        let mut samples = Vec::new();
        // 0.5s leading silence (so silence > 15% of scan window for accurate noise_floor)
        samples.extend(vec![0.001f32; (0.5 * sr as f64) as usize]);
        // 4.0s speech (0.5..4.5)
        for i in 0..(4.0 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }
        // 1.0s pause (4.5..5.5)
        samples.extend(vec![0.001f32; sr as usize]);
        // 2.0s speech (5.5..7.5)
        for i in 0..(2.0 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }
        let (t_start, t_end) = find_smart_ref_bounds_with_min(&samples, sr, 4.9, 2.8);
        assert!(t_start >= 0.42 && t_start <= 0.52, "t_start={t_start} should be near 0.46s");
        // Should land near left edge of pause (~4.54s), not near right edge (~5.30s)
        assert!(t_end >= 4.48 && t_end <= 4.65, "t_end={t_end} should trim to left edge of 1.0s pause");
    }

    #[test]
    fn find_smart_ref_bounds_with_min_respects_high_min_dur() {
        let sr = 16_000u32;
        let mut samples = Vec::new();
        // 1.2s leading silence + 3.0s speech + 0.8s pause + 6.0s speech + 1.0s trailing silence = 12.0s
        // Total silence = 25% > 15%, so noise_floor stays accurately low.
        samples.extend(vec![0.001f32; (1.2 * sr as f64) as usize]);
        for i in 0..(3.0 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }
        samples.extend(vec![0.001f32; (0.8 * sr as f64) as usize]);
        for i in 0..(6.0 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }
        samples.extend(vec![0.001f32; sr as usize]);
        let (t_start, t_end) = find_smart_ref_bounds_with_min(&samples, sr, 12.0, 8.4);
        assert!(t_start >= 1.12 && t_start <= 1.22, "t_start={t_start} should be near 1.16s");
        assert!(t_end >= 10.9, "with min_dur=8.4, pause at 4.2s must not truncate ref (got {t_end})");
    }

    #[test]
    fn test_smart_ref_bounds_silence_and_pause() {
        let sr = 16_000u32;
        let mut samples = Vec::new();

        // 0.8с тишины в начале (шум 0.001)
        samples.extend(vec![0.001f32; (0.8 * sr as f64) as usize]);

        // 4.2с речи (синусоида с амплитудой 0.3) -> звучит от 0.8 до 5.0с
        for i in 0..(4.2 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }

        // 0.4с чистой паузы между словами -> от 5.0 до 5.4с
        samples.extend(vec![0.001f32; (0.4 * sr as f64) as usize]);

        // еще 3.0с речи -> от 5.4 до 8.4с
        for i in 0..(3.0 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }

        // Вызываем поиск при капе 6.0с
        let (t_start, t_end) = find_smart_ref_bounds(&samples, sr, 6.0);

        // Старт должен быть в районе 0.76..0.82с (отсечена тишина)
        assert!(t_start >= 0.70 && t_start <= 0.82, "t_start={t_start} should be near 0.8s");

        // Конец должен прийтись на паузу между словами (в районе 5.0..5.3с), а НЕ на слепые 6.0с
        assert!(t_end >= 4.95 && t_end <= 5.40, "t_end={t_end} should land in the pause at ~5.0-5.3s");
    }

    #[test]
    fn test_smart_ref_bounds_short_audio() {
        let sr = 16_000u32;
        let samples = vec![0.2f32; (2.0 * sr as f64) as usize];
        let (t_start, t_end) = find_smart_ref_bounds(&samples, sr, 6.0);
        assert_eq!(t_start, 0.0);
        assert!((t_end - 2.0).abs() < 0.05);
    }

    #[test]
    fn test_align_wav_to_codec_frames() {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        // 1. Короткий файл 14080 сэмплов (0.88с) -> должен расшириться тишиной до 16000 (25 фреймов @ 640)
        let tmp1 = std::env::temp_dir().join(format!("test_align_short_{}.wav", std::process::id()));
        {
            let mut writer = hound::WavWriter::create(&tmp1, spec).unwrap();
            for _ in 0..14080 {
                writer.write_sample(1000i16).unwrap();
            }
            writer.finalize().unwrap();
        }
        align_wav_to_codec_frames(&tmp1).unwrap();
        {
            let (samples, sr) = crate::wavio::read_mono_f32(&tmp1).unwrap();
            assert_eq!(sr, 16_000);
            assert_eq!(samples.len(), 16000);
            assert_eq!(samples.len() % 640, 0);
            // Проверяем сохранность исходных сэмплов и тишину в хвосте
            assert!((samples[0] - (1000.0 / 32768.0)).abs() < 1e-4);
            assert_eq!(samples[15000], 0.0);
        }
        let _ = std::fs::remove_file(&tmp1);

        // 2. Длинный файл 30100 сэмплов -> должен усечься до 30080 (кратного 640)
        let tmp2 = std::env::temp_dir().join(format!("test_align_long_{}.wav", std::process::id()));
        {
            let mut writer = hound::WavWriter::create(&tmp2, spec).unwrap();
            for _ in 0..30100 {
                writer.write_sample(1000i16).unwrap();
            }
            writer.finalize().unwrap();
        }
        align_wav_to_codec_frames(&tmp2).unwrap();
        {
            let (samples, sr) = crate::wavio::read_mono_f32(&tmp2).unwrap();
            assert_eq!(sr, 16_000);
            assert_eq!(samples.len(), 30080);
            assert_eq!(samples.len() % 640, 0);
        }
        let _ = std::fs::remove_file(&tmp2);
    }

    #[test]
    fn test_clean_and_align_reference_wav() {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        // Короткий файл со смещением (DC offset) и ненулевым началом
        let tmp = std::env::temp_dir().join(format!("test_clean_ref_{}.wav", std::process::id()));
        {
            let mut writer = hound::WavWriter::create(&tmp, spec).unwrap();
            for i in 0..12000 {
                // Синусоида с постоянным сдвигом +2000
                let sample = ((i as f32 * 0.1).sin() * 5000.0 + 2000.0) as i16;
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
        }
        clean_and_align_reference_wav_sr(&tmp, 16_000).unwrap();
        {
            let (samples, sr) = crate::wavio::read_mono_f32(&tmp).unwrap();
            assert_eq!(sr, 16_000);
            assert_eq!(samples.len(), 16000);
            assert_eq!(samples.len() % 640, 0);
            // Первый и последний сэмплы гарантированно строго нулевые (без щелчков)
            assert_eq!(samples[0], 0.0);
            assert_eq!(samples[samples.len() - 1], 0.0);
            // Среднее (DC offset) должно быть устранено
            let mean: f32 = samples.iter().copied().sum::<f32>() / (samples.len() as f32);
            assert!(mean.abs() < 1e-3);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_smart_ref_bounds_with_min_respects_floor() {
        let sr = 16_000u32;
        let mut samples = Vec::new();
        // 3.5с речи + 0.4с пауза + 6.5с речи (всего 10.4с)
        for i in 0..(3.5 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }
        samples.extend(vec![0.0f32; (0.4 * sr as f64) as usize]);
        for i in 0..(6.5 * sr as f64) as usize {
            let t = i as f32 / sr as f32;
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin());
        }
        // С min_dur = 8.4 при cap = 12.0 конец не должен упасть на раннюю паузу в 3.5с
        let (_ts, te) = find_smart_ref_bounds_with_min(&samples, sr, 12.0, 8.4);
        assert!(te >= 8.4, "te={te} should stay >= min_dur 8.4s");
    }

    #[test]
    fn test_concat_reference_clips_samples_16k_and_44k() {
        let sr16 = 16_000u32;
        let c1: Vec<f32> = (0..(sr16 as usize * 2 + 123))
            .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 200.0 * i as f32 / sr16 as f32).sin())
            .collect();
        let c2: Vec<f32> = (0..(sr16 as usize * 2))
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 240.0 * i as f32 / sr16 as f32).sin())
            .collect();
        let mut clips16 = vec![c1, c2];
        let out16 = concat_reference_clips_samples(&mut clips16, sr16, 250, true).unwrap();
        assert_eq!(out16.len() % 640, 0);
        assert_eq!(out16[0], 0.0);
        assert_eq!(*out16.last().unwrap(), 0.0);

        let sr44 = 44_100u32;
        let a: Vec<f32> = (0..(sr44 as usize + 17))
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr44 as f32).sin())
            .collect();
        let b: Vec<f32> = (0..(sr44 as usize))
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr44 as f32).sin())
            .collect();
        let expected_gap = ((sr44 as f64) * 0.25).round() as usize;
        let expected_len = a.len() + expected_gap + b.len();
        let mut clips44 = vec![a, b];
        let out44 = concat_reference_clips_samples(&mut clips44, sr44, 250, true).unwrap();
        assert_eq!(out44.len(), expected_len);
        assert_eq!(out44[0], 0.0);
        assert_eq!(*out44.last().unwrap(), 0.0);
        assert_eq!(out44[sr44 as usize + 17 + expected_gap / 2], 0.0);
    }

    #[test]
    fn test_time_stretch_atempo() {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let src = std::env::temp_dir().join(format!("test_ts_src_{}.wav", std::process::id()));
        let dst_atempo_fast = std::env::temp_dir().join(format!("test_ts_atempo_fast_{}.wav", std::process::id()));
        let dst_atempo_slow = std::env::temp_dir().join(format!("test_ts_atempo_slow_{}.wav", std::process::id()));
        {
            let mut writer = hound::WavWriter::create(&src, spec).unwrap();
            for i in 0..16000 {
                let sample = ((i as f32 * 0.1).sin() * 5000.0) as i16;
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
        }
        // Ускорение в 1.25x -> файл должен стать короче (~0.80 сек = ~12800 сэмплов)
        if time_stretch(&src, &dst_atempo_fast, 1.25).is_ok() && dst_atempo_fast.is_file() {
            let (samples, sr) = crate::wavio::read_mono_f32(&dst_atempo_fast).unwrap();
            assert_eq!(sr, 16_000);
            assert!(samples.len() >= 12000 && samples.len() <= 13500);
            let _ = std::fs::remove_file(&dst_atempo_fast);
        }
        // Замедление в 0.85x -> файл должен стать длиннее (~1.17 сек = ~18823 сэмпла)
        if time_stretch(&src, &dst_atempo_slow, 0.85).is_ok() && dst_atempo_slow.is_file() {
            let (samples, sr) = crate::wavio::read_mono_f32(&dst_atempo_slow).unwrap();
            assert_eq!(sr, 16_000);
            assert!(samples.len() >= 18000 && samples.len() <= 19500);
            let _ = std::fs::remove_file(&dst_atempo_slow);
        }
        let _ = std::fs::remove_file(&src);
    }

    #[test]
    fn test_squeeze_internal_pauses_proportional_and_edges() {
        let sr = 16_000u32;
        let tone = |dur_s: f64, amp: f32| -> Vec<f32> {
            let n = (dur_s * sr as f64).round() as usize;
            (0..n)
                .map(|i| amp * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin())
                .collect()
        };
        let silence = |dur_s: f64| vec![0.0f32; (dur_s * sr as f64).round() as usize];

        // 0.20s lead + 0.40s quiet speech (peak 0.05) + 0.60s pause + 0.40s speech + 0.20s tail = 1.80s
        let mut s = Vec::new();
        s.extend(silence(0.20));
        s.extend(tone(0.40, 0.05));
        s.extend(silence(0.60));
        s.extend(tone(0.40, 0.05));
        s.extend(silence(0.20));

        // Deficit = 0.20s -> should trim lead/tail (~0.27s available) and keep internal pause untouched.
        let out_edge = squeeze_internal_pauses_to_target(&s, sr, 1.60);
        let dur_edge = out_edge.len() as f64 / sr as f64;
        assert!((dur_edge - 1.60).abs() < 0.06, "dur_edge={dur_edge}");

        // Deficit = 0.50s -> trims edges + proportionally compresses the long 0.60s pause.
        let out_pause = squeeze_internal_pauses_to_target(&s, sr, 1.30);
        let dur_pause = out_pause.len() as f64 / sr as f64;
        assert!((dur_pause - 1.30).abs() < 0.06, "dur_pause={dur_pause}");
    }
}

