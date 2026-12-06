//! Мини WAV I/O для сборки таймлайна дубляжа (assemble.timeline): чтение WAV в mono f32 + запись
//! mono f32. Higgs отдаёт PCM f32 через audiocpp::encode_wav (PCM16 WAV) — hound читает оба формата,
//! стерео сводим в mono усреднением (как s.mean(axis=1) в питоне).

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::io::Read;
use std::path::Path;
use std::process::Stdio;

/// Декодирование аудио через ffmpeg (pipe) в mono f32 с заданной частотой дискретизации `target_sr`.
/// Универсально читает MP3, нестандартные WAV (tag 85 MP3-in-WAV, raw MP3 с расширением .wav,
/// ADPCM, 24/32-bit extensible), OGG, FLAC, M4A и любые другие форматы без записи на диск.
pub fn decode_audio_mono_ffmpeg_sr(path: &Path, target_sr: u32) -> Result<(Vec<f32>, u32), String> {
    let ar = target_sr.to_string();
    let mut child = crate::media::cmd_silent(FFMPEG)
        .args(["-v", "quiet", "-i"])
        .arg(path)
        .args(["-ac", "1", "-ar", &ar, "-f", "s16le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg for {}: {e}", path.display()))?;

    let mut stdout = child.stdout.take().ok_or_else(|| "no stdout".to_string())?;
    let mut raw = Vec::new();
    stdout.read_to_end(&mut raw).map_err(|e| format!("read ffmpeg: {e}"))?;
    let _ = child.wait();
    if raw.is_empty() {
        return Err(format!("ffmpeg returned empty audio for {}", path.display()));
    }
    let max = 32768.0f32;
    let samples: Vec<f32> = raw
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / max)
        .collect();
    Ok((samples, target_sr))
}

/// Декодирование аудио через ffmpeg (pipe) в mono f32 @16k.
pub fn decode_audio_mono_ffmpeg(path: &Path) -> Result<(Vec<f32>, u32), String> {
    decode_audio_mono_ffmpeg_sr(path, 16_000)
}

/// Прочитать аудио/WAV -> (mono f32 сэмплы, sample_rate).
/// Сначала пробует быстрый разбор через hound в памяти.
/// Если hound не может прочитать файл (tag 85 mp3-in-wav, raw mp3 c расширением .wav,
/// нестандартные заголовки) — прозрачно переключается на потоковый ffmpeg-декодер.
pub fn read_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), String> {
    read_mono_f32_hound(path).or_else(|_| decode_audio_mono_ffmpeg(path))
}

fn read_mono_f32_hound(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut r = WavReader::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => r
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("read f32: {e}"))?,
        SampleFormat::Int => {
            if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                return Err("invalid bits_per_sample".to_string());
            }
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("read int: {e}"))?
        }
    };
    let mono: Vec<f32> = if ch <= 1 {
        interleaved
    } else {
        interleaved
            .chunks(ch)
            .map(|fr| fr.iter().sum::<f32>() / ch as f32)
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

#[cfg(windows)]
const FFMPEG: &str = "ffmpeg.exe";
#[cfg(not(windows))]
const FFMPEG: &str = "ffmpeg";

fn stream_pcm16le(video: &Path, mut visit: impl FnMut(i16)) -> Result<(), ()> {
    let mut child = crate::media::cmd_silent(FFMPEG)
        .args(["-v", "quiet", "-i"])
        .arg(video)
        .args(["-ac", "1", "-ar", "8000", "-f", "s16le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| ())?;
    let mut stdout = child.stdout.take().ok_or(())?;
    let mut buf = [0u8; 32 * 1024];
    let mut carry = None;
    loop {
        let read = stdout.read(&mut buf).map_err(|_| ())?;
        if read == 0 {
            break;
        }
        let mut bytes = &buf[..read];
        if let Some(lo) = carry.take() {
            let (&hi, rest) = bytes.split_first().ok_or(())?;
            visit(i16::from_le_bytes([lo, hi]));
            bytes = rest;
        }
        for sample in bytes.chunks_exact(2) {
            visit(i16::from_le_bytes([sample[0], sample[1]]));
        }
        carry = bytes.chunks_exact(2).remainder().first().copied();
    }
    drop(stdout);
    if child.wait().map_err(|_| ())?.success() {
        Ok(())
    } else {
        Err(())
    }
}

/// Даунсэмпл-пики аудио для WaveformTimeline. Декодирует PCM двумя потоковыми проходами: первый
/// определяет амплитуду и длину, второй заполняет пики. В памяти остаётся только N бакетов.
pub fn waveform_peaks(video: &Path, n: usize) -> Vec<f64> {
    let mut sample_count = 0usize;
    let mut max_amp = 1.0f32;
    if stream_pcm16le(video, |sample| {
        sample_count += 1;
        max_amp = max_amp.max((sample as f32).abs());
    })
    .is_err()
        || sample_count == 0
    {
        return Vec::new();
    }

    let buckets = n.min(sample_count).max(1);
    let mut maxima = vec![0.0f32; buckets];
    let mut sample = 0usize;
    if stream_pcm16le(video, |pcm| {
        let bucket = sample * buckets / sample_count;
        maxima[bucket] = maxima[bucket].max((pcm as f32).abs());
        sample += 1;
    })
    .is_err()
    {
        return Vec::new();
    }
    if sample != sample_count {
        return Vec::new();
    }

    maxima
        .into_iter()
        .map(|peak| ((peak / max_amp) as f64 * 1000.0).round() / 1000.0)
        .collect()
}

/// Записать mono f32 -> WAV IEEE-float32.
pub fn write_mono_f32(path: &Path, data: &[f32], sample_rate: u32) -> Result<(), String> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut w = WavWriter::create(path, spec).map_err(|e| format!("create {}: {e}", path.display()))?;
    for &s in data {
        w.write_sample(s).map_err(|e| format!("write: {e}"))?;
    }
    w.finalize().map_err(|e| format!("finalize: {e}"))?;
    Ok(())
}

/// Быстрый линейный ресемпл mono f32 в памяти (без I/O и изменений файлов на диске).
pub fn resample_linear(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr || src_sr == 0 || dst_sr == 0 {
        return input.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 / ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let a = input.get(idx).copied().unwrap_or(0.0);
        let b = input.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

/// Антиалиасинговый ресемпл mono f32 в памяти: при понижении `dst_sr < src_sr` применяет
/// оконный sinc ФНЧ (срез ~0.45 * dst_sr) против заворота ВЧ-спектра; при повышении — `resample_linear`.
pub fn resample_antialiased(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr || src_sr == 0 || dst_sr == 0 {
        return input.to_vec();
    }
    if dst_sr > src_sr {
        return resample_linear(input, src_sr, dst_sr);
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let cutoff = 0.45 * ratio; // срез ~7.2 кГц при dst_sr = 16_000 Гц
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let half = ((6.0 / ratio).ceil() as isize).clamp(6, 48);
    let max_idx = (input.len() - 1) as isize;
    let win_scale = std::f64::consts::PI / (half as f64 + 1.0);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = i as f64 / ratio;
        let c_floor = center.floor() as isize;
        let mut sum = 0.0f64;
        let mut w_sum = 0.0f64;
        for k in (c_floor - half)..=(c_floor + half) {
            let dx = k as f64 - center;
            let w = 0.5 * (1.0 + (dx * win_scale).cos());
            let h = if dx.abs() < 1e-8 {
                2.0 * cutoff
            } else {
                (2.0 * std::f64::consts::PI * cutoff * dx).sin() / (std::f64::consts::PI * dx)
            };
            let weight = w * h;
            let sample = input[k.clamp(0, max_idx) as usize] as f64;
            sum += sample * weight;
            w_sum += weight;
        }
        out.push(if w_sum.abs() > 1e-12 { (sum / w_sum) as f32 } else { 0.0 });
    }
    out
}

/// Косинусное сходство двух L2-нормированных векторов эмбеддингов (при несовпадении длин/пустых — 0.0).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Прочитать WAV -> (деинтерливнутые каналы [Vec<f32>; channels], sample_rate).
/// Поддерживает mono, stereo и multi-channel в 16/24/32-bit PCM и IEEE 32-bit float.
pub fn read_audio_f32(path: &Path) -> Result<(Vec<Vec<f32>>, u32), String> {
    let mut r = WavReader::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => r
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("read f32: {e}"))?,
        SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("read int: {e}"))?
        }
    };
    if ch == 1 {
        Ok((vec![interleaved], spec.sample_rate))
    } else {
        let n_frames = interleaved.len() / ch;
        let mut channels = vec![Vec::with_capacity(n_frames); ch];
        for frame in interleaved.chunks(ch) {
            for (c, &s) in frame.iter().enumerate() {
                channels[c].push(s);
            }
        }
        Ok((channels, spec.sample_rate))
    }
}

/// Записать multi-channel f32 -> WAV IEEE-float32 (интерлив).
pub fn write_audio_f32(path: &Path, channels: &[Vec<f32>], sample_rate: u32) -> Result<(), String> {
    if channels.is_empty() {
        return Err("no channels to write".into());
    }
    let n_channels = channels.len() as u16;
    let n_frames = channels[0].len();
    let spec = WavSpec {
        channels: n_channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut w = WavWriter::create(path, spec).map_err(|e| format!("create {}: {e}", path.display()))?;
    for i in 0..n_frames {
        for ch in channels {
            let s = ch.get(i).copied().unwrap_or(0.0);
            w.write_sample(s).map_err(|e| format!("write: {e}"))?;
        }
    }
    w.finalize().map_err(|e| format!("finalize: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_antialiased_attenuates_high_freq_and_keeps_passband() {
        let src_sr = 44_100u32;
        let dst_sr = 16_000u32;
        let n = src_sr as usize; // 1.0 сек
        // 500 Гц (полоса пропускания) должен сохраниться, 12 кГц (выше Найквиста 16 кГц) — подавиться.
        let low: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 500.0 * i as f64 / src_sr as f64).sin() as f32)
            .collect();
        let high: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 12_000.0 * i as f64 / src_sr as f64).sin() as f32)
            .collect();
        let out_low = resample_antialiased(&low, src_sr, dst_sr);
        let out_high = resample_antialiased(&high, src_sr, dst_sr);
        let rms = |s: &[f32]| -> f64 {
            let trim = 1000.min(s.len() / 4);
            let mid = &s[trim..s.len() - trim];
            (mid.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / mid.len() as f64).sqrt()
        };
        assert!(rms(&out_low) > 0.65, "500 Гц должен пройти: rms={}", rms(&out_low));
        assert!(rms(&out_high) < 0.05, "12 кГц должен подавиться ФНЧ: rms={}", rms(&out_high));
    }
}

