//! Whisper-движок ASR как альтернатива Parakeet: обёртка над standalone-бинарём Purfview
//! (Faster-Whisper-XXL на CTranslate2). Запускаем `faster-whisper-xxl.exe` сабпроцессом,
//! просим `--output_format json --word_timestamps True`, парсим словные таймстемпы -> те же Word/Segment,
//! что у Parakeet (единый контракт сегментации `segment_words`). Так пользователь может выбрать движок
//! ASR (Parakeet/Whisper), РАЗНЫЕ модели (tiny…large-v3/turbo) и РАЗНЫЕ кванты (compute_type).
//!
//! Модель ищется локально (`--model <size> --model_dir <dir>`, каталог `faster-whisper-<size>`), сеть
//! глушим `HF_HUB_OFFLINE=1` (оффлайн-first). Диаризация остаётся на Sortformer (как у Parakeet): для
//! per-speaker раскладываем слова whole-clip по репликам, затем сегментируем внутри каждой.

use crate::segment::{segment_words, Segment, Word, SEG_MAX_GAP, SEG_MAX_DUR};
use crate::{load_wav_16k_mono, AsrEngine, AsrError, BatchItemMeta, BatchTranscription, SpeakerSegment, Turn, TARGET_SR};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Порог «длинного» файла, сек: короче — монолитный прогон как раньше (питон-паритет).
const PAR_MIN_DUR: f64 = 600.0;
/// Целевой размер окна параллельного прогона, сек (~5 мин: баланс стартовой цены сабпроцесса и параллели).
const PAR_WIN_SECS: f64 = 300.0;
/// Радиус поиска самой тихой точки вокруг номинальной границы окна (smart-split из transcribe-rs), сек.
const PAR_SEARCH_SECS: f64 = 8.0;
/// Максимум одновременных сабпроцессов Whisper (CPU-инференс; больше — RAM×N и диминишинг).
const PAR_MAX_WORKERS: usize = 4;

/// Длительность WAV по заголовку (сек) — дёшево, без чтения сэмплов.
fn wav_duration_secs(wav: &Path) -> Option<f64> {
    let r = hound::WavReader::open(wav).ok()?;
    let spec = r.spec();
    if spec.sample_rate == 0 || spec.channels == 0 {
        return None;
    }
    Some(r.duration() as f64 / spec.sample_rate as f64)
}

/// Записать 16k mono f32-сэмплы как PCM16 WAV (окно параллельного прогона).
fn write_wav_16k_mono(path: &Path, samples: &[f32]) -> Result<(), AsrError> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_SR,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| AsrError::Io(e.to_string()))?;
    for &x in samples {
        let v = (x.clamp(-1.0, 1.0) * 32767.0) as i16;
        w.write_sample(v).map_err(|e| AsrError::Io(e.to_string()))?;
    }
    w.finalize().map_err(|e| AsrError::Io(e.to_string()))
}

/// Самая тихая точка (мин. RMS по 25мс-кадрам) в ±search_secs от номинального семпла — граница окна
/// в тишине, а не посреди слова (transcribe-rs vad_chunked.rs smart_split, упрощённый порт).
fn quietest_near(samples: &[f32], sr: usize, nominal: usize, search_secs: f64) -> usize {
    let half = (search_secs * sr as f64) as usize;
    let a = nominal.saturating_sub(half);
    let b = (nominal + half).min(samples.len());
    let frame = sr / 40; // 25мс
    if b <= a || frame == 0 || b - a < frame {
        return nominal.min(samples.len());
    }
    let mut best = (f64::MAX, nominal);
    let mut i = a;
    while i + frame <= b {
        let rms: f64 = samples[i..i + frame].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / frame as f64;
        if rms < best.0 {
            best = (rms, i + frame / 2);
        }
        i += frame;
    }
    best.1
}

/// Движок Whisper (standalone faster-whisper). Держит параметры запуска; модель грузится сабпроцессом
/// на каждый вызов (бинарь — отдельный процесс, состояние между вызовами не держим).
///
/// `Clone` дёшев (только пути/строки) — нужен для ПАРАЛЛЕЛЬНОГО оконного прогона: каждое окно
/// транскрибируется отдельным сабпроцессом `faster-whisper-xxl.exe` в своём потоке (движок CPU-bound,
/// монолитный прогон простаивал ядра). Общего состояния между вызовами нет — распараллеливание тривиально.
#[derive(Clone)]
pub struct WhisperAsr {
    /// Путь к faster-whisper-xxl.exe.
    bin: PathBuf,
    /// Каталог с моделями (внутри — `faster-whisper-<size>`).
    model_dir: PathBuf,
    /// Имя модели: tiny|base|small|medium|large-v3|large-v3-turbo.
    model: String,
    /// compute_type (квант): int8|int8_float32|float32|float16|…
    compute: String,
    /// Устройство исполнения: cpu|cuda.
    device: String,
    /// Дополнительные аргументы командной строки WhisperXXL.
    xxl_args: Option<String>,
    /// Разрешён ли автоматический откат CUDA→CPU (только при выборе CPU/Авто, не при явном GPU).
    allow_cpu_fallback: bool,
    detected_language: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

impl WhisperAsr {
    pub fn new(
        bin: impl AsRef<Path>,
        model_dir: impl AsRef<Path>,
        model: impl Into<String>,
        compute: impl Into<String>,
        device: impl Into<String>,
        xxl_args: Option<String>,
    ) -> Self {
        Self {
            bin: bin.as_ref().to_path_buf(),
            model_dir: model_dir.as_ref().to_path_buf(),
            model: model.into(),
            compute: compute.into(),
            device: device.into(),
            xxl_args,
            allow_cpu_fallback: true,
            detected_language: Default::default(),
        }
    }

    /// Настроить политику автоматического отката CUDA→CPU (false — строгий GPU).
    pub fn with_cpu_fallback(mut self, allow: bool) -> Self {
        self.allow_cpu_fallback = allow;
        self
    }

    /// Авто-выбор пути:
    /// - WhisperXXL: ВСЕГДА монолитный прогон (1 процесс на весь файл) без нарезки,
    ///   использует нативный --batched + Silero VAD и пользовательские флаги из UI.
    /// - Классический Faster-Whisper:
    ///   * На GPU (device == "cuda"): ВСЕГДА монолитный прогон (1 процесс на весь файл).
    ///     CTranslate2 нативно и быстро обрабатывает аудио любой длины без VRAM-конфликтов.
    ///   * На CPU (device == "cpu"): короткий файл (< PAR_MIN_DUR) — монолитный прогон;
    ///     длинный (>= PAR_MIN_DUR) — параллельные окна по CPU-ядрам.
    fn run_words_auto(&self, wav: &Path, lang: &str) -> Result<Vec<Word>, AsrError> {
        let is_xxl = self.bin.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.to_ascii_lowercase().contains("xxl"));
        if is_xxl {
            return self.run_words(wav, lang, None);
        }
        let dur = wav_duration_secs(wav).unwrap_or(0.0);
        if self.device == "cuda" || dur < PAR_MIN_DUR {
            return self.run_words(wav, lang, None);
        }
        self.run_words_windowed(wav, lang)
    }

    /// ПАРАЛЛЕЛЬНЫЙ оконный прогон длинного файла (PARALLEL_FINDINGS §1-2). Сабпроцесс
    /// v1.0.1 НЕ имеет `--batched` (проверено --help; флаг появился в XXL r239.1), а движок у нас
    /// CPU-bound (device=cpu из настроек) и монолитный прогон простаивает ядра. Поэтому параллель =
    /// N НЕЗАВИСИМЫХ сабпроцессов по окнам ~PAR_WIN_SECS: для CPU-инференса «VRAM ×N» из ресёрча не
    /// применим, а RAM на копию модели терпим при ≤PAR_MAX_WORKERS. Границы окон — по МИНИМУМУ
    /// энергии в ±PAR_SEARCH_SECS от номинала (smart-split из transcribe-rs vad_chunked.rs: режем в
    /// тишине, не посреди слова) → окна БЕЗ overlap → дубликатов слов на швах нет по построению.
    fn run_words_windowed(&self, wav: &Path, lang: &str) -> Result<Vec<Word>, AsrError> {
        let (samples, _wav_sr) = load_wav_16k_mono(wav)?;
        let sr = TARGET_SR as usize;
        let total = samples.len() as f64 / sr as f64;
        // Границы: каждые PAR_WIN_SECS, сдвиг к самой тихой точке в окрестности.
        let mut bounds: Vec<usize> = vec![0];
        let mut t = PAR_WIN_SECS;
        while t < total - 1.0 {
            bounds.push(quietest_near(&samples, sr, (t * sr as f64) as usize, PAR_SEARCH_SECS));
            t += PAR_WIN_SECS;
        }
        bounds.push(samples.len());
        bounds.dedup();
        if bounds.len() <= 2 {
            return self.run_words(wav, lang, None); // одно окно — обычный путь
        }

        // Temp-каталог под окна: рядом с исходным WAV (тот же диск, живёт только на время прогона).
        let stem = wav.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
        let tmp_dir = wav.parent().unwrap_or(Path::new(".")).join(format!("wsp_par_{stem}"));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).map_err(|e| AsrError::Io(e.to_string()))?;

        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        // Оконная параллель вызывается только на CPU: делим ядра между воркерами.
        // При тяжелой large-v3 ограничиваем до 2 воркеров во избежание насыщения RAM.
        let is_heavy = self.model.contains("large") && !self.model.contains("turbo");
        let max_workers = if is_heavy { 2 } else { PAR_MAX_WORKERS };
        let workers = max_workers.min(bounds.len() - 1).max(1);
        // CPU-потоки на сабпроцесс: делим ядра между воркерами (флаг --threads есть в v1.0.1 help).
        let threads_per = (cores / workers).max(2);

        // Окна: (индекс, старт-семпл, конец-семпл, путь temp wav). Пишем WAV заранее (I/O дёшев).
        let mut wins: Vec<(usize, usize, usize, PathBuf)> = Vec::new();
        for (i, w) in bounds.windows(2).enumerate() {
            let (a, b) = (w[0], w[1]);
            if b <= a {
                continue;
            }
            let p = tmp_dir.join(format!("win_{i:03}.wav"));
            write_wav_16k_mono(&p, &samples[a..b])?;
            wins.push((i, a, b, p));
        }
        drop(samples);

        // Пачки по `workers` потоков: spawn → join (простая, предсказуемая параллель без пула).
        let mut all: Vec<Word> = Vec::new();
        for batch in wins.chunks(workers) {
            let mut handles = Vec::new();
            for (i, a, _b, p) in batch.iter().cloned() {
                let eng = self.clone();
                let lang = lang.to_string();
                handles.push(std::thread::spawn(move || -> Result<Vec<Word>, AsrError> {
                    let off = a as f64 / TARGET_SR as f64;
                    // 1 ретрай на окно: транзиентный сбой сабпроцесса не валит весь файл сразу.
                    let words = match eng.run_words(&p, &lang, Some(threads_per)) {
                        Ok(w) => w,
                        Err(_) => eng.run_words(&p, &lang, Some(threads_per)).map_err(|e| {
                            AsrError::Parakeet(format!("whisper окно {i} (offset {off:.0}s): {e}"))
                        })?,
                    };
                    Ok(words
                        .into_iter()
                        .map(|mut w| {
                            w.start += off;
                            w.end += off;
                            w
                        })
                        .collect())
                }));
            }
            let mut first_err: Option<AsrError> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(mut ws)) => all.append(&mut ws),
                    Ok(Err(e)) => {
                        first_err.get_or_insert(e);
                    }
                    Err(_) => {
                        first_err.get_or_insert(AsrError::Parakeet("whisper: паника окна".into()));
                    }
                }
            }
            if let Some(e) = first_err {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                return Err(e);
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
        all.sort_by(|x, y| x.start.partial_cmp(&y.start).unwrap_or(std::cmp::Ordering::Equal));
        Ok(all)
    }

    /// Прогнать faster-whisper-xxl.exe на WAV, вернуть словный поток (абсолютные секунды). lang="auto" ->
    /// авто-детект (флаг --language не передаём). Оффлайн: HF_HUB_OFFLINE=1, модель из --model_dir.
    /// `threads`: Some(n) -> явный `--threads n` (оконная параллель делит ядра); None -> дефолт движка
    /// (короткий путь БЕЗ изменений — паритет).
    fn run_words(&self, wav: &Path, lang: &str, threads: Option<usize>) -> Result<Vec<Word>, AsrError> {
        let cwd = std::env::current_dir().ok();
        let abs = |p: &Path| -> PathBuf {
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                match &cwd {
                    Some(c) => c.join(p),
                    None => p.to_path_buf(),
                }
            }
        };
        // Свежий выходной каталог рядом с WAV — читаем единственный *.json, старьё не мешает.
        let stem = wav.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
        let out_dir = abs(wav.parent().unwrap_or(Path::new("."))).join(format!("wsp_{stem}"));
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).map_err(|e| AsrError::Io(e.to_string()))?;

        let mut cmd = Command::new(abs(&self.bin));
        cmd.arg(abs(wav))
            .arg("--model").arg(&self.model)
            .arg("--model_dir").arg(abs(&self.model_dir))
            .arg("--task").arg("transcribe")
            .arg("--output_format").arg("json")
            .arg("--output_dir").arg(&out_dir)
            .arg("--compute_type").arg(&self.compute)
            .arg("--device").arg(&self.device)
            .arg("--word_timestamps").arg("True")
            .arg("--condition_on_previous_text").arg("False")
            .arg("--beep_off")
            .arg("--print_progress");
        // Батч-инференс WhisperXXL (--batched, Silero-VAD окна ≤30с пачками). Главный рычаг скорости на GPU.
        let mut has_batched = false;
        if let Some(args_str) = &self.xxl_args {
            for arg in args_str.split_whitespace() {
                if !arg.is_empty() {
                    if arg == "--batched" {
                        has_batched = true;
                    }
                    cmd.arg(arg);
                }
            }
        }
        if self.device == "cuda" && !has_batched {
            cmd.arg("--batched");
        }
        // Явные CPU-потоки (флаг есть в v1.0.1): оконная параллель делит ядра между сабпроцессами.
        if let Some(n) = threads {
            cmd.arg("--threads").arg(n.to_string());
        }
        // Язык: конкретный код -> фиксируем (быстрее и точнее), "auto"/пусто -> авто-детект.
        let l = lang.trim();
        if !l.is_empty() && !l.eq_ignore_ascii_case("auto") {
            cmd.arg("--language").arg(l);
        }
        // Оффлайн: не ходить в сеть за моделью (веса уже на диске).
        cmd.env("HF_HUB_OFFLINE", "1").env("TRANSFORMERS_OFFLINE", "1");
        if let Some(dir) = self.bin.parent() {
            cmd.current_dir(abs(dir)); // ради bundled CTranslate2/oneDNN-DLL рядом с бинарём
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let out = cmd.output().map_err(|e| AsrError::Parakeet(format!("whisper spawn: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            // АВТО-ФОЛБЭК cuda -> cpu: дефолт девайса теперь cuda (быстрее в разы на NVIDIA), но на
            // машине без CUDA/либ сабпроцесс падает — повторяем ОДИН раз на cpu с безопасным int8
            // (float16 на CPU роняет CTranslate2 — гард #41). device=="cpu" сюда не зайдёт (нет рекурсии).
            if self.device == "cuda" && self.allow_cpu_fallback {
                eprintln!("[whisper] CUDA failed (code {:?}), falling back to CPU/int8.\n[whisper] stderr: {}\n[whisper] stdout: {}", out.status.code(), stderr.trim(), stdout.trim());
                let mut fb = self.clone();
                fb.device = "cpu".into();
                if matches!(fb.compute.as_str(), "float16" | "bfloat16" | "int8_float16" | "int8_bfloat16") {
                    fb.compute = "int8".into();
                }
                return fb.run_words_auto(wav, lang);
            }
            let mut tail: Vec<&str> = stderr.lines().chain(stdout.lines()).rev().take(10).collect();
            tail.reverse();
            return Err(AsrError::Parakeet(format!(
                "whisper код {:?}: {}",
                out.status.code(),
                tail.join(" | ")
            )));
        }

        // Читаем единственный *.json из out_dir.
        let json_path = std::fs::read_dir(&out_dir)
            .map_err(|e| AsrError::Io(e.to_string()))?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .ok_or_else(|| AsrError::Parakeet("whisper: нет JSON-вывода".into()))?;
        let txt = std::fs::read_to_string(&json_path)
            .map_err(|e| AsrError::WavRead(json_path.display().to_string(), e.to_string()))?;
        let words = parse_whisper_json(&txt);
        if let Some(language) = serde_json::from_str::<serde_json::Value>(&txt).ok()
            .and_then(|v| v.get("language").and_then(|l| l.as_str()).map(str::to_owned)) {
            if let Ok(mut detected) = self.detected_language.lock() {
                match detected.as_deref() {
                    None => *detected = Some(language),
                    Some(previous) if previous != language => *detected = Some("mixed".into()),
                    _ => {}
                }
            }
        }
        let _ = std::fs::remove_dir_all(&out_dir);
        Ok(words)
    }
}

impl AsrEngine for WhisperAsr {
    fn detected_language(&self) -> Option<String> {
        self.detected_language.lock().ok().and_then(|value| value.clone())
    }
    fn transcribe(&mut self, wav: &Path, lang: &str) -> Result<Vec<Segment>, AsrError> {
        let words = self.run_words_auto(wav, lang)?;
        Ok(segment_words(&words, SEG_MAX_GAP, SEG_MAX_DUR))
    }

    fn transcribe_words(&mut self, wav: &Path, lang: &str) -> Result<Vec<Word>, AsrError> {
        self.run_words_auto(wav, lang)
    }

    /// Пакет: ОДИН сабпроцесс на весь список (filelist .txt — Purfview поддерживает; старт процесса
    /// дорогой, поэтому не по-файлово). JSONы читаем по stem'ам входных файлов. Сбой пакета -> все None
    /// (вызывающий QC это переживает: непроверенные сегменты просто не ретраятся по ASR-критерию).
    fn transcribe_many(&mut self, files: &[PathBuf], lang: &str) -> BatchTranscription {
        if files.is_empty() {
            return BatchTranscription::default();
        }
        let cwd = std::env::current_dir().ok();
        let abs = |p: &Path| -> PathBuf {
            if p.is_absolute() { p.to_path_buf() } else { cwd.as_ref().map(|c| c.join(p)).unwrap_or_else(|| p.to_path_buf()) }
        };
        let parent = files[0].parent().unwrap_or(Path::new(".")).to_path_buf();
        let out_dir = abs(&parent).join("wsp_qc");
        let _ = std::fs::remove_dir_all(&out_dir);
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            return BatchTranscription::all_failed(
                files.len(),
                format!("whisper: не создать каталог {}: {e}", out_dir.display()),
            );
        }
        let list = out_dir.join("files.txt");
        let body = files.iter().map(|f| abs(f).to_string_lossy().to_string()).collect::<Vec<_>>().join("\r\n");
        if let Err(e) = std::fs::write(&list, body) {
            let _ = std::fs::remove_dir_all(&out_dir);
            return BatchTranscription::all_failed(
                files.len(),
                format!("whisper: не записать список файлов {}: {e}", list.display()),
            );
        }
        let mut cmd = Command::new(abs(&self.bin));
        cmd.arg(&list)
            .arg("--model").arg(&self.model)
            .arg("--model_dir").arg(abs(&self.model_dir))
            .arg("--task").arg("transcribe")
            .arg("--output_format").arg("json")
            .arg("--output_dir").arg(&out_dir)
            .arg("--compute_type").arg(&self.compute)
            .arg("--device").arg(&self.device)
            .arg("--condition_on_previous_text").arg("False")
            .arg("--beep_off")
            .arg("--print_progress");

        let l = lang.trim();
        if !l.is_empty() && !l.eq_ignore_ascii_case("auto") {
            cmd.arg("--language").arg(l);
        }
        let mut has_batched = false;
        if let Some(args_str) = &self.xxl_args {
            for arg in args_str.split_whitespace() {
                if !arg.is_empty() {
                    if arg == "--batched" {
                        has_batched = true;
                    }
                    cmd.arg(arg);
                }
            }
        }
        if self.device == "cuda" && !has_batched {
            cmd.arg("--batched");
        }
        cmd.env("HF_HUB_OFFLINE", "1").env("TRANSFORMERS_OFFLINE", "1");
        if let Some(dir) = self.bin.parent() {
            cmd.current_dir(abs(dir));
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let output = match cmd.output() {
            Ok(o) => o,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&out_dir);
                return BatchTranscription::all_failed(
                    files.len(),
                    format!("whisper: не запустить {}: {e}", abs(&self.bin).display()),
                );
            }
        };
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let _ = std::fs::remove_dir_all(&out_dir);
            if self.device == "cuda" && self.allow_cpu_fallback {
                eprintln!(
                    "[whisper] CUDA failed for transcribe_many (QC), falling back to CPU/int8: {}",
                    stderr.trim()
                );
                let mut fb = self.clone();
                fb.device = "cpu".into();
                if matches!(fb.compute.as_str(), "float16" | "bfloat16" | "int8_float16" | "int8_bfloat16") {
                    fb.compute = "int8".into();
                }
                return fb.transcribe_many(files, lang);
            }
            let mut tail: Vec<&str> = stderr.lines().chain(stdout.lines()).rev().take(8).collect();
            tail.reverse();
            let err = format!(
                "whisper пакет (код {:?}): {}",
                output.status.code(),
                if tail.is_empty() { "без вывода".to_string() } else { tail.join(" | ") }
            );
            eprintln!("[whisper] transcribe_many: {err}");
            return BatchTranscription::all_failed(files.len(), err);
        }

        let mut out: Vec<Option<String>> = Vec::with_capacity(files.len());
        let mut metas: Vec<BatchItemMeta> = Vec::with_capacity(files.len());
        for f in files {
            let parsed = f
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| std::fs::read_to_string(out_dir.join(format!("{stem}.json"))).ok())
                .and_then(|j| parse_whisper_batch_json(&j));
            match parsed {
                Some((text, meta)) => {
                    out.push(Some(text));
                    metas.push(meta);
                }
                None => {
                    out.push(None);
                    metas.push(BatchItemMeta::default());
                }
            }
        }
        let _ = std::fs::remove_dir_all(&out_dir);
        let failed = out.iter().filter(|x| x.is_none()).count();
        let error = if failed > 0 {
            let first = files
                .iter()
                .zip(out.iter())
                .find(|(_, r)| r.is_none())
                .map(|(f, _)| f.display().to_string())
                .unwrap_or_else(|| "?".to_string());
            let msg = format!("whisper: нет/битый JSON для {failed} из {} файлов (первый: {first})", files.len());
            eprintln!("[whisper] transcribe_many: {msg}");
            Some(msg)
        } else {
            None
        };
        BatchTranscription { items: out, metas, error, failed }
    }

    /// Per-speaker: whole-clip ОДИН прогон (сабпроцесс дорогой на старт), затем слова раскладываем по
    /// репликам (по середине слова во временном окне реплики; слово вне всех окон -> ближайшая реплика),
    /// внутри каждой — обычная сегментация. Времена уже абсолютные.
    fn transcribe_turns(&mut self, wav: &Path, turns: &[Turn], lang: &str) -> Result<Vec<SpeakerSegment>, AsrError> {
        eprintln!("[asr] Whisper transcribe_turns: {} реплик, wav={}", turns.len(), wav.display());
        let words = self.run_words_auto(wav, lang)?;
        if turns.is_empty() {
            // нет реплик -> single-speaker (0), как fallback
            return Ok(segment_words(&words, SEG_MAX_GAP, SEG_MAX_DUR)
                .into_iter()
                .map(|s| SpeakerSegment { start: s.start, end: s.end, text: s.text, speaker: 0 })
                .collect());
        }
        // Ведро слов на реплику.
        let mut buckets: Vec<Vec<Word>> = vec![Vec::new(); turns.len()];
        for w in words {
            let mid = (w.start + w.end) / 2.0;
            // реплика, чьё окно содержит середину; иначе — ближайшая по центру окна.
            let idx = turns
                .iter()
                .position(|t| mid >= t.start && mid <= t.end)
                .unwrap_or_else(|| {
                    turns
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            let da = (mid - (a.start + a.end) / 2.0).abs();
                            let db = (mid - (b.start + b.end) / 2.0).abs();
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(0)
                });
            buckets[idx].push(w);
        }
        let mut out = Vec::new();
        for (i, ws) in buckets.into_iter().enumerate() {
            if ws.is_empty() {
                continue;
            }
            let spk = turns[i].speaker;
            for s in segment_words(&ws, SEG_MAX_GAP, SEG_MAX_DUR) {
                out.push(SpeakerSegment { start: s.start, end: s.end, text: s.text, speaker: spk });
            }
        }
        out.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));
        Ok(out)
    }
}

/// Распарсить JSON faster-whisper для пакетного QC: текст + язык, вероятность и метрики сегментов.
fn parse_whisper_batch_json(txt: &str) -> Option<(String, BatchItemMeta)> {
    let v: serde_json::Value = serde_json::from_str(txt).ok()?;
    let segs = v.get("segments")?.as_array()?;
    let text = segs
        .iter()
        .filter_map(|s| s.get("text").and_then(|t| t.as_str()))
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string();

    let detected_lang = v
        .get("language")
        .and_then(|l| l.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let lang_prob = v
        .get("language_probability")
        .and_then(|p| p.as_f64())
        .map(|p| p as f32);

    let (mut lp_sum, mut lp_n) = (0.0f64, 0usize);
    let (mut nsp_sum, mut nsp_n) = (0.0f64, 0usize);
    let mut comp_max: Option<f32> = None;

    for seg in segs {
        if let Some(lp) = seg.get("avg_logprob").and_then(|x| x.as_f64()) {
            lp_sum += lp;
            lp_n += 1;
        }
        if let Some(nsp) = seg.get("no_speech_prob").and_then(|x| x.as_f64()) {
            nsp_sum += nsp;
            nsp_n += 1;
        }
        if let Some(cr) = seg.get("compression_ratio").and_then(|x| x.as_f64()) {
            let cr_f = cr as f32;
            comp_max = Some(comp_max.map_or(cr_f, |prev| prev.max(cr_f)));
        }
    }

    let meta = BatchItemMeta {
        detected_lang,
        lang_prob,
        avg_logprob: if lp_n > 0 { Some((lp_sum / lp_n as f64) as f32) } else { None },
        no_speech_prob: if nsp_n > 0 { Some((nsp_sum / nsp_n as f64) as f32) } else { None },
        compression_ratio: comp_max,
    };
    Some((text, meta))
}

/// Распарсить JSON faster-whisper (openai-формат) в словный поток. Берём words каждого сегмента
/// ({word,start,end}); если у сегмента нет words — сам сегмент как одно «слово» (fallback). Ведущий
/// пробел в word тримим (segment_words соединяет через " "). Устойчиво к отсутствующим полям.
fn parse_whisper_json(txt: &str) -> Vec<Word> {
    let v: serde_json::Value = match serde_json::from_str(txt) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let mut words = Vec::new();
    let Some(segs) = v.get("segments").and_then(|s| s.as_array()) else {
        return words;
    };
    for seg in segs {
        let ws = seg.get("words").and_then(|w| w.as_array());
        match ws {
            Some(arr) if !arr.is_empty() => {
                let count = arr.len();
                for (idx, w) in arr.iter().enumerate() {
                    let word = w
                        .get("word")
                        .or_else(|| w.get("text"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if word.is_empty() {
                        continue;
                    }
                    let start = w.get("start").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let end = w.get("end").and_then(|x| x.as_f64()).unwrap_or(start);
                    let is_last = idx + 1 == count;
                    words.push(Word::new(word, start, end.max(start)).with_boundary(is_last));
                }
            }
            _ => {
                // сегмент без словных таймстемпов — одно «слово» на весь сегмент
                let word = seg.get("text").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
                if !word.is_empty() {
                    let start = seg.get("start").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let end = seg.get("end").and_then(|x| x.as_f64()).unwrap_or(start);
                    words.push(Word::new(word, start, end.max(start)).with_boundary(true));
                }
            }
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_word_timestamps() {
        let j = r#"{"segments":[
            {"start":0.0,"end":0.8,"text":" Hello world.","words":[
                {"word":" Hello","start":0.0,"end":0.4,"probability":0.9},
                {"word":" world.","start":0.4,"end":0.8,"probability":0.8}]}],
            "language":"en"}"#;
        let ws = parse_whisper_json(j);
        assert_eq!(ws.len(), 2);
        assert_eq!(ws[0].word, "Hello");
        assert!(!ws[0].is_asr_boundary);
        assert_eq!(ws[1].word, "world.");
        assert!(ws[1].is_asr_boundary);
        assert!((ws[1].end - 0.8).abs() < 1e-6);
    }

    #[test]
    fn falls_back_to_segment_when_no_words() {
        let j = r#"{"segments":[{"start":1.0,"end":2.0,"text":" No words here"}],"language":"ru"}"#;
        let ws = parse_whisper_json(j);
        assert_eq!(ws.len(), 1);
        assert_eq!(ws[0].word, "No words here");
    }

    #[test]
    fn empty_on_garbage() {
        assert!(parse_whisper_json("not json").is_empty());
        assert!(parse_whisper_json("{}").is_empty());
        assert!(parse_whisper_batch_json("not json").is_none());
        assert!(parse_whisper_batch_json("{}").is_none());
    }

    #[test]
    fn parses_batch_json_with_language_and_metrics() {
        let j = r#"{"language":"EN","language_probability":0.97,"segments":[
            {"text":" Hello","avg_logprob":-0.2,"no_speech_prob":0.1,"compression_ratio":1.2},
            {"text":" world.","avg_logprob":-0.6,"no_speech_prob":0.3,"compression_ratio":1.8}
        ]}"#;
        let (text, meta) = parse_whisper_batch_json(j).expect("valid batch json");
        assert_eq!(text, "Hello  world.");
        assert_eq!(meta.detected_lang.as_deref(), Some("en"));
        assert!((meta.lang_prob.unwrap() - 0.97).abs() < 1e-4);
        assert!((meta.avg_logprob.unwrap() - (-0.4)).abs() < 1e-4);
        assert!((meta.no_speech_prob.unwrap() - 0.2).abs() < 1e-4);
        assert!((meta.compression_ratio.unwrap() - 1.8).abs() < 1e-4);
    }

    #[test]
    fn parses_batch_json_without_optional_meta() {
        let j = r#"{"segments":[{"text":" Привет"}]}"#;
        let (text, meta) = parse_whisper_batch_json(j).expect("valid minimal batch json");
        assert_eq!(text, "Привет");
        assert_eq!(meta, BatchItemMeta::default());
    }
}
