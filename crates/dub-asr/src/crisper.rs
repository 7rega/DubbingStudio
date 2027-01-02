//! CrisperWhisper ASR движок через audio.cpp (audiocpp_server) + VoxLingua107 (transcribe.cpp).
//!
//! Высокоточное распознавание речи на 99 языках с пословными таймкодами.
//! Поддерживает режимы:
//! - "verbatim": 100% дословный текст без пропуска запинок
//! - "intended": очищенный литературный текст
//! Если язык оригинала установлен в "auto" или не задан — предварительно вызывается
//! VoxLingua107 на первых 30 секундах аудио для определения языка.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use audiocpp::{AudiocppClient, AudiocppServer, AudiocppServerError, AudiocppServerOpts};
use crate::reconcile::DiarIndex;
use crate::segment::{
    apply_segment_padding_with_limits, clean_bracket_tag, segment_words_with_diarization_and_padding,
    segment_words_with_padding, Segment, SegmentPadding, Word, SEG_MAX_DUR, SEG_MAX_GAP,
};
use crate::whisper_lang::whisper_code;
use crate::{AsrEngine, AsrError, BatchItemMeta, BatchTranscription, SpeakerSegment, Turn};

/// Абсолютный путь для передачи сайдкар-серверу: сервер запущен с current_dir = папка бинарника,
/// поэтому относительный путь к WAV он найдёт не там, где вызывающий.
fn absolute_path(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(p)
    } else {
        p.to_path_buf()
    }
}

/// Ошибка уровня сервера/транспорта (а не конкретного входного файла): повод перезапустить на CPU.
fn is_transport_error(e: &AudiocppServerError) -> bool {
    matches!(
        e,
        AudiocppServerError::Http(_)
            | AudiocppServerError::Io(_)
            | AudiocppServerError::Spawn(_)
            | AudiocppServerError::WavDecode(_)
    )
}

static NORM_SEQ: AtomicU64 = AtomicU64::new(0);

/// Записать WAV, приведённый к 16 кГц моно PCM16 (fallback для файлов, которые сервер не принял как есть).
fn normalized_wav_16k(wav: &Path) -> Result<PathBuf, AsrError> {
    let (samples, sr) = crate::load_wav_16k_mono(wav)?;
    let seq = NORM_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("dub_crisper_norm_{}_{}.wav", std::process::id(), seq));
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec).map_err(|e| AsrError::Io(e.to_string()))?;
    for &x in &samples {
        let v = (x.clamp(-1.0, 1.0) * 32767.0) as i16;
        writer.write_sample(v).map_err(|e| AsrError::Io(e.to_string()))?;
    }
    writer.finalize().map_err(|e| AsrError::Io(e.to_string()))?;
    Ok(path)
}

pub const CRISPER_MODEL_ID: &str = "crisperwhisper";

#[derive(Clone)]
pub struct CrisperWhisperAsr {
    pub server_bin: PathBuf,
    pub model_path: PathBuf,
    pub tcpp_dll: PathBuf,
    pub langid_model: PathBuf,
    pub backend: String,
    /// Разрешён ли автоматический откат CUDA→CPU (только при выборе CPU/Авто, не при явном GPU).
    pub allow_cpu_fallback: bool,
    pub mode: String, // "verbatim" | "intended"
    pub padding: SegmentPadding,
    pub detected_language: Arc<Mutex<Option<String>>>,
    pub server_instance: Arc<Mutex<Option<AudiocppServer>>>,
}

impl std::fmt::Debug for CrisperWhisperAsr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrisperWhisperAsr")
            .field("server_bin", &self.server_bin)
            .field("model_path", &self.model_path)
            .field("tcpp_dll", &self.tcpp_dll)
            .field("langid_model", &self.langid_model)
            .field("backend", &self.backend)
            .field("mode", &self.mode)
            .finish()
    }
}

/// Выбрать наиболее речевое 30-секундное окно для VoxLingua107 (в пределах первых 5 минут аудио),
/// чтобы тихое вступление или паузы не сбивали автоопределение языка (напр. `mg` вместо `en`).
fn select_langid_window(pcm: &[f32], sr: usize) -> &[f32] {
    let win_len = 30 * sr;
    if sr == 0 || pcm.len() <= win_len {
        return pcm;
    }
    let scan_end = pcm.len().min(300 * sr);
    let frame_len = (sr / 10).max(1); // 100 мс
    let n_frames = scan_end / frame_len;
    if n_frames == 0 {
        return &pcm[..win_len];
    }

    let mut frame_rms: Vec<f32> = Vec::with_capacity(n_frames);
    let mut peak_rms = 0.0f32;
    for i in 0..n_frames {
        let a = i * frame_len;
        let b = a + frame_len;
        let sum_sq: f64 = pcm[a..b].iter().map(|&x| (x as f64) * (x as f64)).sum();
        let rms = (sum_sq / frame_len as f64).sqrt() as f32;
        if rms > peak_rms {
            peak_rms = rms;
        }
        frame_rms.push(rms);
    }

    let active_thr = (peak_rms * 0.15).max(0.015);
    let win_frames = (win_len / frame_len).max(1).min(n_frames);
    let step_frames = (5 * sr / frame_len).max(1); // шаг 5 с

    let mut best_start_frame = 0usize;
    let mut best_active = 0usize;
    let mut best_mean = -1.0f64;

    let mut start_frame = 0usize;
    let last_start = n_frames - win_frames;
    loop {
        let slice = &frame_rms[start_frame..start_frame + win_frames];
        let mut active = 0usize;
        let mut sum = 0.0f64;
        for &r in slice {
            if r >= active_thr {
                active += 1;
            }
            sum += r as f64;
        }
        let mean = sum / win_frames as f64;
        if active > best_active || (active == best_active && mean > best_mean) {
            best_active = active;
            best_mean = mean;
            best_start_frame = start_frame;
        }
        if start_frame >= last_start {
            break;
        }
        start_frame = (start_frame + step_frames).min(last_start);
    }

    if best_active == 0 {
        return &pcm[..win_len];
    }
    let start_sample = best_start_frame * frame_len;
    let end_sample = (start_sample + win_len).min(pcm.len());
    &pcm[start_sample..end_sample]
}

impl CrisperWhisperAsr {
    pub fn new(
        server_bin: impl Into<PathBuf>,
        model_path: impl Into<PathBuf>,
        tcpp_dll: impl Into<PathBuf>,
        langid_model: impl Into<PathBuf>,
        backend: impl Into<String>,
        mode: impl Into<String>,
    ) -> Self {
        Self {
            server_bin: server_bin.into(),
            model_path: model_path.into(),
            tcpp_dll: tcpp_dll.into(),
            langid_model: langid_model.into(),
            backend: backend.into(),
            allow_cpu_fallback: true,
            mode: mode.into(),
            padding: SegmentPadding::CRISPER_DEFAULT,
            detected_language: Arc::new(Mutex::new(None)),
            server_instance: Arc::new(Mutex::new(None)),
        }
    }

    /// Настроить политику автоматического отката CUDA→CPU (false — строгий GPU).
    pub fn with_cpu_fallback(mut self, allow: bool) -> Self {
        self.allow_cpu_fallback = allow;
        self
    }

    /// Определить или нормализовать язык речи.
    /// Если "auto" или пустой -> определение через VoxLingua107 на первых 30 сек.
    fn resolve_language(&self, wav: &Path, lang: &str) -> Result<String, AsrError> {
        let chosen = lang.trim();
        if !chosen.is_empty() && !chosen.eq_ignore_ascii_case("auto") {
            let code = whisper_code(chosen).map_err(AsrError::Transcribe)?;
            *self.detected_language.lock().unwrap() = Some(code.to_string());
            return Ok(code.to_string());
        }

        // Авто-определение через VoxLingua107
        if !self.tcpp_dll.is_file() || !self.langid_model.is_file() {
            eprintln!(
                "[crisper] transcribe_engine.dll или langid не найдены (dll: {}, model: {}), fallback на 'en'",
                self.tcpp_dll.display(),
                self.langid_model.display()
            );
            *self.detected_language.lock().unwrap() = Some("en".to_string());
            return Ok("en".to_string());
        }

        let (pcm, _) = crate::load_wav_16k_mono(wav)?;
        let head = select_langid_window(&pcm, 16_000);

        let guess = audiocpp::tcpp::detect_language(&self.tcpp_dll, &self.langid_model, head, &[])
            .map_err(|e| AsrError::Transcribe(format!("VoxLingua107: {e}")))?;

        let top_code = guess
            .ranked
            .first()
            .map(|(c, _)| c.as_str())
            .ok_or_else(|| AsrError::Transcribe("VoxLingua107 не вернул кандидатов языка".into()))?;

        eprintln!("[crisper] VoxLingua107 определил язык: {top_code}");
        let whisper_lang = whisper_code(top_code).map_err(AsrError::Transcribe)?;
        *self.detected_language.lock().unwrap() = Some(whisper_lang.to_string());
        Ok(whisper_lang.to_string())
    }

    fn server_opts(&self) -> AudiocppServerOpts {
        let mut opts = AudiocppServerOpts::new(&self.server_bin, &self.model_path);
        opts.model_family = "crisperwhisper".to_string();
        opts.model_id = CRISPER_MODEL_ID.to_string();
        opts.task = "asr".to_string();
        opts.backend = if self.backend == "cpu" { "cpu".to_string() } else { "cuda".to_string() };
        opts.default_request_options = Some(serde_json::json!({
            "return_timestamps": true,
            "transcription_mode": self.mode
        }));
        opts
    }

    /// Получить или запустить сайдкар-сервер audio.cpp. При сбое CUDA — один раз пробуем CPU.
    fn ensure_server(&mut self) -> Result<AudiocppClient, AsrError> {
        let instance = self.server_instance.clone();
        let mut lock = instance.lock().unwrap_or_else(|p| p.into_inner());
        let opts = self.server_opts();
        let reusable = lock.as_ref().is_some_and(|srv| srv.can_reuse(&opts));
        if reusable {
            return Ok(lock.as_ref().unwrap().client().clone());
        }
        if lock.is_some() {
            *lock = None;
        }

        match AudiocppServer::start(opts) {
            Ok(srv) => {
                let client = srv.client().clone();
                *lock = Some(srv);
                Ok(client)
            }
            Err(e) if self.backend != "cpu" && self.allow_cpu_fallback => {
                let first = e.to_string();
                eprintln!(
                    "[crisper] запуск audiocpp_server на {} не удался: {first}; повтор на CPU",
                    self.backend
                );
                self.backend = "cpu".to_string();
                let opts_cpu = self.server_opts();
                match AudiocppServer::start(opts_cpu) {
                    Ok(srv) => {
                        let client = srv.client().clone();
                        *lock = Some(srv);
                        Ok(client)
                    }
                    Err(e2) => Err(AsrError::Transcribe(format!(
                        "запуск audiocpp_server (cuda: {first}; cpu: {e2})"
                    ))),
                }
            }
            Err(e) => Err(AsrError::Transcribe(format!(
                "запуск audiocpp_server (backend={}): {e}",
                self.backend
            ))),
        }
    }

    /// Принудительно переключить движок на CPU и поднять новый сервер (старый останавливается).
    fn switch_to_cpu(&mut self, reason: &str) -> Result<AudiocppClient, AsrError> {
        if !self.allow_cpu_fallback && self.backend != "cpu" {
            return Err(AsrError::Transcribe(format!(
                "{reason}; CPU-fallback отключён (выбран явный backend={})",
                self.backend
            )));
        }
        if self.backend != "cpu" {
            eprintln!("[crisper] {reason}; переключаю audiocpp_server на CPU");
            self.backend = "cpu".to_string();
        }
        let instance = self.server_instance.clone();
        if let Ok(mut lock) = instance.lock() {
            *lock = None;
        }
        self.ensure_server()
    }

    /// Один запрос к серверу с уже определённым языком. Путь всегда абсолютный.
    fn request_words(
        &self,
        client: &AudiocppClient,
        wav: &Path,
        resolved_lang: &str,
    ) -> Result<Vec<Word>, AudiocppServerError> {
        let abs = absolute_path(wav);
        let transcript = client.transcribe_details(CRISPER_MODEL_ID, &abs, Some(resolved_lang), None, &self.mode)?;
        Ok(self.words_from_transcript(transcript))
    }

    /// Повтор запроса на нормализованном 16 кГц моно WAV (удаляем временный файл в любом случае).
    fn request_words_normalized(
        &self,
        client: &AudiocppClient,
        wav: &Path,
        resolved_lang: &str,
    ) -> Result<Vec<Word>, AudiocppServerError> {
        let norm = normalized_wav_16k(wav).map_err(|e| AudiocppServerError::WavDecode(e.to_string()))?;
        let res = self.request_words(client, &norm, resolved_lang);
        let _ = std::fs::remove_file(&norm);
        res
    }

    fn words_from_transcript(&self, transcript: audiocpp::server::Transcript) -> Vec<Word> {
        transcript
            .words
            .into_iter()
            .filter_map(|w| {
                // Игнорируем паразитные нулевые токены (длительность < 0.001с), возникающие на тишине
                if (w.end - w.start) < 0.001 {
                    return None;
                }
                // Очистка от неречевых тегов ([breath], [laughter], [UM], [cough] и т.д.)
                let clean_text = clean_bracket_tag(&w.word)?;
                Some(Word {
                    word: clean_text,
                    start: w.start,
                    end: w.end,
                    is_asr_boundary: false,
                })
            })
            .collect()
    }

    fn words_to_text(&self, words: &[Word]) -> String {
        segment_words_with_padding(words, SEG_MAX_GAP, SEG_MAX_DUR, self.padding)
            .into_iter()
            .map(|s| s.text)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn turn_of(turns: &[Turn], mid: f64) -> usize {
    turns.iter().position(|t| mid >= t.start && mid <= t.end).unwrap_or_else(|| {
        turns
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (mid - (a.start + a.end) / 2.0)
                    .abs()
                    .total_cmp(&(mid - (b.start + b.end) / 2.0).abs())
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    })
}

impl AsrEngine for CrisperWhisperAsr {
    fn detected_language(&self) -> Option<String> {
        self.detected_language.lock().unwrap().clone()
    }

    fn set_static_padding_enabled(&mut self, enabled: bool) {
        self.padding = if enabled {
            SegmentPadding::CRISPER_DEFAULT
        } else {
            SegmentPadding::NONE
        };
    }

    fn transcribe(&mut self, wav: &Path, lang: &str) -> Result<Vec<Segment>, AsrError> {
        let words = self.transcribe_words(wav, lang)?;
        Ok(segment_words_with_padding(&words, SEG_MAX_GAP, SEG_MAX_DUR, self.padding))
    }

    fn transcribe_turns(&mut self, wav: &Path, turns: &[Turn], lang: &str) -> Result<Vec<SpeakerSegment>, AsrError> {
        let words = self.transcribe_words(wav, lang)?;
        if turns.is_empty() {
            return Ok(segment_words_with_padding(&words, SEG_MAX_GAP, SEG_MAX_DUR, self.padding)
                .into_iter()
                .map(|s| SpeakerSegment {
                    start: s.start,
                    end: s.end,
                    text: s.text,
                    speaker: 0,
                })
                .collect());
        }

        let mut buckets: Vec<Vec<Word>> = vec![Vec::new(); turns.len()];
        for w in words {
            let idx = turn_of(turns, (w.start + w.end) / 2.0);
            buckets[idx].push(w);
        }

        let mut segs: Vec<Segment> = Vec::new();
        for (i, ws) in buckets.into_iter().enumerate() {
            for mut s in segment_words_with_padding(&ws, SEG_MAX_GAP, SEG_MAX_DUR, SegmentPadding::NONE) {
                s.speaker = Some(turns[i].speaker.to_string());
                segs.push(s);
            }
        }
        segs.sort_by(|a, b| a.start.total_cmp(&b.start));

        let diar_index = DiarIndex::new(turns);
        let mut min_starts = Vec::with_capacity(segs.len());
        let mut max_ends = Vec::with_capacity(segs.len());
        for s in &segs {
            let spk = s.speaker.as_deref().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
            let min_start = diar_index.prev_other_speaker_end(s.start, spk).unwrap_or(0.0);
            let mut max_end = diar_index
                .active_turn_end(s.start, spk)
                .map_or(f64::MAX, |e| e + 0.20);
            if let Some(next_start) = diar_index.next_other_speaker_start(s.end, spk) {
                max_end = max_end.min(next_start);
            }
            min_starts.push(min_start);
            max_ends.push(max_end);
        }
        apply_segment_padding_with_limits(&mut segs, &min_starts, &max_ends, self.padding);

        Ok(segs
            .into_iter()
            .map(|s| SpeakerSegment {
                start: s.start,
                end: s.end,
                text: s.text,
                speaker: s.speaker.as_deref().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0),
            })
            .collect())
    }

    fn transcribe_words(&mut self, wav: &Path, lang: &str) -> Result<Vec<Word>, AsrError> {
        let resolved_lang = self.resolve_language(wav, lang)?;
        let mut client = self.ensure_server()?;
        match self.request_words(&client, wav, &resolved_lang) {
            Ok(words) => Ok(words),
            Err(first_err) => {
                let first_txt = first_err.to_string();
                if self.backend != "cpu" && self.allow_cpu_fallback {
                    match self.switch_to_cpu(&format!("ошибка CrisperWhisper на {}: {first_txt}", self.backend)) {
                        Ok(cpu_client) => {
                            client = cpu_client;
                            if let Ok(words) = self.request_words(&client, wav, &resolved_lang) {
                                return Ok(words);
                            }
                        }
                        Err(fb_err) => {
                            return Err(AsrError::Transcribe(format!(
                                "транскрибация CrisperWhisper: {first_txt}; CPU-fallback: {fb_err}"
                            )));
                        }
                    }
                }
                let strict_note = if self.backend != "cpu" && !self.allow_cpu_fallback {
                    format!("; CPU-fallback отключён (выбран явный backend={})", self.backend)
                } else {
                    String::new()
                };
                self.request_words_normalized(&client, wav, &resolved_lang).map_err(|e| {
                    AsrError::Transcribe(format!(
                        "транскрибация CrisperWhisper: {first_txt}; после 16k-нормализации: {e}{strict_note}"
                    ))
                })
            }
        }
    }

    /// Пакет для QC/референсов: один старт сервера, fallback CUDA→CPU и нормализация отдельных
    /// проблемных WAV. В режиме `"auto"` язык определяется отдельно для каждого файла через VoxLingua107,
    /// чтобы не навязывать язык первого клипа всей пачке.
    fn transcribe_many(&mut self, files: &[PathBuf], lang: &str) -> BatchTranscription {
        if files.is_empty() {
            return BatchTranscription::default();
        }
        let per_file_lang = lang.trim().is_empty() || lang.trim().eq_ignore_ascii_case("auto");
        let langid_available = self.tcpp_dll.is_file() && self.langid_model.is_file();
        let fixed_lang = if per_file_lang {
            None
        } else {
            let first_file = files.iter().find(|p| p.is_file()).unwrap_or(&files[0]);
            match self.resolve_language(first_file, lang) {
                Ok(l) => Some(l),
                Err(e) => {
                    let msg = format!("CrisperWhisper: {e}");
                    eprintln!("[crisper] transcribe_many: {msg}");
                    return BatchTranscription::all_failed(files.len(), msg);
                }
            }
        };
        let mut client = match self.ensure_server() {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("CrisperWhisper: {e}");
                eprintln!("[crisper] transcribe_many: {msg}");
                return BatchTranscription::all_failed(files.len(), msg);
            }
        };

        let mut items: Vec<Option<String>> = Vec::with_capacity(files.len());
        let mut metas: Vec<BatchItemMeta> = Vec::with_capacity(files.len());
        let mut error: Option<String> = None;
        let mut failed = 0usize;
        let mut success_count = 0usize;
        let mut i = 0usize;
        while i < files.len() {
            let f = &files[i];
            let resolved_lang = match fixed_lang {
                Some(ref l) => l.clone(),
                None => match self.resolve_language(f, "auto") {
                    Ok(l) => l,
                    Err(e) => {
                        failed += 1;
                        let msg = format!("{}: {e}", f.display());
                        eprintln!("[crisper] transcribe_many: {msg}");
                        if error.is_none() {
                            error = Some(msg);
                        }
                        items.push(None);
                        metas.push(BatchItemMeta::default());
                        i += 1;
                        continue;
                    }
                },
            };
            let mut res = self.request_words(&client, f, &resolved_lang);
            if res.is_err() {
                let err_txt = res.as_ref().err().map(|e| e.to_string()).unwrap_or_default();
                let server_bad = !client.is_healthy() || res.as_ref().err().is_some_and(is_transport_error);
                let can_cpu = self.backend == "cpu" || self.allow_cpu_fallback;
                let need_restart = server_bad
                    || (self.backend != "cpu" && self.allow_cpu_fallback && success_count == 0);
                if need_restart && can_cpu {
                    let reason = format!("ошибка CrisperWhisper на {}: {err_txt}", self.backend);
                    match self.switch_to_cpu(&reason) {
                        Ok(cpu_client) => {
                            client = cpu_client;
                            success_count = 0;
                            res = self.request_words(&client, f, &resolved_lang);
                        }
                        Err(fb_err) => {
                            let msg = format!(
                                "CrisperWhisper: CUDA-сбой ({err_txt}) и CPU-fallback не запустился: {fb_err}"
                            );
                            eprintln!("[crisper] transcribe_many: {msg}");
                            if error.is_none() {
                                error = Some(msg);
                            }
                            let remaining = files.len() - i;
                            items.extend((0..remaining).map(|_| None));
                            metas.extend((0..remaining).map(|_| BatchItemMeta::default()));
                            failed += remaining;
                            break;
                        }
                    }
                } else if server_bad {
                    // Явный GPU: сервер умер, CPU-fallback запрещён — фиксируем причину и выходим,
                    // не пытаясь долбить мёртвый процесс по каждому файлу.
                    let msg = format!(
                        "CrisperWhisper: сервер на {} недоступен ({err_txt}); CPU-fallback отключён (выбран явный backend={})",
                        self.backend, self.backend
                    );
                    eprintln!("[crisper] transcribe_many: {msg}");
                    if error.is_none() {
                        error = Some(msg);
                    }
                    let remaining = files.len() - i;
                    items.extend((0..remaining).map(|_| None));
                    metas.extend((0..remaining).map(|_| BatchItemMeta::default()));
                    failed += remaining;
                    break;
                }
            }
            let item_meta = |lang_code: &str| BatchItemMeta {
                detected_lang: if !per_file_lang || langid_available {
                    Some(lang_code.to_string())
                } else {
                    None
                },
                ..Default::default()
            };
            match res {
                Ok(words) => {
                    items.push(Some(self.words_to_text(&words)));
                    metas.push(item_meta(&resolved_lang));
                    success_count += 1;
                }
                Err(first_err) => {
                    let first_txt = first_err.to_string();
                    match self.request_words_normalized(&client, f, &resolved_lang) {
                        Ok(words) => {
                            items.push(Some(self.words_to_text(&words)));
                            metas.push(item_meta(&resolved_lang));
                            success_count += 1;
                        }
                        Err(norm_err) => {
                            failed += 1;
                            let msg = format!("{}: {first_txt}; 16k-нормализация: {norm_err}", f.display());
                            eprintln!("[crisper] transcribe_many: {msg}");
                            if error.is_none() {
                                error = Some(msg);
                            }
                            items.push(None);
                            metas.push(BatchItemMeta::default());
                            if self.backend != "cpu" && self.allow_cpu_fallback && !client.is_healthy() {
                                if let Ok(cpu_client) = self.switch_to_cpu("сервер CrisperWhisper перестал отвечать") {
                                    client = cpu_client;
                                    success_count = 0;
                                }
                            }
                        }
                    }
                }
            }
            i += 1;
        }
        if failed > 1 {
            eprintln!(
                "[crisper] transcribe_many: не распознано {failed} из {} файлов; первая ошибка: {}",
                files.len(),
                error.as_deref().unwrap_or("-")
            );
        }
        BatchTranscription { items, metas, error, failed }
    }

    fn transcribe_with_diar(&mut self, wav: &Path, turns: &[Turn], lang: &str) -> Result<Vec<Segment>, AsrError> {
        let words = self.transcribe_words(wav, lang)?;
        Ok(segment_words_with_diarization_and_padding(
            &words,
            turns,
            SEG_MAX_GAP,
            SEG_MAX_DUR,
            self.padding,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_reports_unsupported_language_without_starting_server() {
        let mut asr = CrisperWhisperAsr::new(
            "missing-server.exe",
            "missing-model.gguf",
            "missing.dll",
            "missing-langid.gguf",
            "gpu",
            "verbatim",
        );
        let files = vec![PathBuf::from("dummy.wav")];
        let res = asr.transcribe_many(&files, "eo");
        assert_eq!(res.items.len(), 1);
        assert_eq!(res.metas.len(), 1);
        assert!(res.items[0].is_none());
        assert_eq!(res.failed, 1);
        let err = res.error.expect("language error must be reported");
        assert!(err.contains("CrisperWhisper"), "unexpected error: {err}");
        assert!(err.contains("Esperanto") || err.contains("не поддерживает"), "unexpected error: {err}");
    }

    #[test]
    fn batch_auto_mode_aligns_metas_when_server_missing() {
        let mut asr = CrisperWhisperAsr::new(
            "missing-server.exe",
            "missing-model.gguf",
            "missing.dll",
            "missing-langid.gguf",
            "cpu",
            "verbatim",
        );
        let files = vec![PathBuf::from("a.wav"), PathBuf::from("b.wav")];
        let res = asr.transcribe_many(&files, "auto");
        assert_eq!(res.items.len(), 2);
        assert_eq!(res.metas.len(), 2);
        assert_eq!(res.failed, 2);
        assert!(res.error.is_some());
    }

    #[test]
    fn absolute_path_keeps_absolute_and_joins_relative() {
        let abs = if cfg!(windows) { PathBuf::from("C:\\tmp\\a.wav") } else { PathBuf::from("/tmp/a.wav") };
        assert_eq!(absolute_path(&abs), abs);
        assert!(absolute_path(Path::new("rel.wav")).is_absolute());
    }

    #[test]
    fn strict_gpu_disallows_cpu_fallback() {
        let mut asr = CrisperWhisperAsr::new(
            "missing-server.exe",
            "missing-model.gguf",
            "missing.dll",
            "missing-langid.gguf",
            "gpu",
            "verbatim",
        )
        .with_cpu_fallback(false);
        assert!(!asr.allow_cpu_fallback);
        let res = asr.switch_to_cpu("CUDA OOM");
        assert!(res.is_err());
        let msg = res.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(msg.contains("CPU-fallback отключён"), "unexpected error: {msg}");
        assert_eq!(asr.backend, "gpu");
    }

    #[test]
    fn langid_window_short_audio_returns_full() {
        let sr = 16_000usize;
        let pcm = vec![0.1f32; 10 * sr];
        let win = select_langid_window(&pcm, sr);
        assert_eq!(win.len(), 10 * sr);
    }

    #[test]
    fn langid_window_skips_silent_intro() {
        let sr = 16_000usize;
        let mut pcm = vec![0.0f32; 40 * sr];
        pcm.extend(vec![0.2f32; 30 * sr]);
        let win = select_langid_window(&pcm, sr);
        assert_eq!(win.len(), 30 * sr);
        assert!(win.iter().all(|&x| x > 0.1));
    }

    #[test]
    fn langid_window_prefers_sustained_speech_over_brief_spike() {
        let sr = 16_000usize;
        let mut pcm = vec![0.0f32; 90 * sr];
        // Короткий громкий щелчок 0.5 с в начале.
        for x in &mut pcm[sr..(sr + sr / 2)] {
            *x = 0.9;
        }
        // Устойчивая речь 20 с на 45–65 с.
        for x in &mut pcm[(45 * sr)..(65 * sr)] {
            *x = 0.2;
        }
        let win = select_langid_window(&pcm, sr);
        assert_eq!(win.len(), 30 * sr);
        let speech_samples = win.iter().filter(|&&x| (x - 0.2).abs() < 1e-4).count();
        assert_eq!(speech_samples, 20 * sr);
    }
}
