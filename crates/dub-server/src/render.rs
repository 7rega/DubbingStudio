//! Рендер-ядро (порт render-половины pipeline.run + _build_dub TTS-ветки + assemble + compose/mix +
//! captions.build/burn + mux). От Project с переводом до готового дублированного MP4.
//!
//! Конвейер (последовательный, GPU-стадии по очереди — VRAM-инвариант):
//!   probe -> extract 44.1k -> separate (vocals/instrumental через dub-sep) ->
//!   per-segment Higgs clone TTS (реф из вокала) -> fit_to_slot (atempo) -> timeline ->
//!   mix (instrumental + dub) -> build ASS (титры/субтитры/sub_style из Project) ->
//!   burn (blur боксы из project.captions.blur_boxes) -> mux.
//!
//! regen (на экспорте): ре-TTS ТОЛЬКО dirty-сегментов. Кэш per-segment WAV в work_dir (seg_XXX.wav):
//! не-dirty переиспользуются, dirty пере-синтезируются (улучшение против питон-_regen_dub, что гнал
//! весь дубляж заново — правка #10). tgt-текст пустой -> сегмент молчит (как в питоне).

use audiocpp::{AudiocppEngine, AudiocppServer, AudiocppServerOpts, SpeechOptions};
use dub_captions::{BlurBox, Sub, SubStyle as CapSubStyle, Title as CapTitle};
use dub_core::{Project, SubStyle as CoreSubStyle, Title as CoreTitle};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use crate::media;
use crate::wavio;

/// Синхронизировать env-переменную backend-а ONNX ASR с текущей настройкой (exec_config читает её
/// при создании сессии Parakeet). Иначе после смены настроек в процессе остаётся старое значение.
fn sync_asr_backend_env(models_root: &Path) {
    let backend = crate::models::stage_backend(models_root, "asr_backend");
    std::env::set_var("DUB_ASR_BACKEND", backend);
}

/// Транскрибировать реф-клипы спикеров выбранным ASR-движком, заполнив ref_texts (уже заданные — пропуск).
/// Пустой транскрипт не пишем. Общий шаг pack-рефов и обрезанных клон-рефов.
fn fill_ref_texts(
    asr: &mut dyn dub_asr::AsrEngine,
    refs: &std::collections::BTreeMap<String, PathBuf>,
    ref_texts: &mut std::collections::BTreeMap<String, String>,
) {
    for (spk, refp) in refs {
        if ref_texts.contains_key(spk) {
            continue;
        }
        let txt_path = refp.with_extension("txt");
        if txt_path.is_file() {
            if let Ok(cached) = std::fs::read_to_string(&txt_path) {
                let t = cached.trim();
                if !t.is_empty() {
                    ref_texts.insert(spk.clone(), t.to_string());
                    continue;
                }
            }
        }
        if let Ok(rsegs) = asr.transcribe(refp, "auto") {
            let txt = rsegs
                .iter()
                .map(|s| s.text.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            // токены уже trim'нуты и непусты, join(" ") не даёт краевых пробелов -> повторный trim не нужен.
            if !txt.is_empty() {
                let _ = std::fs::write(&txt_path, &txt);
                ref_texts.insert(spk.clone(), txt);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineKey {
    pub dll: PathBuf,
    pub model_root: PathBuf,
    pub backend: String,
    pub device: i32,
    pub threads: i32,
    pub quant: String,
}

/// Пути к моделям/движкам для рендера (резолвятся из AppState).
pub struct RenderPaths {
    pub input: PathBuf,        // исходное видео
    pub work_dir: PathBuf,     // workspace/<pid>
    pub output: PathBuf,       // output.mp4
    pub bsroformer_cli: PathBuf,
    pub bsroformer_model: PathBuf,
    pub higgs_dll: PathBuf,
    pub higgs_model_root: PathBuf,
    pub higgs_quant: String,   // квант выбранного варианта Higgs (q8_0/q6_k/q4_k_m) — для audiocpp load_model
    pub fonts_dir: PathBuf,
    pub higgs_backend: String, // "cuda" | "cpu"
    pub higgs_device: i32,
    pub higgs_threads: i32,
    pub max_stretch: f64,
    pub voices_dir: PathBuf,   // каталог голосов-паков + записей с микрофона
    pub asr: crate::models::AsrChoice, // выбранный ASR-движок — авто-транскрипция реф-клипа (ref_text клона)
    pub bench: bool,           // пер-стадийный бенчмарк (галка настроек, ВЫКЛ по умолчанию)
    pub ref_secs: f64,         // длина реф-клипа клона голоса, сек (настройка «Экономия RAM», дефолт 12.0)
    pub models_root: PathBuf,  // каталог моделей (active.json) — читаем настройки облачного TTS OpenRouter
    pub tts_cache: Arc<Mutex<Option<(EngineKey, Arc<TtsEngine>)>>>,
    pub audiocpp_bin: PathBuf, // путь к audiocpp_server(.exe)
    pub tts_engine: String,    // "higgs" | "drama3"
    pub higgs_execution: String, // "server" | "dll"
    pub cancel_token: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl RenderPaths {
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token
            .as_ref()
            .map_or(false, |t| t.load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// Атомарно зафиксировать успешную генерацию фразы в project.json:
/// выставляет s.ckpt = Some(ckpt_hash) и s.dirty = false под PROJECT_WRITE_LOCK.
pub(crate) fn checkpoint_segment(dir: &Path, seg_id: &str, ckpt: &str) {
    let Ok(_guard) = crate::PROJECT_WRITE_LOCK.lock() else { return; };
    let proj_path = dir.join("project.json");
    let Ok(text) = std::fs::read_to_string(&proj_path) else { return; };
    let Ok(mut cur) = dub_core::Project::from_json(&text) else { return; };
    if let Some(s) = cur.segments.iter_mut().find(|s| s.id == seg_id) {
        s.ckpt = Some(ckpt.to_string());
        s.dirty = false;
        let _ = crate::save_project_unlocked(dir, &cur);
    }
}

/// Атомарно выставить или сбросить предупреждение `s.extra["qc_asr_warn"]` и диагностику `s.extra["qc_asr_detail"]`.
pub(crate) fn checkpoint_qc_asr(
    dir: &Path,
    seg_id: &str,
    warn: Option<&str>,
    detail: Option<&Value>,
) {
    let Ok(_guard) = crate::PROJECT_WRITE_LOCK.lock() else { return; };
    let proj_path = dir.join("project.json");
    let Ok(text) = std::fs::read_to_string(&proj_path) else { return; };
    let Ok(mut cur) = dub_core::Project::from_json(&text) else { return; };
    if let Some(s) = cur.segments.iter_mut().find(|s| s.id == seg_id) {
        let mut changed = false;
        match warn {
            Some(reason) => {
                s.extra.insert("qc_asr_warn".to_string(), json!(reason));
                changed = true;
            }
            None => {
                if s.extra.remove("qc_asr_warn").is_some() {
                    changed = true;
                }
            }
        }
        match detail {
            Some(val) => {
                s.extra.insert("qc_asr_detail".to_string(), val.clone());
                changed = true;
            }
            None => {
                if s.extra.remove("qc_asr_detail").is_some() {
                    changed = true;
                }
            }
        }
        if !changed {
            return;
        }
        let _ = crate::save_project_unlocked(dir, &cur);
    }
}

/// Атомарно выставить или сбросить флаг экстренной подгонки `s.extra["fit_emergency"]`.
pub(crate) fn checkpoint_fit_emergency(dir: &Path, seg_id: &str, warn: Option<&str>) {
    let Ok(_guard) = crate::PROJECT_WRITE_LOCK.lock() else { return; };
    let proj_path = dir.join("project.json");
    let Ok(text) = std::fs::read_to_string(&proj_path) else { return; };
    let Ok(mut cur) = dub_core::Project::from_json(&text) else { return; };
    if let Some(s) = cur.segments.iter_mut().find(|s| s.id == seg_id) {
        match warn {
            Some(reason) => {
                s.extra.insert("fit_emergency".to_string(), json!(reason));
            }
            None => {
                if s.extra.remove("fit_emergency").is_none() {
                    return;
                }
            }
        }
        let _ = crate::save_project_unlocked(dir, &cur);
    }
}

/// Атомарно зафиксировать снимок настроек синтеза в `project.meta.extra["last_synth_settings"]`.
/// Не сбрасывает `seg.ckpt` / `seg.dirty` — используется UI для предупреждения об устаревшем кэше.
pub(crate) fn checkpoint_last_synth_settings(dir: &Path, snapshot: &Value) {
    let Ok(_guard) = crate::PROJECT_WRITE_LOCK.lock() else { return; };
    let proj_path = dir.join("project.json");
    let Ok(text) = std::fs::read_to_string(&proj_path) else { return; };
    let Ok(mut cur) = dub_core::Project::from_json(&text) else { return; };
    if cur.meta.extra.get("last_synth_settings") == Some(snapshot) {
        return;
    }
    cur.meta.extra.insert("last_synth_settings".to_string(), snapshot.clone());
    let _ = crate::save_project_unlocked(dir, &cur);
}

/// Задержка вступления диктора в режиме закадра (UN Lead-in «Золотая секунда»).
pub(crate) fn calc_vo_lead_in(voiceover: bool, vo_lead_in: bool, seg_start: f64, seg_end: f64) -> f64 {
    if voiceover && vo_lead_in {
        let slot_len = (seg_end - seg_start).max(0.1);
        if slot_len >= 1.5 {
            0.60
        } else if slot_len >= 0.8 {
            0.30
        } else {
            0.0
        }
    } else {
        0.0
    }
}

/// Детерминированный 64-битный FNV-1a хэш для ASCII-безопасных имён кэш-файлов на Windows.
fn fnv1a_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

pub type Progress<'a> = dyn Fn(Value) + Send + Sync + 'a;

fn emit(progress: &Progress, stage: &str, msg: &str) {
    progress(json!({ "stage": stage, "msg": msg }));
}

/// Готовый результат рендера.
#[allow(dead_code)]
pub struct RenderResult {
    pub output: PathBuf,
}

/// Отрендерить Project -> output.mp4. `regen_dub` — ре-синтез dirty-сегментов дубляжа (иначе кэш).
pub fn run(
    proj: &Project,
    paths: &RenderPaths,
    regen_dub: bool,
    progress: &Progress,
) -> Result<RenderResult, String> {
    dub_captions::set_fonts_dir(&paths.fonts_dir);
    let wd = &paths.work_dir;
    std::fs::create_dir_all(wd).map_err(|e| e.to_string())?;
    // Бенчмаркинг рендера (галка настроек, ВЫКЛ по умолчанию): probe / dub_audio / burn / mux -> bench.json.
    let mut bench = crate::bench::Bench::start(wd, "render", paths.bench);
    bench.stage("probe");

    // probe: длительность/размеры.
    let meta = media::probe(&paths.input)?;
    let total = if proj.meta.duration > 0.0 {
        proj.meta.duration
    } else {
        meta.duration
    };
    let (vw, vh) = (
        if proj.meta.width > 0 { proj.meta.width } else { meta.width },
        if proj.meta.height > 0 { proj.meta.height } else { meta.height },
    );
    let src_codec = if !proj.meta.src_codec.is_empty() {
        proj.meta.src_codec.clone()
    } else {
        meta.src_codec.clone()
    };
    emit(progress, "probe", &format!("вход {}x{} dur={:.1}s", vw, vh, total));

    // voiceover (закадровый) = как dub, но оригинал слышно приглушённым ПОД переведённым голосом.
    let is_voiceover = proj.mode == "voiceover";
    let is_dub = proj.mode == "dub" || is_voiceover;
    let keep_music = proj.audio.keep_music;

    // ── АУДИО ──────────────────────────────────────────────────────────────────
    // Готовим финальную аудио-дорожку new_audio: dub (клон) поверх инструментала, либо оригинал.
    bench.stage("dub_audio");
    let new_audio: PathBuf = if is_dub {
        build_dub(proj, paths, total, keep_music, is_voiceover, regen_dub, false, progress)?
    } else {
        // nodub/transcribe: оставляем оригинальную дорожку — mux возьмёт её из исходного видео.
        emit(progress, "mix", "nodub: оригинальная аудиодорожка");
        paths.input.clone()
    };

    // ── АУДИО-РЕЖИМ (вход без видео) ────────────────────────────────────────────
    // Нет видеокадра (vw/vh<=0) -> результат = сведённый дубляж как WAV. Ни бёрна, ни титров, ни mux
    // (нечего накладывать/муксить). Пачка WAV -> пачка озвученных WAV.
    if vw <= 0 || vh <= 0 {
        let out_wav = paths.output.with_extension("wav");
        media::to_wav(&new_audio, &out_wav)?;
        // Прибрать stale output.mp4/.mkv от прошлого прогона: find_output отдаёт их приоритетнее wav (#116).
        for ext in ["mp4", "mkv"] {
            let stale = paths.output.with_extension(ext);
            if stale.is_file() {
                let _ = std::fs::remove_file(&stale);
            }
        }
        emit(progress, "done", &format!("готово (только аудио) -> {}", out_wav.display()));
        return Ok(RenderResult { output: out_wav });
    }

    // ── КАПШЕНЫ + BURN (только если subs.burn) ─────────────────────────────────
    // subs.burn=false -> НИКАКИХ наложений (ни субтитров, ни титров/блюра): чистое видео + новая
    // дорожка. Композируемость: дубляж/закадр без субтитров на картинке.
    // Есть ли ВООБЩЕ что накладывать? subs=none + нет титров + нет блюр-боксов (band уже исключён при
    // subs=none) -> накладывать нечего, полный ffmpeg-транскод бессмыслен (экономия времени, баг-репорт).
    let has_overlay = proj.subs.mode != "none"
        || !proj.captions.titles.is_empty()
        || !collect_blur_boxes(proj).is_empty();
    bench.stage("burn");
    let captioned = if proj.subs.burn && has_overlay {
        emit(progress, "build", "сборка ASS (титры + дублированные субтитры)");
        let ass_path = wd.join("caps.ass");
        let sub_covers = build_ass(proj, &ass_path, vw, vh, total)?;
        emit(progress, "burn", "вжигание субтитров + блюр (ffmpeg + libass, NVENC)");
        let mut blur_boxes = collect_blur_boxes(proj);
        blur_boxes.extend(sub_covers.iter().map(cover_to_blur)); // блюр-подложка ПОД нашим текстом
        let captioned = wd.join("captioned.mp4");
        dub_captions::burn(
            &paths.input,
            &ass_path,
            &captioned,
            &blur_boxes,
            Some((vw, vh)),
            proj.render.blur,
            true, // gpu_encode (NVENC)
            true, // gpu_decode
            proj.render.burn_cq,
            Some(&src_codec),
            proj.render.blur_sigma,
        )?;
        captioned
    } else {
        emit(progress, "burn", "субтитры/титры отключены (subs.burn=off)");
        paths.input.clone()
    };

    // ── MUX ────────────────────────────────────────────────────────────────────
    bench.stage("mux");
    emit(progress, "mux", "муксирование видео + аудио");
    // Экспорт с ОРИГИНАЛЬНОЙ дорожкой (#113): дубляж (default, 1-я) + оригинал (2-я). Только dub/voiceover
    // (в nodub/transcribe оригинал уже основной — вторая дорожка ни к чему). Контейнер mp4|mkv из настроек.
    // Выход — output.<container>; при ошибке мультитрек-mux — фолбэк на обычный одинодорожечный mux.
    let mut out_path = paths.output.clone();
    // voiceover тоже может нести оригинал 2-й дорожкой: 1-я = микс (перевод поверх приглушённого ориг.),
    // 2-я = ЧИСТЫЙ оригинал без перевода — своя ценность, НЕ дубль (бай-дизайн). Требует аудио в источнике.
    let two_track = is_dub && proj.audio.keep_original_track && media::has_audio(&paths.input);
    let mkv = two_track && proj.audio.container == "mkv";
    let mut muxed = false;
    if two_track {
        let container = if mkv { "mkv" } else { "mp4" };
        out_path = paths.output.with_extension(container);
        let dub_lang = media::iso639_1_to_2(&proj.tgt_lang);
        let src_code = proj
            .meta
            .extra
            .get("src_lang")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let orig_lang = media::iso639_1_to_2(src_code);
        let dub_title = format!("{} (дубляж)", lang_display(&proj.tgt_lang));
        let orig_title = format!("{} (оригинал)", lang_display(src_code));
        emit(progress, "mux", &format!("две дорожки: {dub_title} + {orig_title} -> {container}"));
        match media::mux_multitrack(
            &captioned, &new_audio, &paths.input, &out_path,
            dub_lang, orig_lang, &dub_title, &orig_title,
        ) {
            Ok(()) => muxed = true,
            Err(e) => {
                emit(progress, "mux", &format!("мультитрек-mux не удался ({e}) -> одна дорожка"));
                out_path = paths.output.clone();
            }
        }
    }
    if !muxed {
        if is_dub || new_audio != paths.input {
            media::mux(&captioned, &new_audio, &out_path)?;
        } else {
            // nodub/транскрипт: дубляжа нет — оригинальную дорожку КОПИРУЕМ без перекода (каналы 5.1/
            // частота/битрейт как есть). Раньше mux() форсил stereo+AAC и портил звук на ровном месте.
            media::mux_keep_audio(&captioned, &paths.input, &out_path)?;
        }
    }
    // MKV-компаньон (#116, находка [3]): WebView2 не играет Matroska -> плеер редактора мёртв. Всегда
    // держим playable output.mp4 (дубляж-дорожка, copy без перекода) РЯДОМ с output.mkv: плеер тянет mp4,
    // «Сохранить» отдаёт mkv. Успешный mkv-mux -> ремукс лёгкого mp4; иначе mp4 уже основной выход.
    let mp4_companion = paths.output.with_extension("mp4");
    if mkv && muxed {
        match media::remux_playable_mp4(&out_path, &mp4_companion) {
            Ok(()) => {} // валидный playable-компаньон рядом с output.mkv
            Err(e) => {
                // Ремукс упал -> компаньон битый/частичный ИЛИ остался stale mp4 от прошлого прогона.
                // Обязательно удалить (find_output отдаёт mp4 приоритетнее mkv -> иначе плеер получит
                // битьё/старьё вместо свежего mkv, регресс #116 находки [0][1]). VLC играет mkv напрямую.
                let _ = std::fs::remove_file(&mp4_companion);
                emit(progress, "mux", &format!("mp4-компаньон не собран ({e}) — плеер откроет mkv (VLC ок)"));
            }
        }
    } else {
        // не-mkv выход: прибрать stale output.mkv от прошлого экспорта (find_output отдаёт mkv приоритетнее).
        let stale_mkv = paths.output.with_extension("mkv");
        if stale_mkv != out_path && stale_mkv.is_file() {
            let _ = std::fs::remove_file(&stale_mkv);
        }
    }

    emit(progress, "done", &format!("готово -> {}", out_path.display()));
    bench.finish(|m| emit(progress, "bench", m));

    // Авто-выгрузка Higgs TTS из VRAM после рендера для освобождения памяти
    crate::evict_tts_cache();

    Ok(RenderResult { output: out_path })
}

/// Человекочитаемое имя языка для title дорожки. Нативных имён в проекте нет — берём английское имя из
/// dub_translate::WHISPER_LANGS (единый источник языков), для незнакомого/auto — код заглавными.
fn lang_display(code: &str) -> String {
    let lc = code.trim().to_lowercase();
    dub_translate::WHISPER_LANGS
        .iter()
        .find(|(k, _)| *k == lc.as_str())
        .map(|(_, v)| v.to_string())
        .unwrap_or_else(|| {
            if lc.is_empty() || lc == "auto" {
                "Original".to_string()
            } else {
                code.to_uppercase()
            }
        })
}

/// Только ДУБ-АУДИО (без бёрна субтитров и mux видео): TTS+fit+timeline+mix -> work_dir/dub_audio.m4a.
/// Нужно, чтобы озвучку можно было СЛУШАТЬ в редакторе сразу после анализа, НЕ собирая финальное видео
/// (само видео на превью не нужно — кадры показывает per-frame preview). Порт _build_dub-ветки без бёрна.
pub fn dub_audio(
    proj: &Project,
    paths: &RenderPaths,
    regen_dub: bool,
    synth_only: bool,
    progress: &Progress,
) -> Result<PathBuf, String> {
    let wd = &paths.work_dir;
    std::fs::create_dir_all(wd).map_err(|e| e.to_string())?;
    let meta = media::probe(&paths.input)?;
    let total = if proj.meta.duration > 0.0 { proj.meta.duration } else { meta.duration };
    let src: PathBuf = if proj.mode == "dub" || proj.mode == "voiceover" {
        build_dub(proj, paths, total, proj.audio.keep_music, proj.mode == "voiceover", regen_dub, synth_only, progress)?
    } else {
        paths.input.clone() // nodub/transcribe -> оригинальная дорожка
    };
    if synth_only {
        emit(progress, "done", "синтез фраз завершён");
        return Ok(src);
    }
    let out = wd.join("dub_audio.m4a");
    // Если build_dub уже выдал final_audio.m4a, копируем его в dub_audio.m4a для плеера
    if src.is_file() && src.extension().and_then(|x| x.to_str()) == Some("m4a") {
        let _ = std::fs::copy(&src, &out);
    } else {
        let _ = media::extract_audio(&src, &out, 44_100, 2);
    }
    emit(progress, "done", "дуб-аудио готово");
    Ok(out)
}

/// Нижний предел приглушения оригинала в режиме voiceover (закадровый): -40 dB ≈ почти тихо.
/// Само значение регулирует пользователь (proj.audio.voiceover_gain_db, дефолт -6 dB).
const VOICEOVER_DUCK_MIN_DB: f64 = -40.0;

/// Анти-артефактный ретрай синтеза фразы: до MAX_TTS_ATTEMPTS попыток; детект дефектов — synth_defect
/// (in-memory по сэмплам voice_clone, ~мкс, без ffmpeg-субпроцесса). Если ПОДРЯД больше CONSECUTIVE_ABORT
/// артефакт-фраз ИЛИ суммарно ретраев больше бюджета (по длине ролика) — стоп с ошибкой (стенд/рефы).
/// Лестница: 1 — дефолт; 2-3 — temp-бамп (0.9/1.2); 4-5 — АЛЬТЕРНАТИВНЫЙ реф спикера (+temp).
/// Смена рефа выбивает вырожденный гул там, где сэмплинг бессилен (QC-вывод: битые кучкуются
/// по коротким фразам с конкретными рефами).
const MAX_TTS_ATTEMPTS: usize = 5;
const CONSECUTIVE_ABORT: usize = 8;

/// Грейс после cancel(): ждём, пока отменённая генерация РЕАЛЬНО выйдет из DLL, прежде чем движок снова
/// тронут ДРУГИМ вызовом. Контракт audiocpp::Engine — single-caller (Send+Sync годен ТОЛЬКО под сериализацией
/// джоб-очереди, engine.rs). Параллельно тронуть движок, пока прошлый вызов в DLL, = гонка/порча.
const GUARD_GRACE_SECS: u64 = 60;
/// Префикс ошибки «движок застрял в DLL после cancel»: вызывающий НЕ ретраит (это был бы конкурентный FFI —
/// гонка), а ОБРЫВАЕТ рендер. Единственный воркер разблокируется (ошибка), состояние движка не портим.
const ENGINE_STUCK: &str = "ENGINE_STUCK";

/// Движок озвучки дубляжа: Higgs Audio v3 или Fish Audio Drama 3.
pub enum TtsEngine {
    Higgs(AudiocppEngine),
    Drama(drama::DramaEngine),
}

impl TtsEngine {
    pub fn voice_clone(
        &self,
        text: &str,
        ref_wav: &str,
        ref_text: Option<&str>,
        opts: &str,
    ) -> Result<(Vec<f32>, i32), String> {
        match self {
            TtsEngine::Higgs(e) => e
                .voice_clone(text, ref_wav, ref_text, opts)
                .map_err(|err| err.to_string()),
            TtsEngine::Drama(e) => {
                let effective_ref_text = ref_text
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .unwrap_or(".");
                let audio = e
                    .speak(text, Path::new(ref_wav), effective_ref_text, &drama_params(opts))
                    .map_err(|err| match err {
                        drama::DramaError::Cancelled => crate::setup::CANCELLED.to_string(),
                        other => other.to_string(),
                    })?;
                Ok((audio, e.sample_rate() as i32))
            }
        }
    }

    pub fn cancel(&self) {
        match self {
            TtsEngine::Higgs(e) => e.cancel(),
            TtsEngine::Drama(e) => e.cancel(),
        }
    }
}

/// Параметры Drama 3 из JSON опций: seed, max_new (21.5 к/с), top_k, top_p и температура.
fn drama_params(opts: &str) -> drama::Params {
    let v: serde_json::Value = serde_json::from_str(opts).unwrap_or_default();
    let seed = v.get("seed").and_then(|s| s.as_u64()).unwrap_or_else(|| uuid::Uuid::new_v4().as_u64_pair().0);
    let tokens = v.get("max_new_tokens").and_then(|t| t.as_u64()).unwrap_or(2048) as f64;
    let max_new = ((tokens * drama::FRAMES_PER_SECOND * 2.0 / (75.0 * 1.5)).ceil() as u32).clamp(64, 2048);
    let temperature = v.get("temperature").and_then(|t| t.as_f64()).map_or(0.80, |t| t.clamp(0.10, 1.50)) as f32;
    let top_p = v.get("top_p").and_then(|p| p.as_f64()).map_or(0.90, |p| p.clamp(0.10, 1.00)) as f32;
    let top_k = v.get("top_k").and_then(|k| k.as_i64()).map(|k| k as i32).unwrap_or(4097);
    drama::Params { temperature, top_k, top_p, seed, max_new }
}

/// Вычисляет эффективный текст референса для Drama 3.
/// Если включен режим Audio-Only (`audio_only = true`), принудительно возвращается акустический маркер `"."`.
/// Если выключен (`audio_only = false`), возвращается очищенный оригинальный текст, либо fallback `"."` если он пуст.
pub fn drama_effective_ref_text<'a>(audio_only: bool, raw_ref_text: Option<&'a str>) -> &'a str {
    if audio_only {
        "."
    } else {
        raw_ref_text.map(str::trim).filter(|t| !t.is_empty()).unwrap_or(".")
    }
}

enum UnitSynthOutcome {
    Ok {
        samples: Vec<f32>,
        sr: i32,
        hard_retried: bool,
        hard_retries: usize,
    },
    EngineStuck,
    FallbackOriginal,
}

#[allow(clippy::too_many_arguments)]
fn synth_chunks_once(
    eng: &Arc<TtsEngine>,
    chunks: &[String],
    ref_wav: &Path,
    synth_rt: Option<&str>,
    base_opts: &str,
    is_drama3: bool,
    drama_temp: f64,
    drama_seed: Option<u64>,
    seed_base: u64,
    attempt: usize,
    tok_part: &str,
    vc_to: Duration,
    tts_cache: &Arc<Mutex<Option<(EngineKey, Arc<TtsEngine>)>>>,
    fi: usize,
    label: &str,
    progress: &Progress,
) -> Result<Option<(Vec<f32>, i32)>, ()> {
    let mut audio_chunks: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
    let mut out_sr = 24_000i32;
    for (ci, chunk_text) in chunks.iter().enumerate() {
        let chunk_opts = if is_drama3 && chunks.len() > 1 {
            crate::voice_qc::drama_attempt_opts(
                drama_temp,
                drama_seed,
                seed_base.wrapping_add(ci as u64),
                attempt,
                tok_part,
                true,
            )
        } else {
            base_opts.to_string()
        };
        match voice_clone_guarded(eng, chunk_text, &ref_wav.to_string_lossy(), synth_rt, &chunk_opts, vc_to) {
            Ok((cs, csr)) => {
                out_sr = csr;
                audio_chunks.push(cs);
            }
            Err(e) if e.starts_with(ENGINE_STUCK) => {
                emit(progress, "tts", &format!("⚠ {label} фраза #{}: {e} — пропуск", fi + 1));
                *tts_cache.lock().unwrap() = None;
                return Err(());
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(1000));
                return Ok(None);
            }
        }
    }
    if audio_chunks.is_empty() {
        return Ok(None);
    }
    let merged = if audio_chunks.len() == 1 {
        audio_chunks.into_iter().next().unwrap()
    } else {
        crate::voice_qc::concat_drama_chunks(&audio_chunks, out_sr as u32, 70)
    };
    Ok(Some((merged, out_sr)))
}

#[allow(clippy::too_many_arguments)]
fn synth_unit_with_retries(
    unit_text: &str,
    unit_chars: usize,
    expected_dur: f64,
    fi: usize,
    synth_counter: usize,
    dirty_total: usize,
    ref_wav: &PathBuf,
    ref_text: Option<&str>,
    alt_ref: Option<&(PathBuf, Option<String>)>,
    proj: &Project,
    paths: &RenderPaths,
    audiocpp_srv: Option<&Arc<Mutex<AudiocppServer>>>,
    engine: Option<&Arc<TtsEngine>>,
    mut voice_qc: Option<&mut crate::voice_qc::VoiceQc>,
    custom_temp: Option<f64>,
    base_temp: f64,
    base_ras_rep: &str,
    spk_seed_base: u64,
    rate_ratio: f64,
    min_timeout_secs: u64,
    max_tokens_opt: Option<u32>,
    tok_part: &str,
    progress: &Progress,
) -> UnitSynthOutcome {
    let is_drama3 = paths.tts_engine == "drama3";
    let mut attempt = 0usize;
    let mut hard_retried = false;
    let mut hard_retries = 0usize;
    let mut timbre_retry = false;
    let mut force_alt = false;
    let mut best_bad: Option<(Vec<f32>, i32, f64)> = None;
    let mut best_voice: Option<(Vec<f32>, i32, f32, Option<crate::voice_qc::VoiceMismatch>)> = None;

    loop {
        let use_alt = alt_ref.is_some() && (force_alt || attempt >= 2);
        let (rw, rt): (&PathBuf, Option<&str>) = if use_alt {
            let (p, t) = alt_ref.unwrap();
            (p, t.as_deref())
        } else {
            (ref_wav, ref_text)
        };
        let seed = spk_seed_base + attempt as u64;
        let opts = if is_drama3 {
            let d_temp = custom_temp.or(proj.audio.drama_temp).unwrap_or(0.80);
            crate::voice_qc::drama_attempt_opts(
                d_temp,
                proj.audio.drama_seed,
                seed,
                attempt,
                tok_part,
                timbre_retry,
            )
        } else {
            match attempt {
                0 | 3 => format!(
                    "{{\"temperature\":{base_temp:.2},\"top_p\":0.95,\"top_k\":50{tok_part},\"ras_win_len\":7{base_ras_rep},\"return_audio_in_tokens\":true,\"seed\":{seed}}}"
                ),
                1 => format!(
                    "{{\"temperature\":{:.2},\"top_p\":0.95,\"top_k\":50{tok_part},\"ras_win_len\":7,\"ras_win_max_num_repeat\":1,\"return_audio_in_tokens\":true,\"seed\":{seed}}}",
                    (base_temp * 0.85).clamp(0.08, 0.35)
                ),
                2 => format!(
                    "{{\"temperature\":{:.2},\"top_p\":0.90,\"top_k\":50{tok_part},\"ras_win_len\":7,\"return_audio_in_tokens\":true,\"seed\":{seed}}}",
                    (base_temp * 0.65).clamp(0.08, 0.25)
                ),
                _ => format!(
                    "{{\"temperature\":{:.2},\"top_p\":0.90,\"top_k\":50{tok_part},\"ras_win_len\":7,\"ras_win_max_num_repeat\":1,\"return_audio_in_tokens\":true,\"seed\":{seed}}}",
                    (base_temp * 0.75).clamp(0.08, 0.30)
                ),
            }
        };
        attempt += 1;
        let vc_to = Duration::from_secs(((expected_dur * 8.0).ceil() as u64).max(min_timeout_secs));
        let (samples, sr) = if let Some(srv_arc) = audiocpp_srv {
            let srv = srv_arc.lock().unwrap();
            let speed = if (rate_ratio - 1.0).abs() > 0.01 && rate_ratio > 0.5 && rate_ratio < 2.0 {
                Some(rate_ratio as f32)
            } else {
                None
            };
            let vr = if rw.is_file() { Some(rw.as_path()) } else { None };
            let model_id = "higgs_audio_tts";
            let prompt = active_tts_prompt(&paths.tts_engine, &proj.audio);
            let tts_text = build_tts_input(&paths.tts_engine, unit_text, prompt);
            let speech_opts = build_speech_options(
                &paths.tts_engine,
                &proj.audio,
                custom_temp,
                attempt.saturating_sub(1) as u64,
                max_tokens_opt,
            );
            match srv.client().speech_pcm(model_id, &tts_text, vr, rt, speed, Some(&speech_opts)) {
                Ok((smp, r, _)) => (smp, r),
                Err(e) => {
                    hard_retried = true;
                    hard_retries += 1;
                    if attempt >= MAX_TTS_ATTEMPTS {
                        if let Some((sm, r, _, _)) = best_voice.take() {
                            emit(progress, "tts", &format!(
                                "⚠ фраза #{}: сбой на повторе ({e}) — взят лучший предыдущий дубль",
                                fi + 1
                            ));
                            return UnitSynthOutcome::Ok { samples: sm, sr: r, hard_retried, hard_retries };
                        }
                        if let Some((sm, r, rng)) = best_bad.take() {
                            emit(progress, "tts", &format!(
                                "⚠ фраза #{}: {MAX_TTS_ATTEMPTS} сбоев синтеза ({e}) — взята сгенерированная озвучка (размах {rng:.0} дБ)",
                                fi + 1
                            ));
                            return UnitSynthOutcome::Ok { samples: sm, sr: r, hard_retried, hard_retries };
                        }
                        emit(progress, "tts", &format!(
                            "⚠ фраза #{}: {MAX_TTS_ATTEMPTS} сбоев синтеза ({e}) — оставлена оригинальная реплика",
                            fi + 1
                        ));
                        return UnitSynthOutcome::FallbackOriginal;
                    }
                    emit(progress, "tts", &format!(
                        "озвучка фраз: {synth_counter} из {dirty_total} (фраза #{}) — {e} (попытка {}/{})",
                        fi + 1, attempt + 1, MAX_TTS_ATTEMPTS
                    ));
                    std::thread::sleep(Duration::from_millis(1000));
                    continue;
                }
            }
        } else {
            let eng = engine.expect("локальный TTS (не облако)");
            let synth_rt = if is_drama3 {
                Some(drama_effective_ref_text(proj.audio.drama_audio_only, rt))
            } else {
                rt
            };
            match voice_clone_guarded(eng, unit_text, &rw.to_string_lossy(), synth_rt, &opts, vc_to) {
                Ok(v) => v,
                Err(e) if e.starts_with(ENGINE_STUCK) => {
                    emit(progress, "tts", &format!(
                        "⚠ фраза #{}: {} — оставлена оригинальная реплика, синтез оставшихся фраз пропущен",
                        fi + 1, e
                    ));
                    *paths.tts_cache.lock().unwrap() = None;
                    return UnitSynthOutcome::EngineStuck;
                }
                Err(e) => {
                    hard_retried = true;
                    hard_retries += 1;
                    if attempt >= MAX_TTS_ATTEMPTS {
                        if let Some((sm, r, _, _)) = best_voice.take() {
                            emit(progress, "tts", &format!(
                                "⚠ фраза #{}: сбой на повторе ({e}) — взят лучший предыдущий дубль",
                                fi + 1
                            ));
                            return UnitSynthOutcome::Ok { samples: sm, sr: r, hard_retried, hard_retries };
                        }
                        if let Some((sm, r, rng)) = best_bad.take() {
                            emit(progress, "tts", &format!(
                                "⚠ фраза #{}: {MAX_TTS_ATTEMPTS} сбоев синтеза ({e}) — взята сгенерированная озвучка (размах {rng:.0} дБ)",
                                fi + 1
                            ));
                            return UnitSynthOutcome::Ok { samples: sm, sr: r, hard_retried, hard_retries };
                        }
                        emit(progress, "tts", &format!(
                            "⚠ фраза #{}: {MAX_TTS_ATTEMPTS} сбоев/таймаутов синтеза ({e}) — оставлена оригинальная реплика",
                            fi + 1
                        ));
                        return UnitSynthOutcome::FallbackOriginal;
                    }
                    emit(progress, "tts", &format!(
                        "озвучка фраз: {synth_counter} из {dirty_total} (фраза #{}) — {e} (попытка {}/{})",
                        fi + 1, attempt + 1, MAX_TTS_ATTEMPTS
                    ));
                    std::thread::sleep(Duration::from_millis(1000));
                    continue;
                }
            }
        };

        if let Some(kind) = synth_defect(&samples, sr, unit_chars) {
            let rng = hum_range_db(&samples, sr);
            if best_bad.as_ref().map_or(true, |(_, _, b)| rng > *b) {
                best_bad = Some((samples, sr, rng));
            }
            hard_retried = true;
            hard_retries += 1;
            timbre_retry = false;
            if attempt >= MAX_TTS_ATTEMPTS {
                if let Some((sm, r, _, _)) = best_voice.take() {
                    emit(progress, "tts", &format!(
                        "⚠ фраза #{}: дефект ({kind}) на последней попытке — взят лучший предыдущий дубль",
                        fi + 1
                    ));
                    return UnitSynthOutcome::Ok { samples: sm, sr: r, hard_retried, hard_retries };
                }
                if let Some((sm, r, rng)) = best_bad.take() {
                    emit(progress, "tts", &format!(
                        "⚠ фраза #{}: все {MAX_TTS_ATTEMPTS} попыток с дефектом ({kind}) — взята сгенерированная озвучка (размах {rng:.0} дБ)",
                        fi + 1
                    ));
                    return UnitSynthOutcome::Ok { samples: sm, sr: r, hard_retried, hard_retries };
                }
                emit(progress, "tts", &format!(
                    "⚠ фраза #{}: {MAX_TTS_ATTEMPTS} попыток без звука — подставлен оригинал",
                    fi + 1
                ));
                return UnitSynthOutcome::FallbackOriginal;
            }
            let next_use_alt = alt_ref.is_some() && (force_alt || attempt >= 2);
            let via = if next_use_alt { "альт-реф" } else { "temp-бамп" };
            emit(progress, "tts", &format!(
                "озвучка фраз: {synth_counter} из {dirty_total} (фраза #{}) — дефект ({kind}), регенерация ({via} {}/{})",
                fi + 1, attempt + 1, MAX_TTS_ATTEMPTS
            ));
            continue;
        }

        if let Some(vqc) = voice_qc.as_deref_mut() {
            let eval = vqc.evaluate_against(ref_wav, rw, &samples, sr as u32);
            let rank = crate::voice_qc::voice_rank_score(&eval);
            if best_voice.as_ref().map_or(true, |(_, _, br, _)| rank > *br) {
                best_voice = Some((samples.clone(), sr, rank, eval.mismatch.clone()));
            }
            if let Some(mm) = eval.mismatch {
                let reason = match mm {
                    crate::voice_qc::VoiceMismatch::GenderFlip { ref_f0, synth_f0 } => {
                        if alt_ref.is_some() {
                            force_alt = true;
                        }
                        format!("смена пола F0: {ref_f0:.0}→{synth_f0:.0} Гц")
                    }
                    crate::voice_qc::VoiceMismatch::TimbreDrift { cos, threshold } => {
                        match (eval.ref_f0, eval.synth_f0) {
                            (Some(rf), Some(sf)) => format!(
                                "дрейф тембра cos={cos:.2} < {threshold:.2}, F0: {rf:.0}→{sf:.0} Гц"
                            ),
                            _ => format!("дрейф тембра cos={cos:.2} < {threshold:.2}"),
                        }
                    }
                };
                if attempt >= MAX_TTS_ATTEMPTS {
                    let (sm, r, _, _) = best_voice.take().unwrap();
                    emit(progress, "tts", &format!(
                        "⚠ фраза #{}: Voice QC ({reason}) — взят лучший дубль из {MAX_TTS_ATTEMPTS} попыток",
                        fi + 1
                    ));
                    return UnitSynthOutcome::Ok { samples: sm, sr: r, hard_retried, hard_retries };
                }
                timbre_retry = true;
                let next_use_alt = alt_ref.is_some() && (force_alt || attempt >= 2);
                let via = if next_use_alt {
                    "альт-реф"
                } else if is_drama3 {
                    "понижение temp/top_p"
                } else {
                    "смена сида/temp"
                };
                emit(progress, "tts", &format!(
                    "озвучка фраз: {synth_counter} из {dirty_total} (фраза #{}) — Voice QC ({reason}), регенерация ({via} {}/{})",
                    fi + 1, attempt + 1, MAX_TTS_ATTEMPTS
                ));
                continue;
            }
        }

        return UnitSynthOutcome::Ok {
            samples,
            sr,
            hard_retried,
            hard_retries,
        };
    }
}

const DRAMA_MAX_LEN: u32 = 2048;

fn load_drama(paths: &RenderPaths) -> Result<drama::DramaEngine, String> {
    if let Some(why) = crate::models::drama_unavailable(&paths.models_root) {
        return Err(why);
    }
    let dll = crate::models::drama_dll(&paths.models_root);
    if !crate::models::drama_installed(&paths.models_root) {
        return Err("Drama 3 выбрана, но не скачана до конца: скачайте её в «Модели» или выберите другую модель".to_string());
    }
    let cuda_dirs = [paths.models_root.join("cuda-runtime"), paths.models_root.join("higgs-engine")];
    let lib_dirs: Vec<&Path> = cuda_dirs.iter().map(PathBuf::as_path).collect();
    let drama_dir = paths.models_root.join("drama3");
    let vram_limit = crate::models::drama_vram_limit_mb(&paths.models_root);
    drama::DramaEngine::load_limited(&dll, &lib_dirs, &drama_dir, DRAMA_MAX_LEN, vram_limit)
        .map_err(|e| format!("загрузка Drama 3: {e}"))
}

/// voice_clone с ЖЁСТКИМ таймаутом. Higgs (прекомпил-DLL) СТОХАСТИЧЕСКИ виснет на редких сегментах; in-process
/// FFI не убить, но есть C-ABI `cancel()`. Гоним синтез в отдельном потоке с таймаутом. По таймауту: cancel()
/// + ЖДЁМ grace, пока поток реально ВЫЙДЕТ из DLL (нельзя трогать движок конкурентно — single-caller контракт).
/// Вышел -> движок свободен, Err(таймаут) => вызывающий ретраит. Не вышел -> Err(ENGINE_STUCK) => вызывающий
/// обрывает рендер (НЕ гоняет движок параллельно с зависшим потоком). Так воркер не блокируется навечно и
/// не ловит гонку FFI.
fn voice_clone_guarded(
    engine: &Arc<TtsEngine>,
    text: &str,
    ref_wav: &str,
    ref_text: Option<&str>,
    opts: &str,
    timeout: Duration,
) -> Result<(Vec<f32>, i32), String> {
    let (tx, rx) = mpsc::channel();
    let eng = engine.clone();
    let (t, rw, rt, op) = (
        text.to_string(),
        ref_wav.to_string(),
        ref_text.map(|s| s.to_string()),
        opts.to_string(),
    );
    std::thread::spawn(move || {
        let r = eng.voice_clone(&t, &rw, rt.as_deref(), &op);
        let _ = tx.send(r); // получателя уже нет по таймауту — send вернёт Err, не паникуем
    });
    match rx.recv_timeout(timeout) {
        Ok(r) => r,
        Err(_) => {
            engine.cancel(); // сигнал движку остановить текущую генерацию
            // Ждём фактического выхода отменённого вызова из DLL — только тогда движок снова можно трогать.
            match rx.recv_timeout(Duration::from_secs(GUARD_GRACE_SECS)) {
                Ok(_) => Err(format!("таймаут синтеза >{}с — отменён, движок свободен", timeout.as_secs())),
                Err(_) => Err(format!(
                    "{ENGINE_STUCK}: синтез не отменяется >{}с — рендер прерван (движок завис в DLL)",
                    timeout.as_secs() + GUARD_GRACE_SECS
                )),
            }
        }
    }
}

/// Детект TTS-артефакта «гудение» по сэмплам фразы (in-memory, прямо из voice_clone). Речь на клипе >0.4с
/// всегда имеет паузы (тихие кадры) и большой размах громкости; непрерывный гул — почти без пауз и с
/// плоской огибающей. Покадровый RMS (окно 25мс): silent_frac (доля кадров тише peak−30дБ = паузы) и
/// range_db (размах peak↔trough). Артефакт, если silent_frac < 5% И range_db < 14дБ. Эмпирика: 4 реальных
/// гудящих фразы → тишина 0%, размах 3-11дБ; 90 нормальных → размах в среднем 53дБ (0 ложных). Быстрее и
/// проще ffmpeg-субпроцесса: сэмплы уже в руках, один проход арифметики, ноль зависимостей.
/// Детектор дефектов синтеза v2. Пороги подобраны ПО ДАННЫМ QC-прогона (69 битых / 80 чистых,
/// ноль ложных на чистой выборке, 2026-07-17):
/// - "runaway": клип длиннее max(6с, 0.4с×символ) — модель ушла в гул до токен-капа (факт: фраза
///   2.5с → клип 40.7с; таких найдено 7+, часть с ПРАВИЛЬНЫМ началом — ASR-sim их не ловил);
/// - "обрыв": ≥4 символов, а клип < 0.045с/симв (факт: «Погнали!» за 0.36с);
/// - "тишина": пик покадрового RMS < 0.02 (минимум чистых 0.0213; провалы 0.014-0.0198 —
///   СТАРЫЙ детектор их намеренно пропускал гейтом «peak<0.0056 = не судим»);
/// - "гул": размах < 16дБ при почти нулевых паузах (уточнённый старый паттерн).
/// None ≠ гарантия чистоты: финальную правду даёт ASR-верификация (QC-пасс после синтеза).
fn synth_defect(samples: &[f32], sr: i32, tgt_chars: usize) -> Option<&'static str> {
    if sr <= 0 || samples.is_empty() {
        return None;
    }
    let srn = sr as usize;
    let dur = samples.len() as f64 / srn as f64;
    if tgt_chars >= 1 && dur > (tgt_chars as f64 * 0.4).max(6.0) {
        return Some("runaway");
    }
    if tgt_chars >= 4 && dur < tgt_chars as f64 * 0.045 {
        return Some("обрыв");
    }
    let w = srn / 40;
    if w == 0 || samples.len() < w * 4 {
        return None;
    }
    let frames = samples.len() / w;
    let mut rms: Vec<f64> = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0.0f64;
        for i in 0..w {
            let v = samples[f * w + i] as f64;
            acc += v * v;
        }
        rms.push((acc / w as f64).sqrt());
    }
    let peak = rms.iter().cloned().fold(0.0f64, f64::max);
    if peak < 0.02 {
        return Some("тишина");
    }
    let thr = peak * 0.0316;
    let silent = rms.iter().filter(|&&r| r < thr).count() as f64 / frames as f64;
    let trough = rms.iter().cloned().filter(|&r| r > 1e-9).fold(peak, f64::min);
    let range = 20.0 * (peak / trough.max(1e-9)).log10();
    if range < 16.0 && silent < 0.03 {
        return Some("гул");
    }
    None
}

/// Очищает текст от всех управляющих тегов и промптов (Higgs `<|...|>`, `(...)`, `[...]`)
/// для безопасного использования в расчётах таймингов, подсчёте произносимых символов, субтитрах и ASR-QC.
pub fn clean_speech_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth_higgs = 0usize;
    let mut depth_sq = 0usize;
    let mut depth_paren = 0usize;

    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let mut i = 0;
    while i < len {
        if i + 1 < len && chars[i] == '<' && chars[i + 1] == '|' {
            depth_higgs += 1;
            i += 2;
        } else if depth_higgs > 0 && i + 1 < len && chars[i] == '|' && chars[i + 1] == '>' {
            depth_higgs -= 1;
            i += 2;
        } else if chars[i] == '[' {
            depth_sq += 1;
            i += 1;
        } else if depth_sq > 0 && chars[i] == ']' {
            depth_sq -= 1;
            i += 1;
        } else if chars[i] == '(' {
            depth_paren += 1;
            i += 1;
        } else if depth_paren > 0 && chars[i] == ')' {
            depth_paren -= 1;
            i += 1;
        } else if depth_higgs == 0 && depth_sq == 0 && depth_paren == 0 {
            out.push(chars[i]);
            i += 1;
        } else {
            i += 1;
        }
    }
    out.split_whitespace().collect::<Vec<&str>>().join(" ")
}

/// Удаляет управляющие теги и промпты (псевдоним для совместимости)
pub fn strip_higgs_tags(s: &str) -> String {
    clean_speech_text(s)
}

/// Извлекает локальные промпты из текста фразы в скобках [] или ().
#[allow(dead_code)]
pub fn extract_phrase_prompts(s: &str, engine: &str) -> Vec<String> {
    let mut prompts = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let mut i = 0;

    while i < len {
        if (engine == "drama3" || engine == "all") && chars[i] == '[' {
            let start = i + 1;
            let mut end = start;
            while end < len && chars[end] != ']' {
                end += 1;
            }
            if end < len {
                let inner: String = chars[start..end].iter().collect();
                let trimmed = inner.trim().to_string();
                if !trimmed.is_empty() {
                    prompts.push(trimmed);
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    prompts
}

/// Формирует входной текст для TTS с учетом глобального промпта проекта и локальных промптов фразы.
pub fn build_tts_input(
    engine: &str,
    raw_tgt: &str,
    global_prompt: &str,
) -> String {
    match engine {
        "higgs" => {
            // Для Higgs Audio v3 сохраняем валидные управляющие теги (<|...|>) для эмоций и стилей
            raw_tgt.trim().to_string()
        }
        "drama3" => {
            // Для Fish Audio Drama 3 сохраняем интонационные теги ([laughs], <whisper> и др.),
            // убирая управляющие теги Higgs (<|...|>)
            let s = raw_tgt.trim();
            let clean_text = if s.contains("<|") {
                clean_speech_text(s)
            } else {
                s.to_string()
            };
            let prompt = global_prompt.trim();
            if prompt.is_empty() {
                clean_text
            } else {
                format!("{prompt} {clean_text}")
            }
        }
        _ => {
            // Для других движков оставляем чистый текст
            clean_speech_text(raw_tgt)
        }
    }
}

/// Определяет активный промпт для выбранного TTS-движка с фоллбэком на общий voice_prompt.
pub fn active_tts_prompt<'a>(tts_engine: &str, audio: &'a dub_core::Audio) -> &'a str {
    if tts_engine == "drama3" {
        if !audio.drama_prompt.trim().is_empty() {
            &audio.drama_prompt
        } else {
            &audio.voice_prompt
        }
    } else {
        &audio.voice_prompt
    }
}

/// Собирает опции генерации речи (температура, сид, шаги, CFG scale) из настроек проекта.
pub fn build_speech_options(
    tts_engine: &str,
    audio: &dub_core::Audio,
    custom_temp: Option<f64>,
    seed_offset: u64,
    max_tokens: Option<u32>,
) -> SpeechOptions {
    if tts_engine == "higgs" {
        let base_temp = custom_temp.or(audio.higgs_temp).unwrap_or(0.80);
        let effective_temp = if seed_offset == 0 {
            (base_temp.clamp(0.05, 2.00) * 100.0).round() / 100.0
        } else {
            // Запрет снижения ниже 0.65! Легкий подогрев для выхода из зацикливания:
            let raw = (base_temp * (1.0 + 0.05 * (seed_offset as f64).min(4.0))).clamp(0.65, 1.10);
            (raw * 100.0).round() / 100.0
        };
        let seed = if let Some(base) = audio.higgs_seed {
            Some(base.wrapping_add(seed_offset))
        } else if seed_offset > 0 {
            Some(42u64.wrapping_add(seed_offset))
        } else {
            None
        };
        SpeechOptions {
            temperature: Some(effective_temp),
            seed,
            num_inference_steps: None,
            guidance_scale: None,
            max_tokens,
        }
    } else if tts_engine == "drama3" {
        let base_temp = custom_temp.or(audio.drama_temp).unwrap_or(0.80);
        let effective_temp = if seed_offset == 0 {
            (base_temp.clamp(0.10, 1.50) * 100.0).round() / 100.0
        } else {
            let raw = (base_temp * (1.0 + 0.05 * (seed_offset as f64).min(4.0))).clamp(0.10, 1.50);
            (raw * 100.0).round() / 100.0
        };
        let seed = audio.drama_seed.map(|s| s.wrapping_add(seed_offset));
        SpeechOptions {
            temperature: Some(effective_temp),
            seed,
            num_inference_steps: None,
            guidance_scale: None,
            max_tokens,
        }
    } else {
        SpeechOptions {
            max_tokens,
            ..SpeechOptions::default()
        }
    }
}

/// Подсчет реальных произносимых буквенно-цифровых символов без управляющих тегов и промптов
pub fn count_speech_chars(s: &str) -> usize {
    clean_speech_text(s)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .count()
}

/// Отобрать слова сегмента `s`, чьи таймстемпы укладываются до `trim_end`, для синхронного `ref_text`.
fn sync_words_text_until(s: &dub_core::Segment, trim_end: f64) -> Option<String> {
    let words = s.extra.get("words").and_then(|v| v.as_array()).filter(|w| !w.is_empty())?;
    let fitting_words: Vec<&str> = words
        .iter()
        .filter(|w| {
            w.get("end")
                .and_then(|v| v.as_f64())
                .map_or(false, |end_t| end_t <= trim_end + 0.03)
        })
        .filter_map(|w| w.get("word").and_then(|v| v.as_str()))
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .collect();
    if fitting_words.is_empty() {
        None
    } else {
        Some(fitting_words.join(" "))
    }
}

/// Вычисляет максимальную допустимую длительность якоря для композитного Emo-Ref.
/// Возвращает `None`, если `emo_dur >= 3.6` сек или оставшийся бюджет < `3.0` сек.
pub(crate) fn composite_emo_ref_anchor_budget(cap: f64, emo_dur: f64) -> Option<f64> {
    if emo_dur <= 0.0 || emo_dur >= crate::voice_qc::COMPOSITE_EMO_REF_MAX_SECS {
        return None;
    }
    let gap_secs = crate::voice_qc::COMPOSITE_EMO_REF_GAP_MS as f64 / 1000.0;
    let budget = cap - emo_dur - gap_secs;
    if budget >= 3.0 {
        Some(budget)
    } else {
        None
    }
}

/// Сводная статистика сборки композитных Emo-Ref за один прогон `build_dub`.
#[derive(Default)]
struct CompositeEmoRefStats {
    candidates_short: usize,
    built: usize,
    skipped_budget: usize,
    skipped_gender_f0: usize,
    skipped_low_cos: usize,
    skipped_no_text: usize,
    skipped_other: usize,
}

/// Если Emo-Ref короче порога (`< 3.6` с) и в пуле есть подходящий по WeSpeaker + F0 длинный якорь,
/// собирает композитный WAV `[якорь] + [пауза] + [emo_ref]` и объединяет их `ref_text`.
#[allow(clippy::too_many_arguments)]
fn maybe_build_composite_emo_ref(
    emo_wav: PathBuf,
    emo_text: Option<String>,
    emo_dur: f64,
    s: &dub_core::Segment,
    sid: &str,
    fi: usize,
    cap: f64,
    ref_sr: u32,
    wd: &Path,
    is_drama3: bool,
    emo_ref_composite_on: bool,
    drama_audio_only: bool,
    anchor_pool: &crate::voice_qc::DramaAnchorPool,
    voice_qc: Option<&mut crate::voice_qc::VoiceQc>,
    stats: &mut CompositeEmoRefStats,
) -> (PathBuf, Option<String>) {
    if !emo_ref_composite_on || !is_drama3 || emo_dur <= 0.0 || emo_dur >= crate::voice_qc::COMPOSITE_EMO_REF_MAX_SECS {
        return (emo_wav, emo_text);
    }
    stats.candidates_short += 1;

    if anchor_pool.is_empty() {
        stats.skipped_other += 1;
        eprintln!("[Emo-Ref] Фраза #{fi}: пропуск композита (пул якорей пуст, emo={emo_dur:.2}с)");
        return (emo_wav, emo_text);
    }
    let Some(max_anchor_dur) = composite_emo_ref_anchor_budget(cap, emo_dur) else {
        stats.skipped_budget += 1;
        eprintln!(
            "[Emo-Ref] Фраза #{fi}: пропуск композита (нет места в капе {cap:.1}с для emo={emo_dur:.2}с)"
        );
        return (emo_wav, emo_text);
    };
    let Some(vqc) = voice_qc else {
        stats.skipped_other += 1;
        return (emo_wav, emo_text);
    };
    let emo_sig = vqc.signature_for(&emo_wav);
    match anchor_pool.best_match_for_emo_ref_with_speaker(
        &emo_sig,
        s.start,
        s.end,
        max_anchor_dur,
        s.speaker.as_deref(),
    ) {
        crate::voice_qc::AnchorMatchResult::Matched { anchor, cos } => {
            let comp_text = if drama_audio_only {
                None
            } else {
                let combined = crate::voice_qc::combine_composite_ref_text(&anchor.ref_text, emo_text.as_deref());
                if combined.is_none() {
                    stats.skipped_no_text += 1;
                    eprintln!("[Emo-Ref] Фраза #{fi}: пропуск композита (пустой ref_text при audio_only=false)");
                    return (emo_wav, emo_text);
                }
                combined
            };
            let comp_wav = wd.join(format!("emoref_comp_{sid}.wav"));
            match crate::voice_qc::build_composite_emo_ref(
                &anchor.wav_path,
                &emo_wav,
                &comp_wav,
                crate::voice_qc::COMPOSITE_EMO_REF_GAP_MS,
                ref_sr,
            ) {
                Ok(()) => {
                    stats.built += 1;
                    eprintln!(
                        "[Emo-Ref] Фраза #{fi}: композитный реф (emo={emo_dur:.2}с + anchor={:.2}с, cos={cos:.2}) -> {}",
                        anchor.dur,
                        comp_wav.display()
                    );
                    (comp_wav, comp_text)
                }
                Err(e) => {
                    stats.skipped_other += 1;
                    eprintln!("[Emo-Ref] Фраза #{fi}: сбой сборки композитного рефа ({e}) -> обычный emo-реф");
                    (emo_wav, emo_text)
                }
            }
        }
        crate::voice_qc::AnchorMatchResult::OverBudget {
            max_anchor_dur,
            min_candidate_dur,
            best_cos,
        } => {
            stats.skipped_budget += 1;
            eprintln!(
                "[Emo-Ref] Фраза #{fi}: пропуск композита (бюджет {max_anchor_dur:.2}с < мин. якорь {min_candidate_dur:.2}с, cos={best_cos:.2}, emo={emo_dur:.2}с)"
            );
            (emo_wav, emo_text)
        }
        crate::voice_qc::AnchorMatchResult::GenderOrF0 {
            emo_f0,
            anchor_f0,
            best_cos,
        } => {
            stats.skipped_gender_f0 += 1;
            eprintln!(
                "[Emo-Ref] Фраза #{fi}: пропуск композита (пол/F0: emo={emo_f0:.0}Гц vs anchor={anchor_f0:.0}Гц, cos={best_cos:.2})"
            );
            (emo_wav, emo_text)
        }
        crate::voice_qc::AnchorMatchResult::BelowThreshold { best_cos, threshold } => {
            stats.skipped_low_cos += 1;
            eprintln!(
                "[Emo-Ref] Фраза #{fi}: пропуск композита (лучший cos={best_cos:.2} < {threshold:.2}, emo={emo_dur:.2}с)"
            );
            (emo_wav, emo_text)
        }
        crate::voice_qc::AnchorMatchResult::EmptyPool | crate::voice_qc::AnchorMatchResult::NoEmbedding => {
            stats.skipped_other += 1;
            eprintln!(
                "[Emo-Ref] Фраза #{fi}: пропуск композита (нет эмбеддинга WeSpeaker или пустой пул, emo={emo_dur:.2}с)"
            );
            (emo_wav, emo_text)
        }
    }
}

/// Извлечение чистых пословных границ (или границ сегмента) и синхронизированного текста.
/// Поддерживает как сегменты со словным потоком Whisper `s.extra["words"]`, так и ручные/импортированные
/// фразы без слов. При короткой длительности (< 1.0с) адаптивно расширяет границы в свободную тишину
/// (учитывая соседей) до ~1.0-1.1с.
/// Возвращает (clean_start, clean_end, Option<synced_ref_text>).
pub fn smart_word_bounds(
    s: &dub_core::Segment,
    cap: f64,
    segs: &[(usize, &dub_core::Segment)],
    key: &str,
) -> Option<(f64, f64, Option<String>)> {
    let maybe_words = s.extra.get("words").and_then(|v| v.as_array()).filter(|w| !w.is_empty());

    let (mut ws, mut we, has_words) = if let Some(words) = maybe_words {
        let first_start = words.first().and_then(|w| w.get("start")).and_then(|v| v.as_f64())?;
        let last_end = words.last().and_then(|w| w.get("end")).and_then(|v| v.as_f64())?;
        if last_end <= first_start || first_start < 0.0 {
            return None;
        }
        // Защитные акустические поля: -20 мс на атаку, +30 мс на затухание
        let start = (first_start - 0.020).max(s.start).max(0.0);
        let end = (last_end + 0.030).min(s.end);
        (start, end, true)
    } else {
        // Нет слов (ручная фраза, импорт .srt/.ass, правка таймингов) -> берем физические границы сегмента
        let start = s.start.max(0.0);
        let end = s.end;
        if end <= start {
            return None;
        }
        (start, end, false)
    };

    let mut dur = we - ws;
    if dur <= 0.0 {
        return None;
    }

    // Проверяем, не перекрывается ли УЖЕ начальный диапазон с другим спикером
    // (с нормализацией ключа спикера; `segs` обязан содержать полный список `proj.segments`).
    let norm_key = crate::ref_builder::normalize_speaker_key(Some(key));
    let initial_conflict = segs.iter().any(|(_, o)| {
        o.id != s.id
            && crate::ref_builder::normalize_speaker_key(o.speaker.as_deref()) != norm_key
            && o.start < we
            && o.end > ws
    });
    if initial_conflict {
        return None;
    }

    // Ищем границы доступного свободного пространства слева и справа среди ВСЕХ соседних реплик
    // (включая реплики того же спикера, чтобы не захватить соседнюю фразу без обновления ref_text).
    let mut left_limit = 0.0f64;
    let mut right_limit = f64::MAX;
    for (_, o) in segs {
        if o.id == s.id {
            continue;
        }
        if o.start < ws && o.end > ws {
            left_limit = ws;
        } else if o.end <= ws && o.end > left_limit {
            left_limit = o.end;
        }
        if o.start < we && o.end > we {
            right_limit = we;
        } else if o.start >= we && o.start < right_limit {
            right_limit = o.start;
        }
    }

    // Контекстный охват коротких фраз (< 1.0с): адаптивно расширяем границы наружу в тишину
    // оригинальной дорожки до 1.0-1.1с, не задевая никакие соседние реплики.
    if dur < 1.0 {
        let needed = 1.0 - dur;

        let max_left_pad = (ws - left_limit).max(0.0);
        let max_right_pad = (right_limit - we).max(0.0);

        let half = needed * 0.5;
        let mut pad_l = half.min(max_left_pad);
        let mut pad_r = half.min(max_right_pad);

        // Если с одной стороны места не хватает (например, начало файла или близко соседняя реплика),
        // компенсируем недостающее расширение за счет противоположной свободной стороны:
        if pad_l < half {
            let deficit = half - pad_l;
            pad_r = (pad_r + deficit).min(max_right_pad);
        } else if pad_r < half {
            let deficit = half - pad_r;
            pad_l = (pad_l + deficit).min(max_left_pad);
        }

        ws = (ws - pad_l).max(0.0);
        we += pad_r;
        dur = we - ws;
    }

    // Если даже после попытки расширения отрезок < 0.5с -> слишком коротко для Higgs (риск дефекта)
    if dur < 0.5 {
        return None;
    }

    let trim_end = we.min(ws + cap);
    let capped = we > ws + cap + 0.05;

    // Синхронизация текста: если аудио обрезано по капу ref_secs и есть слова,
    // отбираем только слова, реально уложившиеся в отрезанный кусок звука trim_end.
    let text = if capped && has_words {
        sync_words_text_until(s, trim_end)
    } else {
        let t = s.src_text.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    };

    Some((ws, trim_end, text))
}

/// Динамический размах фразы (дБ, peak↔trough покадрового RMS 25мс) — скалярный «скор чистоты» для
/// выбора наименее плохой попытки, когда ВСЕ ретраи с артефактом: речь ~53дБ, гул 3-11дБ (та же
/// эмпирика, что у гул-ветки synth_defect). Невалидный/короткий клип -> 0.0 (хуже всех).
fn hum_range_db(samples: &[f32], sr: i32) -> f64 {
    if sr <= 0 {
        return 0.0;
    }
    let sr = sr as usize;
    let w = sr / 40;
    if w == 0 || samples.len() < w * 4 {
        return 0.0;
    }
    let frames = samples.len() / w;
    let mut rms: Vec<f64> = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0.0f64;
        for i in 0..w {
            let v = samples[f * w + i] as f64;
            acc += v * v;
        }
        rms.push((acc / w as f64).sqrt());
    }
    let peak = rms.iter().cloned().fold(0.0f64, f64::max);
    let trough = rms.iter().cloned().filter(|&r| r > 1e-9).fold(peak, f64::min);
    20.0 * (peak / trough.max(1e-9)).log10()
}

/// Загрузить локальный TTS (Higgs DLL/server или Drama 3) и его audiocpp-сервер.
/// Вынесено из build_dub, чтобы можно было перезагрузить TTS после выгрузки VRAM перед GPU-ASR QC.
fn load_tts_runtime(
    paths: &RenderPaths,
    dirty_count: usize,
    cloud_tts_on: bool,
    progress: &Progress,
) -> Result<(Option<Arc<TtsEngine>>, Option<Arc<Mutex<AudiocppServer>>>), String> {
    let is_audiocpp_tts = paths.tts_engine == "higgs"
        && paths.higgs_execution == "server"
        && paths.higgs_quant != "q6_k"
        && paths.higgs_quant != "q4_k_m";

    let mut audiocpp_srv: Option<Arc<Mutex<AudiocppServer>>> = None;
    let engine: Option<Arc<TtsEngine>> = if dirty_count == 0 {
        None
    } else if cloud_tts_on {
        emit(progress, "tts", "TTS через облако (OpenRouter) — локальные движки не загружаем");
        None
    } else {
        // Гарантированно глушим зависшие процессы локальной LLM перед стартом локального TTS
        dub_llm::LlamaServer::kill_zombie_processes(&std::path::PathBuf::from("llama-server.exe"));

        if is_audiocpp_tts {
            let engine_name = "Higgs Audio v3";
            emit(progress, "tts", "Higgs Audio v3 TTS: инициализация аудио-сервера audio.cpp...");
            *paths.tts_cache.lock().unwrap() = None;

            let model_path = crate::models::resolve_higgs_gguf_path(&paths.higgs_model_root, &paths.higgs_quant)
                .ok_or_else(|| {
                    format!(
                        "Модель Higgs Audio v3 ({}) не найдена в {}",
                        paths.higgs_quant,
                        paths.higgs_model_root.display()
                    )
                })?;
            let model_family = "higgs_audio_tts".to_string();
            let model_id = "higgs_audio_tts".to_string();

            let audiocpp_bin = if paths.audiocpp_bin.is_file() {
                paths.audiocpp_bin.clone()
            } else {
                let tools_audiocpp = paths.audiocpp_bin.parent().unwrap_or(&paths.models_root);
                audiocpp::resolve_audiocpp_bin(tools_audiocpp)
            };

            let mut opts = AudiocppServerOpts::new(&audiocpp_bin, &model_path);
            opts.model_family = model_family;
            opts.model_id = model_id;
            opts.backend = paths.higgs_backend.clone();
            opts.device = paths.higgs_device;
            opts.threads = paths.higgs_threads;
            opts.ready_timeout_secs = 60;

            let global = crate::global_audiocpp_server();
            let mut guard = global.lock().unwrap();

            let srv_handle = if let Some(ref existing_arc) = *guard {
                let mut existing = existing_arc.lock().unwrap();
                if existing.can_reuse(&opts) {
                    emit(progress, "tts", &format!("{engine_name} TTS: переиспользование активного сервера audio.cpp..."));
                    existing_arc.clone()
                } else {
                    emit(progress, "tts", &format!("{engine_name} TTS: смена модели или параметров, перезапуск аудио-сервера..."));
                    existing.stop();
                    drop(existing);
                    *guard = None;

                    emit(progress, "tts", &format!("{engine_name} TTS: запуск audiocpp_server с моделью {}...", model_path.file_name().unwrap_or_default().to_string_lossy()));
                    let srv = AudiocppServer::start(opts)
                        .map_err(|e| format!("Сбой запуска audiocpp_server: {e}"))?;
                    let arc = Arc::new(Mutex::new(srv));
                    *guard = Some(arc.clone());
                    arc
                }
            } else {
                emit(progress, "tts", &format!("{engine_name} TTS: запуск audiocpp_server с моделью {}...", model_path.file_name().unwrap_or_default().to_string_lossy()));
                let srv = AudiocppServer::start(opts)
                    .map_err(|e| format!("Сбой запуска audiocpp_server: {e}"))?;
                let arc = Arc::new(Mutex::new(srv));
                *guard = Some(arc.clone());
                arc
            };

            audiocpp_srv = Some(srv_handle);
            None
        } else if paths.tts_engine == "drama3" {
            // При переходе на Drama 3 останавливаем активный audiocpp_server
            let global = crate::global_audiocpp_server();
            if let Ok(mut guard) = global.lock() {
                if let Some(srv_arc) = guard.take() {
                    if let Ok(mut srv) = srv_arc.lock() {
                        srv.stop();
                    }
                }
            }
            let key = EngineKey {
                dll: crate::models::drama_dll(&paths.models_root),
                model_root: paths.models_root.join("drama3"),
                backend: "cuda".to_string(),
                device: paths.higgs_device,
                threads: paths.higgs_threads,
                quant: "drama3".to_string(),
            };
            let mut cache = paths.tts_cache.lock().unwrap();
            if let Some((ref cached_key, ref eng)) = *cache {
                if cached_key == &key {
                    emit(progress, "tts", "Drama 3 TTS: используем уже загруженную модель из кэша");
                    Some(eng.clone())
                } else {
                    emit(progress, "tts", "Drama 3 TTS: параметры изменились, выгружаем старую модель...");
                    *cache = None;
                    emit(progress, "tts", "Drama 3 TTS: загружаем модель в память/VRAM...");
                    let e = Arc::new(TtsEngine::Drama(load_drama(paths)?));
                    *cache = Some((key, e.clone()));
                    Some(e)
                }
            } else {
                emit(progress, "tts", "Drama 3 TTS: загружаем модель в память/VRAM...");
                let e = Arc::new(TtsEngine::Drama(load_drama(paths)?));
                *cache = Some((key, e.clone()));
                Some(e)
            }
        } else {
            // При переходе на Higgs DLL останавливаем активный audiocpp_server
            let global = crate::global_audiocpp_server();
            if let Ok(mut guard) = global.lock() {
                if let Some(srv_arc) = guard.take() {
                    if let Ok(mut srv) = srv_arc.lock() {
                        srv.stop();
                    }
                }
            }
            if paths.tts_engine == "higgs" && paths.higgs_execution == "server" && (paths.higgs_quant == "q6_k" || paths.higgs_quant == "q4_k_m") {
                emit(progress, "tts", &format!("Higgs {}: кванты Q4/Q6 поддерживаются только через DLL (переключение на audiocpp_engine.dll)...", paths.higgs_quant));
            }
            let key = EngineKey {
                dll: paths.higgs_dll.clone(),
                model_root: paths.higgs_model_root.clone(),
                backend: paths.higgs_backend.clone(),
                device: paths.higgs_device,
                threads: paths.higgs_threads,
                quant: paths.higgs_quant.clone(),
            };
            let mut cache = paths.tts_cache.lock().unwrap();
            if let Some((ref cached_key, ref eng)) = *cache {
                if cached_key == &key {
                    emit(progress, "tts", "Higgs TTS: используем уже загруженную модель из кэша");
                    Some(eng.clone())
                } else {
                    emit(progress, "tts", "Higgs TTS: параметры изменились, выгружаем старую модель...");
                    *cache = None; // выгружаем старую
                    let e = AudiocppEngine::load(&paths.higgs_dll).map_err(|e| format!("загрузка Higgs DLL: {e}"))?;
                    emit(progress, "tts", "Higgs TTS: загружаем новую модель...");
                    e.load_model(
                        &paths.higgs_model_root,
                        &paths.higgs_backend,
                        paths.higgs_device,
                        paths.higgs_threads,
                        Some(paths.higgs_quant.as_str()),
                    )
                    .map_err(|e| format!("Higgs load_model: {e}"))?;
                    let e_arc = Arc::new(TtsEngine::Higgs(e));
                    *cache = Some((key, e_arc.clone()));
                    Some(e_arc)
                }
            } else {
                emit(progress, "tts", "Higgs TTS: загружаем модель в память/VRAM...");
                let e = AudiocppEngine::load(&paths.higgs_dll).map_err(|e| format!("загрузка Higgs DLL: {e}"))?;
                e.load_model(
                    &paths.higgs_model_root,
                    &paths.higgs_backend,
                    paths.higgs_device,
                    paths.higgs_threads,
                    Some(paths.higgs_quant.as_str()),
                )
                .map_err(|e| format!("Higgs load_model: {e}"))?;
                let e_arc = Arc::new(TtsEngine::Higgs(e));
                *cache = Some((key, e_arc.clone()));
                Some(e_arc)
            }
        }
    };
    Ok((engine, audiocpp_srv))
}

/// Выгрузить TTS из VRAM/RAM (локальный Arc, кэш и глобальный audiocpp-сервер) перед GPU-ASR.
fn unload_tts_runtime(
    engine: &mut Option<Arc<TtsEngine>>,
    audiocpp_srv: &mut Option<Arc<Mutex<AudiocppServer>>>,
    tts_cache: &Arc<Mutex<Option<(EngineKey, Arc<TtsEngine>)>>>,
) -> bool {
    let had_any = engine.is_some() || audiocpp_srv.is_some() || tts_cache.lock().map(|c| c.is_some()).unwrap_or(false);
    *engine = None;
    *audiocpp_srv = None;
    if let Ok(mut cache) = tts_cache.lock() {
        *cache = None;
    }
    if had_any {
        eprintln!("[memory] Выгружаем TTS из VRAM/RAM перед GPU-ASR (QC)");
    }
    crate::evict_tts_cache();
    had_any
}

/// Дождаться реального освобождения VRAM после выгрузки TTS: опрашиваем NVML, пока свободная память
/// не стабилизируется (дольше фиксированного sleep в evict_tts_cache). NVML недоступен -> пауза 1.5с.
fn wait_for_vram_release(progress: &Progress, timeout: Duration, tts_was_loaded: bool) {
    if !tts_was_loaded {
        std::thread::sleep(Duration::from_millis(400));
        return;
    }
    let (_, total) = match crate::hw::vram_info() {
        Some(v) => v,
        None => {
            eprintln!("[memory] NVML недоступен — ждём 1.5с после выгрузки TTS");
            std::thread::sleep(Duration::from_millis(1500));
            return;
        }
    };
    let start = std::time::Instant::now();
    let mut first_free: Option<u64> = None;
    let mut last_free: Option<u64> = None;
    let mut stable = 0usize;
    let mut announced = false;
    let mut last_logged_free: Option<u64> = None;
    loop {
        let free = crate::hw::vram_info().map(|(f, _)| f).unwrap_or(0);
        let free_mb = free as f64 / 1_048_576.0;
        let total_mb = total as f64 / 1_048_576.0;
        let baseline = *first_free.get_or_insert(free);
        if !announced {
            emit(progress, "tts", &format!("ожидание освобождения VRAM: свободно {free_mb:.0}/{total_mb:.0} МБ"));
            announced = true;
            last_logged_free = Some(free);
        } else if last_logged_free.map_or(true, |f| f.abs_diff(free) >= 256 * 1024 * 1024) {
            eprintln!("[memory] ожидание VRAM: свободно {free_mb:.0}/{total_mb:.0} МБ");
            last_logged_free = Some(free);
        }
        if last_free == Some(free) {
            stable += 1;
        } else {
            stable = 0;
        }
        last_free = Some(free);
        let elapsed = start.elapsed();
        // После явного роста свободной VRAM хватает короткой стабильности; без роста ждём дольше.
        let grown = free > baseline.saturating_add(256 * 1024 * 1024);
        let stable_needed = if grown { 3 } else { 6 };
        if elapsed >= Duration::from_millis(1000) && stable >= stable_needed {
            emit(progress, "tts", &format!("VRAM освобождена: свободно {free_mb:.0}/{total_mb:.0} МБ"));
            return;
        }
        if elapsed >= timeout {
            emit(progress, "tts", &format!(
                "⚠ VRAM не стабилизировалась за {:.0}с (свободно {free_mb:.0}/{total_mb:.0} МБ) — пробуем GPU-ASR",
                timeout.as_secs_f64()
            ));
            return;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Нужно ли обрабатывать сегмент в цикле build_dub.
/// В быстром режиме (`synth_only`) берём только dirty/невалидные не-keep сегменты; в полном — все.
fn should_process_segment(synth_only: bool, is_keep: bool, need_synth: bool) -> bool {
    if synth_only {
        !is_keep && need_synth
    } else {
        true
    }
}

/// Полный аудио-конвейер дубляжа -> путь к new_audio. Порт _build_dub/_regen_dub (TTS+fit+timeline+mix).
fn build_dub(
    proj: &Project,
    paths: &RenderPaths,
    total: f64,
    keep_music: bool,
    voiceover: bool,
    regen_dub: bool,
    synth_only: bool,
    progress: &Progress,
) -> Result<PathBuf, String> {
    let wd = &paths.work_dir;
    // Сегменты с непустым tgt (как в питоне: только строки с текстом синтезируются). Несём индекс в
    // ПОЛНОМ списке proj.segments (для id/логов/кэша); границы слотов считаются по плану укладки
    // `plan_segment_slots` по реально выводимым сегментам (скрытые/пустые не блокируют слот).
    // Порт project.write_artifacts: HIDDEN строки исключаются целиком (нет ни дубляжа, ни субтитра);
    // keep_original — остаются (сплайсим оригинал, без TTS), даже если tgt непустой.
    let seg_hidden = |s: &dub_core::Segment| s.extra.get("hidden").and_then(|v| v.as_bool()).unwrap_or(false);
    let seg_keep = |s: &dub_core::Segment| s.extra.get("keep_original").and_then(|v| v.as_bool()).unwrap_or(false);
    let segs: Vec<(usize, &dub_core::Segment)> = proj
        .segments
        .iter()
        .enumerate()
        .filter(|(_, s)| !seg_hidden(s) && (seg_keep(s) || !s.tgt_text.trim().is_empty()))
        .collect();
    if segs.is_empty() {
        emit(progress, "tts", "нет строк с переводом -> тишина, оригинальная дорожка");
        return Ok(paths.input.clone());
    }

    // 1) extract 44.1k stereo.
    emit(progress, "extract_audio", "извлечение аудио (ffmpeg 44.1k stereo)");
    let audio_hq = wd.join("audio_hq.wav");
    media::extract_audio(&paths.input, &audio_hq, 44100, 2)?;

    // 2) сепарация (vocals/instrumental) через dub-sep
    //    Даже если keep_music=false или voiceover=true (нам не нужен инструментал для финального микса),
    //    сепарация всё равно НУЖНА для клонирования голоса, чтобы референсы были без музыки.
    let stems = wd.join("stems");
    let cached_voc = stems.join("vocals.wav");
    let cached_inst = stems.join("instrumental.wav");

    let want_inst = keep_music && !voiceover;
    let needs_clean_vocals = true; // ВСЕГДА пытаемся получить чистый вокал для референса (TTS/клонирование работает лучше)
    let mut did_sep = false;

    if want_inst || needs_clean_vocals {
        if cached_voc.is_file() && cached_inst.is_file() {
            emit(progress, "separate", "сепарация из кэша (stems уже посчитаны)");
            did_sep = true;
        } else if paths.bsroformer_cli.is_file() && paths.bsroformer_model.is_file() {
            emit(progress, "separate", "сепарация (Mel-Band Roformer voc_fv6)");
            let sep_mode = crate::models::sep_mode(&paths.models_root);
            match dub_sep::separate_with_mode(&audio_hq, &stems, &paths.bsroformer_cli, &paths.bsroformer_model, sep_mode) {
                Ok(_) => did_sep = true,
                Err(e) => emit(progress, "separate", &format!("ошибка сепарации: {e} -> без чистого вокала")),
            }
        } else if want_inst {
            emit(progress, "separate", "движок сепарации не найден -> без фона (keep_music off)");
        }
    }

    let instrumental = if want_inst && did_sep {
        Some(cached_inst.clone())
    } else {
        None
    };
    let vocals = if did_sep {
        cached_voc.clone()
    } else {
        audio_hq.clone()
    };

    // ref_vocals16 -> mono 16k (Higgs / ASR / WeSpeaker). Для Drama 3 дополнительно держим 44.1 кГц моно,
    // чтобы не резать спектр кодека DAC выше 8 кГц.
    let is_drama3 = paths.tts_engine == "drama3";
    let ref_sr: u32 = if is_drama3 { 44_100 } else { 16_000 };
    let vocals16 = wd.join("ref_vocals16.wav");
    let clean16 = wd.join("vocals16_clean.wav"); // from analyze.rs

    if cached_voc.is_file() {
        media::to_16k_mono(&cached_voc, &vocals16)?;
    } else if clean16.is_file() {
        std::fs::copy(&clean16, &vocals16).map_err(|e| e.to_string())?;
    } else {
        media::to_16k_mono(&vocals, &vocals16)?;
    }

    let vocals_ref = if is_drama3 {
        let v44 = wd.join("ref_vocals44.wav");
        if !v44.is_file() {
            media::to_mono_sr(&vocals, &v44, 44_100)?;
        }
        v44
    } else {
        vocals16.clone()
    };

    // 3) Подсчёт сегментов к синтезу. Кэш: seg_XXX.wav; если все сегменты уже в кэше и не dirty
    // (например, при экспорте готового проекта или пересведении) — мы ПОЛНОСТЬЮ пропускаем
    // долгий поиск референсов, ASR-проверки и тяжелую загрузку Higgs в VRAM!
    let dirty_count = segs
        .iter()
        .filter(|&(_, s)| {
            if seg_keep(s) || s.tgt_text.trim().is_empty() {
                return false;
            }
            let sid = crate::segment_cache::audio_key(s);
            let raw = wd.join(format!("seg_{sid}.wav"));
            let cur_ckpt = crate::segment_cache::compute_ckpt(s, &paths.tts_engine);
            let is_valid = raw.is_file() && !s.dirty && s.ckpt.as_deref() == Some(&cur_ckpt);
            (regen_dub && s.dirty) || !is_valid
        })
        .count();

    if dirty_count == 0 {
        emit(progress, "tts", &format!("синтез не требуется: все {} сегментов уже готовы (кэш)", segs.len()));
        if synth_only {
            // Быстрый режим: нечего синтезировать — не грузим TTS/референсы и не идём по всему циклу.
            return Ok(wd.clone());
        }
    } else {
        emit(progress, "tts", &format!("синтез {dirty_count} из {} сегментов", segs.len()));
    }

    // клон-референс. voice.mode="voice" -> реф из пака/записи (voices/<name>.wav|mp3) НА КАЖДОГО спикера.
    // voice.mode="autocast" -> строгий поиск в voices/cast/<speaker>.wav|mp3, иначе клон оригинала.
    // Имя — CSV; позиция = отсортированный спикер (как во фронте: speaker ?? "0", лексикографически),
    // пустой слот берёт первое непустое имя. Иначе (clone) — длиннейшая реплика спикера из вокала.
    // Слот "-" (CLONE_SLOT, авто-распределение #114) — этот спикер остаётся на КЛОНИРОВАНИИ: пак-реф
    // не строим, его identity-реф добавляется ниже из вокала (spk_refs). Существующие CSV без "-"
    // ведут себя как раньше.
    let smart_ref_on = crate::models::smart_ref_trim_enabled(&paths.models_root);
    let cloud_tts_on = crate::models::openrouter_stage_on(&paths.models_root, "tts");
    let qc_voice_on = crate::models::qc_voice_enabled(&paths.models_root);
    let qc_voice_timbre_on = qc_voice_on && crate::models::qc_voice_timbre_enabled(&paths.models_root);
    let pack_source_sig = |src: &Path| -> String {
        let meta = std::fs::metadata(src).ok();
        let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let mtime = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!(
            "{}|{len}|{mtime}|{:.2}|{ref_sr}|{smart_ref_on}",
            src.file_name().and_then(|n| n.to_str()).unwrap_or(""),
            paths.ref_secs
        )
    };
    let mut clone_slot_spks: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut pack_sigs: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let cast_dir = paths.voices_dir.join("cast");
    let pack_refs: std::collections::BTreeMap<String, PathBuf> = if dirty_count > 0 && proj.audio.voice.mode == "autocast" {
        // Режим «Авто-кастинг»: строгий поиск файлов голосов в voices/cast/<speaker>.wav|mp3
        let mut map = std::collections::BTreeMap::new();
        let mut cast_files: std::collections::HashMap<String, PathBuf> = std::collections::HashMap::new();
        if let Ok(rd) = std::fs::read_dir(&cast_dir) {
            for e in rd.flatten() {
                let p = e.path();
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
                if ext == "wav" || ext == "mp3" {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        cast_files.insert(stem.trim().to_lowercase(), p);
                    }
                }
            }
        }
        let sorted: Vec<String> = proj
            .segments
            .iter()
            .map(|s| s.speaker.clone().unwrap_or_else(|| "0".to_string()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        for (i, spk) in sorted.iter().enumerate() {
            let key = spk.trim().to_lowercase();
            if let Some(src) = cast_files.get(&key) {
                let out = wd.join(format!("ref_cast_{i}.wav"));
                let sig = pack_source_sig(src);
                let trimmed = if smart_ref_on {
                    let ref_cfg = crate::ref_builder::RefPlanConfig::from_ref_secs(paths.ref_secs);
                    media::trim_smart_ref_sr_with_min(src, &out, 0.0, paths.ref_secs, ref_cfg.ideal_lo, ref_sr).is_ok()
                } else {
                    media::trim(src, &out, 0.0, paths.ref_secs, ref_sr).is_ok()
                };
                if trimmed && out.is_file() {
                    if smart_ref_on {
                        let _ = media::clean_and_align_reference_wav_sr(&out, ref_sr);
                    } else if !is_drama3 {
                        let _ = media::align_wav_to_codec_frames(&out);
                    }
                    let meta_path = out.with_extension("meta");
                    if std::fs::read_to_string(&meta_path).ok().as_deref() != Some(sig.as_str()) {
                        let _ = std::fs::remove_file(out.with_extension("txt"));
                        let _ = std::fs::write(&meta_path, &sig);
                    }
                    pack_sigs.insert(spk.clone(), sig);
                    map.insert(spk.clone(), out);
                } else {
                    clone_slot_spks.insert(spk.clone());
                }
            } else {
                clone_slot_spks.insert(spk.clone()); // Не найден в voices/cast/ -> клон оригинала
            }
        }
        map
    } else if dirty_count > 0 && proj.audio.voice.mode == "voice" {
        // Явная карта speaker_id -> Pack{voice} | Clone (старый CSV мигрируется effective_assignments).
        let assigns = crate::voice_assign::effective_assignments(proj);
        let sorted = crate::voice_assign::sorted_speakers(proj);
        let mut map = std::collections::BTreeMap::new();
        for (i, spk) in sorted.iter().enumerate() {
            match assigns.get(spk) {
                Some(dub_core::VoiceAssignment::Pack { voice }) => {
                    let src = crate::voice_library::find_voice_file(&paths.voices_dir, voice);
                    let Some(src) = src else { continue };
                    let out = wd.join(format!("ref_pack_{i}.wav"));
                    let sig = pack_source_sig(&src);
                    // реф КАПИТСЯ до paths.ref_secs (дефолт 12с; на слабой RAM юзер уменьшает в настройках —
                    // длинный реф раздувает prefill-граф Higgs -> OOM на 32ГБ).
                    let trimmed = if smart_ref_on {
                        let ref_cfg = crate::ref_builder::RefPlanConfig::from_ref_secs(paths.ref_secs);
                        media::trim_smart_ref_sr_with_min(&src, &out, 0.0, paths.ref_secs, ref_cfg.ideal_lo, ref_sr).is_ok()
                    } else {
                        media::trim(&src, &out, 0.0, paths.ref_secs, ref_sr).is_ok()
                    };
                    if trimmed && out.is_file() {
                        if smart_ref_on {
                            let _ = media::clean_and_align_reference_wav_sr(&out, ref_sr);
                        } else if !is_drama3 {
                            let _ = media::align_wav_to_codec_frames(&out);
                        }
                        let meta_path = out.with_extension("meta");
                        if std::fs::read_to_string(&meta_path).ok().as_deref() != Some(sig.as_str()) {
                            let _ = std::fs::remove_file(out.with_extension("txt"));
                            let _ = std::fs::write(&meta_path, &sig);
                        }
                        pack_sigs.insert(spk.clone(), sig);
                        map.insert(spk.clone(), out);
                    } else {
                        clone_slot_spks.insert(spk.clone());
                    }
                }
                _ => {
                    // Явный клон (или новый спикер без назначения) — identity-реф из вокала ниже.
                    clone_slot_spks.insert(spk.clone());
                }
            }
        }
        map
    } else {
        std::collections::BTreeMap::new()
    };
    let use_pack = !pack_refs.is_empty();
    let emo_ref_on = crate::models::emo_ref_enabled(&paths.models_root);
    let emo_ref_clean = emo_ref_on && crate::models::emo_ref_clean_enabled(&paths.models_root);
    let emo_ref_composite_on = is_drama3
        && emo_ref_on
        && !use_pack
        && crate::models::emo_ref_composite_enabled(&paths.models_root);
    let emo_enabled = emo_ref_on;
    // Полный список сегментов проекта (включая hidden и пустые tgt_text) — нужен для честной
    // проверки оверлапов в vocals_ref, т.к. голос скрытых/непереведённых реплик остаётся в дорожке.
    let all_segs_refs: Vec<(usize, &dub_core::Segment)> = proj.segments.iter().enumerate().collect();
    // ref_texts: расшифровка реф-клипа НА СПИКЕРА (Higgs клонирует качественнее с ref_text).
    // Определяем сегменты, которым РЕАЛЬНО требуется клон-референс из оригинального вокала:
    let segs_needing_vocal_clone: Vec<(usize, &dub_core::Segment)> = segs
        .iter()
        .filter(|(_, s)| {
            if s.voice.as_ref().is_some_and(|v| !v.trim().is_empty()) {
                return false;
            }
            let spk = s.speaker.as_deref().unwrap_or("0");
            !pack_refs.contains_key(spk)
        })
        .cloned()
        .collect();

    let mut voice_qc: Option<crate::voice_qc::VoiceQc> = None;
    let (spk_refs, mut ref_texts, alt_refs) = if dirty_count == 0 || segs_needing_vocal_clone.is_empty() {
        (std::collections::BTreeMap::new(), std::collections::BTreeMap::new(), std::collections::BTreeMap::new())
    } else {
        let needed_speakers: Vec<String> = segs_needing_vocal_clone
            .iter()
            .map(|(_, s)| crate::ref_builder::normalize_speaker_key(s.speaker.as_deref()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();

        let ((mut cached_refs, mut cached_texts, mut cached_alts), missing_speakers) =
            crate::ref_builder::load_cached_speaker_refs_verified(
                wd,
                &needed_speakers,
                &proj.segments,
                paths.ref_secs,
                ref_sr,
                smart_ref_on,
            );

        if missing_speakers.is_empty() {
            emit(progress, "tts", "Референсы голосов спикеров загружены из кэша (ASR-сверка пропущена)");
            (cached_refs, cached_texts, cached_alts)
        } else {
            // Загружаем WeSpeaker заранее (если ещё не загружен), чтобы переиспользовать его и в сборке рефов, и в Voice QC.
            if !cloud_tts_on && voice_qc.is_none() {
                let mut qc = crate::voice_qc::VoiceQc::load(&paths.models_root);
                qc.set_check_timbre(qc_voice_timbre_on);
                voice_qc = Some(qc);
            }
            sync_asr_backend_env(&paths.models_root);
            let mut asr = crate::models::build_engine(&paths.asr);
            // Передаём полный список proj.segments, чтобы проверка оверлапов и добор фраз видели ВСЕХ спикеров!
            let (new_refs, new_texts, new_alts) = crate::ref_builder::build_speaker_refs(
                &missing_speakers,
                &proj.segments,
                &vocals_ref,
                ref_sr,
                wd,
                paths.ref_secs,
                smart_ref_on,
                asr.as_mut(),
                voice_qc.as_mut(),
                progress,
            )?;
            for (k, v) in new_refs {
                cached_refs.insert(k, v);
            }
            for (k, v) in new_texts {
                cached_texts.insert(k, v);
            }
            for (k, v) in new_alts {
                cached_alts.insert(k, v);
            }
            (cached_refs, cached_texts, cached_alts)
        }
    };
    if dirty_count > 0 && use_pack {
        let mut needs_asr = false;
        for (spk, refp) in &pack_refs {
            let norm_key = crate::ref_builder::normalize_speaker_key(Some(spk));
            if ref_texts.contains_key(spk) || ref_texts.contains_key(&norm_key) {
                continue;
            }
            let txt_path = refp.with_extension("txt");
            let meta_ok = pack_sigs
                .get(spk)
                .map(|sig| std::fs::read_to_string(refp.with_extension("meta")).ok().as_deref() == Some(sig.as_str()))
                .unwrap_or(false);
            if meta_ok {
                if let Ok(cached) = std::fs::read_to_string(&txt_path) {
                    let t = cached.trim();
                    if !t.is_empty() {
                        ref_texts.insert(spk.clone(), t.to_string());
                        continue;
                    }
                }
            }
            needs_asr = true;
            break;
        }
        if needs_asr {
            // Реф-транскрипция выбранным движком (Parakeet/Whisper), а НЕ захардкоженным Parakeet — иначе у
            // Whisper-only юзера (без Parakeet-модели) ref_text молча не считался бы. build_engine сам решает.
            sync_asr_backend_env(&paths.models_root);
            let mut asr = crate::models::build_engine(&paths.asr);
            fill_ref_texts(asr.as_mut(), &pack_refs, &mut ref_texts);
        }
    }
    let first_ref = pack_refs
        .values()
        .next()
        .cloned()
        .or_else(|| spk_refs.values().next().cloned())
        .unwrap_or_else(|| wd.join("ref.wav"));
    let ref_of = |s: &dub_core::Segment| -> PathBuf {
        let key = s.speaker.as_deref().unwrap_or("0");
        let norm_key = crate::ref_builder::normalize_speaker_key(s.speaker.as_deref());
        if use_pack {
            // клон-слот (#114 / явный клон): спикер вне pack_refs берёт свой identity-реф из вокала.
            if let Some(p) = pack_refs.get(key) {
                return p.clone();
            }
            if let Some(p) = spk_refs.get(&norm_key) {
                return p.clone();
            }
            // Для клона нельзя молча подставлять pack-голос другого спикера: откат на оригинальный вокал.
            if clone_slot_spks.contains(key) || clone_slot_spks.contains(&norm_key) {
                return vocals_ref.clone();
            }
            return first_ref.clone();
        }
        spk_refs
            .get(&norm_key)
            .cloned()
            .unwrap_or_else(|| first_ref.clone())
    };
    let reftext_of = |s: &dub_core::Segment| -> Option<String> {
        let key = s.speaker.as_deref().unwrap_or("0");
        let norm_key = crate::ref_builder::normalize_speaker_key(s.speaker.as_deref());
        if let Some(t) = ref_texts.get(key).or_else(|| ref_texts.get(&norm_key)) {
            return Some(t.clone());
        }
        // у спикера есть СВОЁ реф-аудио, но текста нет -> None (чужой текст к чужому аудио хуже, чем без
        // текста). Спикер без своего аудио (fit -> first_ref) берёт текст первого спикера (совпадает с ним).
        let has_own = if use_pack {
            pack_refs.contains_key(key) || spk_refs.contains_key(&norm_key) // клон-слот "-" тоже «своё» аудио
        } else {
            spk_refs.contains_key(&norm_key)
        };
        if has_own {
            None
        } else {
            ref_texts.values().next().cloned()
        }
    };

    // Per-segment ЭМОЦ-реф (BORROWINGS #2 «локальный эмоц-реф» / идея «скользящее окно для голоса»):
    // клон наследует крик/шёпот/плач оригинала В ЭТОТ момент, если реф взять из САМОГО сегмента, а не из
    // одного ровного identity-клипа на весь фильм. Гейт: (1) clone-режим (пак — фикс-голос юзера, эмоцию
    // источника не переносим); (2) реплика ЧИСТАЯ (нет оверлапа чужого спикера -> в реф не попадёт чужой
    // голос); (3) длина ≥1.0с (или ≥0.5с в smart word-trim). Иначе -> стабильный identity-реф спикера (ref_of).
    let emo_ref_of = |s: &dub_core::Segment, sid: &str| -> Option<(PathBuf, Option<String>, f64)> {
        if !emo_enabled || dirty_count == 0 {
            return None;
        }
        let key = s.speaker.as_deref().unwrap_or("0");
        if use_pack && !clone_slot_spks.contains(key) {
            return None; // пак — фикс-голос юзера, эмоцию источника не переносим; клон-слоты — можно
        }
        if !seg_is_clean(s, key, &all_segs_refs) {
            return None; // оверлап чужого спикера -> не чистый эмоц-реф
        }
        let cap = paths.ref_secs.min(REF_IDEAL_HI).max(1.0);

        let (raw_start, raw_end, ref_text) = if emo_ref_clean {
            if let Some((ws, we, txt)) = smart_word_bounds(s, cap, &all_segs_refs, key) {
                let orig_dur = (s.end - s.start).max(0.0);
                let new_dur = we - ws;
                if new_dur > orig_dur + 0.02 {
                    eprintln!(
                        "[Emo-Ref] {sid}: адаптивное расширение с {:.2}с до {:.2}с [{:.2}..{:.2}]",
                        orig_dur, new_dur, ws, we
                    );
                }
                (ws, we, txt)
            } else {
                eprintln!(
                    "[Emo-Ref] {sid}: откат на identity-реф (коллизия со спикерами или длина < 0.5с)",
                );
                return None;
            }
        } else {
            // Базовый режим (emo_ref_clean=0): 1:1 оригинальное поведение (+ сохранение words при капе для Drama 3)
            if (s.end - s.start) < 1.0 {
                return None; // слишком коротко (< 1.0с) для отдельного рефа
            }
            let end = s.end.min(s.start + cap);
            let capped = (s.end - s.start) > cap + 0.05;
            let txt = if capped {
                if is_drama3 {
                    sync_words_text_until(s, end)
                } else {
                    None
                }
            } else {
                let t = s.src_text.trim();
                if t.is_empty() { None } else { Some(t.to_string()) }
            };
            (s.start, end, txt)
        };

        let raw_dur = (raw_end - raw_start).max(0.0);
        let out = wd.join(format!("emoref_{sid}.wav"));
        match media::trim(&vocals_ref, &out, raw_start, raw_end.max(raw_start + 0.05), ref_sr) {
            Ok(()) => {
                if emo_ref_clean {
                    let _ = media::clean_and_align_reference_wav_sr(&out, ref_sr);
                } else if !is_drama3 {
                    let _ = media::align_wav_to_codec_frames(&out);
                }
                Some((out, ref_text, raw_dur))
            }
            Err(e) => {
                eprintln!("[Emo-Ref] {sid}: сбой обрезки вокала ffmpeg ({e}) -> откат на identity-реф");
                None
            }
        }
    };

    // 4) TTS каждый сегмент через Higgs или Drama 3.
    // Облачный TTS (OpenRouter) вместо локального: тяжёлую DLL + модель НЕ грузим вовсе — в этом и
    // смысл (снять самую тяжёлую часть). engine=None; синтез идёт по облачной ветке ниже.
    let (mut engine, mut audiocpp_srv) =
        load_tts_runtime(paths, dirty_count, cloud_tts_on, progress)?;

    // Автокастинг облачных голосов по полу спикера: мужскому спикеру — мужской голос, женскому — женский,
    // разным спикерам — разные. Пол — F0-замер (как в кастинге), голоса модели — динамически из API, пол
    // голоса — из спеки провайдера. Только в облачном режиме (локальный Higgs клонирует реальные рефы).
    // Пусто -> облачный TTS уйдёт на дефолтный голос настроек (or_tts_voice).
    let cloud_voice_map: std::collections::HashMap<String, String> = if dirty_count > 0 && cloud_tts_on {
        let mut m: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        // (1) РУЧНОЙ выбор голосов из кастинга: proj.audio.voice — CSV, позиционный по отсортированным
        // спикерам (как локальный пак-путь выше). В облачном режиме имена = ОБЛАЧНЫЕ голоса (casting_apply
        // их не валидирует против локальных voices/). "-"/пусто -> не задан, добьёт автокаст.
        if proj.audio.voice.mode == "voice" {
            for (spk, a) in crate::voice_assign::effective_assignments(proj) {
                if let dub_core::VoiceAssignment::Pack { voice } = a {
                    if !voice.trim().is_empty() {
                        m.insert(spk, voice);
                    }
                }
            }
        }
        // (2) АВТОКАСТ по полу спикера добивает тех, кому голос вручную не назначен.
        if crate::models::openrouter_autocast(&paths.models_root) {
            let mut spk_ids: Vec<String> = proj
                .segments
                .iter()
                .map(|s| s.speaker.clone().unwrap_or_else(|| "0".into()))
                .collect();
            spk_ids.sort();
            spk_ids.dedup();
            let genders = crate::casting::speaker_genders_wd(&paths.work_dir, proj, &spk_ids);
            for (spk, v) in crate::cloud_voices::assign(&paths.models_root, &genders, &proj.tgt_lang) {
                m.entry(spk).or_insert(v);
            }
        }
        if !m.is_empty() {
            let mut desc: Vec<String> = m.iter().map(|(k, v)| format!("{k}→{v}")).collect();
            desc.sort();
            emit(progress, "tts", &format!("облачные голоса по спикерам: {}", desc.join(", ")));
        }
        m
    } else {
        std::collections::HashMap::new()
    };

    // placed = [(at, wav_path, dur, lane, gain_db)]. 2-lane multitrack timeline (Субтитры 1 & Субтитры 2).
    let mut placed: Vec<(f64, PathBuf, f64, usize, f64)> = Vec::with_capacity(segs.len());
    let mut cursors = [0.0f64; 2];
    // Предрасчёт дорожек и границ слотов: sequential-речь не раскладывается на 2 дорожки и не
    // накладывается; Lane 1 — только настоящий оверлап оригинала или ручной extra["lane"].
    let slot_plan = plan_segment_slots(&segs, total);
    // Анти-артефактные счётчики на весь ролик: consec — проблемные фразы ПОДРЯД (сброс на чистой);
    // retry_budget — суммарный лимит ретраев по длине ролика (лестница из 5 попыток длиннее старой).
    let mut consec = 0usize;
    let mut total_retries = 0usize;
    let retry_budget = ((total / 10.0).ceil() as usize).max(20);
    // Альтернативные рефы спикеров (ступени 4-5 лестницы ретраев) — из того же скоринга/REF-QC,
    // что и main-рефы (alt_refs построены выше в build_speaker_refs).
    // QC-список синтезированных в этом прогоне фраз — после цикла сверяем автодетектом ASR,
    // оконным LangID (при наличии VoxLingua107) и каскадом asr_qc относительно s.tgt_text.
    struct QcItem {
        fi: usize,
        pidx: usize,
        raw: PathBuf,
        tgt_text: String,
        src_text: String,
        speaker: String,
        target_slot: f64,
        room_limit: f64,
        eff_cap: f64,
        fitp: PathBuf,
        ref_wav: PathBuf,
        ref_text: Option<String>,
    }
    let mut qc_list: Vec<QcItem> = Vec::new();
    // Телеметрия укладки (#107): сколько сегментов превысили потолок режима.
    let mut fit_total = 0usize;
    let mut fit_over_cap = 0usize;
    // Единое чтение настроек укладки и темпа перед циклом (не перечитываем active.json на каждом сегменте).
    // Multi-take: генерировать 3 дубля и выбирать лучший по близости к target-длительности.
    let multitake_on = crate::models::multitake_enabled(&paths.models_root);
    // Pause Squeeze: умное сжатие межсловных пауз перед ускорением для сохранения естественного тембра.
    let pause_squeeze_on = crate::models::pause_squeeze_enabled(&paths.models_root);
    // Единая политика подгонки хронометража и темпа (natural / strict / free).
    let timing_mode = crate::models::timing_mode(&paths.models_root);
    let fit_rules = dub_core::fit::FitRules {
        mode: timing_mode,
        max_stretch: paths.max_stretch,
    };
    let fit_cps = dub_core::fit::table_cps(&proj.tgt_lang);
    let fit_passthrough = timing_mode == dub_core::fit::TimingMode::Free;
    let is_natural = timing_mode == dub_core::fit::TimingMode::Natural;
    let effective_pause_squeeze = pause_squeeze_on && !fit_passthrough;
    let active_synth_total = segs
        .iter()
        .filter(|(_, s)| !seg_keep(s) && !s.tgt_text.trim().is_empty())
        .count();
    let synth_settings_snap = crate::models::synth_settings_snapshot(&paths.models_root, &paths.tts_engine);
    emit(progress, "mix", match timing_mode {
        dub_core::fit::TimingMode::Natural => "подгонка хронометража: Естественный (цель — длительность реплики; в допуске не трогаем; хвост — только запас; экстренно до соседа)",
        dub_core::fit::TimingMode::Strict => "подгонка хронометража: Строгий синхрон (конец реплики от фактического старта, ускорение до x4.0)",
        dub_core::fit::TimingMode::Free => "подгонка хронометража: Без ускорения (100% чистый выход TTS)",
    });
    // UN Voice-Over Lead-in: вступление диктора с задержкой 0.6с после оригинала (правило «Золотой секунды»).
    let vo_lead_in = crate::models::vo_lead_in_enabled(&paths.models_root);
    if voiceover && vo_lead_in {
        emit(progress, "mix", "закадр: UN Lead-in активен (оригинал звучит первым +0.6с)");
    }
    // Ручной контроль сэмплинга (Temperature): дефолт false (выкл -> динамический 0.18..0.32)
    let voice_manual_ctrl = crate::models::load_selection(&paths.models_root)
        .get("voice_manual_ctrl")
        .and_then(|v| v.as_str())
        .map(|v| v == "1")
        .unwrap_or(false);

    // Настраиваемая температура / стабильность голоса для legacy DLL (0.05..0.50):
    // Приоритет: 1) higgs_temp проекта (если задан), 2) voice_temp из selection при ручном контроле, 3) авто 0.28
    let user_voice_temp: f64 = if let Some(ht) = proj.audio.higgs_temp {
        ht.clamp(0.05, 0.50)
    } else if voice_manual_ctrl {
        crate::models::load_selection(&paths.models_root)
            .get("voice_temp")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.20)
            .clamp(0.05, 0.50)
    } else {
        0.28
    };

    // Лимит токенов TTS (higgs_max_tokens): "default" -> None (дефолт DLL), "auto" -> Some(0), либо число.
    let max_tokens_mode = crate::models::higgs_max_tokens(&paths.models_root);
    let calc_max_tokens = |dur: f64| -> Option<u32> {
        match max_tokens_mode {
            None => Some(2048), // дефолт для audiocpp_server: 2048 (нативный лимит модели)
            Some(0) => {
                let cap = (((dur * 85.0 * 1.6).ceil() as u32) + 128).clamp(512, 1536);
                Some(cap)
            }
            Some(n) => Some(n),
        }
    };
    let tok_json = |dur: f64| -> String {
        match max_tokens_mode {
            None => String::new(), // дефолт DLL (не передаём max_tokens)
            Some(0) => {
                let cap = (((dur * 85.0 * 1.6).ceil() as u32) + 128).clamp(512, 1536);
                format!(",\"max_tokens\":{cap}")
            }
            Some(n) => format!(",\"max_tokens\":{n}"),
        }
    };
    let min_timeout_secs = match max_tokens_mode {
        Some(n) if n <= 384 => 35,
        Some(n) if n <= 512 => 45,
        Some(n) if n <= 768 => 75,
        _ => 90, // default / auto / >= 1024
    };

    // ПАРАЛЛЕЛЬНЫЙ ПРЕ-СИНТЕЗ облачного TTS: OpenRouter держит десятки конкурентных запросов, поэтому все
    // сегменты к синтезу гоним в N потоков (настройка or_concurrency) ДО последовательной укладки — она
    // потом просто подхватит уже готовые seg-файлы (network-latency больше не по одному). Провал сегмента ->
    // файл отсутствует -> цикл ниже синтезирует его сам (ретрай/фолбэк).
    if cloud_tts_on {
        let conc = crate::models::openrouter_concurrency(&paths.models_root);
        let mut jobs: Vec<(PathBuf, String, String)> = Vec::new();
        for &(_fi, s) in segs.iter() {
            if seg_keep(s) {
                continue;
            }
            let tgt = s.tgt_text.trim();
            if tgt.is_empty() {
                continue;
            }
            let sid = crate::segment_cache::audio_key(s);
            let raw = wd.join(format!("seg_{sid}.wav"));
            if !((regen_dub && s.dirty) || !raw.is_file()) {
                continue; // уже в кэше
            }
            let voice = cloud_voice_map.get(s.speaker.as_deref().unwrap_or("0")).cloned().unwrap_or_default();
            jobs.push((raw, strip_higgs_tags(tgt), voice));
        }
        if jobs.len() > 1 && conc > 1 {
            emit(progress, "tts", &format!("облачный TTS: {} сегментов в {} параллельных потоков", jobs.len(), conc));
            let ok = crate::cloud_tts::synth_batch(&paths.models_root, jobs, conc);
            emit(progress, "tts", &format!("облачный TTS: пре-синтез готов ({ok} сегментов)"));
            for &(_fi, s) in segs.iter() {
                let sid = crate::segment_cache::audio_key(s);
                let raw = wd.join(format!("seg_{sid}.wav"));
                if raw.is_file() {
                    let cur_ckpt = crate::segment_cache::compute_ckpt(s, &paths.tts_engine);
                    checkpoint_segment(wd, &s.id, &cur_ckpt);
                }
            }
        }
    }
    let dirty_total = dirty_count;
    let mut synth_counter = 0usize;
    let mut engine_dead = false; // движок завис в DLL (ENGINE_STUCK) — больше не трогаем, остаток на оригинале
    let mut custom_ref_cache: std::collections::HashMap<String, (PathBuf, Option<String>)> = std::collections::HashMap::new();
    if dirty_count > 0 && !cloud_tts_on && (qc_voice_on || emo_ref_composite_on) {
        if voice_qc.is_none() {
            let mut qc = crate::voice_qc::VoiceQc::load(&paths.models_root);
            qc.set_check_timbre(qc_voice_timbre_on);
            voice_qc = Some(qc);
        }
        if let Some(ref qc) = voice_qc {
            if qc_voice_on {
                if qc_voice_timbre_on && qc.has_embedder() {
                    emit(progress, "tts", "Voice QC: активна проверка тембра (WeSpeaker) и пола (F0)");
                } else {
                    emit(progress, "tts", "Voice QC: активна проверка пола (F0)");
                }
            } else {
                emit(progress, "tts", "Voice QC: отключён в настройках");
            }
        }
    } else {
        voice_qc = None;
        if dirty_count > 0 && !cloud_tts_on {
            emit(progress, "tts", "Voice QC: отключён в настройках");
        }
    }
    let drama_anchor_pool = if emo_ref_composite_on && dirty_count > 0 && !cloud_tts_on {
        if let Some(ref mut vqc) = voice_qc {
            let pool = crate::voice_qc::DramaAnchorPool::build(
                &segs,
                &proj.segments,
                &vocals_ref,
                wd,
                smart_ref_on,
                vqc,
            );
            if !pool.is_empty() {
                emit(
                    progress,
                    "tts",
                    &format!(
                        "Drama 3: пул композитного Emo-Ref ({} чистых якорей 44.1кГц)",
                        pool.len()
                    ),
                );
            }
            pool
        } else {
            crate::voice_qc::DramaAnchorPool::default()
        }
    } else {
        crate::voice_qc::DramaAnchorPool::default()
    };
    let mut comp_stats = CompositeEmoRefStats::default();
    for (si, &(fi, s)) in segs.iter().enumerate() {
        if paths.is_cancelled() {
            emit(progress, "tts", "⏹ Озвучка приостановлена пользователем");
            return Err("Озвучка приостановлена пользователем".to_string());
        }
        // Кэш-файл сегмента — ПО ЕГО ID, не по индексу fi. Кэш переиспользуется между рендерами (не-dirty
        // сегменты не ре-синтезируются). При индекс-имени удаление/перестановка сегмента сдвигает индексы —
        // и чистый сегмент подхватил бы seg_{fi}.wav ПРЕДЫДУЩЕГО жильца индекса => чужая речь/длительность =
        // ДРИФТ дубляжа (регресс кэша порта; питон синтезил заново каждый рендер). ID стабилен -> кэш привязан
        // к контенту. Слот next.start (nxt) остаётся по индексу — это про таймлайн-позицию, не про кэш.
        let sid = crate::segment_cache::audio_key(s);
        let raw = wd.join(format!("seg_{sid}.wav"));
        let fitp = wd.join(format!("seg_{sid}_fit.wav"));
        let cur_ckpt = crate::segment_cache::compute_ckpt(s, &paths.tts_engine);
        let is_valid = raw.is_file() && !s.dirty && s.ckpt.as_deref() == Some(&cur_ckpt);
        let need_synth = (regen_dub && s.dirty) || !is_valid;
        if !should_process_segment(synth_only, seg_keep(s), need_synth) {
            continue;
        }
        // 'оставить оригинал': вырезаем ИСХОДНУЮ речь сюда, без TTS и без atempo-подгонки (порт _build_dub keep-ветки).
        // Режем СРАЗУ в 24к моно (питон media.trim(..., sr=24000)) — timeline кладёт по sr ПЕРВОГО файла (TTS=24к),
        // без ресемпла; 44.1к-вырез играл бы не на той скорости. Без промежуточного 16к (не терять ВЧ).
        let lane = slot_plan[si].lane;
        let seg_volume = s.extra.get("volume")
            .or_else(|| s.extra.get("gain_percent"))
            .or_else(|| s.extra.get("gain"))
            .or_else(|| s.extra.get("gain_db"))
            .and_then(|v| v.as_f64())
            .unwrap_or(100.0)
            .clamp(0.0, 200.0);
        if seg_keep(s) {
            media::trim(&vocals, &raw, s.start, s.end, 24_000)?;
            let at = if is_natural { s.start } else { s.start.max(cursors[lane]) };
            let d = media::duration(&raw)?;
            if !is_natural {
                cursors[lane] = at + d;
            }
            placed.push((at, raw, d, lane, seg_volume));
            continue;
        }
        let tgt = s.tgt_text.trim();
        let tgt_chars = count_speech_chars(tgt);
        // Предварительный расчёт UN Voice-Over Lead-in и ожидаемой длительности до синтеза,
        // чтобы нативный `tts_speed` (и multi-take) учитывали реальное оставшееся окно и `text_units`.
        let lead_in = calc_vo_lead_in(voiceover, vo_lead_in, s.start, s.end);
        let expected_dur = (s.end - (s.start + lead_in)).max(dub_core::fit::MIN_SLOT);
        let fit_units = dub_core::fit::text_units(&strip_higgs_tags(tgt));
        let rate_ratio = dub_core::fit::tts_speed(fit_units, expected_dur, fit_cps, timing_mode);

        // Референс голоса для сегмента: custom_ref (голос из пака или донор) -> emo_ref -> identity-реф
        let custom_ref: Option<(PathBuf, Option<String>)> = if let Some(v) = s.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
            let cache_key = serde_json::json!([v, s.extra.get("donor_anchor")]).to_string();
            if let Some(cached) = custom_ref_cache.get(&cache_key) {
                Some(cached.clone())
            } else if v.starts_with("donor:") || v.starts_with("clone:") {
                // Донорский клон из конкретного сегмента (по ID или по индексу #N)
                let donor_seg = crate::segment_cache::donor(proj, s);
                if let Some(ds) = donor_seg {
                    let out = wd.join(format!("ref_donor_{sid}.wav"));
                    let cap = paths.ref_secs.min(REF_IDEAL_HI).max(1.0);

                    // 1. Проверяем, есть ли уже озвученная русская фраза-донор (приоритет чистого donor_raw без сжатия)
                    let donor_sid = crate::segment_cache::audio_key(&ds);
                    let donor_raw = wd.join(format!("seg_{donor_sid}.wav"));
                    let donor_fit = wd.join(format!("seg_{donor_sid}_fit.wav"));
                    let donor_wav = if donor_raw.is_file() {
                        Some(donor_raw)
                    } else if donor_fit.is_file() {
                        Some(donor_fit)
                    } else {
                        let direct_raw = wd.join(format!("seg_{}.wav", ds.id));
                        let direct_fit = wd.join(format!("seg_{}_fit.wav", ds.id));
                        if direct_raw.is_file() {
                            Some(direct_raw)
                        } else if direct_fit.is_file() {
                            Some(direct_fit)
                        } else {
                            None
                        }
                    };

                    let res = if let Some(ref dwav) = donor_wav {
                        // Озвученная русская фраза найдена — берём готовый русский голос!
                        let dur = media::duration(dwav).unwrap_or(0.0);
                        let trim_end = if dur > 0.0 { dur.min(cap) } else { cap };
                        let trim_ok = media::trim(dwav, &out, 0.0, trim_end, ref_sr).is_ok();
                        if trim_ok && out.is_file() {
                            if smart_ref_on {
                                let _ = media::clean_and_align_reference_wav_sr(&out, ref_sr);
                            } else if !is_drama3 {
                                let _ = media::align_wav_to_codec_frames(&out);
                            }
                            // Для донора передаём только акустику без текста (Audio-Only In-Context Prompting).
                            // Экспериментально доказано, что передача чужого текста референса ломает интонацию
                            // и проглатывает окончания целевой фразы (в то время как Audio-Only даёт идеальное произношение).
                            Some((out, None))
                        } else {
                            None
                        }
                    } else {
                        // Фраза-донор ещё не озвучена на русском: фоллбэк на вокал оригинала
                        let end = ds.end.min(ds.start + cap);
                        let trim_ok = if smart_ref_on && (ds.end - ds.start > cap + 0.1) {
                            let ref_cfg = crate::ref_builder::RefPlanConfig::from_ref_secs(cap);
                            media::trim_smart_ref_sr_with_min(&vocals_ref, &out, ds.start, cap, ref_cfg.ideal_lo, ref_sr).is_ok()
                        } else {
                            media::trim(&vocals_ref, &out, ds.start, end.max(ds.start + 0.05), ref_sr).is_ok()
                        };
                        if trim_ok && out.is_file() {
                            if smart_ref_on {
                                let _ = media::clean_and_align_reference_wav_sr(&out, ref_sr);
                            } else if !is_drama3 {
                                let _ = media::align_wav_to_codec_frames(&out);
                            }
                            Some((out, None))
                        } else {
                            None
                        }
                    };

                    if let Some(r) = res {
                        custom_ref_cache.insert(cache_key, r.clone());
                        Some(r)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                // Кастомный голос из библиотеки (voices/<name>.wav/mp3, voices/cast/, или подкаталоги).
                // Кэшируем подготовленный WAV и расшифровку по голосу (а не по каждому сегменту sid),
                // с проверкой сигнатуры (.meta), чтобы умная нарезка и ASR запускались только при изменении файла.
                let voice_file = crate::voice_library::find_voice_file(&paths.voices_dir, v);
                if let Some(vf) = voice_file {
                    let vhash = fnv1a_hex(v);
                    let out = wd.join(format!("ref_voice_{vhash}.wav"));
                    let meta_path = out.with_extension("meta");
                    let txt_path = out.with_extension("txt");
                    let meta = std::fs::metadata(&vf).ok();
                    let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                    let mtime = meta
                        .as_ref()
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let sig = format!(
                        "{}|{len}|{mtime}|{:.2}|{ref_sr}|{smart_ref_on}",
                        vf.file_name().and_then(|n| n.to_str()).unwrap_or(""),
                        paths.ref_secs
                    );
                    let cache_hit = out.is_file()
                        && std::fs::read_to_string(&meta_path).ok().as_deref() == Some(sig.as_str());
                    if cache_hit {
                        let txt_content = std::fs::read_to_string(&txt_path)
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        let res = (out, txt_content);
                        custom_ref_cache.insert(cache_key, res.clone());
                        Some(res)
                    } else {
                        // Копируем во временный ASCII-файл, чтобы MinGW FFmpeg под Windows гарантированно открыл путь без сбоев кодировки
                        let ext = vf.extension().and_then(|x| x.to_str()).unwrap_or("wav");
                        let temp_in = wd.join(format!("temp_v_{vhash}.{ext}"));
                        let _ = std::fs::copy(&vf, &temp_in);
                        let in_p = if temp_in.is_file() { &temp_in } else { &vf };
                        let src_dur = media::duration(in_p).unwrap_or(0.0);
                        let trim_ok = if smart_ref_on {
                            let ref_cfg = crate::ref_builder::RefPlanConfig::from_ref_secs(paths.ref_secs);
                            media::trim_smart_ref_sr_with_min(in_p, &out, 0.0, paths.ref_secs, ref_cfg.ideal_lo, ref_sr).is_ok()
                        } else {
                            media::trim(in_p, &out, 0.0, paths.ref_secs, ref_sr).is_ok()
                        };
                        let _ = std::fs::remove_file(&temp_in);
                        if trim_ok && out.is_file() {
                            if smart_ref_on {
                                let _ = media::clean_and_align_reference_wav_sr(&out, ref_sr);
                            } else if !is_drama3 {
                                let _ = media::align_wav_to_codec_frames(&out);
                            }
                            let sidecar_txt = crate::voice_library::find_voice_txt(&paths.voices_dir, v)
                                .and_then(|tf| std::fs::read_to_string(&tf).ok())
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty());
                            // Если клип не был существенно обрезан и рядом уже есть .txt — экономим дорогой вызов ASR "auto".
                            let trimmed_short = src_dur > 0.0 && src_dur > paths.ref_secs + 0.1;
                            let txt_content = if smart_ref_on && (trimmed_short || sidecar_txt.is_none()) {
                                sync_asr_backend_env(&paths.models_root);
                                let mut asr = crate::models::build_engine(&paths.asr);
                                if let Ok(rsegs) = asr.transcribe(&out, "auto") {
                                    let t = rsegs
                                        .iter()
                                        .map(|s| s.text.trim())
                                        .filter(|s| !s.is_empty())
                                        .collect::<Vec<_>>()
                                        .join(" ");
                                    if !t.is_empty() { Some(t) } else { None }
                                } else {
                                    None
                                }
                            } else {
                                sidecar_txt
                            };
                            let _ = std::fs::write(&meta_path, &sig);
                            if let Some(ref t) = txt_content {
                                let _ = std::fs::write(&txt_path, t);
                            } else {
                                let _ = std::fs::remove_file(&txt_path);
                            }
                            let res = (out, txt_content);
                            custom_ref_cache.insert(cache_key, res.clone());
                            Some(res)
                        } else {
                            None
                        }
                    }
                } else {
                    None
                }
            }
        } else {
            None
        };

        // Реф: если задан custom_ref -> используем его; иначе пробуем эмоц-реф (для Drama 3 < 3.6с -> композитный), иначе identity-реф спикера
        let has_custom_ref = custom_ref.is_some();
        let emo_ref = if has_custom_ref { None } else { emo_ref_of(s, &sid) };
        let (ref_wav, ref_text): (PathBuf, Option<String>) = if let Some(cr) = custom_ref {
            cr
        } else if let Some((er, et, emo_dur)) = emo_ref {
            eprintln!("[Emo-Ref] Фраза #{fi}: применён эмо-реф сцены ({})", er.display());
            let cap = paths.ref_secs.min(REF_IDEAL_HI).max(1.0);
            maybe_build_composite_emo_ref(
                er,
                et,
                emo_dur,
                s,
                &sid,
                fi,
                cap,
                ref_sr,
                wd,
                is_drama3,
                emo_ref_composite_on,
                proj.audio.drama_audio_only,
                &drama_anchor_pool,
                voice_qc.as_mut(),
                &mut comp_stats,
            )
        } else {
            (ref_of(s), reftext_of(s))
        };

        let spk_seed_base: u64 = {
            let n: u64 = s.speaker.as_deref().unwrap_or("0").parse::<u64>().unwrap_or_else(|_| {
                s.speaker.as_deref().unwrap_or("0").bytes().fold(42u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64))
            });
            ((n % 10_000) + 1) * 10_000 + 42
        };

        // Индивидуальная температура фразы (экспрессия / стабильность)
        let custom_temp: Option<f64> = s.extra.get("temp")
            .or_else(|| s.extra.get("temperature"))
            .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|str_v| str_v.parse::<f64>().ok())))
            .map(|t| t.clamp(0.05, 2.00));
        let effective_temp: f64 = custom_temp.unwrap_or(user_voice_temp);

        // Синтез ТОЛЬКО если сегмент dirty (правился текст/спикер/голос) ИЛИ нет валидного кэша (ckpt).
        // need_synth/cur_ckpt вычислены в начале итерации (чтобы synth_only мог пропустить кэш до тяжёлой работы).
        // Полный провал лестницы на КОРОТКОМ сегменте -> оригинальная реплика вместо артефакта
        // (объявлен на уровне итерации: ниже гейтит и ASR-QC этого сегмента).
        let mut kept_original = false;
        if need_synth {
            // Удаляем устаревший fit-файл и временные дубли перед ре-синтезом, чтобы не осталось старых артефактов
            let _ = std::fs::remove_file(&fitp);
            let _ = std::fs::remove_file(fitp.with_extension("squeezed.wav"));
            let _ = std::fs::remove_file(wd.join(format!("seg_{sid}_take1.wav")));
            let _ = std::fs::remove_file(wd.join(format!("seg_{sid}_take2.wav")));
            synth_counter += 1;
            if engine_dead && !cloud_tts_on {
                // Движок завис в DLL ранее — подставляем оригинал для всех оставшихся
                emit(progress, "tts", &format!(
                    "⚠ фраза #{}: движок недоступен (ENGINE_STUCK) — оставлена оригинальная реплика",
                    fi + 1
                ));
                media::trim(&vocals, &raw, s.start, s.end, 24_000)?;
                kept_original = true;
            } else {
            emit(progress, "tts", &format!("озвучка фраз: {synth_counter} из {dirty_total} (фраза #{})", fi + 1));
            if cloud_tts_on {
            // Облачный TTS: wav-байты OpenRouter пишем ПРЯМО в seg-файл (без декода/перекодировки).
            // Голос — из автокастинга по полу спикера (пусто -> дефолт настроек). Провал -> оригинал
            // сегмента (ноль немых мест), как локальный фолбэк.
            let cv = cloud_voice_map
                .get(s.speaker.as_deref().unwrap_or("0"))
                .map(String::as_str)
                .unwrap_or("");
            let clean_cloud_tgt = strip_higgs_tags(tgt);
            match crate::cloud_tts::synth_audio(&paths.models_root, &clean_cloud_tgt, cv) {
                Ok(wav) => {
                    std::fs::write(&raw, &wav).map_err(|e| format!("запись облачного seg_{sid}: {e}"))?;
                    checkpoint_segment(wd, &s.id, &cur_ckpt);
                }
                Err(e) => {
                    emit(progress, "tts", &format!("⚠ фраза #{} ({sid}): облачный TTS не удался ({e}) — оригинал", fi + 1));
                    media::trim(&vocals, &raw, s.start, s.end, 24_000)?;
                    kept_original = true;
                }
            }
            } else {
            // Анти-артефактный ретрай: иногда Higgs выдаёт «гудение» (непрерывный гул без речи). Детект
            // in-memory (synth_defect) по сэмплам; перегенерируем — синтез стохастичен, повтор обычно
            // даёт валидный дубль. Вариативность ретрая (BORROWINGS #17 + ревью-находка D): у Higgs
            // подтверждён рычаг сэмплинга `temperature` (PROSODY_FINDINGS §6.1); поле `seed` НЕ подтверждено
            // (DLL прекомпилена, C++ нет). Если варьировать ТОЛЬКО seed и DLL его игнорит — все 3 попытки
            // битово идентичны → тот же гул → жёсткий abort. Поэтому на ПОВТОРНОЙ попытке бампаем
            // temperature (0.9→1.2) — выше рандом сэмплинга → выход из вырожденного гула; seed добавляем
            // бонусом. Первая попытка — пустой opts = дефолт движка (питон-паритет).
            let spk_key = crate::ref_builder::normalize_speaker_key(s.speaker.as_deref());
            let seg_alt: Option<(PathBuf, Option<String>)> = if has_custom_ref {
                None
            } else {
                alt_refs.get(&spk_key).cloned()
            };
            // `expected_dur` и `rate_ratio` вычислены выше с учётом `vo_lead_in` и `text_units`.
            let base_temp = if let Some(ct) = custom_temp {
                // Если фраза сохранила высокую температуру от audio.cpp (>0.50), для DLL мягко откатываем к безопасному 0.20
                let ct_eff = if ct > 0.50 { 0.20 } else { ct };
                if rate_ratio > 1.12 {
                    (ct_eff * 0.85).clamp(0.05, 0.45)
                } else if rate_ratio < 0.88 {
                    (ct_eff * 1.15).clamp(0.05, 0.45)
                } else {
                    ct_eff
                }
            } else if voice_manual_ctrl || proj.audio.higgs_temp.is_some() {
                // Ручной контроль: масштабирование от выбранного на ползунке значения user_voice_temp
                if rate_ratio > 1.12 {
                    (user_voice_temp * 0.85).clamp(0.08, 0.45)
                } else if rate_ratio < 0.88 {
                    (user_voice_temp * 1.15).clamp(0.08, 0.45)
                } else {
                    user_voice_temp
                }
            } else {
                // Автоматический динамический расчет (0.18 .. 0.32)
                if rate_ratio > 1.12 {
                    0.18 // плотный текст -> собранная быстрая дикция
                } else if rate_ratio < 0.88 {
                    0.32 // просторный слот -> выразительная речь
                } else {
                    0.28 // стандартный сбалансированный темп
                }
            };
            let base_ras_rep = if rate_ratio > 1.12 { ",\"ras_win_max_num_repeat\":1" } else { "" };

            // Для длинных многопредложных реплик Drama 3 бьём текст по предложениям,
            // чтобы Gated DeltaNet не терял тембр и Voice QC проверял каждое предложение отдельно.
            let synth_units: Vec<String> = if is_drama3 {
                let prompt = active_tts_prompt(&paths.tts_engine, &proj.audio);
                let formatted = build_tts_input("drama3", tgt, prompt);
                crate::voice_qc::split_drama_chunks(&formatted, 200)
            } else {
                vec![tgt.to_string()]
            };
            if synth_units.len() > 1 {
                emit(progress, "tts", &format!(
                    "Drama 3: фраза #{} разбита на {} чанков по предложениям",
                    fi + 1, synth_units.len()
                ));
            }

            let mut retried = false;
            let mut chunk_audios: Vec<Vec<f32>> = Vec::with_capacity(synth_units.len());
            let mut chunk_sr = 24_000i32;

            for unit_text in &synth_units {
                let unit_chars = count_speech_chars(unit_text);
                let unit_dur = if synth_units.len() == 1 {
                    expected_dur
                } else {
                    (expected_dur * (unit_chars.max(1) as f64 / tgt_chars.max(1) as f64)).max(0.8)
                };
                let unit_tok_part = tok_json(unit_dur);
                let unit_max_tok = calc_max_tokens(unit_dur);
                match synth_unit_with_retries(
                    unit_text,
                    unit_chars,
                    unit_dur,
                    fi,
                    synth_counter,
                    dirty_total,
                    &ref_wav,
                    ref_text.as_deref(),
                    seg_alt.as_ref(),
                    proj,
                    paths,
                    audiocpp_srv.as_ref(),
                    engine.as_ref(),
                    if qc_voice_on { voice_qc.as_mut() } else { None },
                    custom_temp,
                    base_temp,
                    base_ras_rep,
                    spk_seed_base,
                    rate_ratio,
                    min_timeout_secs,
                    unit_max_tok,
                    &unit_tok_part,
                    progress,
                ) {
                    UnitSynthOutcome::Ok { samples, sr, hard_retried, hard_retries } => {
                        if hard_retried {
                            retried = true;
                            total_retries += hard_retries;
                        }
                        chunk_sr = sr;
                        chunk_audios.push(samples);
                    }
                    UnitSynthOutcome::EngineStuck => {
                        engine_dead = true;
                        media::trim(&vocals, &raw, s.start, s.end, 24_000)?;
                        kept_original = true;
                        break;
                    }
                    UnitSynthOutcome::FallbackOriginal => {
                        media::trim(&vocals, &raw, s.start, s.end, 24_000)?;
                        kept_original = true;
                        break;
                    }
                }
            }

            if !kept_original {
                let samples = if chunk_audios.len() == 1 {
                    chunk_audios.into_iter().next().unwrap()
                } else {
                    crate::voice_qc::concat_drama_chunks(&chunk_audios, chunk_sr as u32, 70)
                };
                let wav = AudiocppEngine::encode_wav(&samples, chunk_sr, 1);
                std::fs::write(&raw, &wav).map_err(|e| format!("запись seg_{sid}: {e}"))?;
                checkpoint_segment(wd, &s.id, &cur_ckpt);
            }
            // Много ретраев подряд/суммарно = систем. проблема (стенд/VRAM или реф-клипы) → стоп с ошибкой.
            if retried {
                consec += 1;
                if consec > CONSECUTIVE_ABORT || total_retries > retry_budget {
                    return Err(format!(
                        "TTS: слишком много артефактов-гудения (подряд {consec}, всего ретраев {total_retries}) — регенерация не помогает. Вероятно проблема со стендом (модель/VRAM) или с реф-клипами голосов. Остановлено на фразе #{}.",
                        fi + 1
                    ));
                }
            } else {
                consec = 0; // чистая фраза сбрасывает серию
            }
            } // конец локальной (Higgs) ветки — при облаке wav уже записан выше
            } // конец else engine_dead
        }
        // слот: от текущего onset до старта СЛЕДУЮЩЕГО сегмента ПО ИНДЕКСУ (fi+1) полного списка /
        // конца видео (питон nxt = segs[i+1].start if i+1<len else total).
        // `lead_in` (UN Voice-Over Lead-in) посчитан до синтеза.
        let lane = slot_plan[si].lane;
        let onset = s.start + lead_in;
        // Natural: старт фразы фиксирован по оригинальному таймингу — соседние фразы не сдвигаются.
        // В synth_only укладка не нужна — тоже считаем от onset, не завися от курсоров пропущенных фраз.
        let at = if is_natural || synth_only { onset } else { onset.max(cursors[lane]) };
        let nxt = slot_plan[si].next_start;
        let slot_info = dub_core::fit::slot(onset, s.end, at, nxt, &fit_rules);
        let target_slot = slot_info.target;
        let room_limit = slot_info.room;

        // ── MULTI-TAKE: адаптивный отбор дублей ──
        if multitake_on && need_synth && !kept_original && !cloud_tts_on && (engine.is_some() || audiocpp_srv.is_some()) {
            let raw_dur = media::duration(&raw).unwrap_or(0.0);
            let target = target_slot;
            let tgt = s.tgt_text.trim();
            let mut best_path = raw.clone();
            let mut best_score = (raw_dur - target).abs();
            let delta = if target > 0.0 { best_score / target } else { 0.0 };

            let mut best_voice_ok = true;
            let mut best_voice_rank = 0.5_f32;
            let take1_ok = if raw_dur > 0.0 {
                if let Ok((samples, sr)) = crate::wavio::read_mono_f32(&raw) {
                    let defect_ok = synth_defect(&samples, sr as i32, count_speech_chars(tgt)).is_none();
                    if qc_voice_on {
                        if let Some(ref mut vqc) = voice_qc {
                            let ev = vqc.evaluate_against(&ref_wav, &ref_wav, &samples, sr as u32);
                            best_voice_ok = ev.mismatch.is_none();
                            best_voice_rank = crate::voice_qc::voice_rank_score(&ev);
                        }
                    }
                    delta <= 0.10 && defect_ok && best_voice_ok
                } else {
                    false
                }
            } else {
                false
            };

            if take1_ok {
                emit(
                    progress,
                    "tts",
                    &format!("фраза #{}: первый дубль идеален (отклонение {:.0}%) — пропуск доп. дублей", fi + 1, delta * 100.0),
                );
            } else {
                let _spk_key = s.speaker.clone().unwrap_or_else(|| "0".into());
                // Multi-take обязан наследовать индивидуальный голос/донор сегмента (ref_wav / ref_text)
                let ref_wav_mt = ref_wav.clone();
                let ref_text_mt = ref_text.clone();
                let tok_part_mt = tok_json(expected_dur);
                let mt_chunks: Vec<String> = if is_drama3 {
                    let prompt = active_tts_prompt(&paths.tts_engine, &proj.audio);
                    let formatted = build_tts_input("drama3", tgt, prompt);
                    crate::voice_qc::split_drama_chunks(&formatted, 200)
                } else {
                    vec![tgt.to_string()]
                };
                for take_i in 1..=2u64 {
                    let take_path = wd.join(format!("seg_{sid}_take{take_i}.wav"));
                    let seed = spk_seed_base + take_i * 100 + 77;
                    let temp = if custom_temp.is_some() || voice_manual_ctrl {
                        if take_i == 1 { (effective_temp * 0.90).clamp(0.05, 0.55) } else { (effective_temp * 1.15).clamp(0.05, 0.60) }
                    } else {
                        if take_i == 1 { 0.25 } else { 0.35 }
                    };
                    let opts = if is_drama3 {
                        let d_temp = custom_temp.or(proj.audio.drama_temp).unwrap_or(0.80);
                        crate::voice_qc::drama_attempt_opts(
                            d_temp,
                            proj.audio.drama_seed,
                            seed,
                            take_i as usize,
                            &tok_part_mt,
                            true,
                        )
                    } else {
                        format!(
                            "{{\"temperature\":{temp:.2},\"top_p\":0.95,\"top_k\":50{tok_part_mt},\"ras_win_len\":7,\"return_audio_in_tokens\":true,\"seed\":{seed}}}"
                        )
                    };
                    let rt_mt = ref_text_mt.as_deref();
                    let vc_to = Duration::from_secs((((s.end - s.start) * 8.0).ceil() as u64).max(min_timeout_secs));
                    let (samples, sr) = if let Some(ref srv_arc) = audiocpp_srv {
                        let srv = srv_arc.lock().unwrap();
                        let speed = if fit_passthrough {
                            None
                        } else {
                            let (sp_min, sp_max) = match timing_mode {
                                dub_core::fit::TimingMode::Strict => (dub_core::fit::STRICT_SPEED_MIN, dub_core::fit::STRICT_SPEED_MAX),
                                _ => (dub_core::fit::NATURAL_SPEED_MIN, dub_core::fit::NATURAL_SPEED_MAX),
                            };
                            let mul = if take_i == 1 { 1.05 } else { 0.95 };
                            Some((rate_ratio * mul).clamp(sp_min, sp_max) as f32)
                        };
                        let vr = if ref_wav_mt.is_file() { Some(ref_wav_mt.as_path()) } else { None };
                        let model_id = "higgs_audio_tts";
                        let prompt = active_tts_prompt(&paths.tts_engine, &proj.audio);
                        let tts_text = build_tts_input(&paths.tts_engine, tgt, prompt);
                        let speech_opts = build_speech_options(&paths.tts_engine, &proj.audio, custom_temp, take_i as u64, calc_max_tokens(expected_dur));
                        match srv.client().speech_pcm(model_id, &tts_text, vr, ref_text_mt.as_deref(), speed, Some(&speech_opts)) {
                            Ok((s, r, _)) => (s, r),
                            Err(_) => continue,
                        }
                    } else {
                        let eng = engine.as_ref().unwrap();
                        let synth_rt = if is_drama3 {
                            Some(drama_effective_ref_text(proj.audio.drama_audio_only, rt_mt))
                        } else {
                            rt_mt
                        };
                        let d_temp = custom_temp.or(proj.audio.drama_temp).unwrap_or(0.80);
                        match synth_chunks_once(
                            eng,
                            &mt_chunks,
                            &ref_wav_mt,
                            synth_rt,
                            &opts,
                            is_drama3,
                            d_temp,
                            proj.audio.drama_seed,
                            seed,
                            take_i as usize,
                            &tok_part_mt,
                            vc_to,
                            &paths.tts_cache,
                            fi,
                            "multi-take",
                            progress,
                        ) {
                            Ok(Some(v)) => v,
                            Ok(None) => continue,
                            Err(()) => {
                                engine_dead = true;
                                break;
                            }
                        }
                    };
                    if synth_defect(&samples, sr, count_speech_chars(tgt)).is_none() {
                        let (take_voice_ok, take_voice_rank) = if qc_voice_on {
                            if let Some(ref mut vqc) = voice_qc {
                                let ev = vqc.evaluate_against(&ref_wav_mt, &ref_wav_mt, &samples, sr as u32);
                                (ev.mismatch.is_none(), crate::voice_qc::voice_rank_score(&ev))
                            } else {
                                (true, 0.5)
                            }
                        } else {
                            (true, 0.5)
                        };
                        // Не подменяем чистый по голосу дубль дублем со сменой пола/дрейфом.
                        if best_voice_ok && !take_voice_ok {
                            continue;
                        }
                        let wav = AudiocppEngine::encode_wav(&samples, sr, 1);
                        let _ = std::fs::write(&take_path, &wav);
                        if let Ok(td) = media::duration(&take_path) {
                            let score = (td - target).abs();
                            let better_voice = !best_voice_ok && (take_voice_ok || take_voice_rank > best_voice_rank + 0.05);
                            if better_voice || (take_voice_ok == best_voice_ok && score < best_score) {
                                best_score = score;
                                best_path = take_path.clone();
                                best_voice_ok = take_voice_ok;
                                best_voice_rank = take_voice_rank;
                            }
                        }
                    }
                }
                // Если лучший дубль — не первый, подменяем raw-файл
                if best_path != raw {
                    let _ = std::fs::copy(&best_path, &raw);
                    emit(progress, "tts", &format!("фраза #{}: multi-take — выбран дубль ближе к цели ({best_score:.2}с отклонение)", fi + 1));
                }
            }
        }

        if synth_only {
            // Быстрый ресинтез: НЕ подгоняем и НЕ укладываем фразу, не пишем _fit.wav и не считаем
            // длину-телеметрию. В QC (если включён) попадает только сама dirty-фраза.
            if !cloud_tts_on && need_synth && !kept_original && !s.tgt_text.trim().is_empty() {
                qc_list.push(QcItem {
                    fi,
                    pidx: usize::MAX, // в synth_only placed не используется
                    raw: raw.clone(),
                    tgt_text: s.tgt_text.trim().to_string(),
                    src_text: s.src_text.trim().to_string(),
                    speaker: s.speaker.clone().unwrap_or_else(|| "0".into()),
                    target_slot,
                    room_limit,
                    eff_cap: slot_info.cap,
                    fitp,
                    ref_wav: ref_wav.clone(),
                    ref_text: ref_text.clone(),
                });
            }
            continue;
        }

        // Единый расчёт слота и потолка через dub_core::fit:
        // - Natural: цель — длительность реплики, в допуске не трогаем; хвост room — жёсткая граница/запас,
        //   штатный потолок max_stretch (1.30x для < 1.5с); экстренное ускорение до room — только чтобы
        //   не выйти за границу и не сдвинуть соседа;
        // - Strict: точные границы реплики (`s.end - onset`), до `4.0x`;
        // - Free: 100% чистый выход TTS (без сжатия пауз и без `atempo`).
        let drift = if is_natural { 0.0 } else { (cursors[lane] - s.start).max(0.0) };
        let raw_dur = media::duration(&raw).unwrap_or(0.0);
        let needed = dub_core::fit::needed(raw_dur, target_slot);
        let eff_cap = dub_core::fit::eff_cap(slot_info.cap, needed, drift, &fit_rules);
        let fit_out = fit_to_slot(
            &raw,
            target_slot,
            room_limit,
            &fitp,
            eff_cap,
            effective_pause_squeeze,
            fit_passthrough,
            timing_mode,
        )?;
        let fit = fit_out.path;
        let d = fit_out.dur;
        let fit_emergency = fit_out.emergency;
        // Честная телеметрия укладки (#107) — ПОСЛЕ сжатия пауз и с учётом реальной границы room.
        if raw_dur > 0.0 {
            fit_total += 1;
            match timing_mode {
                dub_core::fit::TimingMode::Natural => {
                    if fit_emergency || d > room_limit + 0.02 {
                        fit_over_cap += 1;
                    } else if dub_core::fit::over(fit_out.needed_after_squeeze, eff_cap) {
                        emit(progress, "mix", &format!(
                            "сегмент {fi}: выше x{eff_cap:.2} (нужно x{:.2}), но уместилось в свободный хвост ({d:.2}с ≤ {room_limit:.2}с)",
                            fit_out.needed_after_squeeze
                        ));
                    }
                }
                dub_core::fit::TimingMode::Strict => {
                    if dub_core::fit::over(fit_out.needed_after_squeeze, eff_cap) {
                        fit_over_cap += 1;
                        emit(progress, "mix", &format!(
                            "сегмент {fi}: нужно растянуть x{:.2} (слот {target_slot:.2}с), кап x{eff_cap:.2} — текст быстрее нормы",
                            fit_out.needed_after_squeeze
                        ));
                    }
                }
                dub_core::fit::TimingMode::Free => {
                    if d > room_limit + 1e-3 {
                        fit_over_cap += 1;
                        emit(progress, "mix", &format!(
                            "сегмент {fi}: без ускорения (длиннее слота на {:.2}с) — возможен сдвиг",
                            (d - room_limit).max(0.0)
                        ));
                    }
                }
            }
        }
        if is_natural {
            if fit_emergency {
                let msg = format!(
                    "экстренное ускорение x{:.2} до границы окна ({d:.2}с) — фраза не влезла в лимит x{eff_cap:.2}; соседние фразы не сдвигаются",
                    fit_out.applied_factor
                );
                eprintln!("[fit] сегмент {fi}: {msg}");
                emit(progress, "mix", &format!("⚠ сегмент {fi}: {msg}"));
                checkpoint_fit_emergency(wd, &s.id, Some(&msg));
            } else if s.extra.get("fit_emergency").is_some() {
                checkpoint_fit_emergency(wd, &s.id, None);
            }
        }
        if !is_natural {
            cursors[lane] = at + d;
        }
        placed.push((at, fit, d, lane, seg_volume));
        // В QC — только реально синтезированное в этом прогоне (кэш уже проверялся в своём прогоне).
        // kept_original (оригинальная реплика вместо неспасаемого выкрика) НЕ сверяем: там исходный
        // язык, ASR-QC счёл бы его браком и пересинтезировал обратно в артефакт.
        // Higgs-QC (ASR-сверка + пересинтез) — только для локального движка; облачный TTS артефактов-гула
        // не даёт, а его валидация покрытия идёт отдельным гейтом.
        if !cloud_tts_on && need_synth && !kept_original && !s.tgt_text.trim().is_empty() {
            qc_list.push(QcItem {
                fi,
                pidx: placed.len() - 1,
                raw: raw.clone(),
                tgt_text: s.tgt_text.trim().to_string(),
                src_text: s.src_text.trim().to_string(),
                speaker: s.speaker.clone().unwrap_or_else(|| "0".into()),
                target_slot,
                room_limit,
                eff_cap,
                fitp,
                ref_wav: ref_wav.clone(),
                ref_text: ref_text.clone(),
            });
        }
    }
    // Сохраняем снимок настроек синтеза только после полного прохода (или если снимка ещё не было),
    // чтобы точечный ресинтез одной фразы не скрывал предупреждение об устаревшем кэше остальных.
    if synth_counter > 0
        && !engine_dead
        && (dirty_total == active_synth_total || proj.meta.extra.get("last_synth_settings").is_none())
    {
        checkpoint_last_synth_settings(wd, &synth_settings_snap);
    }
    // Итоговая доля сегментов выше капа текущего режима (#107).
    if fit_total > 0 {
        let frac = 100.0 * fit_over_cap as f64 / fit_total as f64;
        let label = match timing_mode {
            dub_core::fit::TimingMode::Natural => "выше жёсткого лимита",
            dub_core::fit::TimingMode::Strict => "выше капа",
            dub_core::fit::TimingMode::Free => "длиннее слота (без ускорения)",
        };
        emit(progress, "mix", &format!(
            "укладка: {fit_over_cap}/{fit_total} сегментов {label} ({frac:.0}%)"
        ));
    }
    if emo_ref_composite_on && comp_stats.candidates_short > 0 {
        emit(
            progress,
            "tts",
            &format!(
                "Drama 3 композитный Emo-Ref: собрано {} из {} (<{:.1}с); пропуски: бюджет={}, пол/F0={}, низкий cos={}, текст={}, прочее={}",
                comp_stats.built,
                comp_stats.candidates_short,
                crate::voice_qc::COMPOSITE_EMO_REF_MAX_SECS,
                comp_stats.skipped_budget,
                comp_stats.skipped_gender_f0,
                comp_stats.skipped_low_cos,
                comp_stats.skipped_no_text,
                comp_stats.skipped_other,
            ),
        );
    }

    // ── QC: ASR-верификация синтеза (выполняется только если qc_asr="1" в настройках) ──
    let run_qc_asr = crate::models::load_selection(&paths.models_root)
        .get("qc_asr")
        .and_then(|v| v.as_str())
        .map(|v| v == "1")
        .unwrap_or(false);
    if run_qc_asr && !qc_list.is_empty() {
        // Один QC-ASR за раз: не даём параллельным/повторным проходам поднять второй ASR-процесс.
        let _asr_process_guard = crate::lock_asr_process();
        let src_lang = proj
            .meta
            .extra
            .get("src_lang")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let langid_dll = crate::models::resolve_transcribe_engine_dll(&paths.models_root);
        let langid_model = crate::models::resolve_langid_model_path(&paths.models_root);
        let langid_ready = langid_dll
            .as_deref()
            .zip(langid_model.as_deref())
            .filter(|(d, m)| d.is_file() && m.is_file());
        let langid_note = if langid_ready.is_some() { " + оконный VoxLingua107" } else { "" };
        emit(
            progress,
            "tts",
            &format!("QC: сверка {} фраз (ASR автодетект{langid_note} + проверка языка и текста)", qc_list.len()),
        );
        // На CPU можно держать один экземпляр ASR на обе проверки; на GPU перед ASR обязательно
        // выгружаем локальный TTS (Drama/Higgs) из VRAM, иначе CrisperWhisper/Parakeet не стартуют.
        let asr_on_cpu = crate::models::stage_backend(&paths.models_root, "asr_backend") == "cpu";
        if asr_on_cpu {
            sync_asr_backend_env(&paths.models_root);
        } else {
            let had_tts = unload_tts_runtime(&mut engine, &mut audiocpp_srv, &paths.tts_cache);
            wait_for_vram_release(progress, Duration::from_secs(20), had_tts);
        }
        let mut cpu_asr_holder = if asr_on_cpu {
            Some(crate::models::build_engine(&paths.asr))
        } else {
            None
        };
        // `None` означает сбой пакетного ASR/отсутствующий JSON, а `Some("")` — честно
        // распознанную тишину. Первое нельзя считать браком TTS: иначе падение Whisper
        // пересинтезирует весь ролик до трёх раз. Второе идёт в asr_qc::evaluate.
        let (bad_items, skipped, first_error) = {
            let mut bad_items: Vec<(usize, crate::asr_qc::QcCode)> = Vec::new();
            let mut skipped = 0usize;
            let mut first_error: Option<String> = None;
            let mut tmp_gpu_asr = if asr_on_cpu {
                None
            } else {
                sync_asr_backend_env(&paths.models_root);
                Some(crate::models::build_engine(&paths.asr))
            };
            let qc_asr = cpu_asr_holder.as_mut().or(tmp_gpu_asr.as_mut()).unwrap();
            let files: Vec<PathBuf> = qc_list.iter().map(|q| q.raw.clone()).collect();
            let batch = qc_asr.transcribe_many(&files, "auto");
            if let Some(err) = batch.error.clone() {
                first_error = Some(err);
            }
            for (i, q) in qc_list.iter().enumerate() {
                let Some(h) = batch.items.get(i).and_then(|x| x.as_deref()) else {
                    skipped += 1;
                    continue;
                };
                let (has_energy, langid_wins) = match langid_ready {
                    Some((dll, mdl)) => crate::asr_qc::analyze_lang_windows_wav(&q.raw, dll, mdl, &proj.tgt_lang),
                    None => crate::wavio::read_mono_f32(&q.raw)
                        .map(|(smp, sr)| (crate::asr_qc::has_speech_energy(&smp, sr), Vec::new()))
                        .unwrap_or((false, Vec::new())),
                };
                let inp = crate::asr_qc::QcInput {
                    expected: &q.tgt_text,
                    src_text: &q.src_text,
                    ref_text: q.ref_text.as_deref(),
                    heard: h,
                    tgt_lang: &proj.tgt_lang,
                    src_lang,
                    meta: batch.meta(i),
                    langid_windows: &langid_wins,
                    has_speech_energy: has_energy,
                };
                if let Some(verdict) = crate::asr_qc::evaluate(&inp) {
                    let lang_tag = verdict
                        .detail
                        .detected_lang
                        .as_deref()
                        .map(|l| format!(", {l}"))
                        .unwrap_or_default();
                    emit(
                        progress,
                        "tts",
                        &format!("QC: фраза #{} отклонена ({}{lang_tag})", q.fi + 1, verdict.reason),
                    );
                    bad_items.push((i, verdict.code));
                } else {
                    checkpoint_qc_asr(wd, &proj.segments[q.fi].id, None, None);
                }
            }
            (bad_items, skipped, first_error)
        }; // tmp_gpu_asr дропается здесь; перед пересинтезом TTS перезагружаем при необходимости
        if skipped > 0 {
            if let Some(err) = first_error.as_deref() {
                eprintln!("[qc_asr] ASR не вернул результат для {skipped} из {} фраз: {err}", qc_list.len());
                emit(progress, "tts", &format!(
                    "⚠ QC: ASR не вернул результат для {skipped} фраз ({err}) — пересинтез по ним пропущен"
                ));
            } else {
                emit(progress, "tts", &format!(
                    "⚠ QC: ASR не вернул результат для {skipped} фраз — пересинтез по ним пропущен"
                ));
            }
        }
        if !bad_items.is_empty() {
            emit(progress, "tts", &format!("QC: {} фраз не прошли проверку — пересинтез", bad_items.len()));
            if !asr_on_cpu && !engine_dead {
                let (e, s) = load_tts_runtime(paths, dirty_count, cloud_tts_on, progress)?;
                engine = e;
                audiocpp_srv = s;
            }
            for &(i, bad_code) in &bad_items {
                if engine_dead { break; } // движок мёртв — остальные QC не пересинтезируем
                let q = &qc_list[i];
                let fi = q.fi;
                let pidx = q.pidx;
                let raw = &q.raw;
                let tgtq = q.tgt_text.as_str();
                let spk = q.speaker.as_str();
                let qc_target = q.target_slot;
                let qc_room = q.room_limit;
                let qc_cap = q.eff_cap;
                let fitp = &q.fitp;
                let s = &proj.segments[fi];
                let custom_temp: Option<f64> = s.extra.get("temp")
                    .or_else(|| s.extra.get("temperature"))
                    .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|str_v| str_v.parse::<f64>().ok())))
                    .map(|t| t.clamp(0.05, 2.00));
                let has_custom_voice = s.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()).is_some();
                let main_rw = q.ref_wav.clone();
                let main_rt = q.ref_text.clone();
                let alt = if has_custom_voice {
                    None
                } else {
                    alt_refs
                        .get(&crate::ref_builder::normalize_speaker_key(Some(spk)))
                        .cloned()
                };
                let is_lang_issue = bad_code.is_language_issue();
                let tgt_chars = count_speech_chars(tgtq);
                // до 3 свежих попыток (низкая temperature + для Drama 3 пониженный top_p; при утечке языка
                // дополнительно пробуем отключение ref_text):
                let e_dur = (s.end - s.start).max(0.6);
                let tok_part_qc = tok_json(e_dur);
                let base = format!("\"top_k\":50{tok_part_qc},\"ras_win_len\":7,\"return_audio_in_tokens\":true");
                let qc_chunks: Vec<String> = if is_drama3 {
                    let prompt = active_tts_prompt(&paths.tts_engine, &proj.audio);
                    let formatted = build_tts_input("drama3", tgtq, prompt);
                    crate::voice_qc::split_drama_chunks(&formatted, 200)
                } else {
                    vec![tgtq.to_string()]
                };
                let mut fixed = false;
                for (k, (rw, rt, opts)) in {
                    let mut plan: Vec<(&PathBuf, Option<&str>, String)> = Vec::new();
                    if is_drama3 {
                        let d_temp = custom_temp.or(proj.audio.drama_temp).unwrap_or(0.80);
                        if is_lang_issue {
                            if let Some((ref ap, ref at_)) = alt {
                                plan.push((ap, at_.as_deref(), crate::voice_qc::drama_attempt_opts(d_temp, proj.audio.drama_seed, (fi as u64) * 1000 + 66, 1, &tok_part_qc, true)));
                                plan.push((ap, None, crate::voice_qc::drama_attempt_opts(d_temp, proj.audio.drama_seed, (fi as u64) * 1000 + 77, 2, &tok_part_qc, true)));
                            }
                            plan.push((&main_rw, None, crate::voice_qc::drama_attempt_opts(d_temp, proj.audio.drama_seed, (fi as u64) * 1000 + 88, 2, &tok_part_qc, true)));
                        } else {
                            if let Some((ref ap, ref at_)) = alt {
                                plan.push((ap, at_.as_deref(), crate::voice_qc::drama_attempt_opts(d_temp, proj.audio.drama_seed, (fi as u64) * 1000 + 66, 1, &tok_part_qc, true)));
                                plan.push((ap, at_.as_deref(), crate::voice_qc::drama_attempt_opts(d_temp, proj.audio.drama_seed, (fi as u64) * 1000 + 77, 2, &tok_part_qc, true)));
                            }
                            plan.push((&main_rw, main_rt.as_deref(), crate::voice_qc::drama_attempt_opts(d_temp, proj.audio.drama_seed, (fi as u64) * 1000 + 88, 2, &tok_part_qc, true)));
                        }
                    } else if is_lang_issue {
                        if let Some((ref ap, ref at_)) = alt {
                            plan.push((ap, at_.as_deref(), format!("{{\"temperature\":0.30,\"top_p\":0.95,{base}}}")));
                            plan.push((ap, None, format!("{{\"temperature\":0.20,\"top_p\":0.90,\"ras_win_max_num_repeat\":1,{base},\"seed\":{}}}", (fi as u64) * 1000 + 77)));
                        }
                        plan.push((&main_rw, None, format!("{{\"temperature\":0.15,\"top_p\":0.90,{base},\"seed\":{}}}", (fi as u64) * 1000 + 88)));
                    } else {
                        if let Some((ref ap, ref at_)) = alt {
                            plan.push((ap, at_.as_deref(), format!("{{\"temperature\":0.30,\"top_p\":0.95,{base}}}")));
                            plan.push((ap, at_.as_deref(), format!("{{\"temperature\":0.15,\"top_p\":0.90,\"ras_win_max_num_repeat\":1,{base},\"seed\":{}}}", (fi as u64) * 1000 + 77)));
                        }
                        plan.push((&main_rw, main_rt.as_deref(), format!("{{\"temperature\":0.10,\"top_p\":0.90,{base},\"seed\":{}}}", (fi as u64) * 1000 + 88)));
                    }
                    plan
                }
                .into_iter()
                .enumerate()
                {
                    let vc_to = Duration::from_secs((((s.end - s.start) * 8.0).ceil() as u64).max(min_timeout_secs));
                    let (smp, r) = if let Some(ref srv_arc) = audiocpp_srv {
                        let srv = srv_arc.lock().unwrap();
                        let vr = if rw.is_file() { Some(rw.as_path()) } else { None };
                        let model_id = "higgs_audio_tts";
                        let prompt = active_tts_prompt(&paths.tts_engine, &proj.audio);
                        let tts_text = build_tts_input(&paths.tts_engine, tgtq, prompt);
                        let speech_opts = build_speech_options(&paths.tts_engine, &proj.audio, custom_temp, 100, calc_max_tokens(e_dur));
                        match srv.client().speech_pcm(model_id, &tts_text, vr, rt, None, Some(&speech_opts)) {
                            Ok((s, rate, _)) => (s, rate),
                            Err(_) => {
                                std::thread::sleep(Duration::from_millis(500));
                                continue;
                            }
                        }
                    } else {
                        let eng = engine.as_ref().expect("локальный TTS (QC не для облака)");
                        let synth_rt = if is_drama3 {
                            Some(drama_effective_ref_text(proj.audio.drama_audio_only, rt))
                        } else {
                            rt
                        };
                        let d_temp = custom_temp.or(proj.audio.drama_temp).unwrap_or(0.80);
                        match synth_chunks_once(
                            eng,
                            &qc_chunks,
                            rw,
                            synth_rt,
                            &opts,
                            is_drama3,
                            d_temp,
                            proj.audio.drama_seed,
                            (fi as u64) * 1000 + 88,
                            k + 1,
                            &tok_part_qc,
                            vc_to,
                            &paths.tts_cache,
                            fi,
                            "QC",
                            progress,
                        ) {
                            Ok(Some(v)) => v,
                            Ok(None) => continue,
                            Err(()) => {
                                engine_dead = true;
                                break;
                            }
                        }
                    };
                    if synth_defect(&smp, r, tgt_chars).is_some() {
                        continue;
                    }
                    if qc_voice_on {
                        if let Some(ref mut vqc) = voice_qc {
                            let ev = vqc.evaluate_against(&main_rw, rw, &smp, r as u32);
                            if ev.mismatch.is_some() {
                                continue;
                            }
                        }
                    }
                    // Быстрый CPU LangID-гейт прямо в цикле пересинтеза (без выгрузки TTS из VRAM).
                    if let Some((dll, mdl)) = langid_ready {
                        let wins = crate::asr_qc::analyze_lang_windows_pcm(
                            &smp,
                            r as u32,
                            dll,
                            mdl,
                            &proj.tgt_lang,
                        );
                        if crate::asr_qc::evaluate_lang_windows(&wins, &proj.tgt_lang, src_lang).is_some() {
                            continue;
                        }
                    }
                    let wav = AudiocppEngine::encode_wav(&smp, r, 1);
                    if std::fs::write(raw, &wav).is_ok() {
                        if synth_only {
                            // Быстрый ресинтез: обновлён только raw; фит/укладку сделает полный рендер.
                            let _ = pidx;
                            fixed = true;
                            emit(progress, "tts", &format!("QC: фраза #{} пересинтезирована (попытка {})", fi + 1, k + 1));
                            break;
                        }
                        // пере-fit в ту же цель/границу с тем же eff_cap, что в основном проходе.
                        if let Ok(fit_out) = fit_to_slot(
                            raw,
                            qc_target,
                            qc_room,
                            fitp,
                            qc_cap,
                            effective_pause_squeeze,
                            fit_passthrough,
                            timing_mode,
                        ) {
                            let nd = fit_out.dur;
                            let emergency_fit = fit_out.emergency;
                            placed[pidx].1 = fit_out.path;
                            placed[pidx].2 = nd;
                            if is_natural && emergency_fit {
                                let msg = format!(
                                    "экстренное ускорение x{:.2} после QC-пересинтеза ({nd:.2}с) — фраза не влезла в лимит x{qc_cap:.2}; соседние фразы не сдвигаются",
                                    fit_out.applied_factor
                                );
                                eprintln!("[fit] сегмент {fi}: {msg}");
                                emit(progress, "mix", &format!("⚠ сегмент {fi}: {msg}"));
                                checkpoint_fit_emergency(wd, &s.id, Some(&msg));
                            } else if is_natural && s.extra.get("fit_emergency").is_some() {
                                checkpoint_fit_emergency(wd, &s.id, None);
                            }
                            fixed = true;
                            emit(progress, "tts", &format!("QC: фраза #{} пересинтезирована (попытка {})", fi + 1, k + 1));
                            break;
                        }
                    }
                }
                if !fixed {
                    emit(progress, "tts", &format!("⚠ QC: фраза #{} («{}») не удалось подтвердить — проверь фразу вручную", fi + 1, tgtq.chars().take(40).collect::<String>()));
                }
            }
            // финальная сверка пересинтезированных — честный отчёт в журнал + qc_asr_warn/qc_asr_detail в project.json
            let mut still = 0usize;
            // Перед повторным GPU-ASR снова выгружаем перезагруженный для пересинтеза TTS.
            if !asr_on_cpu {
                let had_tts = unload_tts_runtime(&mut engine, &mut audiocpp_srv, &paths.tts_cache);
                wait_for_vram_release(progress, Duration::from_secs(20), had_tts);
            }
            let (skipped_final, final_error) = {
                let mut skipped_final = 0usize;
                let mut final_error: Option<String> = None;
                let mut tmp_gpu_asr = if asr_on_cpu {
                    None
                } else {
                    sync_asr_backend_env(&paths.models_root);
                    Some(crate::models::build_engine(&paths.asr))
                };
                let qc_asr = cpu_asr_holder.as_mut().or(tmp_gpu_asr.as_mut()).unwrap();
                let files2: Vec<PathBuf> = bad_items.iter().map(|&(i, _)| qc_list[i].raw.clone()).collect();
                let batch2 = qc_asr.transcribe_many(&files2, "auto");
                if let Some(err) = batch2.error.clone() {
                    final_error = Some(err);
                }
                for (j, &(i, _)) in bad_items.iter().enumerate() {
                    let Some(h) = batch2.items.get(j).and_then(|x| x.as_deref()) else {
                        skipped_final += 1;
                        continue;
                    };
                    let q = &qc_list[i];
                    let fi_seg = q.fi;
                    let (has_energy, langid_wins) = match langid_ready {
                        Some((dll, mdl)) => crate::asr_qc::analyze_lang_windows_wav(&q.raw, dll, mdl, &proj.tgt_lang),
                        None => crate::wavio::read_mono_f32(&q.raw)
                            .map(|(smp, sr)| (crate::asr_qc::has_speech_energy(&smp, sr), Vec::new()))
                            .unwrap_or((false, Vec::new())),
                    };
                    let inp = crate::asr_qc::QcInput {
                        expected: &q.tgt_text,
                        src_text: &q.src_text,
                        ref_text: q.ref_text.as_deref(),
                        heard: h,
                        tgt_lang: &proj.tgt_lang,
                        src_lang,
                        meta: batch2.meta(j),
                        langid_windows: &langid_wins,
                        has_speech_energy: has_energy,
                    };
                    if let Some(verdict) = crate::asr_qc::evaluate(&inp) {
                        // Отключён сброс на оригинальное аудио: помечаем фразу предупреждением и диагностикой для UI.
                        still += 1;
                        let detail_val = verdict.detail.to_json_value();
                        checkpoint_qc_asr(
                            wd,
                            &proj.segments[fi_seg].id,
                            Some(verdict.reason),
                            Some(&detail_val),
                        );
                        let lang_tag = verdict
                            .detail
                            .detected_lang
                            .as_deref()
                            .map(|l| format!(", {l}"))
                            .unwrap_or_default();
                        emit(
                            progress,
                            "tts",
                            &format!(
                                "⚠ QC: фраза #{} ({}{lang_tag}) — оставлена сгенерированная озвучка и добавлена метка проверки",
                                fi_seg + 1,
                                verdict.reason
                            ),
                        );
                    } else {
                        checkpoint_qc_asr(wd, &proj.segments[fi_seg].id, None, None);
                    }
                }
                (skipped_final, final_error)
            }; // tmp_gpu_asr дропается здесь
            if skipped_final > 0 {
                if let Some(err) = final_error.as_deref() {
                    eprintln!("[qc_asr] повторный ASR не вернул результат для {skipped_final} фраз: {err}");
                    emit(progress, "tts", &format!(
                        "⚠ QC: повторный ASR не вернул результат для {skipped_final} пересинтезированных фраз ({err})"
                    ));
                } else {
                    emit(progress, "tts", &format!(
                        "⚠ QC: повторный ASR не вернул результат для {skipped_final} пересинтезированных фраз"
                    ));
                }
            }
            let confirmed_fixed = bad_items.len().saturating_sub(still + skipped_final);
            emit(progress, "tts", &format!(
                "QC итог: исправлено {confirmed_fixed}/{}, осталось помеченных {still}, не проверено {skipped_final}",
                bad_items.len()
            ));
        } else {
            if skipped == 0 {
                emit(progress, "tts", &format!("QC: все {} проверенных фраз подтверждены транскрипцией ✓", qc_list.len()));
            } else {
                emit(progress, "tts", &format!(
                    "QC: подтверждено {} фраз, {} пропущено из-за сбоя ASR",
                    qc_list.len() - skipped,
                    skipped
                ));
            }
        }
    }

    if engine_dead {
        emit(progress, "tts", "⚠ Higgs движок завис в DLL — часть фраз оставлена на оригинальном языке. Перезапустите приложение и повторите экспорт для досинтеза.");
    }

    // Быстрый режим (Fast Segment Regen): завершить сразу после синтеза dirty сегментов, не запуская
    // тяжелую укладку, SoXR ресемплинг, микширование и EBU R128 на весь фильм.
    if synth_only {
        emit(progress, "tts", "быстрый синтез сегментов завершён");
        return Ok(wd.clone());
    }

    // 5) timeline -> dub_vocals.wav. Возвращает фактические спаны укладки.
    emit(progress, "mix", "укладка дубляжа на таймлайн");
    let dub = wd.join("dub_vocals.wav");
    let laid_spans = timeline(&placed, total, &dub)?;
    // Речевые блоки для дакинга (#106) — из ФАКТИЧЕСКИХ спанов timeline (единый источник: с учётом
    // cursor-ripple и QC-пересинтеза), а не из onset'ов placed.
    let speech_blocks = build_speech_blocks(&laid_spans);
    let dub = dub;
    let dub_dur = media::duration(&dub).unwrap_or(total);
    // Гарантия хронометража: если финальный хвост дорожки вышел за total_dur, аккуратно обрезаем хвост,
    // но НИКОГДА не ускоряем весь фильм целиком (time-stretch всей дорожки ломал синхрон и утягивал фразы влево).
    let dub = if dub_dur > total + 0.15 {
        let fit = wd.join("dub_trimmed.wav");
        if media::trim(&dub, &fit, 0.0, total, 24_000).is_ok() {
            fit
        } else {
            dub
        }
    } else {
        dub
    };

    // Применение гейна дорожки речи (TTS / дубляж) перед сведением, если задан (voice_gain_db)
    let dub = if proj.audio.voice_gain_db.abs() > 0.05 {
        let gained_dub = wd.join("dub_voice_gained.wav");
        emit(progress, "mix", &format!("гейн речи дубляжа {:+.1} dB", proj.audio.voice_gain_db));
        match media::gain_wav(&dub, &gained_dub, proj.audio.voice_gain_db) {
            Ok(()) => gained_dub,
            Err(_) => dub,
        }
    } else {
        dub
    };

    // 6) свести дорожку.
    let mixed = if voiceover {
        // Закадровый (UN-style voice-over): оригинал ЗВУЧИТ ПОЛНЫМ между репликами перевода (слышно
        // исходного спикера/эмоцию) и ДИНАМИЧЕСКИ приглушается на voiceover_gain_db ПОД переводом,
        // восстанавливаясь после — best-practice (IVA/Wikipedia). В паузах и во время lead-in (0.6с) оригинал 100%.
        // Либо классический плоский (статичный) дакинг, если включена опция "flat".
        let duck_db = proj.audio.voiceover_gain_db.clamp(VOICEOVER_DUCK_MIN_DB, 0.0);
        let duck_style = proj.audio.voiceover_duck.as_str();

        if duck_style == "flat" || duck_style == "static" {
            emit(progress, "mix", &format!(
                "voiceover: плоский дакинг (старый режим), оригинал {duck_db:+.1} dB на всю дорожку"
            ));
            let new_audio = wd.join("new_audio.m4a");
            let bed = if duck_db.abs() < 0.05 {
                audio_hq.clone()
            } else {
                let ducked = wd.join("orig_ducked.m4a");
                match media::gain(&audio_hq, &ducked, duck_db) {
                    Ok(()) => ducked,
                    Err(_) => audio_hq.clone(),
                }
            };
            media::mix(&dub, &bed, &new_audio)?;
            new_audio
        } else {
            let has_vocal_stem = cached_voc.is_file();
            let duck_mode = if has_vocal_stem { "speech_aware" } else { "full_original" };

            if !has_vocal_stem {
                emit(progress, "mix", "voiceover: speech-aware ducking unavailable (vocal stem missing) -> fallback: full_original_duck");
            }

            emit(progress, "mix", &format!(
                "voiceover: mode={duck_mode}, оригинал {duck_db:+.1} dB ПОД переводом, полный в паузах (sample-accurate ducking, {} блоков)",
                speech_blocks.len()));

            let mixed_float_wav = wd.join("mixed_float.wav");
            match media::mix_voiceover_file(
                &dub,
                &audio_hq,
                &speech_blocks,
                duck_db,
                &mixed_float_wav,
                duck_mode,
            ) {
                Ok(metrics) => {
                    emit(progress, "mix", &format!(
                        "voiceover метрики: duck_mode={} sr={} tts_peak={:.2} orig_peak={:.2} mix_peak={:.2} true_peak~{:.2} clip_samples={}",
                        metrics.duck_mode, metrics.sample_rate, metrics.tts_peak, metrics.original_peak, metrics.mix_peak, metrics.true_peak_est, metrics.clipping_samples
                    ));
                    mixed_float_wav
                }
                Err(e) => {
                    emit(progress, "mix", &format!("voiceover: sample-accurate mix failed ({e}) -> fallback ffmpeg mix"));
                    let new_audio = wd.join("new_audio.m4a");
                    let bed = if duck_db.abs() < 0.05 {
                        audio_hq.clone()
                    } else {
                        let ducked = wd.join("orig_ducked.m4a");
                        match media::gain(&audio_hq, &ducked, duck_db) {
                            Ok(()) => ducked,
                            Err(_) => audio_hq.clone(),
                        }
                    };
                    media::mix(&dub, &bed, &new_audio)?;
                    new_audio
                }
            }
        }
    } else if proj.audio.dub_mix_mode == "master_mute" {
        // Дубляж «С эффектами» (#dub master_mute — 3-трековое сведение):
        // 1) Фоновый инструментал (BGM) — играет 100% НЕПРЕРЫВНО (музыка НЕ глушится и не прерывается!);
        // 2) Вокал оригинала (vocals.wav) — глушится в 0 под речью дубляжа, а в паузах звучит 100% (сохраняет вздохи, крики, стоны, звуки боя);
        // 3) Дубляж (dub_vocals.wav) — звучит поверх.
        let mut mute_spans = laid_spans.clone();
        for (_, s) in &segs {
            if s.end > s.start {
                mute_spans.push((s.start, s.end));
            }
        }
        let master_speech_blocks = build_speech_blocks(&mute_spans);

        let mixed_float_wav = wd.join("mixed_float.wav");

        if let Some(ref inst) = instrumental {
            let inst_to_use = if proj.audio.music_gain_db.abs() > 0.05 {
                let gained_inst = wd.join("inst_gained_3way.wav");
                emit(progress, "mix", &format!("гейн фоновой музыки {:+.1} dB", proj.audio.music_gain_db));
                match media::gain_wav(inst, &gained_inst, proj.audio.music_gain_db) {
                    Ok(()) => gained_inst,
                    Err(_) => inst.clone(),
                }
            } else {
                inst.clone()
            };

            emit(progress, "mix", &format!(
                "дубляж: режим «С эффектами» (3-трековый микс: непрерывный BGM + вокал 100% в паузах / 0% под речью, {} блоков)",
                master_speech_blocks.len()
            ));

            match media::mix_3way_dub_file(
                &dub,
                &inst_to_use,
                &cached_voc,
                &master_speech_blocks,
                &mixed_float_wav,
            ) {
                Ok(metrics) => {
                    emit(progress, "mix", &format!(
                        "дубляж метрики (3-трековый микс): sr={} tts_peak={:.2} orig_peak={:.2} mix_peak={:.2} true_peak~{:.2} clip_samples={}",
                        metrics.sample_rate, metrics.tts_peak, metrics.original_peak, metrics.mix_peak, metrics.true_peak_est, metrics.clipping_samples
                    ));
                    mixed_float_wav
                }
                Err(e) => {
                    emit(progress, "mix", &format!("дубляж (3-трековый микс failed: {e}) -> fallback to master mix"));
                    let _ = media::mix_voiceover_file(
                        &dub,
                        &audio_hq,
                        &master_speech_blocks,
                        -100.0,
                        &mixed_float_wav,
                        "dub_master_fallback",
                    );
                    mixed_float_wav
                }
            }
        } else {
            // Фолбэк, если сепарация не сработала: сведение с оригинальным мастером
            emit(progress, "mix", &format!(
                "дубляж: режим «С эффектами» (фолбэк на мастер-трек, {} блоков)",
                master_speech_blocks.len()
            ));
            let _ = media::mix_voiceover_file(
                &dub,
                &audio_hq,
                &master_speech_blocks,
                -100.0,
                &mixed_float_wav,
                "dub_master_fallback",
            );
            mixed_float_wav
        }
    } else if let Some(inst) = instrumental {
        // Применение гейна фоновой музыки (BGM) перед сведением, если задан (music_gain_db)
        let inst = if proj.audio.music_gain_db.abs() > 0.05 {
            let gained_inst = wd.join("inst_gained.wav");
            emit(progress, "mix", &format!("гейн фоновой музыки {:+.1} dB", proj.audio.music_gain_db));
            match media::gain_wav(&inst, &gained_inst, proj.audio.music_gain_db) {
                Ok(()) => gained_inst,
                Err(_) => inst,
            }
        } else {
            inst
        };

        // Детерминированный дакинг (#106): фон приглушается на дефолтные −3 дБ (env DUB_DUCK_DB) по
        // кусочно-линейной ОГИБАЮЩЕЙ из точных таймингов речевых блоков — компрессор (sidechaincompress)
        // реагировал на мгновенную амплитуду TTS и давал «качели» на микропаузах внутри фраз. Требование
        // юзера: «дубляж громче фона, но фон НЕ гробить» (−12 дБ срезали весь фон). Каскад фолбэков:
        // огибающая -> sidechain -> прямой mix.
        let new_audio = wd.join("new_audio.m4a");

        // Высококачественный SoXR ресемплинг 24k -> 44.1k с крутым фильтром Найквиста перед сведением с музыкой
        let dub_44k = wd.join("dub_vocals_44k.wav");
        let dub_mix_source = match media::resample_soxr(&dub, &dub_44k, 44100) {
            Ok(()) => dub_44k,
            Err(_) => dub.clone(),
        };

        // Дакинг фона под дубляжом — ОПЦИЯ (duck_on), ВЫКЛ по умолчанию: не всем нужен, многим фон нужен
        // на полной громкости. Выкл -> прямой mix (фон 1:1). Вкл -> огибающая −3дБ (каскад фолбэков).
        if !crate::models::duck_enabled(&paths.models_root) {
            emit(progress, "mix", "сведение: инструментал + дубль-вокал (дакинг ВЫКЛ — фон полный)");
            media::mix(&dub_mix_source, &inst, &new_audio)?;
        } else {
            emit(progress, "mix", &format!("сведение: инструментал + дубль-вокал (дакинг ВКЛ, огибающая, {} блоков)", speech_blocks.len()));
            if media::mix_env(&dub_mix_source, &inst, &speech_blocks, &new_audio).is_err() {
                emit(progress, "mix", "огибающая недоступна -> сайдчейн-дакинг");
                if media::mix_ducked(&dub_mix_source, &inst, &new_audio).is_err() {
                    emit(progress, "mix", "sidechain недоступен -> прямой mix");
                    media::mix(&dub_mix_source, &inst, &new_audio)?;
                }
            }
        }
        new_audio
    } else {
        dub
    };
    // 7) финальная нормализация программы EBU R128 + true-peak лимитер (-1 dBTP). РЕШЕНИЕ ЮЗЕРА
    // (best-practice, НЕ питон — приказ 2026-07-12): пофразный normalize_voice выровнял спикеров (и
    // клипнул редкие пики фразы на 0.985), здесь программа приводится к целевой громкости соцсетей
    // (-14 LUFS); финальный true-peak лимитер держит межфразовые суммы и микс с фоном.
    emit(progress, "mix", "нормализация громкости (EBU R128, true-peak)");
    let final_audio = wd.join("final_audio.m4a");
    let normalized = match media::loudnorm(&mixed, &final_audio, -14.0, -1.0, 11.0) {
        Ok(()) => final_audio,
        Err(e) => {
            emit(progress, "mix", &format!("loudnorm пропущен ({e})"));
            mixed
        }
    };
    // 8) монтажный гейн всей дорожки (если задан) — наша opt-in фича «усилить всё» поверх нормализации.
    let gain_db = proj.audio.gain_db;
    if gain_db.abs() > 0.05 {
        emit(progress, "mix", &format!("гейн дорожки {gain_db:+.1} dB"));
        let gained = wd.join("gained_audio.m4a");
        match media::gain(&normalized, &gained, gain_db) {
            Ok(()) => Ok(gained),
            Err(_) => Ok(normalized),
        }
    } else {
        Ok(normalized)
    }
}

/// Верхний предел длины реф-клипа клона голоса (сек), поверх которого капится `ref_secs`.
const REF_IDEAL_HI: f64 = 12.0;

/// Реплика спикера «чистая», если НЕ перекрывается по времени репликой ДРУГОГО спикера (BORROWINGS #2
/// `_adjacent_to_other_speaker`): пересечение = захват чужого голоса в реф -> грязный тембр/эмоция.
/// Реплики того же спикера не считаются загрязнением. `all` — полный транскрипт (`proj.segments`,
/// включая скрытые и непереведённые реплики).
fn seg_is_clean(s: &dub_core::Segment, spk: &str, all: &[(usize, &dub_core::Segment)]) -> bool {
    let norm_spk = crate::ref_builder::normalize_speaker_key(Some(spk));
    !all.iter().any(|(_, o)| {
        o.id != s.id
            && crate::ref_builder::normalize_speaker_key(o.speaker.as_deref()) != norm_spk
            && o.start < s.end
            && o.end > s.start
    })
}

/// Пауза между речевыми блоками, короче которой блоки СЛИВАЮТСЯ (музыку в коротких паузах не поднимаем).
const DUCK_BLOCK_GAP: f64 = 1.6;

/// Слить уложенные сегменты в речевые блоки для дакинг-огибающей (#106). Границы — по ФАКТУ: onset +
/// длительность fit-файла (то, что реально легло в таймлайн). Сортируем по onset, объединяем в один блок,
/// если пауза между концом предыдущего и стартом следующего < DUCK_BLOCK_GAP. Сбой чтения длительности —
/// Спаны — ФАКТИЧЕСКАЯ укладка из timeline (единый источник правды, без повторного ffprobe [22]/[5]).
fn build_speech_blocks(spans: &[(f64, f64)]) -> Vec<media::SpeechBlock> {
    let mut spans: Vec<(f64, f64)> = spans.to_vec();
    spans.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut blocks: Vec<media::SpeechBlock> = Vec::new();
    for (s, e) in spans {
        match blocks.last_mut() {
            Some(b) if s - b.end < DUCK_BLOCK_GAP => b.end = b.end.max(e),
            _ => blocks.push(media::SpeechBlock { start: s, end: e }),
        }
    }
    blocks
}

/// Результат подгонки одной фразы под слот (`fit_to_slot`).
struct FitOutcome {
    path: PathBuf,
    dur: f64,
    emergency: bool,
    needed_after_squeeze: f64,
    applied_factor: f64,
}

/// Ускорить или замедлить дубль под target_dur. factor>1 ускоряет (укорачивает); <1 замедляет
/// (растягивает). Для Strict/Free сохранена прежняя логика (замедление ограничено 0.85, допуск
/// 0.98..1.02). Для Natural используется `fit_to_slot_natural`: свободный хвост room не растягивает
/// фразу, а служит жёсткой границей; экстренное ускорение выше cap допускается только чтобы не выйти
/// за room и не сдвинуть соседа.
fn fit_to_slot(
    seg_wav: &Path,
    target_dur: f64,
    room_limit: f64,
    work_path: &Path,
    cap: f64,
    pause_squeeze: bool,
    passthrough: bool,
    timing_mode: dub_core::fit::TimingMode,
) -> Result<FitOutcome, String> {
    if timing_mode == dub_core::fit::TimingMode::Natural {
        return fit_to_slot_natural(seg_wav, target_dur, room_limit, work_path, cap, pause_squeeze);
    }
    let actual = media::duration(seg_wav)?;
    if passthrough || target_dur <= 0.05 || actual <= 0.05 {
        let out_path = if std::fs::copy(seg_wav, work_path).is_ok() {
            work_path.to_path_buf()
        } else {
            seg_wav.to_path_buf()
        };
        return Ok(FitOutcome {
            path: out_path,
            dur: actual.max(0.0),
            emergency: false,
            needed_after_squeeze: dub_core::fit::needed(actual, target_dur),
            applied_factor: 1.0,
        });
    }
    const MIN_SLOW: f64 = 0.85;

    // Если фраза не помещается (actual > target_dur) и включено сжатие пауз:
    let (cur_wav, actual_dur) = if pause_squeeze && actual > target_dur * 1.02 {
        let sq_path = work_path.with_extension("squeezed.wav");
        if let Ok((p, sq_dur)) = media::squeeze_internal_pauses_wav(seg_wav, &sq_path, target_dur) {
            (p, sq_dur)
        } else {
            (seg_wav.to_path_buf(), actual)
        }
    } else {
        (seg_wav.to_path_buf(), actual)
    };

    let raw_factor = actual_dur / target_dur;
    let factor = raw_factor.min(cap).max(MIN_SLOW);
    if (0.98..=1.02).contains(&factor) {
        if cur_wav.as_path() != seg_wav {
            // Если паузы сжаты и этого хватило, сохраняем результат в work_path
            let _ = std::fs::copy(&cur_wav, work_path);
            let _ = std::fs::remove_file(&cur_wav);
            return Ok(FitOutcome {
                path: work_path.to_path_buf(),
                dur: actual_dur,
                emergency: false,
                needed_after_squeeze: raw_factor,
                applied_factor: 1.0,
            });
        }
        // Сохраняем результат в work_path, чтобы seg_{sid}_fit.wav ВСЕГДА был актуален и перезаписан
        let out_path = if std::fs::copy(seg_wav, work_path).is_ok() {
            work_path.to_path_buf()
        } else {
            seg_wav.to_path_buf()
        };
        return Ok(FitOutcome {
            path: out_path,
            dur: actual,
            emergency: false,
            needed_after_squeeze: raw_factor,
            applied_factor: 1.0,
        });
    }
    media::time_stretch(&cur_wav, work_path, factor)?;
    if cur_wav.as_path() != seg_wav {
        let _ = std::fs::remove_file(&cur_wav);
    }
    let d = media::duration(work_path).unwrap_or(actual_dur / factor);
    Ok(FitOutcome {
        path: work_path.to_path_buf(),
        dur: d,
        emergency: false,
        needed_after_squeeze: raw_factor,
        applied_factor: factor,
    })
}

/// Natural: подгонка к длительности реплики в пределах допуска, с жёсткой границей room.
/// В пределах допуска и `<= room` файл не трогаем (свободный хвост остаётся тишиной).
/// Если не влезает даже с cap — экстренно ускоряем до room (вариант A), чтобы не сдвигать соседа.
fn fit_to_slot_natural(
    seg_wav: &Path,
    target_dur: f64,
    room_limit: f64,
    work_path: &Path,
    cap: f64,
    pause_squeeze: bool,
) -> Result<FitOutcome, String> {
    use dub_core::fit::{plan_natural_fit, NaturalFitAction, MIN_HARD_ROOM, NATURAL_MAX_SLOW};
    let actual = media::duration(seg_wav)?;
    if target_dur <= MIN_HARD_ROOM || actual <= 0.05 {
        let out_path = if std::fs::copy(seg_wav, work_path).is_ok() {
            work_path.to_path_buf()
        } else {
            seg_wav.to_path_buf()
        };
        return Ok(FitOutcome {
            path: out_path,
            dur: actual.max(0.0),
            emergency: false,
            needed_after_squeeze: 1.0,
            applied_factor: 1.0,
        });
    }
    let room = room_limit.max(MIN_HARD_ROOM);
    let mut cur_wav = seg_wav.to_path_buf();
    let mut actual_dur = actual;

    if matches!(
        plan_natural_fit(actual_dur, target_dur, room, cap, NATURAL_MAX_SLOW, pause_squeeze, false),
        NaturalFitAction::SqueezePauses
    ) {
        let sq_path = work_path.with_extension("squeezed.wav");
        if let Ok((p, sq_dur)) = media::squeeze_internal_pauses_wav(seg_wav, &sq_path, target_dur) {
            cur_wav = p;
            actual_dur = sq_dur;
        }
    }

    let needed_after_squeeze = dub_core::fit::needed(actual_dur, target_dur);
    let action = plan_natural_fit(actual_dur, target_dur, room, cap, NATURAL_MAX_SLOW, false, true);
    match action {
        NaturalFitAction::Untouched => {
            if cur_wav.as_path() != seg_wav {
                if std::fs::copy(&cur_wav, work_path).is_ok() {
                    let _ = std::fs::remove_file(&cur_wav);
                    return Ok(FitOutcome {
                        path: work_path.to_path_buf(),
                        dur: actual_dur,
                        emergency: false,
                        needed_after_squeeze,
                        applied_factor: 1.0,
                    });
                }
                return Ok(FitOutcome {
                    path: cur_wav,
                    dur: actual_dur,
                    emergency: false,
                    needed_after_squeeze,
                    applied_factor: 1.0,
                });
            }
            let out_path = if std::fs::copy(seg_wav, work_path).is_ok() {
                work_path.to_path_buf()
            } else {
                seg_wav.to_path_buf()
            };
            Ok(FitOutcome {
                path: out_path,
                dur: actual_dur,
                emergency: false,
                needed_after_squeeze,
                applied_factor: 1.0,
            })
        }
        NaturalFitAction::Atempo { factor, emergency } => {
            media::time_stretch(&cur_wav, work_path, factor)?;
            if cur_wav.as_path() != seg_wav {
                let _ = std::fs::remove_file(&cur_wav);
            }
            let d = media::duration(work_path).unwrap_or(actual_dur / factor);
            Ok(FitOutcome {
                path: work_path.to_path_buf(),
                dur: d,
                emergency,
                needed_after_squeeze,
                applied_factor: factor,
            })
        }
        NaturalFitAction::SqueezePauses => {
            // Второй вызов идёт с pause_squeeze=false, сюда попасть не должны.
            Err("natural fit: unexpected SqueezePauses state".to_string())
        }
    }
}

/// План укладки одного выводимого сегмента: дорожка и абсолютная граница слота (начало следующей
/// реплики, до которой можно тянуть текущую фразу).
#[derive(Clone, Copy, Debug, PartialEq)]
struct SegmentSlotPlan {
    lane: usize,
    next_start: f64,
}

/// Минимальный оверлап оригинала (сек), чтобы считать наложение настоящим (реплики разных спикеров).
const OVERLAP_EPS_SECS: f64 = 0.15;

fn explicit_lane(s: &dub_core::Segment) -> Option<usize> {
    s.extra
        .get("lane")
        .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|x| x.max(0) as u64)))
        .map(|lane| (lane as usize) % 2)
}

fn segment_speaker_key(s: &dub_core::Segment) -> &str {
    s.speaker.as_deref().unwrap_or("0")
}

/// Предрасчёт плана укладки по списку реально выводимых сегментов (`segs` в хронологическом порядке).
///
/// Дорожки:
/// - явный `extra["lane"]` уважается;
/// - обычная последовательная речь (в том числе разные спикеры подряд, один спикер, переполнение
///   дубляжа) всегда идёт по Lane 0 — никакого автоматического вытеснения на вторую дорожку;
/// - Lane 1 назначается только при настоящем наложении в оригинале на реплику другого спикера
///   (`prev.end > cur.start + 0.15`) и если Lane 1 свободна.
///
/// Слот (`next_start`):
/// - по умолчанию — старт следующего по хронологии выводимого сегмента (независимо от дорожки);
/// - при настоящем/ручном наложении на другой дорожке — старт следующего сегмента на своей дорожке
///   (разрешаем реальную параллельную речь), либо `total`.
fn plan_segment_slots(segs: &[(usize, &dub_core::Segment)], total: f64) -> Vec<SegmentSlotPlan> {
    let n = segs.len();
    let mut lanes = vec![0usize; n];
    let mut last_end = [f64::NEG_INFINITY; 2];
    for i in 0..n {
        let s = segs[i].1;
        let lane = if let Some(l) = explicit_lane(s) {
            l
        } else {
            let overlaps_other = (0..i).any(|j| {
                let p = segs[j].1;
                p.end > s.start + OVERLAP_EPS_SECS && segment_speaker_key(p) != segment_speaker_key(s)
            });
            if overlaps_other && last_end[1] <= s.start + OVERLAP_EPS_SECS {
                1
            } else {
                0
            }
        };
        lanes[i] = lane;
        last_end[lane] = last_end[lane].max(s.end);
    }

    let mut plans = Vec::with_capacity(n);
    for i in 0..n {
        let s = segs[i].1;
        let lane = lanes[i];
        let next_start = if i + 1 >= n {
            total
        } else {
            let next_s = segs[i + 1].1;
            let concurrent_overlap = lanes[i + 1] != lane && next_s.start < s.end - OVERLAP_EPS_SECS;
            if concurrent_overlap {
                let mut found = total;
                for k in (i + 1)..n {
                    if lanes[k] == lane {
                        found = segs[k].1.start.min(total);
                        break;
                    }
                }
                found
            } else {
                next_s.start.min(total)
            }
        };
        plans.push(SegmentSlotPlan { lane, next_start });
    }
    plans
}

/// Уложить сегменты на 2-дорожечный таймлайн (Субтитры 1 и Субтитры 2) с независимыми курсорами
/// и цифровым суммированием (Digital Summing) одновременной речи.
/// Применяет 10 мс crossfade к краям фраз для устранения кликов, индивидуальный Clip Gain и soft-limiter от перегруза.
fn timeline(placed: &[(f64, PathBuf, f64, usize, f64)], total_dur: f64, out_wav: &Path) -> Result<Vec<(f64, f64)>, String> {
    if placed.is_empty() {
        // тишина total_dur @ 24000.
        let n = (total_dur * 24000.0) as usize;
        wavio::write_mono_f32(out_wav, &vec![0.0f32; n], 24000)?;
        return Ok(Vec::new());
    }
    let mut placed = placed.to_vec();
    placed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // sr берём из первого файла.
    let first = wavio::read_mono_f32(&placed[0].1)?;
    let sr = first.1;
    let mut laid: Vec<(f64, Vec<f32>)> = Vec::with_capacity(placed.len());
    let mut spans: Vec<(f64, f64)> = Vec::with_capacity(placed.len());
    let mut lane_cursors = [0.0f64; 2];
    for (start, wav, _, lane, seg_volume) in &placed {
        let (mut s, ssr) = if *wav == placed[0].1 {
            (first.0.clone(), first.1)
        } else {
            wavio::read_mono_f32(wav)?
        };
        normalize_voice(&mut s, ssr); // все фразы/спикеры к одной громкости

        // Применяем индивидуальную громкость фразы в процентах (0..200%, по умолчанию 100%)
        if (*seg_volume - 100.0).abs() > 0.5 {
            let gain_mul = (*seg_volume as f32) / 100.0;
            for sample in &mut s {
                *sample *= gain_mul;
            }
        }

        // 10ms Crossfade (fade-in & fade-out) для бесшовного стыка без кликов
        let fade_len = ((sr as f64 * 0.010) as usize).min(s.len() / 2);
        if fade_len > 0 {
            for k in 0..fade_len {
                let f = k as f32 / fade_len as f32;
                s[k] *= f;
                let end_k = s.len() - 1 - k;
                s[end_k] *= f;
            }
        }

        let l = *lane % 2;
        let at = start.max(lane_cursors[l]);
        let end = at + s.len() as f64 / sr as f64;

        lane_cursors[l] = end;
        spans.push((at, end));
        laid.push((at, s));
    }
    let max_cursor = lane_cursors[0].max(lane_cursors[1]);
    let len = ((total_dur.max(max_cursor) * sr as f64).ceil()) as usize;
    let mut track = vec![0.0f32; len];
    for (at, s) in &laid {
        let i = (at * sr as f64) as usize;
        let end = (i + s.len()).min(track.len());
        for (k, v) in s.iter().take(end - i).enumerate() {
            track[i + k] += *v;
        }
    }
    // Soft-Knee Peak Limiter вместо жесткого clamp: мягко сатурирует редкие межфразовые суммы
    // при наложении дорожек без внесения прямоугольных ступенек, треска и кликов.
    crate::duck::apply_peak_control_slice(&mut track, -0.2);
    wavio::write_mono_f32(out_wav, &track, sr)?;
    Ok(spans)
}

/// Выровнять ОДНУ фразу к общей громкости, чтобы все спикеры звучали одинаково громко (dialog-gated
/// нормализация): High-Pass (75 Гц) -> De-Esser (6.5 кГц) -> интегральная громкость BS.1770 к -14 LUFS -> Soft-Knee Limiter.
/// РЕШЕНИЕ ЮЗЕРА (EBU R128 best-practice, НЕ копия питона — «гугли best practices, не повторяй за мной»,
/// приказ 2026-07-12): гейн НЕ клэмпится вниз (тихая фраза дожимается, сани-кап +40 dB от раздувания
/// почти-тишины), а редкие пики результата мягко сглаживаются параболическим лимитером (Soft-Knee -0.2 dBFS)
/// вместо жесткого clamp, исключая цифровой хруст и щелчки.
fn normalize_voice(x: &mut [f32], sr: u32) {
    if x.is_empty() {
        return;
    }
    let peak = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if peak < 1e-4 {
        return; // почти тишина -> не трогаем
    }

    // 1. High-Pass фильтр 75 Гц (устранение DC-offset, инфразвука и ударов по микрофону)
    apply_high_pass_filter(x, sr, 75.0);

    // 2. DSP De-Esser (смягчение свистящих сибилянтов «с/ц/щ» и звона TTS на 5.5–8.5 кГц)
    apply_deesser(x, sr);

    // 3. Расчёт целевого гейна через ITU-R BS.1770 LUFS / RMS
    let mut gain: Option<f64> = None;
    if x.len() >= (0.4 * sr as f64) as usize {
        if let Some(li) = integrated_lufs(x, sr) {
            if li.is_finite() && li > -60.0 {
                gain = Some(10f64.powf((-14.0 - li) / 20.0));
            }
        }
    }
    let gain = gain.unwrap_or_else(|| {
        let thr = peak * 0.05;
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for &v in x.iter() {
            if v.abs() > thr {
                sum += (v as f64) * (v as f64);
                cnt += 1;
            }
        }
        let rms = if cnt > 0 {
            (sum / cnt as f64).sqrt()
        } else {
            (x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64).sqrt()
        }
        .max(1e-9);
        10f64.powf(-16.0 / 20.0) / rms
    });
    let gain = gain.min(10f64.powf(40.0 / 20.0)); // сани-кап +40 dB (не раздувать почти-тишину)

    for v in x.iter_mut() {
        *v = (*v as f64 * gain) as f32;
    }

    // 4. Soft-Knee Peak Limiter вместо жесткого clamp (исключает щелчки и гармонический треск)
    crate::duck::apply_peak_control_slice(x, -0.2);
}

/// Применить High-Pass фильтр 2-го порядка (Butterworth) для устранения DC-смещения и инфразвука (<75 Гц).
pub fn apply_high_pass_filter(samples: &mut [f32], sr: u32, cutoff_hz: f64) {
    if samples.is_empty() || sr == 0 {
        return;
    }
    let fc = cutoff_hz.clamp(20.0, sr as f64 * 0.45);
    // Q = 1/sqrt(2) ≈ 0.70710678 для максимально гладкой характеристики Butterworth
    let hp = biquad_high_pass(fc, 0.7071067811865475, sr as f64);
    apply_biquad_in_place(samples, &hp);
}

/// Полосовой биквад-фильтр (Audio EQ Cookbook Bandpass, peak gain = Q).
fn biquad_band_pass(fc: f64, q: f64, sr: f64) -> [f64; 5] {
    let w0 = 2.0 * std::f64::consts::PI * fc / sr;
    let (cw, sw) = (w0.cos(), w0.sin());
    let alpha = sw / (2.0 * q);
    let b0 = alpha;
    let b1 = 0.0;
    let b2 = -alpha;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cw;
    let a2 = 1.0 - alpha;
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]
}

/// Встроенный DSP Split-Band De-Esser: динамически смягчает резкие свистящие согласные («с», «ц», «ш», «щ»)
/// на частотах 5.5–8.5 кГц без глушения гласных и потери яркости голоса.
pub fn apply_deesser(samples: &mut [f32], sr: u32) {
    if samples.is_empty() || sr < 12000 {
        return;
    }
    let fc = (6500.0f64).min(sr as f64 * 0.42);
    let bp_coeffs = biquad_band_pass(fc, 1.4, sr as f64);
    let sibilance = apply_biquad(samples, &bp_coeffs);

    // Коэффициенты огибающей: быстрая атака (1.5 мс) и плавный релиз (20 мс)
    let sr_f = sr as f32;
    let att = (-1.0 / (0.0015 * sr_f)).exp();
    let rel = (-1.0 / (0.020 * sr_f)).exp();
    let att_bb = (-1.0 / (0.005 * sr_f)).exp();
    let rel_bb = (-1.0 / (0.050 * sr_f)).exp();

    let mut env_sib = 0.0f32;
    let mut env_bb = 0.0f32;

    // Порог срабатывания: энергия сибилянтов превышает 28% от широкополосного сигнала (-11 dB)
    // и абсолютный уровень выше -42 dBFS (0.008)
    let threshold_ratio = 0.28f32;
    let abs_threshold = 0.008f32;

    for i in 0..samples.len() {
        let abs_s = sibilance[i].abs();
        let abs_x = samples[i].abs();

        if abs_s > env_sib {
            env_sib = att * env_sib + (1.0 - att) * abs_s;
        } else {
            env_sib = rel * env_sib + (1.0 - rel) * abs_s;
        }

        if abs_x > env_bb {
            env_bb = att_bb * env_bb + (1.0 - att_bb) * abs_x;
        } else {
            env_bb = rel_bb * env_bb + (1.0 - rel_bb) * abs_x;
        }

        let target_ratio = env_bb * threshold_ratio;
        if env_sib > target_ratio && env_sib > abs_threshold {
            let excess = env_sib / target_ratio.max(1e-5);
            // Мягкая компрессия сибилянтов: коэффициент подавления от 1.0 до 0.45 (-7 dB max cut)
            let atten = (1.0 / (1.0 + (excess - 1.0) * 0.8)).clamp(0.40, 1.0);
            // Вычитаем избыток сибилянтной полосы
            samples[i] += (atten - 1.0) * sibilance[i];
        }
    }
}

/// Интегральная громкость ITU-R BS.1770 (LUFS) моно-сигнала: K-weighting (high-shelf + high-pass
/// биквады как в pyloudnorm) -> блоки 400мс с overlap 75% -> абсолютный гейт -70 + относительный -10.
/// None если блоков не осталось (слишком коротко/тихо).
fn integrated_lufs(x: &[f32], sr: u32) -> Option<f64> {
    let hs = biquad_high_shelf(1681.9744509555319, 0.7071752369554196, 4.0, sr as f64);
    let hp = biquad_high_pass(38.13547087613982, 0.5003270373253953, sr as f64);
    let y = apply_biquad(&apply_biquad(x, &hs), &hp);
    let block = (0.4 * sr as f64) as usize;
    let step = (0.1 * sr as f64) as usize;
    if block == 0 || step == 0 || y.len() < block {
        return None;
    }
    let mut zs: Vec<f64> = Vec::new();
    let mut i = 0;
    while i + block <= y.len() {
        let ms: f64 = y[i..i + block].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / block as f64;
        zs.push(ms);
        i += step;
    }
    if zs.is_empty() {
        return None;
    }
    let loud = |z: f64| -0.691 + 10.0 * (z.max(1e-12)).log10();
    // абсолютный гейт -70 LUFS
    let abs_gated: Vec<f64> = zs.iter().copied().filter(|&z| loud(z) >= -70.0).collect();
    if abs_gated.is_empty() {
        return None;
    }
    let mean_abs = abs_gated.iter().sum::<f64>() / abs_gated.len() as f64;
    let rel_thr = loud(mean_abs) - 10.0;
    let rel_gated: Vec<f64> = abs_gated.into_iter().filter(|&z| loud(z) >= rel_thr).collect();
    if rel_gated.is_empty() {
        return None;
    }
    let mean_rel = rel_gated.iter().sum::<f64>() / rel_gated.len() as f64;
    Some(loud(mean_rel))
}

/// Биквад-фильтр прямой формы I на месте (in-place).
fn apply_biquad_in_place(x: &mut [f32], c: &[f64; 5]) {
    let [b0, b1, b2, a1, a2] = *c;
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for sample in x.iter_mut() {
        let xn = *sample as f64;
        let yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = xn;
        y2 = y1;
        y1 = yn;
        *sample = yn as f32;
    }
}

/// Биквад-фильтр прямой формы I (b/a нормированы на a0). Возвращает отфильтрованный сигнал.
fn apply_biquad(x: &[f32], c: &[f64; 5]) -> Vec<f32> {
    let [b0, b1, b2, a1, a2] = *c;
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut out = Vec::with_capacity(x.len());
    for &xn in x {
        let xn = xn as f64;
        let yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = xn;
        y2 = y1;
        y1 = yn;
        out.push(yn as f32);
    }
    out
}

/// High-shelf биквад (pyloudnorm K-weighting stage 1). Коэффы [b0,b1,b2,a1,a2] нормированы на a0.
fn biquad_high_shelf(fc: f64, q: f64, gain_db: f64, sr: f64) -> [f64; 5] {
    let a = 10f64.powf(gain_db / 40.0);
    let w0 = 2.0 * std::f64::consts::PI * fc / sr;
    let (cw, sw) = (w0.cos(), w0.sin());
    let alpha = sw / (2.0 * q);
    let am = a - 1.0;
    let ap = a + 1.0;
    let sa = 2.0 * a.sqrt() * alpha;
    let b0 = a * (ap + am * cw + sa);
    let b1 = -2.0 * a * (am + ap * cw);
    let b2 = a * (ap + am * cw - sa);
    let a0 = ap - am * cw + sa;
    let a1 = 2.0 * (am - ap * cw);
    let a2 = ap - am * cw - sa;
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]
}

/// High-pass биквад (pyloudnorm K-weighting stage 2, RLB). Коэффы нормированы на a0.
fn biquad_high_pass(fc: f64, q: f64, sr: f64) -> [f64; 5] {
    let w0 = 2.0 * std::f64::consts::PI * fc / sr;
    let (cw, sw) = (w0.cos(), w0.sin());
    let alpha = sw / (2.0 * q);
    let b0 = (1.0 + cw) / 2.0;
    let b1 = -(1.0 + cw);
    let b2 = (1.0 + cw) / 2.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cw;
    let a2 = 1.0 - alpha;
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]
}

/// E2E-верификация капшенов без TTS/аудио: собрать ASS из Project и вжечь блюр+сабы в captioned.mp4.
/// Используется примером verify_captions (реальные кадры порт-vs-эталон). Порт captions.build+burn
/// call-site pipeline.run, но БЕЗ аудио-ветки.
pub(crate) fn build_and_burn_captions(
    proj: &Project,
    input: &Path,
    out_ass: &Path,
    captioned: &Path,
    fonts_dir: &Path,
    vw: i64,
    vh: i64,
    total: f64,
    src_codec: &str,
) -> Result<(), String> {
    dub_captions::set_fonts_dir(fonts_dir);
    let sub_covers = build_ass(proj, out_ass, vw, vh, total)?;
    let mut blur_boxes = collect_blur_boxes(proj);
    blur_boxes.extend(sub_covers.iter().map(cover_to_blur));
    dub_captions::burn(
        input,
        out_ass,
        captioned,
        &blur_boxes,
        Some((vw, vh)),
        proj.render.blur,
        true,
        true,
        proj.render.burn_cq,
        Some(src_codec),
        proj.render.blur_sigma,
    )
}

/// Блюр-подложка под нашим субтитром -> BlurBox (fill=None -> gblur). Старые band-боксы не трогаем.
pub(crate) fn cover_to_blur(c: &dub_captions::SubCover) -> BlurBox {
    BlurBox { x: c.x, y: c.y, w: c.w, h: c.h, t0: c.t0, t1: c.t1, fill: None }
}

/// Собрать ASS через dub-captions из Project. Порт captions.build call-site pipeline.run. Возвращает
/// габариты подложек под дублированными субтитрами (для блюр-подложки; см. SubCover).
pub(crate) fn build_ass(proj: &Project, out_ass: &Path, vw: i64, vh: i64, total: f64) -> Result<Vec<dub_captions::SubCover>, String> {
    let titles: Vec<CapTitle> = proj.captions.titles.iter().map(map_title).collect();
    let sub_style = proj.captions.sub_style.as_ref().map(map_sub_style);
    // sub_y дефолт vh*0.84 если не задан (как pipeline.py: не затирать edited/pinned sub_y).
    let sub_y = proj.captions.sub_y.unwrap_or((vh as f64 * 0.84) as i64);
    // PER-SEGMENT Y-RIDE (порт pipeline.py 616-631). Каждую дублированную строку кладём на y, где в этот
    // момент была ОРИГИНАЛЬНАЯ полоса сабов, чтобы наш текст/плашка НАКРЫЛИ заблюренный оригинал (а не
    // висели на одной фикс-линии, пока блюр другой строки просвечивает). Источник полосы —
    // persisted blur_boxes. Питон медианит per-segment seg_y (pipeline.py 757-765) ТОЛЬКО по caption_boxes
    // (субтитр-полоса из analyze_layout), а НЕ по всему blur-набору — титры/таглайны/group туда не входят.
    // Порт складывает всё в blur_boxes, поэтому band-подмножество помечено compose.rs маркером extra["band"]
    // (= питоновский caption_boxes-производный band_blur). seg_y едет ТОЛЬКО по нему. Без такого — верхний
    // title/tagline-блюр в нижней половине кадра затягивал медиану вверх и строка садилась мимо полосы
    // Fallback (старые проекты без
    // маркера / ручной blur из редактора): весь blur-набор, как было — иначе потеряли бы band целиком.
    let all_band: Vec<&dub_core::BlurBox> =
        proj.captions.blur_boxes.iter().filter(|b| !b.hidden).collect();
    let tagged: Vec<&dub_core::BlurBox> = all_band
        .iter()
        .copied()
        .filter(|b| b.extra.get("band").and_then(|v| v.as_bool()).unwrap_or(false))
        .collect();
    let band: Vec<&dub_core::BlurBox> = if tagged.is_empty() { all_band } else { tagged };
    let no_band = band.len() < 3; // нет повторяющейся ОРИГИНАЛЬНОЙ полосы -> не на что ехать
    let cap_lo = 0.40 * vw as f64;
    let cap_hi = 0.60 * vw as f64;
    let seg_y = |st: f64, en: f64| -> i64 {
        if proj.captions.sub_y_locked || no_band || proj.captions.sub_y.is_some() {
            return sub_y; // editor-pinned или задан sub_y -> строго выбранная высота
        }
        // медиана y-центров band-боксов, перекрывающих сегмент по времени, центрированных по X,
        // в нижней половине кадра (ехать на нижнюю оригинальную полосу, не на верхний оверлей).
        let mut ys: Vec<f64> = band
            .iter()
            .filter(|b| {
                let cyb = b.y as f64 + b.h as f64 / 2.0;
                (b.t0 as f64) < en + 0.3
                    && (b.t1 as f64) > st - 0.3
                    && (b.x as f64) < cap_hi
                    && (b.x as f64 + b.w as f64) > cap_lo
                    && cyb >= 0.45 * vh as f64
            })
            .map(|b| b.y as f64 + b.h as f64 / 2.0)
            .collect();
        if ys.is_empty() {
            return sub_y;
        }
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ys[ys.len() / 2] as i64
    };
    // Per-segment CaptionOverride: карта seg_id -> текст-оверрайд (редактор дал свой текст строки).
    // Порт продуктового требования «научить build_ass читать overrides»: питоновский write_artifacts
    // overrides в план НЕ прокидывает (хранит round-trip), поэтому текст-оверрайд — Rust-улучшение поверх
    // источника истины: если для сегмента задан override.text, рисуем ЕГО вместо tgt_text. Стилевые
    // per-seg поля (override.style/x/y/w/fs) сохраняются в Project, но в ASS-строку пока не вплетаются —
    // dub-captions строит субтитр из общего sub_style; это совпадает с питоном (тоже не рендерит их).
    let overrides: std::collections::HashMap<&str, &str> = proj
        .captions
        .overrides
        .iter()
        .filter_map(|o| o.text.as_deref().map(|t| (o.seg_id.as_str(), t)))
        .collect();
    let is_dub = proj.mode == "dub" || proj.mode == "voiceover";
    // Режим «без субтитров» (subs.mode=none) -> НЕ рисуем строки субтитров вообще. Титры/локализация
    // экранного текста живут отдельно (proj.captions.titles) и не затрагиваются. Раньше build_ass
    // рендерил сегменты безусловно -> в режиме «без субтитров» они всё равно прожигались (баг-репорт).
    let subs: Vec<Sub> = if proj.subs.mode == "none" {
        Vec::new()
    } else {
        proj.segments
            .iter()
            .filter(|s| {   // hidden -> нет субтитра; keep_original -> играет оригинал, субтитра нет (порт write_artifacts)
                !s.extra.get("hidden").and_then(|v| v.as_bool()).unwrap_or(false)
                    && !s.extra.get("keep_original").and_then(|v| v.as_bool()).unwrap_or(false)
            })
            .map(|s| {
                let tgt = match overrides.get(s.id.as_str()) {
                    Some(t) => strip_higgs_tags(t),
                    None => {
                        let t = strip_higgs_tags(&s.tgt_text);
                        if !t.is_empty() {
                            t
                        } else {
                            strip_higgs_tags(&s.src_text)
                        }
                    }
                };
                (s, tgt)
            })
            .map(|(s, tgt)| (s, crate::subs_text::lines(&proj.subs.mode, is_dub, s, &tgt)))
            .filter(|(_, l)| !l.primary.is_empty())
            .map(|(s, l)| {
                let end = if s.end > 0.0 { s.end } else { total };
                let words: Option<Vec<(String, f64, f64)>> = s.extra.get("words").and_then(|v| v.as_array()).map(|arr| {
                    arr.iter().filter_map(|w| {
                        let text = w.get("word").or_else(|| w.get("w")).or_else(|| w.get("text")).and_then(|x| x.as_str())?;
                        let st = w.get("start").or_else(|| w.get("s")).and_then(|x| x.as_f64())?;
                        let en = w.get("end").or_else(|| w.get("e")).and_then(|x| x.as_f64())?;
                        Some((text.to_string(), st, en))
                    }).collect()
                }).filter(|v: &Vec<(String, f64, f64)>| !v.is_empty());
                Sub {
                    start: s.start,
                    end,
                    tgt: l.primary,
                    y: Some(seg_y(s.start, end)),
                    words,
                    secondary: l.secondary,
                }
            })
            .collect()
    };
    let secondary = (proj.subs.mode == "bilingual").then(|| secondary_look(&proj.subs.bilingual));

    let preset = proj.captions.preset.name.clone();
    let caption_style = preset.as_deref().filter(|n| *n != "match");
    let args = dub_captions::BuildArgs {
        preset: caption_style,
        titles: &titles,
        subs: &subs,
        max_lines: 2,
        sub_y: Some(sub_y),
        sub_style: sub_style.as_ref(),
        caption_style,
        caption_plate: proj.captions.preset.plate.as_deref(),
        caption_reveal: proj.captions.preset.reveal.as_deref(),
        caption_font: proj.captions.preset.font.as_deref(),
        sub_px: proj
            .captions
            .raw_plan
            .get("sub_px")
            .and_then(|v| v.as_i64()),
        secondary: secondary.as_ref(),
    };
    dub_captions::build(vw, vh, out_ass, args)
}

fn secondary_look(b: &dub_core::Bilingual) -> dub_captions::Secondary {
    dub_captions::Secondary {
        below: b.order != dub_core::ORDER_ORIGINAL_TOP,
        size_pct: b.secondary.size_pct,
        color: b.secondary.color.clone(),
        opacity: b.secondary.opacity,
    }
}

/// Blur-боксы из Project (project.captions.blur_boxes, hidden исключаются). Порт caption_plan blur_boxes.
/// В режиме «без субтитров» (subs.mode=none) НЕ блюрим band-полосу (место оригинальных субтитров) — раз
/// мы не накладываем свои субтитры, незачем и закрашивать оригинал (баг-репорт: лишний блюр + прогон).
/// OCR-блюр экранного текста/титров (не-band) остаётся — локализация картинки от субтитров не зависит.
fn collect_blur_boxes(proj: &Project) -> Vec<BlurBox> {
    let drop_band = proj.subs.mode == "none";
    proj.captions
        .blur_boxes
        .iter()
        .filter(|b| !b.hidden)
        .filter(|b| !(drop_band && b.extra.get("band").and_then(|v| v.as_bool()).unwrap_or(false)))
        .map(|b| BlurBox { x: b.x, y: b.y, w: b.w, h: b.h, t0: b.t0, t1: b.t1, fill: b.fill.clone() })
        .collect()
}

fn map_title(t: &CoreTitle) -> CapTitle {
    CapTitle {
        text: if !t.tgt.is_empty() { t.tgt.clone() } else { t.text.clone() },
        bbox: t.bbox.clone(),
        color: t.color.clone(),
        bg: t.bg.clone(),
        font: t.font.clone(),
        italic: t.italic,
        align: t.align.clone(),
        start: t.start,
        end: t.end,
        lh: t.lh,
        solid: t.solid,
        bold: t.bold,
        size_px: t.size_px,
        outline: t.outline.clone(),
        outline_w: t.outline_w,
        shadow_dir: t.shadow_dir,
        uppercase: t.uppercase,
    }
}

fn map_sub_style(s: &CoreSubStyle) -> CapSubStyle {
    // background берём из extra (vision кладёт "background"); scene_* тоже могут быть в extra/типизированы.
    let bg = s
        .extra
        .get("background")
        .and_then(|v| v.as_str())
        .map(|x| x.to_string());
    let size_frac = s.extra.get("size_frac").and_then(|v| v.as_f64());
    CapSubStyle {
        color: s.color.clone(),
        background: bg,
        outline: Some(s.outline.clone()),
        outline_w: s.outline_w,
        shadow_dir: s.shadow_dir,
        bold: s.bold,
        italic: s.italic,
        uppercase: s.uppercase,
        align: s.align.clone(),
        font: s.font.clone(),
        n_lines: s.n_lines,
        size_frac,
        size_px: s.size_px,
        scene_color: s.scene_color.clone(),
        scene_flat: s.scene_flat,
        solid: s.extra.get("solid").and_then(|v| v.as_bool()).unwrap_or(false),
        // plate/plate_color из extra (PATCH caption их кладёт).
        plate: s.extra.get("plate").and_then(|v| v.as_bool()),
        plate_color: s
            .extra
            .get("plate_color")
            .and_then(|v| v.as_str())
            .map(|x| x.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dub_core::{BlurBox as CoreBlurBox, Segment};

    fn bb(x: i64, y: i64, w: i64, h: i64, t0: f64, t1: f64, band: bool) -> CoreBlurBox {
        let mut b = CoreBlurBox {
            x, y, w, h, t0, t1, hidden: false, fill: None, extra: Default::default(),
        };
        if band {
            b.extra.insert("band".into(), Value::Bool(true));
        }
        b
    }

    fn seg(id: &str, start: f64, end: f64, tgt: &str) -> Segment {
        // ..Default::default() для полей вне интереса теста (id/тайминги/tgt) — устойчиво к добавлению
        // новых полей Segment смежными подсистемами (напр. ckpt чекпоинтинга).
        Segment {
            id: id.into(),
            start,
            end,
            src_text: tgt.into(),
            tgt_text: tgt.into(),
            ..Default::default()
        }
    }

    // Y самого раннего S-субтитра (наш дублированный) в ASS: \pos(cx,cy) -> cy.
    fn first_sub_y(ass: &str) -> i64 {
        for l in ass.lines() {
            if l.starts_with("Dialogue:") && l.contains(",S,") {
                if let Some(i) = l.find("\\pos(") {
                    let rest = &l[i + 5..];
                    let close = rest.find(')').unwrap();
                    let inner = &rest[..close];
                    let cy: i64 = inner.split(',').nth(1).unwrap().trim().parse().unwrap();
                    return cy;
                }
            }
        }
        panic!("нет S-субтитра с \\pos в ASS:\n{ass}");
    }

    fn build_to_string(proj: &Project, vw: i64, vh: i64) -> String {
        let dir = std::env::temp_dir()
            .join(format!("render_segy_{}_{}.ass", std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        build_ass(proj, &dir, vw, vh, 44.77).unwrap();
        let s = std::fs::read_to_string(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);
        s
    }

    // ducks_ru (ru→en), кадр s0 «SUBSCRIPTION.»: верхний title/tagline-блюр (cy≈438,464)
    // сидит в НИЖНЕЙ половине 824-кадра (>=0.45vh=371) вместе с настоящей полосой (cy≈630-642). Питон медианит
    // seg_y ТОЛЬКО по caption_boxes (полоса). Band-боксы помечены extra["band"], seg_y едет только
    // по ним -> строка на полосе, плашка (BorderStyle=3) обнимает текст там же, блюр оригинала накрыт.
    // Две фразы разной входной громкости после normalize_voice звучат одинаково (RMS сходится) —
    // все спикеры на выходе на одном уровне.
    #[test]
    fn normalize_equalizes_speaker_loudness() {
        let sr = 24000u32;
        let sine = |amp: f32| -> Vec<f32> {
            (0..sr) // 1 c
                .map(|i| amp * (2.0 * std::f64::consts::PI * 180.0 * i as f64 / sr as f64).sin() as f32)
                .collect()
        };
        let rms = |x: &[f32]| (x.iter().map(|&v| (v * v) as f64).sum::<f64>() / x.len() as f64).sqrt();
        let mut loud = sine(0.8);
        let mut quiet = sine(0.08);
        normalize_voice(&mut loud, sr);
        normalize_voice(&mut quiet, sr);
        let (rl, rq) = (rms(&loud), rms(&quiet));
        // после выравнивания уровни должны сойтись (dialog-gated нормализация); пики держит финальный
        // media::loudnorm true-peak лимитер на смиксованной дорожке (пофразного клэмпа нет — решение юзера).
        assert!((rl - rq).abs() / rl.max(1e-9) < 0.15, "уровни должны сойтись: loud={rl:.4} quiet={rq:.4}");
    }

    #[test]
    fn seg_y_rides_band_not_tagline_ducks() {
        let (vw, vh) = (464i64, 824i64);
        let mut proj = Project::default();
        proj.mode = "dub".into();
        proj.subs.mode = "translate".into(); // включить субтитры (subs=none даёт пустой ASS с фикса #47)
        proj.captions.sub_y = Some(634);
        proj.captions.sub_y_locked = false;
        // sub_style как у ducks: белый Oswald caps на тёмной полосе (vision background -> BorderStyle=3).
        let mut ss = CoreSubStyle::default();
        ss.color = "#FFFFFF".into();
        ss.bold = true;
        ss.uppercase = true;
        ss.font = Some("Oswald".into());
        ss.extra.insert("background".into(), Value::String("#000000".into()));
        proj.captions.sub_style = Some(ss);
        // Покадровый таглайн cy≈437/464 (10 боксов, НЕ band) равен по числу настоящей полосе
        // cy≈630-686 (9 боксов, band): без разделения списков таглайн затянул бы медиану.
        let mut boxes = Vec::new();
        for t in [1.75, 2.0, 2.25, 2.5, 2.75].iter() {
            boxes.push(bb(161, 427, 140, 21, *t, *t + 0.25, false)); // таглайн стр.1 cy=437
            boxes.push(bb(42, 453, 378, 22, *t, *t + 0.25, false));  // таглайн стр.2 cy=464 (широкая)
        }
        for (cy, t) in [(630.0, 1.75), (630.0, 2.0), (641.0, 2.25), (641.0, 2.5),
                        (641.0, 2.75), (641.0, 3.0), (652.0, 1.75), (652.0, 2.0), (686.0, 2.5)]
        {
            let y = cy as i64 - 9;
            boxes.push(bb(120, y, 220, 19, t, t + 0.25, true)); // полоса
        }
        proj.captions.blur_boxes = boxes;
        proj.segments = vec![
            seg("s0", 2.22, 2.80, "SUBSCRIPTION."), // окно 4-й word-группы s0
        ];
        let ass = build_to_string(&proj, vw, vh);
        let y = first_sub_y(&ass);
        assert!(
            (630..=650).contains(&y),
            "строка должна ехать на полосу оригинала (~640), а не на таглайн (~464): y={y}\n{ass}"
        );
        // плашка обнимает текст: S-style несёт BorderStyle=3 (плашка = обводка вокруг текста той же строки).
        let s_style = ass.lines().find(|l| l.starts_with("Style: S,")).unwrap();
        assert!(s_style.contains(",3,11,"), "плашка = BorderStyle=3 в стиле строки: {s_style}");
    }

    // Fallback: проект без маркеров band (ручной blur из редактора) — seg_y работает по всему
    // blur-набору. Здесь только полоса без тегов -> едет на неё.
    #[test]
    fn seg_y_fallback_untagged_boxes() {
        let (vw, vh) = (464i64, 824i64);
        let mut proj = Project::default();
        proj.mode = "dub".into();
        proj.subs.mode = "translate".into(); // включить субтитры (subs=none даёт пустой ASS с фикса #47)
        proj.captions.sub_y = Some(634);
        let mut boxes = Vec::new();
        for t in [0.75, 1.0, 1.25, 1.5].iter() {
            boxes.push(bb(120, 631, 220, 19, *t, *t + 0.25, false)); // НЕ помечены band
        }
        proj.captions.blur_boxes = boxes;
        proj.segments = vec![seg("s0", 1.0, 1.5, "TEXT")];
        let ass = build_to_string(&proj, vw, vh);
        let y = first_sub_y(&ass);
        assert!((630..=650).contains(&y), "fallback: без маркеров едем по всему набору: y={y}");
    }

    #[test]
    fn test_strip_higgs_tags_basic() {
        assert_eq!(strip_higgs_tags("<|emotion:anger|>Привет мир!"), "Привет мир!");
        assert_eq!(strip_higgs_tags("<|style:whispering|>Тихий шепот"), "Тихий шепот");
        assert_eq!(strip_higgs_tags("Начало <|prosody:pause|> конец."), "Начало конец.");
        assert_eq!(strip_higgs_tags("<|sfx:laughter|>Haha, смешная шутка!"), "Haha, смешная шутка!");
        assert_eq!(strip_higgs_tags("<|emotion:fear|><|style:shouting|> Помогите! <|prosody:speed_fast|>"), "Помогите!");
        assert_eq!(strip_higgs_tags("Обычный текст без тегов."), "Обычный текст без тегов.");
        assert_eq!(strip_higgs_tags("<|emotion:sadness|>"), "");

        // Подсчет реальных букв без раздувания тегами
        assert_eq!(count_speech_chars("<|emotion:anger|>Привет мир!"), 9); // "Приветмир" = 9 букв
        assert_eq!(count_speech_chars("<|style:whispering|>Тихий шепот"), 10);
        assert_eq!(count_speech_chars("<|emotion:fear|><|style:shouting|> Помогите! <|prosody:speed_fast|>"), 8);
        assert_eq!(count_speech_chars("<|emotion:sadness|>"), 0);
    }

    #[test]
    fn test_build_ass_strips_higgs_tags() {
        let (vw, vh) = (1080i64, 1920i64);
        let mut proj = Project::default();
        proj.mode = "dub".into();
        proj.subs.mode = "translate".into();
        proj.segments = vec![
            seg("s0", 1.0, 2.0, "<|emotion:anger|>Сердитая фраза!"),
            seg("s1", 2.5, 3.5, "<|sfx:laughter|>Haha, смешно!"),
        ];
        let ass = build_to_string(&proj, vw, vh);
        assert!(ass.contains("Сердитая фраза!"));
        assert!(ass.contains("Haha, смешно!"));
        assert!(!ass.contains("<|emotion:anger|>"));
        assert!(!ass.contains("<|sfx:laughter|>"));
    }

    #[test]
    fn test_high_pass_filter_attenuation() {
        let sr = 24000u32;
        let n = sr as usize;
        let mut sub_bass = vec![0.0f32; n];
        let mut mid_tone = vec![0.0f32; n];

        // 30 Гц инфразвук (должен быть сильно ослаблен фильтром 75 Гц)
        for (i, s) in sub_bass.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            *s = (2.0 * std::f64::consts::PI * 30.0 * t).sin() as f32;
        }

        // 1000 Гц тон (должен пройти без изменений)
        for (i, s) in mid_tone.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            *s = (2.0 * std::f64::consts::PI * 1000.0 * t).sin() as f32;
        }

        let rms = |x: &[f32]| (x.iter().map(|&v| (v * v) as f64).sum::<f64>() / x.len() as f64).sqrt();
        let orig_sub_rms = rms(&sub_bass);
        let orig_mid_rms = rms(&mid_tone);

        apply_high_pass_filter(&mut sub_bass, sr, 75.0);
        apply_high_pass_filter(&mut mid_tone, sr, 75.0);

        let filtered_sub_rms = rms(&sub_bass);
        let filtered_mid_rms = rms(&mid_tone);

        // Ослабление 30 Гц более чем на 12 дБ (в 4+ раза)
        assert!(filtered_sub_rms < orig_sub_rms * 0.25, "HPF 75Hz must attenuate 30Hz: {filtered_sub_rms} vs {orig_sub_rms}");
        // 1000 Гц проходит практически без изменений (< 2% дельта)
        assert!((filtered_mid_rms - orig_mid_rms).abs() / orig_mid_rms < 0.02, "1000Hz should pass transparently");
    }

    #[test]
    fn test_deesser_dynamic_attenuation() {
        let sr = 24000u32;
        let n = sr as usize;
        let mut sibilant_burst = vec![0.0f32; n];

        // Имитируем всплеск резкого сибилянта «с» (6.5 кГц) поверх речи 300 Гц
        for (i, s) in sibilant_burst.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            let vowel = (2.0 * std::f64::consts::PI * 300.0 * t).sin() as f32 * 0.4;
            let sib = if (0.3..=0.6).contains(&t) {
                (2.0 * std::f64::consts::PI * 6500.0 * t).sin() as f32 * 0.8 // резкий свист
            } else {
                0.0
            };
            *s = vowel + sib;
        }

        let peak_before = sibilant_burst[(0.35 * sr as f64) as usize..(0.55 * sr as f64) as usize]
            .iter().fold(0.0f32, |m, &v| m.max(v.abs()));

        apply_deesser(&mut sibilant_burst, sr);

        let peak_after = sibilant_burst[(0.35 * sr as f64) as usize..(0.55 * sr as f64) as usize]
            .iter().fold(0.0f32, |m, &v| m.max(v.abs()));

        // Де-эссер должен динамически поджать резкий сибилянтный пик
        assert!(peak_after < peak_before * 0.85, "De-Esser must tame harsh sibilance: {peak_after} vs {peak_before}");
    }

    #[test]
    fn test_smart_word_bounds_trim_and_sync() {
        let mut s = seg("s0", 10.0, 15.0, "I don't believe you at all");
        let words = serde_json::json!([
            { "word": "I", "start": 10.40, "end": 10.60 },
            { "word": "don't", "start": 10.65, "end": 11.00 },
            { "word": "believe", "start": 11.05, "end": 11.80 },
            { "word": "you", "start": 11.85, "end": 12.30 },
            { "word": "at", "start": 12.35, "end": 12.60 },
            { "word": "all", "start": 12.65, "end": 13.10 }
        ]);
        s.extra.insert("words".into(), words);

        let segs = vec![(0, &s)];

        // Без капа (cap = 10.0) -> срез строго по первому и последнему слову
        let (ws, we, txt) = smart_word_bounds(&s, 10.0, &segs, "0").expect("should find bounds");
        assert!((ws - 10.38).abs() < 0.001); // 10.40 - 0.020
        assert!((we - 13.13).abs() < 0.001); // 13.10 + 0.030
        assert_eq!(txt.as_deref(), Some("I don't believe you at all"));

        // С капом 1.5с (cap = 1.5) -> обрезка по капу и синхронизация текста
        // ws = 10.38, trim_end = 10.38 + 1.5 = 11.88
        // Слова до 11.88 + 0.10 (11.98): "I", "don't", "believe" (end 11.80)
        let (ws2, we2, txt2) = smart_word_bounds(&s, 1.5, &segs, "0").expect("should find bounds");
        assert!((ws2 - 10.38).abs() < 0.001);
        assert!((we2 - 11.88).abs() < 0.001);
        assert_eq!(txt2.as_deref(), Some("I don't believe"));
    }

    #[test]
    fn test_smart_word_bounds_short_context_pad() {
        let mut s = seg("s0", 5.0, 5.8, "Stop!");
        let words = serde_json::json!([
            { "word": "Stop!", "start": 5.20, "end": 5.60 }
        ]);
        s.extra.insert("words".into(), words);
        let segs = vec![(0, &s)];

        // Чистая речь 0.4с (5.18..5.63). Контекстный паддинг расширяет до >= 0.8с, если нет других спикеров
        let (ws, we, txt) = smart_word_bounds(&s, 10.0, &segs, "0").expect("should pad short");
        assert!(we - ws >= 0.8, "duration should be padded: {}", we - ws);
        assert_eq!(txt.as_deref(), Some("Stop!"));
    }

    #[test]
    fn test_smart_word_bounds_without_words_fallback() {
        // Фраза без Whisper-слов (создана вручную или импортирована из SRT): 10.0 .. 10.4 (0.4с)
        let s = seg("s0", 10.0, 10.4, "Нет!");
        let segs = vec![(0, &s)];

        let (ws, we, txt) = smart_word_bounds(&s, 10.0, &segs, "0").expect("should expand without words");
        assert!((ws - 9.70).abs() < 0.001, "ws should be 9.70: got {ws}");
        assert!((we - 10.70).abs() < 0.001, "we should be 10.70: got {we}");
        assert!((we - ws - 1.00).abs() < 0.001, "duration should be 1.0s");
        assert_eq!(txt.as_deref(), Some("Нет!"));
    }

    #[test]
    fn test_smart_word_bounds_asymmetric_padding() {
        // Фраза 10.0 .. 10.4 (0.4с). Слева чужой спикер до 9.90 (свободно только 0.10с).
        // Алгоритм должен компенсировать нехватку расширением вправо на 0.50с.
        let s0 = seg("s0", 10.0, 10.4, "Да");
        let mut s_other = seg("s_other", 8.0, 9.90, "Другой спикер");
        s_other.speaker = Some("1".to_string());
        let segs = vec![(0, &s0), (1, &s_other)];

        let (ws, we, _) = smart_word_bounds(&s0, 10.0, &segs, "0").expect("should pad asymmetrically");
        assert!((ws - 9.90).abs() < 0.001, "ws should stop at 9.90 (left limit): got {ws}");
        assert!((we - 10.90).abs() < 0.001, "we should expand to 10.90 (compensating right): got {we}");
        assert!((we - ws - 1.00).abs() < 0.001, "duration should be exactly 1.0s");
    }

    #[test]
    fn test_smart_word_bounds_sandwiched_fallback() {
        // Фраза 10.0 .. 10.3 (0.3с) зажата между репликами спикера "1" (9.0..10.0 и 10.3..11.0)
        let s0 = seg("s0", 10.0, 10.3, "Ой");
        let mut s_left = seg("sl", 9.0, 10.0, "Слева");
        s_left.speaker = Some("1".to_string());
        let mut s_right = seg("sr", 10.3, 11.0, "Справа");
        s_right.speaker = Some("1".to_string());
        let segs = vec![(0, &s0), (1, &s_left), (2, &s_right)];

        // Расширяться некуда, длительность 0.3с < 0.5с -> безопасный откат на None
        let res = smart_word_bounds(&s0, 10.0, &segs, "0");
        assert!(res.is_none(), "sandwiched phrase < 0.5s must safely return None");
    }

    #[test]
    fn test_smart_word_bounds_respects_same_speaker_neighbor() {
        // Две соседние короткие фразы ОДНОГО спикера "0": расширение s0 не должно заходить на s1.
        let s0 = seg("s0", 10.0, 10.6, "Привет");
        let s1 = seg("s1", 10.65, 11.2, "Друг");
        let segs = vec![(0, &s0), (1, &s1)];

        let (ws, we, _) = smart_word_bounds(&s0, 10.0, &segs, "0").expect("should expand leftward only");
        assert!(we <= 10.65 + 1e-6, "must not expand into same-speaker neighbor: we={we}");
        assert!(ws < 10.0, "should compensate by expanding left: ws={ws}");
    }

    #[test]
    fn test_seg_is_clean_detects_untranslated_overlap_and_normalizes_speaker() {
        let mut s0 = seg("s0", 1.0, 3.0, "Hello");
        s0.speaker = Some("Alice".into());
        let mut s_same_case = seg("s1", 1.5, 2.5, "Same speaker");
        s_same_case.speaker = Some(" alice ".into());
        let all_same = vec![(0, &s0), (1, &s_same_case)];
        assert!(seg_is_clean(&s0, "Alice", &all_same));

        let mut s_other_untranslated = seg("s2", 2.0, 2.8, "Overlap");
        s_other_untranslated.speaker = Some("Bob".into());
        s_other_untranslated.tgt_text = String::new();
        let all_overlap = vec![(0, &s0), (1, &s_other_untranslated)];
        assert!(!seg_is_clean(&s0, "Alice", &all_overlap));
    }

    #[test]
    fn test_sync_words_text_until_tight_30ms_margin() {
        let mut s = seg("s0", 10.0, 13.0, "one two three");
        s.extra.insert(
            "words".into(),
            serde_json::json!([
                { "word": "one", "start": 10.0, "end": 10.5 },
                { "word": "two", "start": 10.6, "end": 11.02 },
                { "word": "three", "start": 11.05, "end": 11.08 }
            ]),
        );
        // trim_end = 11.00 -> margin 0.03 -> 11.03 includes "two" (11.02) and excludes "three" (11.08)
        assert_eq!(sync_words_text_until(&s, 11.00).as_deref(), Some("one two"));
    }

    #[test]
    fn test_calc_vo_lead_in_thresholds() {
        assert_eq!(calc_vo_lead_in(false, true, 0.0, 3.0), 0.0);
        assert_eq!(calc_vo_lead_in(true, false, 0.0, 3.0), 0.0);
        assert_eq!(calc_vo_lead_in(true, true, 0.0, 0.6), 0.0);
        assert_eq!(calc_vo_lead_in(true, true, 0.0, 1.0), 0.30);
        assert_eq!(calc_vo_lead_in(true, true, 0.0, 2.0), 0.60);
    }

    #[test]
    fn test_qc_check_text_via_asr_qc_core() {
        let eval = |exp, heard, tgt| {
            crate::asr_qc::evaluate(&crate::asr_qc::QcInput {
                expected: exp,
                src_text: "",
                ref_text: None,
                heard,
                tgt_lang: tgt,
                src_lang: "",
                meta: None,
                langid_windows: &[],
                has_speech_energy: true,
            })
            .map(|v| v.reason)
        };
        assert_eq!(eval("Привет как твои дела", "Привет как твои дела", "ru"), None);
        assert_eq!(eval("Привет как твои дела", "Привет как", "ru"), Some("обрыв конца"));
        assert_eq!(eval("Привет как твои дела", "Совершенно другой текст тут", "ru"), Some("низкое совпадение"));
        assert_eq!(eval("Да", "Да", "ru"), None);
        assert_eq!(eval("О", "ООООООООО", "ru"), Some("лишняя речь/повтор"));
        assert_eq!(eval("我不知道你在说什么", "我不知道你在说什么", "zh"), None);
        assert_eq!(eval("我不知道你在说什么", "今天天气很好啊", "zh"), Some("низкое совпадение"));
    }

    #[test]
    fn test_clean_speech_text_prompts_and_tags() {
        assert_eq!(clean_speech_text("[native Russian speaker] Привет мир!"), "Привет мир!");
        assert_eq!(clean_speech_text("(slowly pace) Спокойная речь."), "Спокойная речь.");
        assert_eq!(clean_speech_text("<|emotion:anger|>[whisper] (calm) Смесь тегов!"), "Смесь тегов!");
        assert_eq!(clean_speech_text("[prompt 1] Текст [prompt 2] продолжение"), "Текст продолжение");
        assert_eq!(clean_speech_text("(prompt 1) Текст (prompt 2) конец"), "Текст конец");
        assert_eq!(count_speech_chars("[native Russian speaker] Привет"), 6);
        assert_eq!(count_speech_chars("(slowly pace) Привет"), 6);
    }

    #[test]
    fn test_extract_phrase_prompts() {
        let text_drama = "[whisper] [happy] Привет!";
        assert_eq!(extract_phrase_prompts(text_drama, "drama3"), vec!["whisper", "happy"]);
    }

    #[test]
    fn test_build_tts_input() {
        // Higgs Audio: сохраняются управляющие теги (<|...|>)
        assert_eq!(
            build_tts_input("higgs", "<|emotion:anger|>Привет мир!", ""),
            "<|emotion:anger|>Привет мир!"
        );
        assert_eq!(
            build_tts_input("higgs", "Привет, <|style:whispering|>тихий шепот", "global prompt"),
            "Привет, <|style:whispering|>тихий шепот"
        );
        assert_eq!(
            build_tts_input("higgs", "  Обычный текст.  ", ""),
            "Обычный текст."
        );

        // Drama 3: сохраняются интонационные теги ([laughs], <whisper>) и подставляется глобальный промпт
        assert_eq!(
            build_tts_input("drama3", "[laughs] Привет мир!", ""),
            "[laughs] Привет мир!"
        );
        assert_eq!(
            build_tts_input("drama3", "<whisper>тихий шепот</whisper>", ""),
            "<whisper>тихий шепот</whisper>"
        );
        assert_eq!(
            build_tts_input("drama3", "Привет!", "[whisper]"),
            "[whisper] Привет!"
        );
    }

    #[test]
    fn test_drama_params() {
        let first = r#"{"temperature":1.00,"max_new_tokens":365}"#;
        assert_ne!(drama_params(first).seed, drama_params(first).seed, "regenerating a line must give a new take");
        let seeded = r#"{"temperature":0.80,"max_new_tokens":365,"seed":2002}"#;
        assert_eq!(drama_params(seeded).seed, 2002);
        assert_eq!(drama_params(seeded).max_new, 140);
        assert!((drama_params(seeded).temperature - 0.8).abs() < 1e-6);
        assert!((drama_params(seeded).top_p - 0.9).abs() < 1e-6);
        assert!((drama_params(first).temperature - 1.0).abs() < 1e-6);

        let with_top_p = r#"{"temperature":0.55,"top_p":0.72,"seed":42}"#;
        let p = drama_params(with_top_p);
        assert!((p.temperature - 0.55).abs() < 1e-6);
        assert!((p.top_p - 0.72).abs() < 1e-6);
    }

    #[test]
    fn test_active_tts_prompt_and_speech_options() {
        let mut audio = dub_core::Audio::default();
        audio.voice_prompt = "fallback prompt".into();

        // 1. Fallback к voice_prompt при пустых специфичных
        assert_eq!(active_tts_prompt("drama3", &audio), "fallback prompt");

        // 2. Специфичные промпты приоритетнее
        audio.drama_prompt = "[whisper]".into();
        assert_eq!(active_tts_prompt("drama3", &audio), "[whisper]");

        // 3. build_speech_options для Higgs Audio
        let mut audio_higgs = dub_core::Audio::default();
        let opts_higgs = build_speech_options("higgs", &audio_higgs, None, 0, Some(512));
        assert_eq!(opts_higgs.temperature, Some(0.8));
        assert_eq!(opts_higgs.seed, None);
        assert_eq!(opts_higgs.max_tokens, Some(512));

        // Higgs Audio на повторе (seed_offset > 0) без явного сида получает смещение от 42 и температуру >= 0.65
        let opts_higgs_retry = build_speech_options("higgs", &audio_higgs, None, 1, Some(256));
        assert_eq!(opts_higgs_retry.seed, Some(43));
        assert!((opts_higgs_retry.temperature.unwrap() - 0.84).abs() < 1e-4);
        assert_eq!(opts_higgs_retry.max_tokens, Some(256));

        // Higgs Audio с явными higgs_temp и higgs_seed
        audio_higgs.higgs_temp = Some(0.70);
        audio_higgs.higgs_seed = Some(7000);
        let opts_higgs_custom = build_speech_options("higgs", &audio_higgs, None, 2, None);
        assert_eq!(opts_higgs_custom.seed, Some(7002));
        assert!((opts_higgs_custom.temperature.unwrap() - 0.77).abs() < 1e-4);

        // 6. build_speech_options для Drama 3
        let mut audio_drama = dub_core::Audio::default();
        let opts_drama = build_speech_options("drama3", &audio_drama, None, 0, None);
        assert_eq!(opts_drama.temperature, Some(0.80));
        assert_eq!(opts_drama.seed, None);

        audio_drama.drama_temp = Some(1.20);
        audio_drama.drama_seed = Some(5000);
        let opts_drama_base = build_speech_options("drama3", &audio_drama, None, 0, None);
        assert_eq!(opts_drama_base.seed, Some(5000));
        assert!((opts_drama_base.temperature.unwrap() - 1.20).abs() < 1e-4);

        // При ретрае (seed_offset = 3) температура масштабируется: 1.20 * (1.0 + 0.05 * 3) = 1.38
        let opts_drama_retry = build_speech_options("drama3", &audio_drama, None, 3, None);
        assert_eq!(opts_drama_retry.seed, Some(5003));
        assert!((opts_drama_retry.temperature.unwrap() - 1.38).abs() < 1e-4);
    }

    #[test]
    fn test_drama_effective_ref_text() {
        // audio_only = true: всегда маркер ".", даже если передан непустой текст
        assert_eq!(drama_effective_ref_text(true, Some("Привет, мир!")), ".");
        assert_eq!(drama_effective_ref_text(true, None), ".");
        assert_eq!(drama_effective_ref_text(true, Some("   ")), ".");

        // audio_only = false: оригинальный текст сохраняется при наличии
        assert_eq!(drama_effective_ref_text(false, Some("Привет, мир!")), "Привет, мир!");
        assert_eq!(drama_effective_ref_text(false, Some("   Hello   ")), "Hello");

        // audio_only = false: fallback на маркер ".", если текст пустой или None
        assert_eq!(drama_effective_ref_text(false, None), ".");
        assert_eq!(drama_effective_ref_text(false, Some("")), ".");
        assert_eq!(drama_effective_ref_text(false, Some("   \t\n  ")), ".");
    }

    #[test]
    fn test_composite_emo_ref_anchor_budget_and_word_sync() {
        // Порог < 3.6 сек и учёт капа
        assert!(composite_emo_ref_anchor_budget(12.0, 3.6).is_none());
        assert!(composite_emo_ref_anchor_budget(12.0, 4.2).is_none());
        assert!(composite_emo_ref_anchor_budget(12.0, 0.0).is_none());
        let b = composite_emo_ref_anchor_budget(12.0, 2.5).expect("2.5s should get anchor budget");
        assert!((b - 9.25).abs() < 1e-6);
        // При маленьком капе 4.0 сек и emo_dur = 2.0 сек места под 3-сек якорь не хватает
        assert!(composite_emo_ref_anchor_budget(4.0, 2.0).is_none());

        let mut s = seg("w1", 0.0, 15.0, "Fallback");
        s.src_text = "One two three four five".into();
        s.extra.insert(
            "words".into(),
            serde_json::json!([
                {"word": "One", "start": 0.1, "end": 1.0},
                {"word": "two", "start": 1.2, "end": 2.5},
                {"word": "three", "start": 4.0, "end": 5.5}
            ]),
        );
        assert_eq!(sync_words_text_until(&s, 2.6).as_deref(), Some("One two"));
    }

    fn seg_spk(id: &str, start: f64, end: f64, speaker: &str) -> Segment {
        let mut s = seg(id, start, end, "");
        s.speaker = Some(speaker.to_string());
        s
    }

    #[test]
    fn slot_plan_alternating_speakers_stay_on_lane0_and_bound_by_next() {
        let a = seg_spk("a", 0.0, 1.0, "0");
        let b = seg_spk("b", 1.1, 2.0, "1");
        let c = seg_spk("c", 2.1, 3.0, "0");
        let segs = vec![(0, &a), (1, &b), (2, &c)];
        let plans = plan_segment_slots(&segs, 5.0);
        assert!(plans.iter().all(|p| p.lane == 0), "sequential dialogue must stay on lane 0: {plans:?}");
        assert!((plans[0].next_start - 1.1).abs() < 1e-9);
        assert!((plans[1].next_start - 2.1).abs() < 1e-9);
        assert!((plans[2].next_start - 5.0).abs() < 1e-9);
    }

    #[test]
    fn slot_plan_same_speaker_sequential_stays_lane0() {
        let a = seg_spk("a", 0.0, 1.0, "0");
        let b = seg_spk("b", 1.05, 2.0, "0");
        let segs = vec![(0, &a), (1, &b)];
        let plans = plan_segment_slots(&segs, 4.0);
        assert_eq!(plans[0].lane, 0);
        assert_eq!(plans[1].lane, 0);
        assert!((plans[0].next_start - 1.05).abs() < 1e-9);
    }

    #[test]
    fn slot_plan_real_overlap_uses_lane1_and_allows_parallel_room() {
        let a = seg_spk("a", 0.0, 3.0, "0");
        let b = seg_spk("b", 1.0, 2.0, "1");
        let c = seg_spk("c", 4.0, 5.0, "0");
        let segs = vec![(0, &a), (1, &b), (2, &c)];
        let plans = plan_segment_slots(&segs, 6.0);
        assert_eq!(plans[0].lane, 0);
        assert_eq!(plans[1].lane, 1, "real overlap of different speakers goes to lane 1");
        assert_eq!(plans[2].lane, 0);
        assert!((plans[0].next_start - 4.0).abs() < 1e-9, "overlapped phrase keeps room until next same-lane phrase");
        assert!((plans[1].next_start - 4.0).abs() < 1e-9);
    }

    #[test]
    fn synth_only_skips_cached_and_keep_segments() {
        assert!(!should_process_segment(true, false, false), "cached phrase must be skipped in synth_only");
        assert!(!should_process_segment(true, true, true), "keep_original is not synthesized in synth_only");
        assert!(should_process_segment(true, false, true), "dirty phrase must be processed in synth_only");
        assert!(should_process_segment(false, false, false), "full render processes all segments");
        assert!(should_process_segment(false, true, false));
    }

    #[test]
    fn slot_plan_manual_lane_is_respected() {
        let mut a = seg_spk("a", 0.0, 1.0, "0");
        a.extra.insert("lane".into(), serde_json::json!(1));
        let b = seg_spk("b", 1.1, 2.0, "1");
        let segs = vec![(0, &a), (1, &b)];
        let plans = plan_segment_slots(&segs, 3.0);
        assert_eq!(plans[0].lane, 1);
        assert_eq!(plans[1].lane, 0);
        assert!((plans[0].next_start - 1.1).abs() < 1e-9);
    }
}
