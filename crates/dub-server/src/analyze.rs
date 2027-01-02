//! Analyze-ядро (транскрипт-стадия). Порт ASR-части dubengine/pipeline._build_dub + сборки Project
//! из api.analyze/Project.from_artifacts, но БЕЗ перевода/vision/captions (раунд 3).
//!
//! Что покрыто: ffmpeg -> wav 16k mono; диаризация Nemotron-3 (turns); при 1 спикере / пустой
//! диаризации — штатная single-speaker ветка (как в питоне); транскрипция со словными таймстемпами;
//! Project с сегментами (src-текст, words в extra, speaker, mode-дефолты). Поля перевода/капшенов
//! остаются пустыми (tgt_text="", subs.mode как задано, captions по умолчанию).
//!
//! Фазы прогресса (msg + stage) повторяют питон: extract_audio / diarize / asr.

use dub_core::{Meta, Project, Segment};
use serde_json::{json, Value};

use crate::media;

pub use cache::StageCache;

#[allow(dead_code)]
pub(crate) const STAGE_FILES: [&str; 5] = ["diar.json", "transcript.json", "translated.json", "ocr.json", "casting.json"];

/// Content-addressable per-stage кэш стадий analyze (#80 «чекпоинты»).
///
/// Файл `workspace/<pid>/cache.json` хранит по стадии: `param_hash = blake3(явные параметры стадии)`
/// и список выходных артефактов `outputs[]` с размером. Стадия считается закэшированной (reuse), только
/// если хэш параметров совпал И все её выходы присутствуют непусты (паттерн Nextflow: полнота+успех).
/// Правка одного параметра стадии меняет её `param_hash` → стадия честно пересчитывается.
///
/// Запись атомарна (tmp→rename), чтобы краш между стадиями не оставил битый манифест. Модуль чистый
/// (ФС+хэш, без GPU/Tokio) — тестируемый юнитами, не тянет тяжёлые зависимости.
mod cache {
    use serde::{Deserialize, Serialize};
    use serde_json::Value;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    /// Один выход стадии: путь (относительно work_dir, если внутри неё — иначе абсолютный) + размер в байтах.
    /// Размер — дешёвый признак «файл на месте и непуст»; полный рехэш многочасовых wav избыточен.
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct StageOutput {
        pub path: String,
        #[serde(default)]
        pub size: u64,
    }

    /// Запись о посчитанной стадии.
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct StageEntry {
        /// blake3(явные параметры стадии) в hex.
        pub param_hash: String,
        #[serde(default)]
        pub outputs: Vec<StageOutput>,
        /// Юникс-время записи (диагностика; не участвует в решении о reuse).
        #[serde(default)]
        pub ts: u64,
    }

    /// Манифест кэша всего проекта: стадия → запись. BTreeMap → стабильный порядок ключей в JSON.
    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct StageCache {
        #[serde(default)]
        pub stages: BTreeMap<String, StageEntry>,
        /// Неизвестные поля переживают round-trip (как extra=allow в Project).
        #[serde(flatten)]
        pub extra: BTreeMap<String, Value>,
    }

    fn cache_path(work_dir: &Path) -> PathBuf {
        work_dir.join("cache.json")
    }

    fn now_secs() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    impl StageCache {
        /// Загрузить `cache.json` из work_dir. Отсутствие/битый файл → пустой кэш (честный пересчёт всех
        /// стадий): кэш — ускорение, а не источник истины, поэтому его потеря безопасна.
        pub fn load(work_dir: &Path) -> Self {
            match std::fs::read_to_string(cache_path(work_dir)) {
                Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
                Err(_) => Self::default(),
            }
        }

        /// Атомарно записать `cache.json` (tmp→rename). Ошибку не роняем наружу как фатальную — кэш
        /// вспомогательный; вызывающий может залогировать. Возвращает Result для явности.
        pub fn save(&self, work_dir: &Path) -> Result<(), String> {
            let body = serde_json::to_string_pretty(self)
                .map_err(|e| format!("сериализация cache.json: {e}"))?;
            let final_path = cache_path(work_dir);
            let tmp = final_path.with_extension("json.tmp");
            std::fs::write(&tmp, body.as_bytes())
                .map_err(|e| format!("запись {}: {e}", tmp.display()))?;
            std::fs::rename(&tmp, &final_path)
                .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), final_path.display()))?;
            Ok(())
        }

        /// Закэширована ли стадия: param_hash совпал И все её выходы присутствуют непусты (size>0 и файл
        /// реально на диске с тем же размером). Ручное удаление файла из workspace → miss → честный пересчёт.
        pub fn stage_cached(&self, work_dir: &Path, stage: &str, param_hash: &str) -> bool {
            let Some(entry) = self.stages.get(stage) else {
                return false;
            };
            if entry.param_hash != param_hash {
                return false;
            }
            if entry.outputs.is_empty() {
                // Стадия без файловых выходов (результат в project.json): при совпавшем хэше считаем
                // валидной — durable-выход такой стадии это сам project.json, живущий рядом.
                return true;
            }
            entry.outputs.iter().all(|o| {
                let p = resolve(work_dir, &o.path);
                match std::fs::metadata(&p) {
                    Ok(m) => m.is_file() && m.len() > 0 && m.len() == o.size,
                    Err(_) => false,
                }
            })
        }

        /// Записать (или обновить) запись стадии в память кэша: param_hash + фактические размеры выходов.
        /// НЕ пишет на диск — вызвать `save` отдельно (обычно один раз в конце или после каждой стадии).
        pub fn write_stage(&mut self, work_dir: &Path, stage: &str, param_hash: &str, outputs: &[&Path]) {
            let outs: Vec<StageOutput> = outputs
                .iter()
                .map(|p| StageOutput {
                    path: rel_or_abs(work_dir, p),
                    size: std::fs::metadata(p).map(|m| m.len()).unwrap_or(0),
                })
                .collect();
            self.stages.insert(
                stage.to_string(),
                StageEntry { param_hash: param_hash.to_string(), outputs: outs, ts: now_secs() },
            );
        }

        /// Инвалидировать стадию (удалить её запись) — например, при ручном сбросе из UI
        /// (POST /projects/{pid}/invalidate?stage=, проводка в lib.rs — вне владения этой подсистемы).
        #[allow(dead_code)] // публичное API под ручной сброс стадии; вызывающий — lib.rs (другой агент).
        pub fn invalidate(&mut self, stage: &str) {
            self.stages.remove(stage);
        }
    }

    /// Путь выхода относительно work_dir, если он внутри неё (переносимость каталога проекта); иначе абс.
    fn rel_or_abs(work_dir: &Path, p: &Path) -> String {
        match p.strip_prefix(work_dir) {
            Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
            Err(_) => p.to_string_lossy().into_owned(),
        }
    }

    /// Обратное к rel_or_abs: относительный путь резолвим от work_dir, абсолютный — как есть.
    fn resolve(work_dir: &Path, stored: &str) -> PathBuf {
        let p = Path::new(stored);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            work_dir.join(stored)
        }
    }

    /// blake3-хэш конкатенации строк-параметров стадии → hex. Разделитель `\x1f` (unit separator) не
    /// встречается в реальных параметрах, поэтому границы полей не спутать (a|b ≠ a||b — коллизия исключена).
    pub fn hash_stage(parts: &[&str]) -> String {
        let mut h = blake3::Hasher::new();
        for p in parts {
            h.update(p.as_bytes());
            h.update(b"\x1f");
        }
        h.finalize().to_hex().to_string()
    }

    /// Быстрый префикс-хэш файла как ключ инвалидации стадий вниз по DAG: blake3(размер ‖ первые 8МБ ‖
    /// последние 8МБ). Полный рехэш многочасового wav избыточен; для реального контента совпадение
    /// размера+префикса+суффикса означает тот же файл. Нет файла → "0" (стадия честно пересчитается).
    pub fn hash_file_prefix(path: &Path) -> String {
        use std::io::{Seek, SeekFrom};
        const CHUNK: u64 = 8 * 1024 * 1024;
        let Ok(mut f) = std::fs::File::open(path) else {
            return "0".to_string();
        };
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        let mut h = blake3::Hasher::new();
        h.update(&len.to_le_bytes());
        let mut buf = vec![0u8; CHUNK as usize];
        // Первые CHUNK байт.
        let head = read_up_to(&mut f, &mut buf);
        h.update(&buf[..head]);
        // Последние CHUNK байт (если файл длиннее 2×CHUNK — иначе перекрытие с головой безвредно).
        if len > CHUNK {
            let start = len.saturating_sub(CHUNK);
            if f.seek(SeekFrom::Start(start)).is_ok() {
                let tail = read_up_to(&mut f, &mut buf);
                h.update(&buf[..tail]);
            }
        }
        h.finalize().to_hex().to_string()
    }

    fn read_up_to(f: &mut std::fs::File, buf: &mut [u8]) -> usize {
        use std::io::Read;
        let mut filled = 0;
        while filled < buf.len() {
            match f.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(_) => break,
            }
        }
        filled
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn hash_stage_field_boundaries_distinct() {
            // "a"+"b" не должно коллидировать с "ab"+"" из-за разделителя.
            assert_ne!(hash_stage(&["a", "b"]), hash_stage(&["ab", ""]));
            // Детерминизм.
            assert_eq!(hash_stage(&["x", "y"]), hash_stage(&["x", "y"]));
        }

        #[test]
        fn stage_cached_roundtrip() {
            let dir = std::env::temp_dir().join(format!("dubcache_test_{}", std::process::id()));
            let _ = std::fs::create_dir_all(&dir);
            let out = dir.join("vocals16.wav");
            std::fs::write(&out, b"1234567890").unwrap();
            let mut c = StageCache::default();
            let key = hash_stage(&["extract", "v1"]);
            c.write_stage(&dir, "extract", &key, &[&out]);
            c.save(&dir).unwrap();

            let loaded = StageCache::load(&dir);
            assert!(loaded.stage_cached(&dir, "extract", &key));
            // Другой хэш → miss.
            assert!(!loaded.stage_cached(&dir, "extract", "deadbeef"));
            // Удалили выход → miss даже при совпавшем хэше.
            std::fs::remove_file(&out).unwrap();
            assert!(!loaded.stage_cached(&dir, "extract", &key));
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn empty_outputs_valid_on_hash_match() {
            let dir = std::env::temp_dir().join(format!("dubcache_empty_{}", std::process::id()));
            let _ = std::fs::create_dir_all(&dir);
            let mut c = StageCache::default();
            let key = hash_stage(&["diarize", "params"]);
            c.write_stage(&dir, "diarize", &key, &[]); // результат в project.json, файловых выходов нет
            assert!(c.stage_cached(&dir, "diarize", &key));
            assert!(!c.stage_cached(&dir, "diarize", "other"));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// Параметры analyze (из query POST /projects/{pid}/analyze). tgt_lang/mode/src_lang/subs/rewrite —
/// как в app.py.analyze_project. В этой стадии влияют только на mode-дефолты Project и mode/subs поля.
pub struct AnalyzeArgs {
    pub tgt_lang: String,
    pub mode: String,   // auto | dub | nodub | transcribe (auto -> dub по умолчанию, до vision-стадии)
    pub src_lang: String,
    pub subs: String,   // auto | none | translate | transcribe
    pub rewrite: String,
    pub translate_style: String, // доп-инструкция стиля перевода (#112); пусто = без стиля
    pub burn: bool,     // вжигать ли субтитры/титры на видео (композируемость; дефолт true)
    pub detect_text: bool, // OCR-детекция вшитого текста (блюр + локализация титров). Дорогая (минуты на 4K);
                           // в режиме без субтитров/блюра не нужна — галочка в UI, дефолт true.
    pub casting: bool,     // кастинг персонажей (#115): SCRFD+LVFace-скан кадров. ВЫКЛ по умолчанию —
                           // при false НИ ОДНОГО кадра не сканируется (галочка в UI, как detect_text).
    pub casting_ref: String, // slug профиля из app-библиотеки кастингов (#115): применить к этому ролику
                             // (загрузить как prev, матчить кластеры по face+voice). Пусто = без применения.
    pub content_type: String, // тип контента для кастинга: "real" (SCRFD+LVFace) | "anime" (детектор
                              // рисованных лиц + CCIP). Пусто = "real". Аниме-путь ловит мульт/аниме лица.
    pub import_translated: bool, // импортированные субтитры УЖЕ на языке перевода -> MT/vision пропустить,
                                 // tgt = импортированный текст, Даб Студио только озвучивает. Работает лишь с import_subs.
    pub num_speakers: usize,     // 0 = авто, 1..=8 = заданное число спикеров через WeSpeaker кластеризацию
    pub vision: bool,            // true = полный vision; false = fast text mode (без видеокадров)
    pub auto_align: bool,
    /// Пересборка фраз в авто-потоке: авто-сплит по доказанной тишине ПОСЛЕ выравнивания, ДО перевода
    /// (разбитые части получают пустой tgt_text и переводятся этим же прогоном). Склейка в авто-режиме
    /// НЕ выполняется никогда (нужно решение пользователя на слух) — лишь пишутся предложения в extra.
    /// Эффективна только при auto_align (нужны выровненные слова).
    pub regroup: bool,
    /// Пропустить стадию машинного перевода (Gemma) — подготовка проекта под ручную или агентную адаптацию.
    pub skip_translate: bool,
    /// Режим сведения звука: "master_mute" / "with_effects" (с эффектами) или "separated" / "classic" (классический).
    pub dub_mix_mode: Option<String>,
}

/// Пути к моделям/входу для одной джобы analyze.
pub struct AnalyzePaths {
    pub input: std::path::PathBuf,   // исходное видео (source.txt)
    pub work_dir: std::path::PathBuf, // workspace/<pid>
    pub repo_root: std::path::PathBuf, // корень репо (для app-библиотеки кастингов: <repo>/casting_library)
    pub asr: crate::models::AsrChoice, // выбранный ASR-движок (Parakeet/Whisper) на эту джобу
    pub llama_bin: std::path::PathBuf, // llama-server(.exe) — сайдкар перевода/vision
    pub mt_model: std::path::PathBuf, // Gemma GGUF
    pub mmproj: std::path::PathBuf,   // mmproj GGUF (vision-проектор)
    pub models_root: std::path::PathBuf, // корень моделей (для OCR: <root>/ocr/…)
    pub caption_fps: i32,             // частота семплинга кадров OCR
    /// Импортированные субтитры (SRT/ASS) — если есть, берём текст+тайминг отсюда вместо ASR.
    pub import_subs: Option<std::path::PathBuf>,
    /// BSRoformer (сепарация вокала) — best practices: ЧИСТЫЙ вокал до диаризации/ASR, а не сырой микс.
    pub bsroformer_cli: std::path::PathBuf,
    pub bsroformer_model: std::path::PathBuf,
}

/// Колбэк прогресса джобы (msg + произвольные поля). stage — фаза как в питоне.
pub type Progress<'a> = dyn Fn(Value) + Send + Sync + 'a;

fn emit(progress: &Progress, stage: &str, msg: &str) {
    progress(json!({ "stage": stage, "msg": msg }));
}

/// speaker-метка сегмента (Option<String>) -> i64 для dub-translate Seg. Метки бывают числовые ("0") ИЛИ
/// голосовые ("v0" после recluster_segments) — снимаем префикс 'v' перед парсом, иначе nspk схлопывается в 1
/// и «диалог из N спикеров»-хинт теряется. ЕДИНАЯ точка для translate/remix/re-lang (были 3 копии, 2
/// разъехались — ревью #3). Пусто/непарсится -> 0 (питон-дефолт speaker=0).
pub fn speaker_to_i64(speaker: Option<&str>) -> i64 {
    speaker
        .map(|x| x.trim_start_matches('v'))
        .and_then(|x| x.parse::<i64>().ok())
        .unwrap_or(0)
}

/// _has_speech (порт pipeline.py:66-78): есть ли РЕАЛЬНАЯ дубляж-годная речь? ASR галлюцинирует на
/// музыке/неподдерживаемом языке — обычно короткая фраза повторяется (заполняет таймлайн, но почти без
/// РАЗНООБРАЗИЯ слов). Гейтим по разнообразию слов + покрытию: uniq>=0.35 и coverage>=0.10. Пустой
/// транскрипт (<4 слов) -> нет речи.
fn has_speech(segs: &[Segment], total: f64) -> bool {
    let mut words: Vec<String> = Vec::new();
    let mut cjk_chars: usize = 0;
    for s in segs {
        for w in s.src_text.split(|c: char| !c.is_alphabetic()) {
            if !w.is_empty() {
                words.push(w.to_lowercase());
            }
        }
        cjk_chars += s.src_text.chars().filter(|c| is_cjk(*c)).count();
    }
    // CJK: иероглифы не разделяются пробелами — считаем символы вместо слов
    let effective_words = words.len().max(cjk_chars);
    if effective_words < 4 {
        return false;
    }
    let cov: f64 = segs.iter().map(|s| (s.end - s.start).max(0.0)).sum::<f64>() / total.max(0.1);
    let uniq = if words.is_empty() {
        1.0 // CJK-only: каждый иероглиф уникален по определению в этом контексте
    } else {
        words.iter().collect::<std::collections::HashSet<_>>().len() as f64 / words.len() as f64
    };
    cov >= 0.10 && uniq >= 0.35
}

/// Является ли символ CJK-иероглифом (китайский, японский кандзи, корейский хангыль).
fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF      // CJK Unified Ideographs
        | 0x3400..=0x4DBF    // CJK Extension A
        | 0x20000..=0x2A6DF  // CJK Extension B
        | 0xAC00..=0xD7AF    // Hangul Syllables
        | 0x3040..=0x309F    // Hiragana
        | 0x30A0..=0x30FF    // Katakana
    )
}

/// Разбить mode/subs как в pipeline: dub vs subs-only vs transcribe. В транскрипт-стадии нам нужно лишь
/// решить итоговый Project.mode и Project.subs.mode. auto -> dub (флип в nodub делает has_speech-гейт
/// ниже, после ASR — как в питоне pipeline.py:124-129).
fn resolve_modes(args: &AnalyzeArgs) -> (String, String) {
    // subs=auto: для dub/transcribe режимов оставляем translate (перевод придёт в раунде 3), для
    // transcribe-режима — transcribe. Совпадает с логикой api.analyze mode-присвоения.
    let mode = match args.mode.as_str() {
        "nodub" => "nodub",
        "transcribe" => "transcribe",
        "voiceover" => "voiceover", // закадровый: переводим+TTS, но оригинал слышно приглушённым
        _ => "dub", // dub | auto -> dub
    }
    .to_string();
    let subs = match (args.subs.as_str(), mode.as_str()) {
        ("none", _) => "none",
        ("transcribe", _) | (_, "transcribe") => "transcribe",
        // dub / nodub c subs=auto|translate -> translate
        _ => "translate",
    }
    .to_string();
    (mode, subs)
}

/// Спикер для импортированной реплики субтитров — по максимальному перекрытию по времени с
/// диаризацией. Нет перекрытия / нет диаризации -> "0" (тот же single-speaker контракт, что у ASR).
fn speaker_for(start: f64, end: f64, turns: &[dub_asr::Turn]) -> String {
    let mut best_spk = 0i32;
    let mut best_ov = 0.0f64;
    for t in turns {
        let ov = end.min(t.end) - start.max(t.start);
        if ov > best_ov {
            best_ov = ov;
            best_spk = t.speaker;
        }
    }
    // Нет перекрытия — назначаем ближайшего по времени спикера вместо дефолтного "0"
    if best_ov <= 0.0 {
        let mid = (start + end) / 2.0;
        let mut best_dist = f64::MAX;
        for t in turns {
            let dist = ((t.start + t.end) / 2.0 - mid).abs();
            if dist < best_dist {
                best_dist = dist;
                best_spk = t.speaker;
            }
        }
    }
    best_spk.to_string()
}

// ─── Параметры оконного драйвера (#79) и версии стадий (компонент кэш-ключа) ──────────────────
//
// Версии-строки — ручной bump при смене движка/дефолтов стадии: правка инвалидирует ТОЛЬКО свою
// стадию + downstream, а не весь фильм. Все — env-override через DUB_* для тюнинга без пересборки.

/// Порог включения оконного пути (сек). Короче → монолитный путь (байт-паритет с текущим поведением).
/// Дефолт 900с (15мин). Env DUB_CHUNK_MIN_SEC.
fn chunk_min_sec() -> f64 {
    std::env::var("DUB_CHUNK_MIN_SEC").ok().and_then(|v| v.parse().ok()).unwrap_or(900.0)
}
/// Целевой размер окна (сек) для оконного ASR/диаризации. Дефолт 600с. Env DUB_WIN_TARGET_SEC.
fn win_target_sec() -> f64 {
    std::env::var("DUB_WIN_TARGET_SEC").ok().and_then(|v| v.parse().ok()).unwrap_or(600.0)
}

const EXTRACT_VER: &str = "extract-16kmono-v1";
const DIAR_VER: &str = "nemotron-3-diar · merge_gap=0.8 · min_spk=1.0";
const ASR_VER: &str = "asr-v1";
const TRANSLATE_VER: &str = "gemma-ctx-v1";
const OCR_VER: &str = "ppocr-onnx-v1";

/// План оконной обработки длинных дорожек. Короткий файл = 1 окно = текущее поведение (паритет).
struct WindowPlan {
    /// Число окон (≥1). 1 → монолитный путь.
    n_windows: usize,
    /// Границы окон [start,end) в секундах (для будущего оконного dub-asr API). При n=1 — весь файл.
    windows: Vec<(f64, f64)>,
}

impl WindowPlan {
    /// Построить план по длительности. Длиннее порога → нарезка на ~равные окна ≤win_target_sec.
    /// ВНИМАНИЕ: пока dub-asr не имеет оконного API (turns_windowed/transcribe_windowed), фактическая
    /// обработка идёт как window=1 (см. TODO-гейт в run) — план строится и эмитится для видимости и как
    /// каркас под #79, но НЕ меняет вызовы стадий, чтобы не сломать паритет. Короткий файл → n=1 всегда.
    fn build(duration: f64) -> Self {
        let dur = duration.max(0.0);
        if dur <= chunk_min_sec() || dur <= 0.0 {
            return WindowPlan { n_windows: 1, windows: vec![(0.0, dur)] };
        }
        let target = win_target_sec().max(60.0);
        let n = (dur / target).ceil().max(1.0) as usize;
        let step = dur / n as f64;
        let mut windows = Vec::with_capacity(n);
        for i in 0..n {
            let s = step * i as f64;
            let e = if i + 1 == n { dur } else { step * (i + 1) as f64 };
            windows.push((s, e));
        }
        WindowPlan { n_windows: n, windows }
    }
}

/// Проверить, завершено ли предложение в конце текста с учетом словарей сокращений dub-asr.
fn ends_sentence_text(text: &str, next_text: Option<&str>) -> bool {
    let last_word = text.split_whitespace().last().unwrap_or("");
    let first_next = next_text.and_then(|t| t.split_whitespace().next());
    dub_asr::ends_sentence(last_word, first_next)
}

/// Исходные границы сегмента по его словам (`extra["words"]`), если они присутствуют и валидны.
/// Нужны `merge_short_turns` и клампу конца файла, чтобы статические отступы (`-40 / +80 мс`) не
/// искажали реальную паузу между репликами.
fn segment_word_bounds(s: &Segment) -> Option<(f64, f64)> {
    let arr = s.extra.get("words")?.as_array()?;
    let first_start = arr.first()?.get("start")?.as_f64()?;
    let last_end = arr.last()?.get("end")?.as_f64()?;
    if first_start.is_finite() && last_end.is_finite() && last_end >= first_start {
        Some((first_start, last_end))
    } else {
        None
    }
}

/// Нормализация слова для проверки повтора на границе оторванного сегмента.
fn norm_orphan_word(w: &str) -> String {
    w.trim()
        .trim_matches(|c: char| {
            matches!(
                c,
                '.' | ',' | '!' | '?' | '…' | ';' | ':' | '"' | '\'' | '«' | '»' | '„' | '“' | '”'
                    | '‘' | '’' | '(' | ')' | '[' | ']' | '-' | '—' | '–'
            )
        })
        .to_lowercase()
}

/// Заканчивается ли фрагмент любым знаком завершения предложения или клаузы.
/// Запятые и тире исключают обращения/вводные («But, Romeo,», «You know,», «Father,»).
fn ends_with_any_boundary_punct(text: &str) -> bool {
    let trimmed = text.trim_end().trim_end_matches(|c: char| {
        matches!(c, '"' | '\'' | '»' | '”' | '’' | ')' | ']' | '}')
    });
    trimmed.ends_with([
        '.', '!', '?', '…', ',', ';', ':', '-', '—', '–',
        '。', '！', '？', '؟', '۔', '、', '，', '；', '：', '،',
    ])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrphanKind {
    Continuation, // next начинается со строчной буквы ("A" + "story for...")
    Repeat,       // 1 слово, повторяющее первое слово next ("What" + "what will...")
}

/// Строгий детектор оторванного CrisperWhisper-фрагмента: ровно 1 слово без пунктуации
/// перед паузой > SEG_MAX_GAP (0.8с), после которой идёт продолжение со строчной буквы или повтор.
fn classify_crisper_orphan(cur: &Segment, nxt: &Segment) -> Option<OrphanKind> {
    let cur_txt = cur.src_text.trim();
    let nxt_txt = nxt.src_text.trim();
    if cur_txt.is_empty() || nxt_txt.is_empty() {
        return None;
    }
    if ends_with_any_boundary_punct(cur_txt) {
        return None;
    }
    if cur_txt.split_whitespace().count() != 1 {
        return None;
    }
    let (_, cur_end) = segment_word_bounds(cur).unwrap_or((cur.start, cur.end));
    let (nxt_start, _) = segment_word_bounds(nxt).unwrap_or((nxt.start, nxt.end));
    if nxt_start - cur_end <= dub_asr::SEG_MAX_GAP {
        return None;
    }
    let first_next = nxt_txt.split_whitespace().next()?;
    let next_is_lower = first_next
        .chars()
        .find(|c| c.is_alphabetic())
        .is_some_and(char::is_lowercase);
    let is_repeat = {
        let a = norm_orphan_word(cur_txt);
        !a.is_empty() && a == norm_orphan_word(first_next)
    };
    if is_repeat {
        Some(OrphanKind::Repeat)
    } else if next_is_lower {
        Some(OrphanKind::Continuation)
    } else {
        None
    }
}

/// Индекс склеенной фразы и исходное узкое окно следующей реплики для опционального Qwen3 FA.
struct RepairedOrphan {
    seg_index: usize,
    anchor_start: f64,
    anchor_end: f64,
}

/// Склеить одиночные оторванные слова CrisperWhisper к началу следующей фразы
/// (без растягивания через паузу; при повторе — убрать строчный дубликат).
fn merge_crisper_orphans(segs: &mut Vec<Segment>) -> Vec<RepairedOrphan> {
    if segs.len() < 2 {
        return Vec::new();
    }
    let mut out: Vec<Segment> = Vec::with_capacity(segs.len());
    let mut repaired: Vec<RepairedOrphan> = Vec::new();
    let src = std::mem::take(segs);
    let mut i = 0usize;

    while i < src.len() {
        if i + 1 < src.len() {
            if let Some(kind) = classify_crisper_orphan(&src[i], &src[i + 1]) {
                let orphan_tok = src[i].src_text.trim();
                let mut merged = src[i + 1].clone();
                let (nxt_w_start, nxt_w_end) =
                    segment_word_bounds(&merged).unwrap_or((merged.start, merged.end));
                let lead_pad = (nxt_w_start - merged.start).max(0.0);

                match kind {
                    OrphanKind::Repeat => {
                        let first_tok = merged.src_text.split_whitespace().next().unwrap_or("");
                        let rest: String = merged
                            .src_text
                            .split_whitespace()
                            .skip(1)
                            .collect::<Vec<_>>()
                            .join(" ");
                        let trailing: String = first_tok
                            .chars()
                            .rev()
                            .take_while(|c| !c.is_alphanumeric())
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .collect();
                        let repl = if trailing.is_empty() || orphan_tok.ends_with(&trailing) {
                            orphan_tok.to_string()
                        } else {
                            format!("{orphan_tok}{trailing}")
                        };
                        if let Some(Value::Array(words)) = merged.extra.get_mut("words") {
                            if let Some(Value::Object(obj)) = words.first_mut() {
                                obj.insert("word".into(), Value::String(repl.clone()));
                            }
                        }
                        merged.src_text = if rest.is_empty() {
                            repl
                        } else {
                            format!("{repl} {rest}")
                        };
                    }
                    OrphanKind::Continuation => {
                        let est_dur = 0.05f64;
                        let prev_limit = out.last().map(|s| s.end + 0.05).unwrap_or(0.0);
                        let placed_start = (nxt_w_start - est_dur).max(prev_limit).min(nxt_w_start);

                        let mut new_words: Vec<Value> = vec![json!({
                            "word": orphan_tok,
                            "start": placed_start,
                            "end": nxt_w_start,
                        })];
                        if let Some(Value::Array(existing)) = merged.extra.get("words") {
                            new_words.extend(existing.clone());
                        }
                        merged.extra.insert("words".into(), Value::Array(new_words));
                        merged.src_text = format!(
                            "{orphan_tok} {}",
                            merged.src_text.trim_start()
                        );
                        merged.start = (placed_start - lead_pad)
                            .max(prev_limit)
                            .min(placed_start)
                            .max(0.0);
                    }
                }

                // Всегда сохраняем спикера основной фразы (ранний вздох часто попадал в чужой turn).
                let seg_index = out.len();
                repaired.push(RepairedOrphan {
                    seg_index,
                    anchor_start: nxt_w_start,
                    anchor_end: nxt_w_end,
                });
                out.push(merged);
                i += 2;
                continue;
            }
        }
        out.push(src[i].clone());
        i += 1;
    }

    for (idx, s) in out.iter_mut().enumerate() {
        s.id = format!("s{idx}");
    }
    *segs = out;
    repaired
}

/// Уточнить пословные границы ТОЛЬКО склеенных кандидатов CrisperWhisper на узком окне.
/// Безопасно пропускается, если qwen3-forced-aligner не скачан, язык не поддерживается или произошёл сбой.
fn refine_crisper_orphans_with_fa(
    segs: &mut [Segment],
    repaired: &[RepairedOrphan],
    asr_wav: &std::path::Path,
    models_root: &std::path::Path,
    lang: &str,
    progress: &Progress,
) {
    if repaired.is_empty() {
        return;
    }
    if !dub_asr::forced::verified_model_ready(models_root) {
        return;
    }
    let Ok(norm_lang) = dub_asr::forced::normalize_language(lang) else {
        return;
    };
    let Ok(mut aligner) = dub_asr::forced::Aligner::load(models_root) else {
        return;
    };
    let Ok((samples, _)) = dub_asr::load_wav_16k_mono(asr_wav) else {
        return;
    };
    if samples.is_empty() {
        return;
    }

    let mut inputs: Vec<dub_asr::forced::Input> = Vec::with_capacity(repaired.len());
    let mut map_idx: Vec<usize> = Vec::with_capacity(repaired.len());
    let mut prev_end = 0.0f64;
    for r in repaired {
        let s = &segs[r.seg_index];
        let start = r.anchor_start.max(prev_end);
        let end = r.anchor_end;
        if !start.is_finite() || !end.is_finite() || end <= start || s.src_text.trim().is_empty() {
            continue;
        }
        prev_end = end;
        inputs.push(dub_asr::forced::Input {
            id: s.id.clone(),
            text: s.src_text.clone(),
            start,
            end,
        });
        map_idx.push(r.seg_index);
    }
    if inputs.is_empty() {
        return;
    }

    emit(
        progress,
        "asr",
        &format!("уточнение {} склеенных фраз CrisperWhisper (Qwen3 FA)", inputs.len()),
    );
    let Ok(outcomes) = aligner.align_with_language(&inputs, &samples, &norm_lang, &|_, _| {}) else {
        return;
    };

    let mut applied = 0usize;
    for (pos, outcome) in outcomes.into_iter().enumerate() {
        let Some(aligned) = outcome.aligned else {
            continue;
        };
        let seg_idx = map_idx[pos];
        let prev_limit = if seg_idx > 0 { segs[seg_idx - 1].end } else { 0.0 };
        let next_limit = if seg_idx + 1 < segs.len() {
            segs[seg_idx + 1].start
        } else {
            f64::INFINITY
        };
        if aligned.start < prev_limit || aligned.end > next_limit {
            continue;
        }
        let s = &mut segs[seg_idx];
        s.start = aligned.start;
        s.end = aligned.end;
        let words: Vec<Value> = aligned
            .words
            .iter()
            .map(|w| json!({ "word": w.word, "start": w.start, "end": w.end }))
            .collect();
        s.extra.insert("words".into(), Value::Array(words));
        applied += 1;
    }
    if applied > 0 {
        emit(
            progress,
            "asr",
            &format!("уточнено границ CrisperWhisper (Qwen3 FA): {applied}/{}", inputs.len()),
        );
    }
}

/// Слить короткие огрызки ОДНОГО спикера в одну фразу (#115). Whisper дробит предложение на «If» +
/// «they find you.» — каждый огрызок озвучивается отдельно и звучит рвано. Клеим сосед в предыдущий,
/// если: тот же спикер, зазор < 0.35с, хотя бы один из двух короткий (<1.6с), суммарно ≤12с и <200 симв.
/// Так «одна фраза, разбитая таймингом» снова становится одной; две полные разные фразы НЕ склеиваются.
fn merge_short_turns(segs: &mut Vec<Segment>) {
    if segs.len() < 2 {
        return;
    }
    const GAP: f64 = 0.35;
    // Whisper иногда даёт лёгкое ПЕРЕКРЫТИЕ соседних слов (w[i+1].start < w[i].end) -> отрицательный зазор
    // на границе огрызков ОДНОЙ фразы. Допускаем небольшой overlap, иначе «If|they find you» с −0.02с не
    // склеится и озвучится рвано (ровно то, что merge и должен убирать).
    const OVERLAP: f64 = 0.2;
    const SHORT: f64 = 1.6;
    const MAX_DUR: f64 = 12.0;
    const MAX_CH: usize = 200;
    let src = std::mem::take(segs);
    let mut out: Vec<Segment> = Vec::with_capacity(src.len());
    for s in src {
        if let Some(last) = out.last_mut() {
            let same_spk = last.speaker == s.speaker;
            let prev_end = segment_word_bounds(last).map(|(_, e)| e).unwrap_or(last.end);
            let next_start = segment_word_bounds(&s).map(|(st, _)| st).unwrap_or(s.start);
            let gap = next_start - prev_end;
            let short = (last.end - last.start) < SHORT || (s.end - s.start) < SHORT;
            let dur_ok = (s.end - last.start) <= MAX_DUR;
            let ch_ok = last.src_text.chars().count() + s.src_text.chars().count() < MAX_CH;
            let last_finished = ends_sentence_text(&last.src_text, Some(&s.src_text));
            // Если предыдущее предложение одного спикера завершено точкой, разрешаем слияние при естественной речевой паузе вдоха (<0.25с)
            let can_merge = if last_finished {
                gap > -OVERLAP && gap < 0.25 && ((last.end - last.start) < 2.5 || (s.end - s.start) < 2.5)
            } else {
                gap > -OVERLAP && gap < GAP && short
            };
            if same_spk && can_merge && dur_ok && ch_ok {
                let lt = last.src_text.trim_end();
                let rt = s.src_text.trim_start();
                let sep = if lt.is_empty() || rt.is_empty() { "" } else { " " };
                last.src_text = format!("{lt}{sep}{rt}");
                last.end = last.end.max(s.end); // overlap: не укорачивать вложенным сегментом
                // слить пословный тайминг (karaoke) если есть у обоих.
                if let Some(Value::Array(wr)) = s.extra.get("words") {
                    match last.extra.get_mut("words") {
                        Some(Value::Array(wl)) => wl.extend(wr.clone()),
                        _ => {
                            last.extra.insert("words".into(), Value::Array(wr.clone()));
                        }
                    }
                }
                continue;
            }
        }
        out.push(s);
    }
    for (i, s) in out.iter_mut().enumerate() {
        s.id = format!("s{i}");
    }
    *segs = out;
}

/// Запустить analyze: extract -> diarize -> transcribe -> Project. Возвращает готовый Project.
/// Диаризация/транскрипция тяжёлые (ONNX CPU) — вызывать в блокирующем контексте (job worker).
///
/// Поверх стадий лежит content-addressable per-stage кэш (cache.json): extract с файловым выходом
/// (vocals16.wav) реально гейтится (skip+reuse при неизменном источнике); param-хэши остальных стадий
/// (diarize/asr/translate/ocr) пишутся в cache.json + project.stage_ckpts — задел под честный resume
/// (durable-выход этих стадий — сам project.json, который сохраняет вызывающий).
pub fn run(args: &AnalyzeArgs, paths: &AnalyzePaths, progress: &Progress) -> Result<Project, String> {
    // 0) кэш стадий (#80). Отсутствие/битый cache.json → пустой кэш (честный пересчёт).
    let mut cache = StageCache::load(&paths.work_dir);
    // Бенчмаркинг (галка в настройках, ВЫКЛ по умолчанию): семплер GPU/CPU/VRAM -> bench.json + ⏱ в журнал.
    let mut bench = crate::bench::Bench::start(&paths.work_dir, "analyze", crate::models::bench_enabled(&paths.models_root));
    bench.stage("probe");

    // 1) probe (метаданные видео).
    let meta = media::probe(&paths.input)?;
    emit(
        progress,
        "probe",
        &format!(
            "input {} dur={:.1}s {}x{}",
            paths.input.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            meta.duration,
            meta.width,
            meta.height
        ),
    );

    // 1b) оконный план (#79). Короткий файл / import_subs → 1 окно (текущее поведение).
    let plan = if paths.import_subs.is_some() {
        WindowPlan { n_windows: 1, windows: vec![(0.0, meta.duration.max(0.0))] }
    } else {
        WindowPlan::build(meta.duration)
    };
    if plan.n_windows > 1 {
        // TODO(#79): фактический оконный ASR/диаризация подключаются, когда dub-asr отдаст
        // turns_windowed/transcribe_windowed. Пока — window=1-путь: план построен и виден в прогрессе,
        // но стадии идут монолитно (паритет). Не ломаем короткие/длинные режимы.
        let first = plan.windows.first().map(|w| w.1 - w.0).unwrap_or(0.0);
        emit(
            progress,
            "window_plan",
            &format!(
                "длинная дорожка {:.0}с: план {} окон (первое ~{:.0}с) — оконный ASR ещё не активен, обработка монолитная",
                meta.duration, plan.n_windows, first
            ),
        );
    }

    // 2) extract audio -> wav 16k mono. Кэш-гейт: если источник не менялся (префикс-хэш) и vocals16
    //    на месте непуст — переиспользуем без повторного ffmpeg (дорого на многочасовом входе).
    bench.stage("extract");
    let vocals16 = paths.work_dir.join("vocals16.wav");
    let src_hash = cache::hash_file_prefix(&paths.input);
    let extract_key = cache::hash_stage(&[EXTRACT_VER, &src_hash]);
    if cache.stage_cached(&paths.work_dir, "extract", &extract_key) {
        // resumed:true — SSE-маркер «возобновлено из чекпоинта» (#80); фронт без поля его игнорирует.
        progress(json!({
            "stage": "extract_audio",
            "msg": "аудио из кэша (источник не менялся) — пропуск ffmpeg",
            "resumed": true
        }));
    } else {
        emit(progress, "extract_audio", "извлечение аудио (ffmpeg -> 16k mono)");
        media::extract_wav_16k_mono(&paths.input, &vocals16)?;
        cache.write_stage(&paths.work_dir, "extract", &extract_key, &[&vocals16]);
        let _ = cache.save(&paths.work_dir);
    }

    // 3) диаризация. merge_gap=0.8, min_speaker_dur=2.5 — дефолты diarize.turns питона (asr.py-контракт).
    //    Если диаризация недоступна ИЛИ вернула <2 спикеров -> single-speaker (штатная ветка).
    //    ГЕЙТ. Два случая: (1) dub/auto — ПАРИТЕТ с питоном (pipeline.py:169 `cfg.dub and _per_spk`; голос по
    //    умолчанию clone -> _per_spk=true, поэтому диаризуем). (2) transcribe — НАМЕРЕННОЕ РАСШИРЕНИЕ порта:
    //    в питоне transcribe ставит cfg.dub=False и НЕ диаризует, но у нас это отдельный режим «транскрипт+
    //    диаризация» (спикеры показываются в UI), поэтому диаризуем. nodub (только субтитры) — НЕ диаризуем
    //    (как питон whole-clip; иначе diarize-first порезал бы субтитры по спикерам иначе, чем оригинал).
    // 2c) СЕПАРАЦИЯ ДО диаризации/ASR (best practices: чистый вокал вместо сырого микса — диаризация
    // не путается на музыке, ASR точнее; приказ 2026-07-17). stems-кэш ОБЩИЙ с рендером (wd/stems) —
    // рендер переиспользует, двойной сепарации нет. Fail-safe: сбой/нет движка -> сырой vocals16.
    let want_diar = args.mode != "nodub";
    bench.stage("separate");
    let asr_wav: std::path::PathBuf = if want_diar
        && paths.bsroformer_cli.is_file()
        && paths.bsroformer_model.is_file()
    {
        let clean16 = paths.work_dir.join("vocals16_clean.wav");
        let stems = paths.work_dir.join("stems");
        let cached_voc = stems.join("vocals.wav");
        let sep_result: Result<std::path::PathBuf, String> = (|| {
            if !cached_voc.is_file() {
                let audio_hq = paths.work_dir.join("audio_hq.wav");
                if !audio_hq.is_file() {
                    emit(progress, "separate", "извлечение аудио 44.1k для сепарации");
                    media::extract_audio(&paths.input, &audio_hq, 44100, 2)?;
                }
                emit(progress, "separate", "сепарация вокала (BSRoformer) — чистый голос для диаризации/ASR");
                let sep_mode = crate::models::sep_mode(&paths.models_root);
                dub_sep::separate_with_mode(&audio_hq, &stems, &paths.bsroformer_cli, &paths.bsroformer_model, sep_mode)
                    .map_err(|e| e.to_string())?;
            } else {
                emit(progress, "separate", "сепарация из кэша (stems уже посчитаны)");
            }
            media::to_16k_mono(&cached_voc, &clean16)?;
            Ok(clean16.clone())
        })();
        match sep_result {
            Ok(p) => p,
            Err(e) => {
                emit(progress, "separate", &format!("сепарация не удалась ({e}) — диаризация/ASR по сырому аудио"));
                vocals16.clone()
            }
        }
    } else {
        if want_diar {
            emit(progress, "separate", "BSRoformer не найден — диаризация/ASR по сырому аудио");
        }
        vocals16.clone()
    };
    bench.stage("diarize");
    // Backend диаризации (CUDA / CPU)
    let diar_bk = crate::models::stage_backend(&paths.models_root, "diar_backend");
    std::env::set_var("DUB_ASR_BACKEND", diar_bk);

    let chosen_model = crate::models::diar_model_selection(&paths.models_root);
    let nemotron_threshold = crate::models::diar_nemotron_threshold(&paths.models_root);
    let audiocpp_cli = audiocpp::resolve_audiocpp_cli(&paths.models_root);
    let nemotron_model = crate::models::resolve_nemotron_path(&paths.models_root, chosen_model);

    let diar = if !want_diar {
        emit(progress, "diarize", "субтитры: без диаризации (single-speaker)");
        None
    } else if audiocpp_cli.is_file() {
        if let Some(mpath) = nemotron_model {
            emit(progress, "diarize", &format!("диаризация Nemotron-3 (backend: {diar_bk}, до 8 спикеров)"));
            match dub_asr::diarize_nemotron_simple(
                &asr_wav,
                &audiocpp_cli,
                &mpath,
                diar_bk,
                nemotron_threshold,
                0.8,
                1.0,
            ) {
                Ok(d) => Some(d),
                Err(e) => {
                    emit(progress, "diarize", &format!("диаризация Nemotron-3 не удалась ({e}); single-speaker путь"));
                    None
                }
            }
        } else {
            emit(progress, "diarize", "модель Nemotron-3 не найдена; single-speaker путь");
            None
        }
    } else {
        emit(
            progress,
            "diarize",
            "audiocpp_cli не найден; single-speaker путь",
        );
        None
    };
    // Param-хэш диаризации в cache.json. Вход = отпечаток источника + выбранная модель + бэкенд + режим.
    let diar_key = cache::hash_stage(&[DIAR_VER, chosen_model, diar_bk, &src_hash, &args.mode]);
    cache.write_stage(&paths.work_dir, "diarize", &diar_key, &[]);

    // 4) сегменты: из импортированных субтитров (точный текст+тайминг, ASR пропущен) ЛИБО через ASR.
    //    Импорт: спикеров всё равно раздаём — по максимальному перекрытию реплики с диаризацией.
    let mut detected_language = None;
    let (mut segments, mut n_spk): (Vec<Segment>, usize) = if let Some(subs_path) = &paths.import_subs {
        let content = std::fs::read_to_string(subs_path)
            .map_err(|e| format!("чтение субтитров {}: {e}", subs_path.display()))?;
        let ext = subs_path.extension().and_then(|s| s.to_str()).unwrap_or("srt");
        let cues = crate::subimport::parse(&content, ext);
        if cues.is_empty() {
            return Err(format!("субтитры не распознаны/пусты: {}", subs_path.display()));
        }
        let turns: &[dub_asr::Turn] = diar.as_ref().map(|d| d.turns.as_slice()).unwrap_or(&[]);
        let segs: Vec<Segment> = cues
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                // Сабы УЖЕ на языке перевода -> текст в tgt (озвучка читает tgt), src пустой (оригинал не
                // транскрибировали). Иначе (сабы на языке оригинала) -> текст в src, перевод заполнит tgt.
                let (src_text, tgt_text) = if args.import_translated {
                    (String::new(), c.text)
                } else {
                    (c.text, String::new())
                };
                let spk = c.speaker.unwrap_or_else(|| {
                    if turns.is_empty() {
                        "0".to_string()
                    } else {
                        speaker_for(c.start, c.end, turns)
                    }
                });
                Segment {
                    id: format!("s{i}"),
                    start: c.start,
                    end: c.end,
                    speaker: Some(spk),
                    src_text,
                    tgt_text,
                    voice: None,
                    dirty: false,
                    ckpt: None,
                    extra: Default::default(),
                }
            })
            .collect();
        let unique_spks: std::collections::HashSet<&str> = segs
            .iter()
            .filter_map(|s| s.speaker.as_deref())
            .collect();
        let n = if !unique_spks.is_empty() {
            unique_spks.len()
        } else {
            diar.as_ref().map(|d| d.n_speakers).unwrap_or(1).max(1)
        };
        emit(progress, "asr", &format!("субтитры импортированы: {} реплик, {} спикер(ов)", segs.len(), n));
        (segs, n)
    } else if crate::models::openrouter_asr_on(&paths.models_root) {
        // Облачная транскрипция (OpenRouter STT): сегменты из облака, спикеров раздаём диаризацией (как
        // локальный ASR). Тяжёлые Parakeet/Whisper не нужны — облачный пресет для слабых ПК.
        bench.stage("asr");
        emit(progress, "asr", "транскрипция через облако (OpenRouter STT)");
        let raw = crate::cloud_asr::transcribe(&paths.models_root, &asr_wav, &args.src_lang)
            .map_err(|e| format!("облачный STT: {e}"))?;
        let turns: &[dub_asr::Turn] = diar.as_ref().map(|d| d.turns.as_slice()).unwrap_or(&[]);
        let nsp = diar.as_ref().map(|d| d.n_speakers).unwrap_or(1).max(1);
        let segs: Vec<Segment> = raw
            .into_iter()
            .enumerate()
            .map(|(i, (st, en, tx))| Segment {
                id: format!("s{i}"),
                start: st,
                end: en,
                speaker: Some(if turns.is_empty() { "0".to_string() } else { speaker_for(st, en, turns) }),
                src_text: tx,
                tgt_text: String::new(),
                voice: None,
                dirty: false,
                ckpt: None,
                extra: Default::default(),
            })
            .collect();
        emit(progress, "asr", &format!("облако: {} реплик, {} спикер(ов)", segs.len(), nsp));
        (segs, nsp)
    } else {
        // Движок выбран настройкой (Parakeet/Whisper) — analyze не знает деталей (build_engine).
        bench.stage("asr");
        // Backend локального ASR (Parakeet onnx CUDA-EP/CPU, Whisper cuda/cpu) — до создания движка/сессии.
        std::env::set_var("DUB_ASR_BACKEND", crate::models::stage_backend(&paths.models_root, "asr_backend"));
        let mut asr = crate::models::build_engine(&paths.asr);
        if args.auto_align {
            // При auto_align отключаем статические отступы (актуально для CrisperWhisper),
            // чтобы не наслаивать их поверх границ Forced Aligner (speech_edges.rs).
            asr.set_static_padding_enabled(false);
        }
        let turns: &[dub_asr::Turn] = diar.as_ref().map(|d| d.turns.as_slice()).unwrap_or(&[]);
        let nsp = diar.as_ref().map(|d| d.n_speakers).unwrap_or(1).max(1);
        emit(
            progress,
            "asr",
            &format!("транскрипция единым прогоном на GPU ({} спикер(ов))", nsp),
        );
        let ts = asr
            .transcribe_with_diar(&asr_wav, turns, &args.src_lang)
            .map_err(|e| format!("transcribe: {e}"))?;
        detected_language = asr.detected_language();
        let segs: Vec<Segment> = ts
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let words: Vec<Value> = s
                    .words
                    .iter()
                    .map(|w| json!({ "word": w.word, "start": w.start, "end": w.end }))
                    .collect();
                let mut extra = serde_json::Map::new();
                extra.insert("words".into(), Value::Array(words));
                let spk = s.speaker.unwrap_or_else(|| {
                    if turns.is_empty() {
                        "0".to_string()
                    } else {
                        speaker_for(s.start, s.end, turns)
                    }
                });
                Segment {
                    id: format!("s{i}"),
                    start: s.start,
                    end: s.end,
                    speaker: Some(spk),
                    src_text: s.text,
                    tgt_text: String::new(),
                    voice: None,
                    dirty: false,
                    ckpt: None,
                    extra,
                }
            })
            .collect();
        (segs, nsp)
    };

    if paths.import_subs.is_none()
        && matches!(paths.asr, crate::models::AsrChoice::CrisperWhisper { .. })
    {
        let repaired = merge_crisper_orphans(&mut segments);
        if !repaired.is_empty() {
            emit(
                progress,
                "asr",
                &format!("ремонт оторванных слов CrisperWhisper: {} пар(ы)", repaired.len()),
            );
            // При auto_align все сегменты всё равно перевыровняются чуть ниже на уже исправленных узких окнах.
            if !args.auto_align {
                let fa_lang = detected_language.as_deref().unwrap_or(&args.src_lang);
                refine_crisper_orphans_with_fa(
                    &mut segments,
                    &repaired,
                    &asr_wav,
                    &paths.models_root,
                    fa_lang,
                    progress,
                );
            }
        }
    }

    // Слияние коротких огрызков (#115): whisper режет «If they find you» на «If» + «they find you.» —
    // каждый огрызок TTS-ится отдельно и звучит рвано. Клеим near-continuous короткие реплики ОДНОГО
    // спикера в одну фразу (не для import_subs — там реплики уже цельные из сабов).
    if paths.import_subs.is_none() {
        let before = segments.len();
        merge_short_turns(&mut segments);
        if segments.len() != before {
            emit(progress, "asr", &format!("слияние огрызков: {before} -> {} сегментов", segments.len()));
        }
    }

    // Не позволяем статическим отступам (+80 мс и т.п.) вылезать за реальную длительность ролика,
    // при этом не обрезая фактический конец последнего слова.
    if meta.duration > 0.0 {
        for s in &mut segments {
            if s.end > meta.duration {
                let min_end = segment_word_bounds(s).map(|(_, e)| e).unwrap_or(s.start);
                s.end = meta.duration.max(min_end);
            }
        }
    }

    // Голосовая переразметка спикеров (#115 / WeSpeaker): при кастинге или при явном указании числа
    // спикеров (num_speakers > 0) распределяем сегменты по голосам через WeSpeaker голосовые эмбеддинги.
    if (args.casting || args.num_speakers > 0) && paths.import_subs.is_none() {
        let k = crate::casting::recluster_segments(paths, &mut segments, args.num_speakers, progress);
        if k > 0 {
            n_spk = k;
            emit(progress, "diarize", &format!("WeSpeaker: {k} спикер(ов) по голосу"));
        }
    }

    // F0 Gender Consistency: авто-коррекция привязки спикеров по фундаментальной высоте тона
    crate::f0::fix_cross_gender_segments(&mut segments, &asr_wav, args.num_speakers);

    let unique_spks: std::collections::HashSet<&str> = segments
        .iter()
        .filter_map(|s| s.speaker.as_deref())
        .collect();
    if !unique_spks.is_empty() {
        n_spk = unique_spks.len();
    }

    emit(
        progress,
        "asr",
        &format!("{} сегментов, {} спикер(ов)", segments.len(), n_spk),
    );

    // Param-хэш ASR в cache.json. Вход = отпечаток источника + движок ASR + src_lang + режим импорта
    // (import_subs подменяет ASR субтитрами). Durable-выход — segments в project.json (файловых нет).
    let import_tag = if paths.import_subs.is_some() { "import" } else { "asr" };
    let asr_key = cache::hash_stage(&[ASR_VER, &src_hash, paths.asr.describe().as_str(), &args.src_lang, import_tag]);
    cache.write_stage(&paths.work_dir, "asr", &asr_key, &[]);

    // Отпечаток транскрипта (вход перевода): хэш всех src-текстов+спикеров по порядку. Правка src
    // инвалидирует translate; правка tgt (ручная в редакторе) — нет (её ключ в render, не здесь).
    let transcript_fp = {
        let mut h = blake3::Hasher::new();
        for s in &segments {
            h.update(s.src_text.as_bytes());
            h.update(b"\x1f");
            h.update(s.speaker.as_deref().unwrap_or("").as_bytes());
            h.update(b"\x1e");
        }
        h.finalize().to_hex().to_string()
    };

    // 5) собрать Project по контракту dub-core (mode-дефолты).
    let (mut mode, subs_mode) = resolve_modes(args);
    // auto -> nodub гейт (порт pipeline.py:124-129): режим auto дублирует ТОЛЬКО при реальной речи;
    // музыкальный/иноязычный клип (пустой транскрипт ИЛИ галлюцинация-повтор) -> nodub (оставить
    // оригинальную дорожку, локализовать лишь экранный текст). Пустые сегменты -> тоже nodub.
    if args.mode == "auto" && (segments.is_empty() || !has_speech(&segments, meta.duration)) {
        mode = "nodub".to_string();
        emit(
            progress,
            "asr",
            if segments.is_empty() {
                "нет речевых сегментов; оставляю оригинальную дорожку (nodub)"
            } else {
                "auto: нет дубляж-годной речи -> NODUB (оригинал + локализация экранного текста)"
            },
        );
    }
    let mut proj = Project::default();
    // Стиль перевода (#112): ОСНОВНОЙ путь — параметр analyze (со стартового экрана; patch ДО analyze
    // невозможен — project.json ещё не создан). Фолбэк — перенос из существующего project.json, чтобы
    // стиль, выставленный в редакторе, пережил ре-анализ (там project.json уже есть).
    if !args.translate_style.is_empty() {
        let flat: String = args.translate_style.split_whitespace().collect::<Vec<_>>().join(" ");
        proj.audio.translate_style = flat.chars().take(1000).collect();
    } else if let Ok(text) = std::fs::read_to_string(paths.work_dir.join("project.json")) {
        if let Ok(prev) = Project::from_json(&text) {
            proj.audio.translate_style = prev.audio.translate_style;
        }
    }
    // #115 ИНЖЕКЦИЯ ОПИСАНИЙ ПЕРСОНАЖЕЙ: при casting_ref подмешиваем speech_note профиля в translate_style
    // ДО перевода — Gemma переводит реплики с учётом манеры речи/характера каждого персонажа. Профиль
    // грузим по slug из app-библиотеки. Дополняет (не затирает) явный стиль перевода. Гейтим по args.casting
    // тоже — иначе casting_ref без включённого кастинга протёк бы описания в промпт без применения профиля.
    if args.casting && !args.casting_ref.trim().is_empty() {
        if let Some(prof) = crate::casting_library::load_profile_casting(&paths.repo_root, args.casting_ref.trim()) {
            let notes = crate::casting::speech_notes_to_style(&prof);
            if !notes.is_empty() {
                // Идемпотентно (единый маркер-блок): ре-анализ не копит дубли — см. merge_speech_notes_style.
                proj.audio.translate_style =
                    crate::casting::merge_speech_notes_style(&proj.audio.translate_style, &notes);
                emit(progress, "translate", &format!(
                    "описания персонажей из профиля кастинга -> стиль перевода ({} симв.)",
                    proj.audio.translate_style.len()));
            }
        }
    }
    proj.meta = Meta {
        video: paths.input.to_string_lossy().into_owned(),
        duration: meta.duration,
        width: meta.width,
        height: meta.height,
        fps: meta.fps,
        src_codec: meta.src_codec,
        extra: Default::default(),
    };
    proj.mode = mode;
    proj.tgt_lang = args.tgt_lang.clone();
    if let Some(ref m) = args.dub_mix_mode {
        proj.audio.dub_mix_mode = if m == "master_mute" || m == "effects" || m == "with_effects" {
            "master_mute".to_string()
        } else {
            "separated".to_string()
        };
    }
    // Язык оригинала (для метки 2-й дорожки при keep_original_track). "auto" не детектится типизированно —
    // храним как есть; render маппит непустой не-auto код через iso639, иначе "und". Инвариант extra=allow.
    proj.meta.extra.insert("src_lang".into(), Value::String(args.src_lang.clone()));
    if let Some(language) = detected_language {
        proj.meta.extra.insert("detected_src_lang".into(), Value::String(language));
    }
    proj.subs.mode = subs_mode;
    proj.subs.burn = args.burn; // композируемость: вжигать субтитры/титры или нет
    proj.segments = segments;
    proj.work_dir = Some(paths.work_dir.to_string_lossy().into_owned());
    if !args.rewrite.is_empty() {
        proj.audio.rewrite = Some(args.rewrite.clone());
    }

    // 6) стадии translate + vision (раунд 3). Порт pipeline._build_dub translate-ветки: если есть
    //    что переводить, поднимаем llama-server (сайдкар Gemma+mmproj), гоним единый ctx-проход
    //    (vision layout/scene + перевод всего транскрипта), заполняем tgt_text/titles/sub_style.
    //    Пайплайн последовательный: TTS в этот момент не загружен (как tts.release() в питоне) —
    //    Gemma получает всю VRAM. Fail-safe: сбой стадии оставляет tgt пустым (перевод — не блокер analyze).
    // vocals16 уже объявлен выше (стадия ASR) и не перемещался — переиспользуем.
    // Сигнатуру translate::stage НЕ трогаем — только пишем её param-хэш вокруг вызова (задел под resume).
    if args.auto_align {
        bench.stage("aligning");
        // Fail-safe: сбой выравнивания не блокирует analyze (перевод/дубляж продолжаются).
        let mut aligned_ok = true;
        if let Err(e) = crate::alignment::run(&mut proj, &paths.work_dir, &paths.models_root, Some(&args.src_lang), progress) {
            aligned_ok = false;
            progress(json!({ "stage": "aligning", "pct": 100, "msg": format!("Выравнивание пропущено: {e}") }));
        }
        // Пересборка (авто): сплит по доказанной тишине ДО перевода — разбитые части переводятся этим
        // же прогоном. Склейка в авто-потоке не выполняется (решение пользователя, см. regroup.rs).
        if args.regroup && aligned_ok {
            bench.stage("regroup");
            if let Err(e) = crate::regroup::auto_split(&mut proj, &paths.work_dir, progress) {
                progress(json!({ "stage": "regroup", "msg": format!("Пересборка пропущена: {e}") }));
            }
        }
    }
    bench.stage("translate");
    if args.skip_translate {
        emit(progress, "translate", "перевод пропущен (подготовка для адаптации агентом)");
        for s in &mut proj.segments {
            s.tgt_text.clear();
            s.extra.insert("translation_pending".into(), Value::Bool(true));
        }
    } else {
        crate::translate::stage(args, paths, &mut proj, &asr_wav, meta.height, meta.duration, progress)?;
        let translate_key = cache::hash_stage(&[
            TRANSLATE_VER,
            &transcript_fp,
            &proj.tgt_lang,
            &proj.mode,
            &args.rewrite,
            if args.import_translated { "imp1" } else { "imp0" },
            if args.vision { "vis1" } else { "vis0" },
        ]);
        cache.write_stage(&paths.work_dir, "translate", &translate_key, &[]);
    }

    // 7) OCR-стадия (раунд 4): детекция вшитого текста -> блюр-боксы субтитр-полосы + уточнение sub_y.
    //    Порт pipeline.run ocr_detect + compose.analyze_layout. Fail-safe: сбой OCR не валит analyze
    //    (боксы блюра — не блокер; их можно добавить руками в редакторе). Дорогая стадия (минуты на 4K):
    //    пропускаем по галочке detect_text (в режиме без субтитров вшитый текст не трогаем — экономит время).
    bench.stage("ocr");
    if args.detect_text && meta.width > 0 && meta.height > 0 {
        crate::ocr::stage(args, paths, &mut proj, meta.width, meta.height, meta.duration, progress);
        let ocr_key = cache::hash_stage(&[
            OCR_VER,
            &src_hash,
            &meta.width.to_string(),
            &meta.height.to_string(),
            &paths.caption_fps.to_string(),
        ]);
        cache.write_stage(&paths.work_dir, "ocr", &ocr_key, &[]);
    } else if args.detect_text {
        emit(progress, "ocr_detect", "аудио-режим: без видео, детекция экранного текста не нужна");
    }

    // 7b) КАСТИНГ ПЕРСОНАЖЕЙ (#115). ГЕЙТ: только при галочке casting И наличии видео. При выкл — НИ
    //     ОДНОГО кадра не сканируется (ноль оверхеда, как OCR). Ставится ПОСЛЕ ASR/диаризации (нужны
    //     спикеры+тайминги) и перевода. Fail-safe: сбой не валит analyze (кастинг — не блокер).
    proj.casting_enabled = args.casting;
    bench.stage("casting");
    if args.casting && meta.width > 0 && meta.height > 0 {
        // content_type="auto" -> берём тип, определённый Gemma в translate-стадии (proj.audio.content_type).
        // Если translate пропущен ранним return (same-lang/transcribe/нет LLM) — тип пуст: классифицируем
        // АВТОНОМНО здесь (иначе анимация молча пойдёт через "real"-детектор). Только тогда, ноль оверхеда
        // если тип уже определён. Не удалось — честный дефолт "real".
        let eff_ct = if args.content_type == "auto" {
            let mut d = proj.audio.content_type.clone();
            if d.is_empty() && args.vision {
                if let Some(ct) = crate::translate::classify_content_type_standalone(paths, meta.duration, progress) {
                    emit(progress, "casting", &format!("тип контента (авто): {ct}"));
                    d = ct;
                }
            }
            if d.is_empty() { "real".to_string() } else { d }
        } else {
            args.content_type.clone()
        };
        crate::casting::stage(paths, &proj, &args.casting_ref, &eff_ct, progress);

        // #115 АВТО-ПРИМЕНЕНИЕ ПЕРЕНЕСЁННЫХ ГОЛОСОВ: при casting_ref кросс-матч проставил персонажам
        // dub_voice из профиля (в casting.json). Строим позиционный voice-CSV по спикерам ЭТОЙ серии и
        // кладём в proj.audio.voice -> РЕНДЕР сразу озвучит правильными голосами, без ручного «Применить».
        if !args.casting_ref.trim().is_empty() {
            if let Some(casting) = dub_faces::load_casting(&paths.work_dir.join("casting.json")) {
                let mut vmap = crate::casting::casting_voice_map(&casting);
                // Перенесённый из профиля голос может отсутствовать в voices/ ЭТОЙ установки (профиль собран
                // на другой машине). Без проверки рендер молча свалится на клон. Отсекаем несуществующие ->
                // клон + явное предупреждение (а не тихая подмена).
                let voices_dir = std::env::var("DUBENGINE_VOICES")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|_| paths.repo_root.join("voices"));
                let mut missing: Vec<String> = Vec::new();
                for v in vmap.values_mut() {
                    if let Some(nm) = v.clone() {
                        let exists = crate::voice_library::find_voice_file(&voices_dir, &nm).is_some();
                        if !exists {
                            missing.push(nm);
                            *v = None;
                        }
                    }
                }
                if !missing.is_empty() {
                    missing.sort();
                    missing.dedup();
                    emit(progress, "casting", &format!(
                        "голоса профиля не найдены в voices/ -> клон: {}", missing.join(", ")));
                }
                if vmap.values().any(|v| v.is_some()) {
                    if proj.audio.voice.mode == "voice" {
                        crate::voice_assign::migrate_in_memory(&mut proj);
                    } else {
                        proj.audio.voice.by_speaker.clear();
                    }
                    let mut map = proj.audio.voice.by_speaker.clone();
                    for (spk, v) in &vmap {
                        let a = match v {
                            Some(nm) => dub_core::VoiceAssignment::Pack {
                                voice: crate::voice_library::canonical_voice_key(&voices_dir, nm, None)
                                    .unwrap_or_else(|| nm.clone()),
                            },
                            None => dub_core::VoiceAssignment::Clone,
                        };
                        map.insert(crate::voice_assign::speaker_key(Some(spk.as_str())), a);
                    }
                    proj.audio.voice.mode = "voice".to_string();
                    crate::voice_assign::write_assignments(&mut proj, map);
                    // Считаем по ОТФИЛЬТРОВАННОМУ vmap (не по casting.characters) — иначе персонажи с
                    // отсутствующим в voices/ голосом (сброшены в клон выше) попадают в счётчик.
                    let n = vmap.values().filter(|v| v.is_some()).count();
                    emit(progress, "casting", &format!("перенесённые голоса профиля применены к дубляжу ({n} персонаж(ей))"));
                }
            }
        }
    } else if args.casting {
        emit(progress, "casting", "аудио-режим: без видео, кастинг персонажей не нужен");
    }

    // 8) финализация кэша: зеркалим param-ключи крупных стадий в project.stage_ckpts (resume работает
    //    даже при потере work_dir/cache.json, т.к. project.json автосейвится), и атомарно пишем cache.json.
    for (stage, entry) in &cache.stages {
        proj.stage_ckpts.insert(stage.clone(), Value::String(entry.param_hash.clone()));
    }
    if let Err(e) = cache.save(&paths.work_dir) {
        emit(progress, "cache", &format!("не удалось сохранить cache.json: {e} (не критично)"));
    }
    bench.finish(|m| emit(progress, "bench", m));

    Ok(proj)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg_with_words(id: &str, start: f64, end: f64, word_start: f64, word_end: f64, text: &str) -> Segment {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "words".into(),
            json!([{ "word": text, "start": word_start, "end": word_end }]),
        );
        Segment {
            id: id.to_string(),
            start,
            end,
            speaker: Some("0".to_string()),
            src_text: text.to_string(),
            tgt_text: String::new(),
            voice: None,
            dirty: false,
            ckpt: None,
            extra,
        }
    }

    #[test]
    fn merge_short_turns_uses_word_bounds_over_padded_edges() {
        // Реальная пауза по словам: 1.40 - 1.00 = 0.40с (>= 0.35с -> НЕ сливать).
        // Пауза по расширенным границам (-40/+80 мс): 1.36 - 1.08 = 0.28с (< 0.35с).
        let mut segs = vec![
            seg_with_words("s0", 0.46, 1.08, 0.50, 1.00, "Wait"),
            seg_with_words("s1", 1.36, 1.88, 1.40, 1.80, "here"),
        ];
        merge_short_turns(&mut segs);
        assert_eq!(segs.len(), 2, "статические отступы не должны вызывать ложную склейку");
    }

    #[test]
    fn merge_short_turns_still_merges_true_short_gap() {
        let mut segs = vec![
            seg_with_words("s0", 0.46, 1.08, 0.50, 1.00, "If"),
            seg_with_words("s1", 1.16, 1.88, 1.20, 1.80, "you go."),
        ];
        merge_short_turns(&mut segs);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].src_text, "If you go.");
        assert!((segs[0].start - 0.46).abs() < 1e-6);
        assert!((segs[0].end - 1.88).abs() < 1e-6);
    }

    fn seg_with_phrase(
        id: &str,
        start: f64,
        end: f64,
        speaker: &str,
        words: &[(&str, f64, f64)],
    ) -> Segment {
        let mut extra = serde_json::Map::new();
        let arr: Vec<Value> = words
            .iter()
            .map(|(w, ws, we)| json!({ "word": w, "start": ws, "end": we }))
            .collect();
        extra.insert("words".into(), Value::Array(arr));
        let src_text = words
            .iter()
            .map(|(w, _, _)| *w)
            .collect::<Vec<_>>()
            .join(" ");
        Segment {
            id: id.to_string(),
            start,
            end,
            speaker: Some(speaker.to_string()),
            src_text,
            tgt_text: String::new(),
            voice: None,
            dirty: false,
            ckpt: None,
            extra,
        }
    }

    #[test]
    fn crisper_orphan_merges_continuation_to_next_start() {
        let mut segs = vec![
            seg_with_phrase("s0", 73.12, 73.34, "0", &[("A", 73.16, 73.26)]),
            seg_with_phrase(
                "s1",
                75.30,
                76.98,
                "0",
                &[
                    ("story", 75.34, 75.74),
                    ("for", 75.74, 75.94),
                    ("my", 75.94, 76.14),
                    ("grandchildren.", 76.14, 76.90),
                ],
            ),
        ];
        let repaired = merge_crisper_orphans(&mut segs);
        assert_eq!(repaired.len(), 1);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].src_text, "A story for my grandchildren.");
        assert!(segs[0].start >= 75.20, "start не должен тянуться к 73.12: {}", segs[0].start);
        assert!((segs[0].end - 76.98).abs() < 1e-6);
        assert!((repaired[0].anchor_start - 75.34).abs() < 1e-6);
        assert!((repaired[0].anchor_end - 76.90).abs() < 1e-6);
    }

    #[test]
    fn crisper_orphan_merges_repeat_and_uses_next_speaker() {
        let mut segs = vec![
            seg_with_phrase("s0", 82.98, 83.46, "0", &[("What", 83.02, 83.38)]),
            seg_with_phrase(
                "s1",
                87.34,
                88.68,
                "1",
                &[
                    ("what", 87.38, 87.51),
                    ("will", 87.51, 87.70),
                    ("we", 87.70, 87.84),
                    ("tell", 87.84, 88.08),
                    ("the", 88.08, 88.22),
                    ("king?", 88.22, 88.60),
                ],
            ),
        ];
        let repaired = merge_crisper_orphans(&mut segs);
        assert_eq!(repaired.len(), 1);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].src_text, "What will we tell the king?");
        assert_eq!(segs[0].speaker.as_deref(), Some("1"));
        assert!((segs[0].start - 87.34).abs() < 1e-6);
        let words = segs[0].extra.get("words").and_then(Value::as_array).unwrap();
        assert_eq!(words[0].get("word").and_then(Value::as_str), Some("What"));
    }

    #[test]
    fn crisper_orphan_merges_its_coming_back() {
        let mut segs = vec![
            seg_with_phrase("s0", 586.82, 587.00, "0", &[("It's", 586.86, 586.92)]),
            seg_with_phrase(
                "s1",
                591.58,
                592.38,
                "0",
                &[("coming", 591.62, 591.90), ("back.", 591.90, 592.30)],
            ),
        ];
        let repaired = merge_crisper_orphans(&mut segs);
        assert_eq!(repaired.len(), 1);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].src_text, "It's coming back.");
        assert!(segs[0].start >= 591.50 && segs[0].start <= 591.62);
    }

    #[test]
    fn crisper_orphan_preserves_terminal_comma_multiword_and_short_gaps() {
        let mut segs = vec![
            seg_with_phrase("s0", 1.0, 1.4, "0", &[("Yes.", 1.04, 1.32)]),
            seg_with_phrase("s1", 3.0, 4.0, "0", &[("you", 3.04, 3.2), ("know.", 3.2, 3.92)]),
            seg_with_phrase("s2", 6.0, 6.4, "0", &[("No.", 6.04, 6.32)]),
            seg_with_phrase("s3", 8.0, 9.0, "0", &[("have", 8.04, 8.2), ("trust.", 8.2, 8.92)]),
            seg_with_phrase("s4", 11.0, 11.4, "0", &[("Bjorn,", 11.04, 11.32)]),
            seg_with_phrase("s5", 13.0, 14.0, "0", &[("your", 13.04, 13.2), ("call.", 13.2, 13.92)]),
            // 2 слова ("The truth") — исключены правилом wc == 1
            seg_with_phrase("s6", 16.0, 16.5, "0", &[("The", 16.04, 16.15), ("truth", 16.15, 16.42)]),
            seg_with_phrase("s7", 18.0, 19.0, "0", &[("that", 18.04, 18.2), ("remains.", 18.2, 18.92)]),
            // Заглавная буква следующей фразы и не повтор
            seg_with_phrase("s8", 21.0, 21.3, "0", &[("Wait", 21.04, 21.22)]),
            seg_with_phrase("s9", 23.0, 24.0, "0", &[("On", 23.04, 23.2), ("command.", 23.2, 23.92)]),
            // Короткая пауза <= 0.8с
            seg_with_phrase("s10", 26.0, 26.2, "0", &[("A", 26.04, 26.12)]),
            seg_with_phrase("s11", 26.5, 27.5, "0", &[("story.", 26.54, 27.42)]),
        ];
        let repaired = merge_crisper_orphans(&mut segs);
        assert!(repaired.is_empty());
        assert_eq!(segs.len(), 12);
    }

    #[test]
    fn crisper_orphan_fa_gracefully_skips_missing_model() {
        let mut segs = vec![seg_with_phrase(
            "s0",
            75.25,
            76.98,
            "0",
            &[
                ("A", 75.29, 75.34),
                ("story.", 75.34, 76.90),
            ],
        )];
        let repaired = vec![RepairedOrphan {
            seg_index: 0,
            anchor_start: 75.34,
            anchor_end: 76.90,
        }];
        let before = segs[0].clone();
        let cb = |_: Value| {};
        refine_crisper_orphans_with_fa(
            &mut segs,
            &repaired,
            std::path::Path::new("missing.wav"),
            std::path::Path::new("missing-models-root"),
            "en",
            &cb,
        );
        assert_eq!(segs[0].start, before.start);
        assert_eq!(segs[0].end, before.end);
        assert_eq!(segs[0].src_text, before.src_text);
    }
}
