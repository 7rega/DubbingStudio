//! Автоподбор голосов (Auto-Cast) из папки voices/ по спикерам и актёрам.
//!
//! Гибридный алгоритм:
//! 1. Определение пола по F0 (<165 Гц — male, >=165 Гц — female) из чистых вокалов (vocals16.wav).
//! 2. Тембральное сходство через 256-d эмбеддинги WeSpeaker ResNet34-LM (если доступна модель).
//! 3. Ранжирование по суммарной длительности речи: главные герои выбирают лучшие доноры первыми.
//! 4. Повтор доноров из пака при дефиците уникальных голосов (без фолбэка на клон).
//! 5. Учёт назначенных актёров (casting.json или segment.speaker).
//! 6. Двухуровневая иерархия: запись в proj.audio.voice.name (CSV), s.voice = None (сохраняя donor: и clone:).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use dub_core::Project;

use crate::wavio::{self, cosine_similarity};

/// Порог основного тона для разделения полов (Гц).
pub const GENDER_F0_THRESHOLD_HZ: f32 = 160.0;
/// Порог основного тона для детских голосов в паках доноров без маркеров (Гц).
pub const CHILD_F0_THRESHOLD_HZ: f32 = 300.0;

/// Профиль одного голоса из библиотеки voices/.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PackVoiceProfile {
    pub name: String,
    pub rel_path: String,
    pub gender: String, // "male" | "female" | "boy" | "girl" | "child"
    pub f0: f32,
    #[serde(default)]
    pub hnr: f32, // Harmonics-to-Noise Ratio в дБ (шероховатость / хрипота)
    #[serde(default)]
    pub spectral_tilt: f32, // Спектральный наклон в дБ (зрелость / глубина тембра)
    #[serde(default)]
    pub embedding: Vec<f32>, // 256-d WeSpeaker (может быть пуст, если модель недоступна)
    pub mtime: u64,
}

/// Версия схемы `.voices_cache.json`: сброс старых кэшей при изменении полосы расчёта Spectral Tilt.
const VOICE_CACHE_VER: u32 = 3;

/// Кэш базы голосов для исключения повторного анализа на каждом клике.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct VoiceCache {
    #[serde(default)]
    version: u32,
    voices: HashMap<String, PackVoiceProfile>,
}

impl VoiceCache {
    fn load(path: &Path) -> Self {
        let mut c: Self = std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        if c.version < VOICE_CACHE_VER {
            c.voices.clear();
            c.version = VOICE_CACHE_VER;
        }
        c
    }

    fn save(&self, path: &Path) {
        if let Ok(data) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, data);
        }
    }
}

/// Расчёт медианы F0 через проверенный детектор crate::f0::median_f0 с нормированной
/// кросс-корреляцией и защитой от октавных ошибок (halving/doubling).
pub fn estimate_f0_median(samples: &[f32], sr: u32) -> Option<f32> {
    crate::f0::median_f0(samples, sr).map(|f| f as f32)
}

/// Антиалиасинговый ресемпл в 16к (тот же путь, что voice_qc/кастинг), без линейных искажений ВЧ.
fn to_16k(samples: &[f32], sr: u32) -> Vec<f32> {
    if sr == 16_000 {
        samples.to_vec()
    } else {
        wavio::resample_antialiased(samples, sr, 16_000)
    }
}

/// Выбрать лучший речевой фрагмент до `max_secs`: энергетический VAD, скользящее окно с максимумом
/// активных кадров, затем обрезка тишины по краям. Пустой результат = валидной речи нет.
fn select_speech_window(input: &[f32], sr: u32, max_secs: f32) -> Vec<f32> {
    if input.is_empty() || sr == 0 || max_secs <= 0.0 {
        return Vec::new();
    }
    let frame = ((sr as f32) * 0.02).round().max(1.0) as usize;
    let hop = ((sr as f32) * 0.01).round().max(1.0) as usize;
    if input.len() < frame {
        return Vec::new();
    }
    let n_frames = 1 + (input.len() - frame) / hop;
    let mut rms = Vec::with_capacity(n_frames);
    let mut max_rms = 0.0f32;
    for f in 0..n_frames {
        let start = f * hop;
        let win = &input[start..start + frame];
        let e: f64 = win.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let r = (e / frame as f64).sqrt() as f32;
        max_rms = max_rms.max(r);
        rms.push(r);
    }
    if max_rms < 0.01 {
        return Vec::new();
    }
    let thr = (max_rms * 0.08).max(0.01);
    let active: Vec<usize> = rms.iter().map(|&r| if r >= thr { 1 } else { 0 }).collect();
    let win_frames = (((max_secs * sr as f32) / hop as f32).ceil() as usize).max(1).min(n_frames);
    let mut cur: usize = active[..win_frames].iter().sum();
    let mut best_sum = cur;
    let mut best_start = 0usize;
    for s in 1..=(n_frames - win_frames) {
        cur = cur - active[s - 1] + active[s + win_frames - 1];
        if cur > best_sum {
            best_sum = cur;
            best_start = s;
        }
    }
    if best_sum == 0 {
        return Vec::new();
    }
    // Обрезаем тишину внутри выбранного окна.
    let mut lo = best_start;
    let mut hi = best_start + win_frames - 1;
    while lo < hi && active[lo] == 0 {
        lo += 1;
    }
    while hi > lo && active[hi] == 0 {
        hi -= 1;
    }
    let pad = (sr as f32 * 0.04) as usize;
    let start = (lo * hop).saturating_sub(pad);
    let end = ((hi * hop + frame).saturating_add(pad)).min(input.len());
    if end <= start {
        return Vec::new();
    }
    input[start..end].to_vec()
}

/// Скалярное произведение L2-нормированных векторов (косинусное сходство).
/// Получение mtime файла в миллисекундах.
fn file_mtime(p: &Path) -> u64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Проверка наличия хотя бы одного токена или подстроки в нижнем регистре.
fn matches_voice_marker(lower: &str, exact_tokens: &[&str], substrings: &[&str]) -> bool {
    for sub in substrings {
        if lower.contains(sub) {
            return true;
        }
    }
    for part in lower.split(['_', '-', ' ', '.', '(', ')', '[', ']', '/', '\\', ':', ';', ',', '!']) {
        if part.is_empty() {
            continue;
        }
        for tok in exact_tokens {
            if part == *tok {
                return true;
            }
        }
    }
    false
}

/// Определение мягкого возрастного маркера по имени файла или роли (`old` / `young`).
/// Не меняет категорию пола, используется только как дополнительный сигнал в `compute_match_score`.
fn detect_age_tag(name: &str) -> Option<&'static str> {
    let lower = name.to_lowercase();
    if matches_voice_marker(
        &lower,
        &["old", "elder", "elderly", "senior", "grandpa", "grandma", "старик", "дед", "дедушка", "бабушка", "бабка", "пожилой", "пожилая", "возрастной", "старец"],
        &["_old_", "_old", "old_"],
    ) {
        return Some("old");
    }
    if matches_voice_marker(
        &lower,
        &["young", "youth", "teen", "молодой", "молодая", "юный", "юная", "парень", "девушка"],
        &["_young_", "_young", "young_"],
    ) {
        return Some("young");
    }
    None
}

/// Определение категории донорского голоса из пака voices/ (male, female, boy, girl, child).
/// Анализирует маркеры в имени файла или опирается на основной тон F0.
pub fn detect_voice_gender(name: &str, f0: f32) -> String {
    let lower = name.to_lowercase();

    // 1. Мальчик (Boy)
    if matches_voice_marker(
        &lower,
        &["boy", "мальчик", "пацан", "паренёк", "паренек", "сынок", "сын", "внук", "школьник"],
        &["_boy_", "_boy", "boy_", "ru_boy", "en_boy", "kid_m", "child_m"],
    ) {
        return "boy".to_string();
    }

    // 2. Девочка (Girl)
    if matches_voice_marker(
        &lower,
        &["girl", "девочка", "дочка", "дочь", "внучка", "школьница"],
        &["_girl_", "_girl", "girl_", "ru_girl", "en_girl", "kid_f", "child_f"],
    ) {
        return "girl".to_string();
    }

    // 3. Общий детский маркер (Child / Kid)
    if matches_voice_marker(
        &lower,
        &["child", "kid", "kids", "ребенок", "ребёнок", "дитя", "детский", "детск"],
        &["_child_", "_child", "child_", "ru_child", "en_child", "_kid_", "_kid", "kid_"],
    ) {
        return "child".to_string();
    }

    // 4. Взрослый женский голос (Female)
    if matches_voice_marker(
        &lower,
        &["female", "famale", "жен", "женщина", "девушка", "мать", "мама", "woman", "lady"],
        &["_fem_", "_fem", "fem_", "ru_fem", "en_fem", "female", "famale"],
    ) {
        return "female".to_string();
    }

    // 5. Взрослый мужской голос (Male)
    if matches_voice_marker(
        &lower,
        &["male", "муж", "мужчина", "парень", "отец", "папа", "man", "guy"],
        &["_male_", "_male", "male_", "_m_", "ru_male", "en_male"],
    ) {
        return "male".to_string();
    }

    // 6. Акустическое разделение по F0 (если маркеров в имени файла нет)
    if f0 >= CHILD_F0_THRESHOLD_HZ {
        "child".to_string()
    } else if f0 < GENDER_F0_THRESHOLD_HZ {
        "male".to_string()
    } else {
        "female".to_string()
    }
}

/// Определение категории спикера/персонажа из видео (male, female, boy, girl, child).
/// В отличие от доноров, персонаж видео может быть признан ребёнком ТОЛЬКО при наличии
/// детских маркеров в имени/роли («Мальчик», «Девочка», «Сын», «Kid»).
/// Обычные взрослые роли («Врач», «Игрок», «Спикер 0») всегда классифицируются как взрослые
/// (male/female), даже при эмоциональных выкриках с высокой частотой.
pub fn detect_speaker_gender(
    name: &str,
    f0: f32,
    casting_gender: Option<&str>,
    tract_gender: Option<&str>,
) -> String {
    let lower = name.to_lowercase();

    // 1. Проверяем явные детские маркеры в имени персонажа
    if matches_voice_marker(
        &lower,
        &["boy", "мальчик", "пацан", "паренёк", "паренек", "сынок", "сын", "внук", "школьник"],
        &["_boy_", "_boy", "boy_", "ru_boy", "en_boy", "kid_m", "child_m"],
    ) {
        return "boy".to_string();
    }
    if matches_voice_marker(
        &lower,
        &["girl", "девочка", "дочка", "дочь", "внучка", "школьница"],
        &["_girl_", "_girl", "girl_", "ru_girl", "en_girl", "kid_f", "child_f"],
    ) {
        return "girl".to_string();
    }
    if matches_voice_marker(
        &lower,
        &["child", "kid", "kids", "ребенок", "ребёнок", "дитя", "детский", "детск"],
        &["_child_", "_child", "child_", "ru_child", "en_child", "_kid_", "_kid", "kid_"],
    ) {
        return "child".to_string();
    }

    // 2. Если в casting.json задан пол персонажа (из распознавания лиц или кастинга)
    if let Some(cg) = casting_gender {
        let cg_lower = cg.trim().to_lowercase();
        if cg_lower == "female" || cg_lower == "жен" || cg_lower == "женский" {
            return "female".to_string();
        }
        if cg_lower == "male" || cg_lower == "муж" || cg_lower == "мужской" {
            return "male".to_string();
        }
    }

    // 3. Маркеры пола в имени/роли персонажа
    if matches_voice_marker(
        &lower,
        &["female", "famale", "жен", "женщина", "девушка", "мать", "мама", "woman", "lady", "дочь", "дочка", "сестра", "бабушка"],
        &["_fem_", "_fem", "fem_", "ru_fem", "en_fem", "female", "famale"],
    ) {
        return "female".to_string();
    }
    if matches_voice_marker(
        &lower,
        &["male", "муж", "мужчина", "парень", "отец", "папа", "man", "guy", "player", "игрок", "coach", "тренер", "дедушка", "брат", "боец", "солдат"],
        &["_male_", "_male", "male_", "_m_", "ru_male", "en_male"],
    ) {
        return "male".to_string();
    }

    // 4. Физическая частота связок F0:
    // Мужской диапазон в нормальной речи: до 160 Гц.
    // Физика вибрации мужских связок первична — спокойный голос <= 160 Гц не может принадлежать женщине!
    if f0 <= GENDER_F0_THRESHOLD_HZ {
        return "male".to_string();
    }

    // 5. Если частота выше 160 Гц:
    // Это либо взрослая женщина (норма 165-255 Гц), либо эмоционально кричащий взрослый мужчина (220-350 Гц).
    // Если WeSpeaker уверенно подтверждает мужской голосовой тракт — защищаем кричащего мужчину:
    if tract_gender == Some("male") {
        return "male".to_string();
    }

    // По умолчанию выше 160 Гц — взрослая женщина
    "female".to_string()
}

/// Определение пола по голосовому тракту WeSpeaker (форманты и тембр)
/// по отношению к профилям доноров пака.
/// Сравниваем топ-3 ближайших мужских и топ-3 ближайших женских доноров.
/// Возвращает Some("male") только при заметном перевесе мужского сходства над женским.
fn detect_tract_gender(emb: &[f32], pack: &[PackVoiceProfile]) -> Option<&'static str> {
    if emb.is_empty() {
        return None;
    }
    let mut fem_sims: Vec<f32> = Vec::new();
    let mut male_sims: Vec<f32> = Vec::new();

    for p in pack {
        if p.embedding.is_empty() {
            continue;
        }
        let sim = cosine_similarity(emb, &p.embedding);
        if p.gender == "female" || p.gender == "girl" {
            fem_sims.push(sim);
        } else if p.gender == "male" || p.gender == "boy" {
            male_sims.push(sim);
        }
    }

    if fem_sims.len() < 2 || male_sims.len() < 2 {
        return None;
    }

    fem_sims.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    male_sims.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    let k = 3;
    let fem_top_k = &fem_sims[..fem_sims.len().min(k)];
    let male_top_k = &male_sims[..male_sims.len().min(k)];

    let fem_avg: f32 = fem_top_k.iter().sum::<f32>() / fem_top_k.len() as f32;
    let male_avg: f32 = male_top_k.iter().sum::<f32>() / male_top_k.len() as f32;

    let margin = male_avg - fem_avg;
    if margin > 0.04 {
        Some("male")
    } else if (fem_avg - male_avg) > 0.04 {
        Some("female")
    } else {
        None
    }
}

/// Сбор аудиофайлов из каталога (с опциональной рекурсией).
fn collect_audio_files(dir: &Path, rel_prefix: &str, recursive: bool, out: &mut Vec<(String, PathBuf)>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            // Служебная cast/ не является паковой библиотекой: не подмешиваем её в режим «Все папки».
            if rel_prefix.is_empty() && name.eq_ignore_ascii_case("cast") {
                continue;
            }
            if recursive {
                let next_prefix = if rel_prefix.is_empty() {
                    name.to_string()
                } else {
                    format!("{rel_prefix}/{name}")
                };
                collect_audio_files(&p, &next_prefix, true, out);
            }
        } else if p.is_file() {
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
            if ext == "wav" || ext == "mp3" || ext == "ogg" || ext == "flac" || ext == "m4a" {
                let rel = if rel_prefix.is_empty() {
                    name.to_string()
                } else {
                    format!("{rel_prefix}/{name}")
                };
                out.push((rel, p));
            }
        }
    }
}

/// Сканирование каталога голосов (с кэшированием в .voices_cache.json).
pub fn scan_pack_voices(
    voices_dir: &Path,
    subfolder: Option<&str>,
    models_root: &Path,
    tmp_dir: &Path,
) -> Vec<PackVoiceProfile> {
    let normalized = subfolder.unwrap_or("").trim();
    let (target_dir, rel_base, recursive) = if normalized.eq_ignore_ascii_case("all") {
        (voices_dir.to_path_buf(), "".to_string(), true)
    } else if normalized.is_empty() || normalized.eq_ignore_ascii_case("root") {
        (voices_dir.to_path_buf(), "".to_string(), false)
    } else {
        let clean_sub = normalized.replace('\\', "/");
        (voices_dir.join(&clean_sub), clean_sub, true)
    };

    let cache_file = voices_dir.join(".voices_cache.json");
    let mut cache = VoiceCache::load(&cache_file);
    let mut cache_modified = false;

    let mut audio_files = Vec::new();
    collect_audio_files(&target_dir, &rel_base, recursive, &mut audio_files);
    audio_files.sort_by(|a, b| a.0.cmp(&b.0));

    if audio_files.is_empty() {
        return Vec::new();
    }

    // Инициализируем WeSpeaker эмбеддер, если доступен
    let onnx_path = std::env::var("DUB_FACES_WESPEAKER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dub_faces::wespeaker_path(models_root));
    let mut embedder = if onnx_path.is_file() {
        dub_faces::VoiceEmbedder::load(&onnx_path).ok()
    } else {
        None
    };

    let mut profiles = Vec::new();

    for (rel_path, file_path) in audio_files {
        let stem = file_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if stem.is_empty() {
            continue;
        }

        let mtime = file_mtime(&file_path);

        if let Some(mut cached) = cache.voices.get(&rel_path).cloned() {
            if cached.mtime == mtime
                && cached.f0 > 0.0
                && (!cached.embedding.is_empty() || embedder.is_none())
                && cached.hnr > 0.0
                && cached.spectral_tilt.is_finite()
            {
                let fresh_gender = detect_voice_gender(&stem, cached.f0);
                if cached.gender != fresh_gender {
                    cached.gender = fresh_gender;
                    cache.voices.insert(rel_path.clone(), cached.clone());
                    cache_modified = true;
                }
                profiles.push(cached);
                continue;
            }
        }

        // Читаем аудио: wavio::read_mono_f32 читает PCM WAV, а при любых сбоях (tag 85, MP3-in-WAV)
        // автоматически декодирует через ffmpeg pipe в память. Если прямой pipe дал сбой — резервный media::trim.
        let samples_sr: Option<(Vec<f32>, u32)> = wavio::read_mono_f32(&file_path).ok().or_else(|| {
            let tmp_wav = tmp_dir.join(format!("scan_tmp_{}.wav", stem));
            let res = crate::media::trim(&file_path, &tmp_wav, 0.0, 15.0, 16_000)
                .ok()
                .and_then(|_| wavio::read_mono_f32(&tmp_wav).ok());
            let _ = std::fs::remove_file(&tmp_wav);
            res
        });

        let Some((samples, sr)) = samples_sr else {
            continue;
        };

        // Донор: только реальная речь (VAD + лучшее окно), а не тишина/музыка с начала файла.
        let speech = select_speech_window(&samples, sr, 20.0);
        if speech.len() < (sr as usize / 5).max(1) {
            continue; // нет валидной речи — файл не участвует в подборе
        }
        let Some(f0) = estimate_f0_median(&speech, sr) else {
            continue; // нет voiced-кадров
        };
        let Some(texture) = crate::acoustic::analyze_voice_texture(&speech, sr) else {
            continue;
        };
        let gender = detect_voice_gender(&stem, f0);

        // 256-d WeSpeaker: антиалиасинговый ресемпл, до 10с выбранной речи.
        let embedding = if let Some(ref mut emb) = embedder {
            let samples_16k = to_16k(&speech, sr);
            let max_len = 16_000 * 10;
            let slice = if samples_16k.len() > max_len {
                &samples_16k[..max_len]
            } else {
                &samples_16k
            };
            if !slice.is_empty() {
                emb.embed_samples(slice).unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let profile = PackVoiceProfile {
            name: stem,
            rel_path: rel_path.clone(),
            gender,
            f0,
            hnr: texture.hnr,
            spectral_tilt: texture.spectral_tilt,
            embedding,
            mtime,
        };

        cache.voices.insert(rel_path, profile.clone());
        cache_modified = true;
        profiles.push(profile);
    }

    if cache_modified {
        cache.save(&cache_file);
    }

    profiles.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    profiles
}

/// Информация о спикере/актёре для матчинга.
struct SpeakerCandidate {
    spk_id: String,
    actor_name: String,
    gender: String,
    f0: f32,
    hnr: f32,
    spectral_tilt: f32,
    embedding: Vec<f32>,
    line_count: usize,
    total_speech_sec: f64,
}

impl SpeakerCandidate {
    /// Приоритет при подборе: главные герои (хронометраж речи, затем число реплик) первыми.
    pub fn priority(&self) -> f64 {
        self.total_speech_sec * 10.0 + self.line_count as f64
    }
}

/// Собрать отдельные чистые речевые фрагменты спикера. Чистые реплики (без оверлапа) идут первыми
/// по длительности; если их мало (< 3с) — добираем перекрытые, но не выбрасываем всё из-за одного
/// короткого чистого сегмента. Внутри каждого окна работает VAD.
fn collect_speaker_chunks(
    spk_id: &str,
    proj: &Project,
    vocals_samples: &[f32],
    sr: u32,
) -> (Vec<Vec<f32>>, usize, f64) {
    let key = crate::voice_assign::speaker_key(Some(spk_id));
    let mut total_sec = 0.0f64;
    let mut line_count = 0usize;
    let max_sample_len = (sr as f64 * 15.0) as usize;
    let min_clean_len = (sr as f64 * 1.0) as usize;

    let mut clean_spans: Vec<(f64, f64)> = Vec::new();
    let mut fallback_spans: Vec<(f64, f64)> = Vec::new();

    for s in &proj.segments {
        if s.extra.get("hidden").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        let spk = crate::voice_assign::speaker_key(s.speaker.as_deref());
        if spk == key && s.end > s.start {
            let dur = s.end - s.start;
            total_sec += dur;
            line_count += 1;

            let overlapped = proj.segments.iter().any(|o| {
                let ospk = crate::voice_assign::speaker_key(o.speaker.as_deref());
                ospk != key && o.start < s.end && o.end > s.start
            });
            if !overlapped && dur >= 0.5 {
                clean_spans.push((s.start, s.end));
            } else {
                fallback_spans.push((s.start, s.end));
            }
        }
    }

    clean_spans.sort_by(|a, b| {
        (b.1 - b.0).partial_cmp(&(a.1 - a.0)).unwrap_or(std::cmp::Ordering::Equal)
    });
    fallback_spans.sort_by(|a, b| {
        (b.1 - b.0).partial_cmp(&(a.1 - a.0)).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut chosen: Vec<(f64, f64)> = Vec::new();
    let mut chosen_len = 0usize;
    for &(a, b) in &clean_spans {
        if chosen_len >= max_sample_len {
            break;
        }
        chosen.push((a, b));
        chosen_len += ((b - a).max(0.0) * sr as f64) as usize;
    }
    if chosen_len < min_clean_len {
        for &(a, b) in &fallback_spans {
            if chosen_len >= max_sample_len || chosen_len >= min_clean_len {
                break;
            }
            chosen.push((a, b));
            chosen_len += ((b - a).max(0.0) * sr as f64) as usize;
        }
    }

    let mut chunks: Vec<Vec<f32>> = Vec::new();
    let mut collected_len = 0usize;
    for (start, end) in chosen {
        if collected_len >= max_sample_len {
            break;
        }
        let start_idx = ((start * sr as f64).round() as usize).min(vocals_samples.len());
        let end_idx = ((end * sr as f64).round() as usize).min(vocals_samples.len());
        if end_idx <= start_idx {
            continue;
        }
        let remain_secs = (max_sample_len - collected_len) as f32 / sr as f32;
        let vox = select_speech_window(&vocals_samples[start_idx..end_idx], sr, remain_secs);
        if vox.is_empty() {
            continue;
        }
        let take = vox.len().min(max_sample_len - collected_len);
        chunks.push(vox[..take].to_vec());
        collected_len += take;
    }
    (chunks, line_count, total_sec)
}

/// Совместимая обёртка: склеенные сэмплы речи спикера (только для юнит-тестов).
#[cfg(test)]
fn collect_speaker_audio(
    spk_id: &str,
    proj: &Project,
    vocals_samples: &[f32],
    sr: u32,
) -> (Vec<f32>, usize, f64) {
    let (chunks, line_count, total_sec) = collect_speaker_chunks(spk_id, proj, vocals_samples, sr);
    let mut collected = Vec::new();
    for c in chunks {
        collected.extend_from_slice(&c);
    }
    (collected, line_count, total_sec)
}

fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-8 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

/// Сбор реплик конкретного спикера из вокала и вычисление его профиля.
fn extract_speaker_candidate(
    spk_id: &str,
    actor_name: String,
    casting_gender: Option<&str>,
    pack_profiles: &[PackVoiceProfile],
    proj: &Project,
    vocals_samples: &[f32],
    sr: u32,
    embedder: &mut Option<dub_faces::VoiceEmbedder>,
) -> SpeakerCandidate {
    let (chunks, line_count, total_sec) = collect_speaker_chunks(spk_id, proj, vocals_samples, sr);
    let mut collected = Vec::new();
    for c in &chunks {
        collected.extend_from_slice(c);
    }

    // Эмбеддинг по каждой реплике отдельно + среднее нормализованных векторов:
    // устойчивее, чем один эмбеддинг по склейке разнородных фраз.
    let embedding = if let Some(ref mut emb) = embedder {
        let mut sum: Vec<f32> = Vec::new();
        let mut count = 0usize;
        let mut budget = 16_000usize * 12;
        for c in &chunks {
            if budget == 0 {
                break;
            }
            let s16 = to_16k(c, sr);
            let take = s16.len().min(budget).min(16_000 * 6);
            if take < 400 {
                continue;
            }
            if let Ok(v) = emb.embed_samples(&s16[..take]) {
                if !v.is_empty() {
                    if sum.is_empty() {
                        sum = vec![0.0; v.len()];
                    }
                    if sum.len() == v.len() {
                        for (a, b) in sum.iter_mut().zip(v.iter()) {
                            *a += *b;
                        }
                        count += 1;
                        budget = budget.saturating_sub(take);
                    }
                }
            }
        }
        if count > 0 {
            l2_normalize(sum)
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let tract_gender = detect_tract_gender(&embedding, pack_profiles);

    let f0_measured = estimate_f0_median(&collected, sr);
    let f0 = match f0_measured {
        Some(val) => val,
        None => {
            // Если F0 не удалось замерить физически (тишина/шепот):
            // сначала ориентируемся на пол из кастинга, затем на голосовой тракт WeSpeaker.
            let cast_fem = casting_gender.is_some_and(|g| {
                let gl = g.trim().to_lowercase();
                gl == "female" || gl == "жен" || gl == "женский"
            });
            if cast_fem || tract_gender == Some("female") {
                210.0
            } else {
                135.0
            }
        }
    };

    let gender = detect_speaker_gender(&actor_name, f0, casting_gender, tract_gender);
    let texture = crate::acoustic::analyze_voice_texture(&collected, sr).unwrap_or_default();

    SpeakerCandidate {
        spk_id: spk_id.to_string(),
        actor_name,
        gender,
        f0,
        hnr: texture.hnr,
        spectral_tilt: texture.spectral_tilt,
        embedding,
        line_count,
        total_speech_sec: total_sec,
    }
}

/// Вычисление скора совместимости спикера и донорского голоса.
fn compute_match_score(spk: &SpeakerCandidate, donor: &PackVoiceProfile, is_used: bool) -> f32 {
    let mut score = 0.0f32;

    // 1. Тембральное сходство WeSpeaker (косинус [-1..1])
    if !spk.embedding.is_empty() && !donor.embedding.is_empty() {
        score += cosine_similarity(&spk.embedding, &donor.embedding);
    }

    // 2. Штраф за разницу регистров F0 (высоты тона в полутонах/октавах).
    let f0_ratio = donor.f0 / spk.f0.max(50.0);
    let f0_penalty = f0_ratio.log2().abs() * 1.5;
    score -= f0_penalty;

    // 3. Штраф за несовпадение фактуры/хрипоты (HNR).
    if spk.hnr.is_finite() && donor.hnr.is_finite() {
        let hnr_diff = (donor.hnr - spk.hnr).abs();
        score -= (hnr_diff / 10.0) * 0.55;
    }

    // 4. Штраф за несовпадение спектральной зрелости/глубины (Spectral Tilt, включая отрицательные значения ярких голосов).
    if spk.spectral_tilt.is_finite() && donor.spectral_tilt.is_finite() {
        let tilt_diff = (donor.spectral_tilt - spk.spectral_tilt).abs();
        score -= (tilt_diff / 10.0) * 0.45;

        // Защита от контраста «звонкий молодой ↔ хриплый старик».
        let spk_bright = spk.hnr >= 10.5 && spk.spectral_tilt <= 7.0;
        let spk_aged = spk.hnr <= 7.0 && spk.spectral_tilt >= 12.0;
        let donor_bright = donor.hnr >= 10.5 && donor.spectral_tilt <= 7.0;
        let donor_aged = donor.hnr <= 7.0 && donor.spectral_tilt >= 12.0;
        if (spk_bright && donor_aged) || (spk_aged && donor_bright) {
            score -= 0.45;
        }
    }

    // 5. Мягкий учёт возрастного маркера из имени файла/персонажа (если задан явно).
    if let (Some(sa), Some(da)) = (detect_age_tag(&spk.actor_name), detect_age_tag(&donor.name)) {
        if sa == da {
            score += 0.35;
        } else {
            score -= 0.35;
        }
    }

    // 6. Мягкий штраф за уже использованный голос (-0.25): лучше повторить подходящий молодой голос,
    // чем при дефиците свободных молодых голосов отдать молодому актёру свободного старика.
    if is_used {
        score -= 0.25;
    }

    score
}

/// Выполнить автоподбор голосов и обновить проект.
pub fn auto_assign_pack_voices_direct(
    proj: &mut Project,
    vocals16: &Path,
    voices_dir: &Path,
    models_root: &Path,
    tmp_dir: &Path,
    subfolder: Option<&str>,
    recompute_all: bool,
) -> Result<Vec<String>, String> {
    // 1. Уникальные ID спикеров
    let sorted_spks: Vec<String> = crate::voice_assign::sorted_speakers(proj);

    if sorted_spks.is_empty() {
        return Ok(vec!["В проекте нет реплик со спикерами".into()]);
    }

    // Уже назначенные голоса/клоны сохраняем по умолчанию (recompute_all=false).
    let existing: std::collections::BTreeMap<String, dub_core::VoiceAssignment> =
        if proj.audio.voice.mode == "voice" {
            crate::voice_assign::effective_assignments(proj)
        } else {
            std::collections::BTreeMap::new()
        };

    // 2. Сканируем пак доноров
    let pack_profiles = scan_pack_voices(voices_dir, subfolder, models_root, tmp_dir);
    if pack_profiles.is_empty() {
        return Err("В каталоге voices/ не найдены аудиофайлы (.wav / .mp3)".into());
    }

    // 3. Читаем вокал проекта
    let (vocals_samples, sr) = wavio::read_mono_f32(vocals16)
        .map_err(|e| format!("Не удалось прочитать {}: {e}", vocals16.display()))?;

    // 4. Подгружаем имена персонажей из casting.json (если кастинг проводился)
    let project_dir = vocals16.parent().unwrap_or_else(|| Path::new("."));
    let casting_path = if project_dir.is_file() {
        project_dir.to_path_buf()
    } else {
        project_dir.join("casting.json")
    };
    let casting_opt = dub_faces::load_casting(&casting_path);

    // 5. Инициализируем WeSpeaker для вокала проекта
    let onnx_path = std::env::var("DUB_FACES_WESPEAKER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dub_faces::wespeaker_path(models_root));
    let mut embedder = if onnx_path.is_file() {
        dub_faces::VoiceEmbedder::load(&onnx_path).ok()
    } else {
        None
    };

    // 6. Извлекаем профили спикеров/актёров
    let mut candidates: Vec<SpeakerCandidate> = Vec::new();
    for spk_id in &sorted_spks {
        let char_match = casting_opt.as_ref().and_then(|c| {
            c.characters.iter().find(|ch| {
                ch.speaker_ids
                    .iter()
                    .any(|s| crate::voice_assign::speaker_key(Some(s.as_str())) == spk_id.as_str())
            })
        });

        let actor_name = char_match
            .map(|ch| ch.name.trim())
            .filter(|n| !n.is_empty())
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("Спикер {spk_id}"));

        let casting_gender = char_match
            .map(|ch| ch.gender.as_str())
            .filter(|g| !g.trim().is_empty());

        candidates.push(extract_speaker_candidate(
            spk_id,
            actor_name,
            casting_gender,
            &pack_profiles,
            proj,
            &vocals_samples,
            sr,
            &mut embedder,
        ));
    }

    // 7. Сортируем очередь подбора: главные герои (много реплик + хронометраж) первыми!
    candidates.sort_by(|a, b| {
        b.priority()
            .partial_cmp(&a.priority())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 8. Распределение доноров. Ключ голоса — ВСЕГДА относительный путь без расширения:
    // так подпапки не конфликтуют с одноимёнными файлами в корне.
    let assign_voice_key = |p: &PackVoiceProfile| -> String {
        Path::new(&p.rel_path)
            .with_extension("")
            .to_string_lossy()
            .replace('\\', "/")
    };

    let mut assigned_voices: HashMap<String, String> = HashMap::new();
    let mut assigned_scores: HashMap<String, f32> = HashMap::new();
    let mut assigned_reused: HashMap<String, bool> = HashMap::new();
    let mut assigned_fixed: HashMap<String, bool> = HashMap::new();
    let mut used_voices: BTreeSet<String> = BTreeSet::new();

    // Сначала фиксируем сохраняемые ручные назначения и помечаем их доноров занятыми.
    if !recompute_all {
        for spk_id in &sorted_spks {
            match existing.get(spk_id) {
                Some(dub_core::VoiceAssignment::Pack { voice }) => {
                    assigned_voices.insert(spk_id.clone(), voice.clone());
                    assigned_fixed.insert(spk_id.clone(), true);
                    if let Some(p) = pack_profiles.iter().find(|p| assign_voice_key(p).as_str() == voice.as_str()) {
                        used_voices.insert(p.rel_path.clone());
                    }
                }
                Some(dub_core::VoiceAssignment::Clone) => {
                    assigned_fixed.insert(spk_id.clone(), true);
                }
                None => {}
            }
        }
    }

    for spk in &candidates {
        if assigned_fixed.contains_key(&spk.spk_id) {
            continue; // ручное назначение/клон сохраняем
        }
        // Фильтр по категории (пол / возраст) с каскадной иерархией приоритетов
        let mut pool: Vec<&PackVoiceProfile> = match spk.gender.as_str() {
            "boy" => {
                // 1. Точное совпадение: голоса мальчиков
                let exact: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "boy").collect();
                if !exact.is_empty() {
                    exact
                } else {
                    // 2. Нейтральные детские голоса
                    let kids: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "child").collect();
                    if !kids.is_empty() {
                        kids
                    } else {
                        // 3. Молодые женские голоса (травести)
                        let female: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "female").collect();
                        if !female.is_empty() {
                            female
                        } else {
                            pack_profiles.iter().collect()
                        }
                    }
                }
            }
            "girl" => {
                // 1. Точное совпадение: голоса девочек
                let exact: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "girl").collect();
                if !exact.is_empty() {
                    exact
                } else {
                    // 2. Нейтральные детские голоса
                    let kids: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "child").collect();
                    if !kids.is_empty() {
                        kids
                    } else {
                        // 3. Женские голоса
                        let female: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "female").collect();
                        if !female.is_empty() {
                            female
                        } else {
                            pack_profiles.iter().collect()
                        }
                    }
                }
            }
            "child" => {
                // Если пол ребенка не определен — объединяем всех детей (мальчики, девочки, нейтральные)
                // Нейросеть WeSpeaker выберет ближайший тембр
                let kids: Vec<_> = pack_profiles
                    .iter()
                    .filter(|p| p.gender == "boy" || p.gender == "girl" || p.gender == "child")
                    .collect();
                if !kids.is_empty() {
                    kids
                } else {
                    let female: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "female").collect();
                    if !female.is_empty() {
                        female
                    } else {
                        pack_profiles.iter().collect()
                    }
                }
            }
            "female" => {
                // 1. Взрослые женские голоса
                let exact: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "female").collect();
                if !exact.is_empty() {
                    exact
                } else {
                    // Если взрослых женских нет — пробуем девочек/детей, затем любые
                    let kids: Vec<_> = pack_profiles
                        .iter()
                        .filter(|p| p.gender == "girl" || p.gender == "child")
                        .collect();
                    if !kids.is_empty() {
                        kids
                    } else {
                        // Нет женского/детского голоса — лучше оставить клон, чем назначить мужской.
                        Vec::new()
                    }
                }
            }
            "male" => {
                // 1. Взрослые мужские голоса
                let exact: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "male").collect();
                if !exact.is_empty() {
                    exact
                } else {
                    // Если взрослых мужских нет — пробуем мальчиков; иначе клон (не женский голос).
                    let boys: Vec<_> = pack_profiles.iter().filter(|p| p.gender == "boy").collect();
                    if !boys.is_empty() {
                        boys
                    } else {
                        Vec::new()
                    }
                }
            }
            _ => {
                let exact: Vec<_> = pack_profiles.iter().filter(|p| p.gender == spk.gender).collect();
                if !exact.is_empty() {
                    exact
                } else {
                    pack_profiles.iter().collect()
                }
            }
        };

        // Нет подходящего донора категории — оставляем спикера на клоне (клон стал полноценным вариантом).
        if pool.is_empty() {
            continue;
        }

        // Сначала уникальные голоса: если в пуле есть свободные доноры — выбираем только из них.
        // Повтор допускаем лишь при дефиците голосов этой категории.
        let unused_pool: Vec<&PackVoiceProfile> =
            pool.iter().copied().filter(|p| !used_voices.contains(&p.rel_path)).collect();
        if !unused_pool.is_empty() {
            pool = unused_pool;
        }

        // Сортируем кандидатов по скору; tie-break по rel_path — детерминированно.
        pool.sort_by(|a, b| {
            let used_a = used_voices.contains(&a.rel_path);
            let used_b = used_voices.contains(&b.rel_path);
            let score_a = compute_match_score(spk, a, used_a);
            let score_b = compute_match_score(spk, b, used_b);

            score_b
                .partial_cmp(&score_a)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });

        if let Some(best) = pool.first() {
            let key = assign_voice_key(best);
            assigned_voices.insert(spk.spk_id.clone(), key);
            let used = used_voices.contains(&best.rel_path);
            assigned_scores.insert(spk.spk_id.clone(), compute_match_score(spk, best, used));
            assigned_reused.insert(spk.spk_id.clone(), used);
            used_voices.insert(best.rel_path.clone());
        }
    }

    // 9. Явная карта speaker_id -> голос/клон + legacy CSV для совместимости.
    let mut final_map: std::collections::BTreeMap<String, dub_core::VoiceAssignment> =
        std::collections::BTreeMap::new();
    for id in &sorted_spks {
        let a = match assigned_voices.get(id) {
            Some(v) => dub_core::VoiceAssignment::Pack { voice: v.clone() },
            None => dub_core::VoiceAssignment::Clone,
        };
        final_map.insert(id.clone(), a);
    }
    proj.audio.voice.mode = "voice".to_string();
    crate::voice_assign::write_assignments(proj, final_map);
    proj.audio.mix_dirty = true;

    // Синхронизируем dub_voice у персонажей casting.json с новой картой (включая clone).
    crate::voice_assign::sync_casting(proj, project_dir);

    // 10. Очищаем s.voice у обычных реплик, сохраняя точечные оверрайды
    for s in &mut proj.segments {
        if let Some(v) = &s.voice {
            if !v.starts_with("donor:") && !v.starts_with("clone:") {
                s.voice = None;
            }
        }
        // Ротация аудио-версии: новый голос спикера требует ре-синтеза в новом ключе кэша (Undo возвращает прежний WAV).
        crate::segment_cache::invalidate_audio(s);
    }

    // 11. Человекочитаемый отчёт: голос, уверенность/повтор, сохранённое ручное назначение.
    let mut summary: Vec<String> = Vec::new();
    if embedder.is_none() {
        summary.push(
            "WeSpeaker недоступен — подбор идёт по упрощённым признакам (F0/фактура), тембр не учитывается"
                .into(),
        );
    }
    for spk in &candidates {
        let v = assigned_voices
            .get(&spk.spk_id)
            .map(|s| s.as_str())
            .unwrap_or("-");
        let gender_ru = match spk.gender.as_str() {
            "boy" => "мальчик",
            "girl" => "девочка",
            "child" => "ребёнок",
            "male" => "муж.",
            "female" => "жен.",
            _ => "голос",
        };
        let tex_desc = if spk.hnr > 0.0 && spk.hnr < 7.5 {
            ", хриплый"
        } else if spk.spectral_tilt > 12.0 {
            ", глубокий"
        } else {
            ""
        };
        let mut extra = String::new();
        if assigned_fixed.get(&spk.spk_id).copied().unwrap_or(false) {
            extra.push_str(", ручное/сохранено");
        } else if let Some(s) = assigned_scores.get(&spk.spk_id) {
            extra.push_str(&format!(", скор {s:.2}"));
            if assigned_reused.get(&spk.spk_id).copied().unwrap_or(false) {
                extra.push_str(", повтор");
            }
        }
        let voice_shown = if v == "-" { "клон оригинала" } else { v };
        summary.push(format!(
            "{} ({} фраз, {:.1}с, {}, {:.0} Гц{}{}) -> {}",
            spk.actor_name, spk.line_count, spk.total_speech_sec, gender_ru, spk.f0, tex_desc, extra, voice_shown
        ));
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_match_score_texture() {
        let spk = SpeakerCandidate {
            spk_id: "0".into(),
            actor_name: "Sheriff".into(),
            gender: "male".into(),
            f0: 110.0,
            hnr: 5.0, // хриплый, прокуренный
            spectral_tilt: 14.0, // глубокий, тяжелый
            embedding: vec![0.5; 256],
            line_count: 10,
            total_speech_sec: 20.0,
        };

        // Донор 1: Тоже хриплый и глубокий
        let donor_husky = PackVoiceProfile {
            name: "Husky_Baritone".into(),
            rel_path: "husky.wav".into(),
            gender: "male".into(),
            f0: 110.0,
            hnr: 5.5,
            spectral_tilt: 13.5,
            embedding: vec![0.5; 256],
            mtime: 0,
        };

        // Донор 2: Чистый звонкий диктор (молодой)
        let donor_smooth = PackVoiceProfile {
            name: "Smooth_Announcer".into(),
            rel_path: "smooth.wav".into(),
            gender: "male".into(),
            f0: 110.0,
            hnr: 15.0, // очень чистый
            spectral_tilt: 6.0, // яркий, звонкий
            embedding: vec![0.5; 256],
            mtime: 0,
        };

        let score_husky = compute_match_score(&spk, &donor_husky, false);
        let score_smooth = compute_match_score(&spk, &donor_smooth, false);

        assert!(score_husky > score_smooth, "Husky donor must score higher for husky speaker! Husky: {:.2}, Smooth: {:.2}", score_husky, score_smooth);
    }

    #[test]
    fn test_detect_speaker_gender_rules() {
        // Парни (Elliot, Kane, Coach, Opponent) с глубокими мужскими голосами:
        assert_eq!(detect_speaker_gender("Elliot", 114.3, None, None), "male");
        assert_eq!(detect_speaker_gender("Kane", 116.8, None, None), "male");
        assert_eq!(detect_speaker_gender("Coach", 94.1, None, None), "male");
        assert_eq!(detect_speaker_gender("Opponent", 111.1, None, None), "male");

        // Женщины («Doctor», «Врач» ~163-220 Гц):
        assert_eq!(detect_speaker_gender("Doctor", 163.3, None, None), "female");
        assert_eq!(detect_speaker_gender("Врач", 210.0, None, None), "female");
        assert_eq!(detect_speaker_gender("Врач", 150.0, Some("female"), None), "female");

        // Кричащий взрослый мужчина (Player на 291 Гц):
        assert_eq!(detect_speaker_gender("Player", 290.9, None, Some("male")), "male");
        assert_eq!(detect_speaker_gender("Игрок", 260.0, None, Some("male")), "male");

        // Детские маркеры:
        assert_eq!(detect_speaker_gender("Мальчик", 240.0, None, None), "boy");
        assert_eq!(detect_speaker_gender("Девочка", 250.0, None, None), "girl");
        assert_eq!(detect_speaker_gender("Ребёнок", 280.0, None, None), "child");
        assert_eq!(detect_speaker_gender("Сын", 220.0, None, None), "boy");
        assert_eq!(detect_speaker_gender("Дочь", 220.0, None, None), "girl");
    }

    #[test]
    fn test_detect_voice_gender_library() {
        assert_eq!(detect_voice_gender("RU_Male_Dmitry", 120.0), "male");
        assert_eq!(detect_voice_gender("RU_Female_Anna", 220.0), "female");
        assert_eq!(detect_voice_gender("RU_Boy_Anton", 270.0), "boy");
        assert_eq!(detect_voice_gender("RU_Girl_Alisa", 280.0), "girl");
    }

    #[test]
    fn test_young_bright_actor_prefers_used_young_over_unused_old() {
        let young_spk = SpeakerCandidate {
            spk_id: "1".into(),
            actor_name: "Young_Hero".into(),
            gender: "male".into(),
            f0: 135.0,
            hnr: 13.0,
            spectral_tilt: -1.5, // отрицательный наклон яркого молодого голоса
            embedding: vec![0.05; 256],
            line_count: 8,
            total_speech_sec: 14.0,
        };

        let used_young = PackVoiceProfile {
            name: "Young_Actor".into(),
            rel_path: "young.wav".into(),
            gender: "male".into(),
            f0: 132.0,
            hnr: 12.5,
            spectral_tilt: 1.0,
            embedding: vec![0.05; 256],
            mtime: 0,
        };

        let unused_old = PackVoiceProfile {
            name: "Old_Grandpa".into(),
            rel_path: "old.wav".into(),
            gender: "male".into(),
            f0: 105.0,
            hnr: 5.5,
            spectral_tilt: 14.5,
            embedding: vec![0.05; 256],
            mtime: 0,
        };

        let score_used_young = compute_match_score(&young_spk, &used_young, true);
        let score_unused_old = compute_match_score(&young_spk, &unused_old, false);
        assert!(
            score_used_young > score_unused_old,
            "Used young voice ({score_used_young:.2}) must outscore unused old voice ({score_unused_old:.2})"
        );
    }

    #[test]
    fn test_collect_speaker_audio_skips_overlaps_when_clean_exists() {
        let mut proj = Project::default();
        proj.segments = vec![
            dub_core::Segment {
                id: "s1".into(),
                start: 0.0,
                end: 2.0,
                speaker: Some("0".into()),
                ..Default::default()
            },
            dub_core::Segment {
                id: "s2".into(),
                start: 1.0, // перекрывается с s1!
                end: 3.0,
                speaker: Some("1".into()),
                ..Default::default()
            },
            dub_core::Segment {
                id: "s3".into(),
                start: 4.0, // чистый сегмент спикера "0"
                end: 6.0,
                speaker: Some("0".into()),
                ..Default::default()
            },
        ];

        // В [0..2] лежит 0.1, а в [4..6] лежит 0.9: чистый отбор должен взять только [4..6].
        let sr = 1000u32;
        let mut vocals = vec![0.1_f32; 7000];
        for sample in &mut vocals[4000..6000] {
            *sample = 0.9;
        }
        let (collected, count, dur) = collect_speaker_audio("0", &proj, &vocals, sr);
        assert_eq!(count, 2);
        assert!((dur - 4.0).abs() < 1e-6);
        assert_eq!(collected.len(), 2000);
        assert!(collected.iter().all(|&x| (x - 0.9).abs() < 1e-6));
    }
}
