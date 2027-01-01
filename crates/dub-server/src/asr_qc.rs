//! Ядро проверки качества озвучки через ASR QC.
//!
//! Эталон сравнения — `s.tgt_text` (переведённый или вручную исправленный текст для озвучки).
//! Проверка строится каскадом:
//! 1. Пустой ответ ASR при наличии речевой энергии.
//! 2. Несовпадение детектированного языка ASR с целевым языком.
//! 3. Оконный акустический LangID (полное несовпадение или смешанная речь).
//! 4. Новые слова чужого алфавита (латиница для нелатинского целевого языка), отсутствующие в `tgt_text`.
//! 5. Утечка слов/биграмм из `src_text` или `ref_text`, отсутствующих в `tgt_text`.
//! 6. Адаптивное сравнение текста: пропуски (LCS omission), лишние вставки (extra), WER/CER,
//!    якоря начала и конца, нормализация чисел и мягкое сравнение окончаний.

use std::collections::HashSet;
use std::path::Path;

use dub_asr::BatchItemMeta;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Частота дискретизации входа VoxLingua107 ECAPA.
const LANGID_SR: usize = 16_000;
/// До этой длительности (сек) клип проверяется одним окном целиком.
const LANGID_SINGLE_MAX_SECS: f64 = 2.0;
/// Длина скользящего окна LangID (сек) и шаг перекрытия (сек).
const LANGID_WIN_SECS: f64 = 1.4;
const LANGID_HOP_SECS: f64 = 0.7;
/// Минимальный RMS для фильтрации тишины/пауз при нарезке окон LangID.
const LANGID_MIN_SPEECH_RMS_ABS: f64 = 0.01;
const LANGID_MIN_SPEECH_RMS_REL: f64 = 0.12;
/// Минимальный пиковый покадровый RMS (25 мс), начиная с которого клип считается содержащим речь.
const SPEECH_ENERGY_MIN_PEAK_RMS: f64 = 0.02;

/// Пороги для проверки детектированного языка ASR.
const ASR_SRC_LANG_MIN_PROB: f32 = 0.45;
const ASR_OTHER_LANG_MIN_PROB: f32 = 0.70;
const ASR_OTHER_LANG_LONG_MIN_PROB: f32 = 0.55;

/// Пороги для проверки оконного LangID.
const WIN_SRC_LANG_MIN_PROB: f32 = 0.55;
const WIN_SRC_TGT_MAX_PROB: f32 = 0.35;
const WIN_OTHER_LANG_MIN_PROB: f32 = 0.75;
const WIN_OTHER_TGT_MAX_PROB: f32 = 0.20;
const WIN_CLOSE_LANG_MIN_PROB: f32 = 0.85;
const WIN_CLOSE_TGT_MAX_PROB: f32 = 0.10;

/// Результат определения языка одного речевого окна (из VoxLingua107).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LangWindowResult {
    pub start: f64,
    pub end: f64,
    pub lang: String,
    pub prob: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tgt_prob: Option<f32>,
}

/// Проблемное временное окно с чужим языком.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BadWindow {
    pub start: f64,
    pub end: f64,
    pub lang: String,
    pub prob: f32,
}

/// Входные данные для оценки одной озвученной фразы.
#[derive(Debug, Clone)]
pub struct QcInput<'a> {
    pub expected: &'a str,
    pub src_text: &'a str,
    pub ref_text: Option<&'a str>,
    pub heard: &'a str,
    pub tgt_lang: &'a str,
    pub src_lang: &'a str,
    pub meta: Option<&'a BatchItemMeta>,
    pub langid_windows: &'a [LangWindowResult],
    pub has_speech_energy: bool,
}

/// Код причины браковки ASR QC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QcCode {
    WrongLang,
    MixedLang,
    ForeignScript,
    SrcLeak,
    RefLeak,
    EmptyAsr,
    ExtraSpeech,
    TruncationStart,
    TruncationEnd,
    Omission,
    LowMatch,
}

impl QcCode {
    /// Короткая русская формулировка для `s.extra["qc_asr_warn"]`.
    pub fn reason(self) -> &'static str {
        match self {
            QcCode::WrongLang => "чужой язык",
            QcCode::MixedLang => "смешанный язык",
            QcCode::ForeignScript => "чужой алфавит/английские слова",
            QcCode::SrcLeak => "утечка оригинала",
            QcCode::RefLeak => "утечка референса",
            QcCode::EmptyAsr => "пустой ASR при речи",
            QcCode::ExtraSpeech => "лишняя речь/повтор",
            QcCode::TruncationStart => "обрыв начала",
            QcCode::TruncationEnd => "обрыв конца",
            QcCode::Omission => "пропуск части фразы",
            QcCode::LowMatch => "низкое совпадение",
        }
    }

    /// Является ли причина именно языковым срывом (нужна особая стратегия ретрая TTS).
    pub fn is_language_issue(self) -> bool {
        matches!(
            self,
            QcCode::WrongLang
                | QcCode::MixedLang
                | QcCode::ForeignScript
                | QcCode::SrcLeak
                | QcCode::RefLeak
        )
    }
}

/// Подробная диагностика QC для сохранения в `s.extra["qc_asr_detail"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QcDetail {
    pub code: QcCode,
    pub reason: String,
    pub heard: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_lang: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang_prob: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wer: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omission_rate: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_rate: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub foreign_words: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bad_window: Option<BadWindow>,
}

impl QcDetail {
    pub fn to_json_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Итоговый вердикт QC при отклонении фразы.
#[derive(Debug, Clone, PartialEq)]
pub struct QcVerdict {
    pub code: QcCode,
    pub reason: &'static str,
    pub detail: QcDetail,
}

/// Нормализовать код или английское имя языка (например `"ru-RU"`, `"Russian"`, `"iw"` → `"ru"`, `"he"`).
pub fn normalize_lang_code(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "auto" {
        return None;
    }
    let primary = lower.split(['-', '_']).next().unwrap_or(lower.as_str());
    let code = match primary {
        "en" | "eng" | "english" => "en",
        "ru" | "rus" | "russian" => "ru",
        "uk" | "ukr" | "ukrainian" => "uk",
        "be" | "bel" | "belarusian" => "be",
        "bg" | "bul" | "bulgarian" => "bg",
        "sr" | "srp" | "serbian" => "sr",
        "de" | "deu" | "ger" | "german" => "de",
        "fr" | "fra" | "fre" | "french" => "fr",
        "es" | "spa" | "spanish" => "es",
        "it" | "ita" | "italian" => "it",
        "pt" | "por" | "portuguese" => "pt",
        "ja" | "jpn" | "japanese" => "ja",
        "ko" | "kor" | "korean" => "ko",
        "zh" | "zho" | "chi" | "chinese" => "zh",
        "yue" | "cantonese" => "yue",
        "ar" | "ara" | "arabic" => "ar",
        "iw" | "he" | "heb" | "hebrew" => "he",
        "jv" | "jw" | "javanese" => "jw",
        "fil" | "tl" | "tagalog" => "tl",
        "nb" | "no" | "nor" | "norwegian" => "no",
        "id" | "ind" | "indonesian" => "id",
        "tr" | "tur" | "turkish" => "tr",
        "vi" | "vie" | "vietnamese" => "vi",
        "th" | "tha" | "thai" => "th",
        "pl" | "pol" | "polish" => "pl",
        "nl" | "nld" | "dut" | "dutch" => "nl",
        "sv" | "swe" | "swedish" => "sv",
        "da" | "dan" | "danish" => "da",
        "fi" | "fin" | "finnish" => "fi",
        "cs" | "ces" | "cze" | "czech" => "cs",
        "el" | "ell" | "gre" | "greek" => "el",
        "hu" | "hun" | "hungarian" => "hu",
        "ro" | "ron" | "rum" | "romanian" => "ro",
        "hi" | "hin" | "hindi" => "hi",
        "kk" | "kaz" | "kazakh" => "kk",
        other => other,
    };
    Some(code.to_string())
}

/// Проверка близкородственных языков, которые VoxLingua107 иногда путает на коротких окнах.
fn are_close_languages(a: &str, b: &str) -> bool {
    let pair = |x: &str, y: &str| (a == x && b == y) || (a == y && b == x);
    pair("ru", "uk")
        || pair("ru", "be")
        || pair("ru", "bg")
        || pair("uk", "be")
        || pair("cs", "sk")
        || pair("sr", "hr")
        || pair("sr", "bs")
        || pair("hr", "bs")
        || pair("id", "ms")
        || pair("no", "nn")
        || pair("da", "no")
}

/// Очистка эталонного `tgt_text` специально для QC: удаляются только управляющие теги `<|...|>` и `[...]`.
/// Обычные круглые скобки сохраняются, чтобы не терять произносимый текст из эталона.
pub fn clean_qc_expected(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth_higgs = 0usize;
    let mut depth_sq = 0usize;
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
        } else if depth_higgs == 0 && depth_sq == 0 {
            out.push(chars[i]);
            i += 1;
        } else {
            i += 1;
        }
    }
    out.split_whitespace().collect::<Vec<&str>>().join(" ")
}

fn is_unspaced_script(lang: &str, text: &str) -> bool {
    let lc = normalize_lang_code(lang).unwrap_or_default();
    matches!(lc.as_str(), "zh" | "yue" | "ja" | "ko" | "th" | "lo" | "km" | "my")
        || text.chars().any(|c| {
            matches!(
                c as u32,
                0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF
            )
        })
}

/// Нормализовать текст в список словесных токенов (нижний регистр, `ё -> е`, без пунктуации).
fn norm_words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .replace('ё', "е")
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(|w| w.to_string())
        .collect()
}

/// Множество допустимых латинских слов из эталонного текста (включая склеенные формы `Wi-Fi` → `wifi`).
fn allowed_latin_tokens(expected: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for raw in expected.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'') {
        if raw.is_empty() {
            continue;
        }
        let lower = raw.to_ascii_lowercase();
        let compact: String = lower.chars().filter(|c| c.is_alphanumeric()).collect();
        if compact.chars().any(|c| c.is_ascii_alphabetic()) {
            set.insert(compact);
        }
        for part in lower.split(|c: char| !c.is_alphanumeric()) {
            if !part.is_empty() && part.chars().any(|c| c.is_ascii_alphabetic()) {
                set.insert(part.to_string());
            }
        }
    }
    set
}

/// Найти в `heard` слова с латиницей, которых не было в эталонном `expected`.
fn find_unexpected_latin_words(
    expected: &str,
    heard: &str,
    src_text: &str,
) -> Vec<String> {
    let allowed = allowed_latin_tokens(expected);
    let src_words: HashSet<String> = norm_words(src_text)
        .into_iter()
        .filter(|w| w.chars().any(|c| c.is_ascii_alphabetic()))
        .collect();

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for w in norm_words(heard) {
        let latin_count = w.chars().filter(|c| c.is_ascii_alphabetic()).count();
        if latin_count == 0 {
            continue;
        }
        if allowed.contains(&w) {
            continue;
        }
        // Короткую одиночную латинскую букву бракуем только если она есть в src_text (например "i"/"a").
        let is_suspicious = latin_count >= 2 || (latin_count == 1 && src_words.contains(&w));
        if is_suspicious && seen.insert(w.clone()) {
            out.push(w);
        }
    }
    out
}

/// Проверка, является ли слово числом (цифры или распространённые русские/английские числительные).
fn is_number_token(w: &str) -> bool {
    if w.is_empty() {
        return false;
    }
    if w.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    matches!(
        w,
        // RU (кардинальные + частые порядковые для годов/дат)
        "ноль" | "нуль" | "один" | "одна" | "одно" | "одного" | "одном" | "два" | "две" | "двух"
            | "три" | "трех" | "четыре" | "четырех" | "пять" | "пяти" | "шесть" | "шести"
            | "семь" | "семи" | "восемь" | "восьми" | "девять" | "девяти" | "десять" | "десяти"
            | "одиннадцать" | "двенадцать" | "тринадцать" | "четырнадцать" | "пятнадцать"
            | "шестнадцать" | "семнадцать" | "восемнадцать" | "девятнадцать"
            | "двадцать" | "двадцати" | "тридцать" | "тридцати" | "сорок" | "сорока"
            | "пятьдесят" | "пятидесяти" | "шестьдесят" | "шестидесяти"
            | "семьдесят" | "семидесяти" | "восемьдесят" | "восьмидесяти" | "девяносто" | "девяноста"
            | "сто" | "ста" | "двести" | "двухсот" | "триста" | "трехсот" | "четыреста" | "четырехсот"
            | "пятьсот" | "пятисот" | "шестьсот" | "шестисот" | "семьсот" | "семисот"
            | "восемьсот" | "восьмисот" | "девятьсот" | "девятисот"
            | "тысяча" | "тысячи" | "тысяч" | "тысячн" | "тысячном" | "тысячного"
            | "миллион" | "миллиона" | "миллионов" | "миллиард" | "миллиарда" | "миллиардов"
            | "первый" | "первом" | "первого" | "первая" | "второй" | "втором" | "второго" | "вторая"
            | "третий" | "третьем" | "третьего" | "третья" | "четвертый" | "четвертом" | "четвертого" | "четвертая"
            | "пятый" | "пятом" | "пятого" | "шестой" | "шестом" | "шестого"
            | "седьмой" | "седьмом" | "седьмого" | "восьмой" | "восьмом" | "восьмого"
            | "девятый" | "девятом" | "девятого" | "десятый" | "десятом" | "десятого"
            // EN
            | "zero" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
            | "ten" | "eleven" | "twelve" | "thirteen" | "fourteen" | "fifteen" | "sixteen"
            | "seventeen" | "eighteen" | "nineteen" | "twenty" | "thirty" | "forty" | "fifty"
            | "sixty" | "seventy" | "eighty" | "ninety" | "hundred" | "thousand" | "million" | "billion"
            | "first" | "second" | "third" | "fourth" | "fifth"
    )
}

/// Свернуть последовательности числительных и чисел в единый токен `"#num"`.
fn fold_numbers(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut prev_num = false;
    for t in tokens {
        if is_number_token(t) {
            if !prev_num {
                out.push("#num".to_string());
            }
            prev_num = true;
        } else {
            out.push(t.clone());
            prev_num = false;
        }
    }
    out
}

/// Поиск утечки слов или биграмм из `source` (оригинала/референса), которых нет в `expected`.
fn find_source_leak(
    expected_words: &[String],
    heard_words: &[String],
    source_text: &str,
    strict_single_min_len: usize,
) -> Vec<String> {
    let src_words = norm_words(source_text);
    if src_words.is_empty() || heard_words.is_empty() {
        return Vec::new();
    }
    let exp_set: HashSet<&str> = expected_words.iter().map(String::as_str).collect();
    let exp_bigrams: HashSet<(&str, &str)> = expected_words
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    let heard_set: HashSet<&str> = heard_words.iter().map(String::as_str).collect();
    let src_set: HashSet<&str> = src_words.iter().map(String::as_str).collect();

    let mut leaked = Vec::new();
    let mut seen = HashSet::new();

    // 1. Биграммы из source, отсутствующие в expected, но появившиеся в heard.
    for w in src_words.windows(2) {
        let (a, b) = (w[0].as_str(), w[1].as_str());
        if exp_bigrams.contains(&(a, b)) {
            continue;
        }
        if heard_words.windows(2).any(|hw| hw[0] == a && hw[1] == b) {
            let both_in_exp = exp_set.contains(a) && exp_set.contains(b);
            if !both_in_exp {
                let phrase = format!("{a} {b}");
                if seen.insert(phrase.clone()) {
                    leaked.push(phrase);
                }
            }
        }
    }

    // 2. Отдельные достаточно длинные слова из source, которых нет в expected.
    for hw in &heard_set {
        if exp_set.contains(hw) || !src_set.contains(hw) {
            continue;
        }
        if hw.chars().count() >= strict_single_min_len && seen.insert((*hw).to_string()) {
            leaked.push((*hw).to_string());
        }
    }

    leaked
}

/// Расстояние Левенштейна по произвольному срезу токенов с пользовательской функцией совпадения.
fn levenshtein_by<T, F>(a: &[T], b: &[T], eq: F) -> usize
where
    F: Fn(&T, &T) -> bool,
{
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr: Vec<usize> = vec![0; b.len() + 1];
    for (i, ai) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, bj) in b.iter().enumerate() {
            let cost = usize::from(!eq(ai, bj));
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Длина наибольшей общей подпоследовательности (LCS) с мягким сравнением токенов.
fn lcs_len_by<T, F>(a: &[T], b: &[T], eq: F) -> usize
where
    F: Fn(&T, &T) -> bool,
{
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let mut prev: Vec<usize> = vec![0; b.len() + 1];
    let mut curr: Vec<usize> = vec![0; b.len() + 1];
    for ai in a {
        for (j, bj) in b.iter().enumerate() {
            if eq(ai, bj) {
                curr[j + 1] = prev[j] + 1;
            } else {
                curr[j + 1] = prev[j + 1].max(curr[j]);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
        curr.fill(0);
    }
    prev[b.len()]
}

fn char_similarity(a: &str, b: &str) -> f64 {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let max_len = ac.len().max(bc.len());
    if max_len == 0 {
        return 1.0;
    }
    let dist = levenshtein_by(&ac, &bc, |x, y| x == y);
    1.0 - (dist as f64 / max_len as f64)
}

/// Мягкое сравнение слов: допускает небольшие расхождения окончаний/орфографии у длинных слов,
/// но не пропускает слова на другом языке или совершенно иные корни.
fn soft_word_eq(a: &String, b: &String) -> bool {
    if a == b {
        return true;
    }
    if a == "#num" || b == "#num" {
        return false;
    }
    let al = a.chars().count();
    let bl = b.chars().count();
    if al < 4 || bl < 4 {
        return false;
    }
    let min_l = al.min(bl);
    let common_prefix = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    if common_prefix >= min_l.saturating_sub(2).max(4) && (al as isize - bl as isize).abs() <= 3 {
        return true;
    }
    char_similarity(a, b) >= 0.72
}

/// Оценить массив оконных замеров языка (чистая функция, используется и в юнит-тестах).
pub fn evaluate_lang_windows(
    windows: &[LangWindowResult],
    tgt_lang: &str,
    src_lang: &str,
) -> Option<(QcCode, BadWindow)> {
    if windows.is_empty() {
        return None;
    }
    let tgt = normalize_lang_code(tgt_lang)?;
    let src = normalize_lang_code(src_lang);

    let mut bad_windows: Vec<BadWindow> = Vec::new();
    for w in windows {
        let Some(wl) = normalize_lang_code(&w.lang) else {
            continue;
        };
        if wl == tgt {
            continue;
        }
        let is_src = src.as_deref() == Some(wl.as_str());
        let is_bad = if is_src {
            w.prob >= WIN_SRC_LANG_MIN_PROB
                && w.tgt_prob.map_or(true, |tp| tp < WIN_SRC_TGT_MAX_PROB && w.prob > tp * 1.5)
        } else if are_close_languages(&tgt, &wl) {
            w.prob >= WIN_CLOSE_LANG_MIN_PROB
                && w.tgt_prob.map_or(true, |tp| tp < WIN_CLOSE_TGT_MAX_PROB)
        } else {
            w.prob >= WIN_OTHER_LANG_MIN_PROB
                && w.tgt_prob.map_or(true, |tp| tp < WIN_OTHER_TGT_MAX_PROB)
        };
        if is_bad {
            bad_windows.push(BadWindow {
                start: w.start,
                end: w.end,
                lang: wl,
                prob: w.prob,
            });
        }
    }

    if bad_windows.is_empty() {
        return None;
    }

    let worst = bad_windows
        .iter()
        .max_by(|a, b| a.prob.total_cmp(&b.prob))
        .cloned()?;
    let code = if bad_windows.len() * 2 >= windows.len() {
        QcCode::WrongLang
    } else {
        QcCode::MixedLang
    };
    Some((code, worst))
}

fn make_verdict(
    code: QcCode,
    heard: &str,
    meta: Option<&BatchItemMeta>,
    wer: Option<f32>,
    omission_rate: Option<f32>,
    extra_rate: Option<f32>,
    foreign_words: Vec<String>,
    bad_window: Option<BadWindow>,
) -> QcVerdict {
    let reason = code.reason();
    let detected_lang = meta
        .and_then(|m| m.detected_lang.clone())
        .or_else(|| bad_window.as_ref().map(|w| w.lang.clone()));
    let lang_prob = meta
        .and_then(|m| m.lang_prob)
        .or_else(|| bad_window.as_ref().map(|w| w.prob));
    let detail = QcDetail {
        code,
        reason: reason.to_string(),
        heard: heard.trim().to_string(),
        detected_lang,
        lang_prob,
        wer,
        omission_rate,
        extra_rate,
        foreign_words,
        bad_window,
    };
    QcVerdict {
        code,
        reason,
        detail,
    }
}

/// Главная функция оценки озвученной фразы относительно `input.expected` (`s.tgt_text`).
/// Возвращает `None`, если фраза подтверждена, или `Some(QcVerdict)` с причиной и диагностикой.
pub fn evaluate(input: &QcInput<'_>) -> Option<QcVerdict> {
    let expected_clean = clean_qc_expected(input.expected);
    let exp_raw = norm_words(&expected_clean);
    let heard_raw = norm_words(input.heard);
    if exp_raw.is_empty() {
        return None;
    }

    let tgt_norm = normalize_lang_code(input.tgt_lang);
    let src_norm = normalize_lang_code(input.src_lang);
    let exp_chars: usize = exp_raw.iter().map(|w| w.chars().count()).sum();
    let exp_latin_chars: usize = exp_raw
        .iter()
        .flat_map(|w| w.chars())
        .filter(|c| c.is_ascii_alphabetic())
        .count();
    let exp_latin_share = if exp_chars > 0 {
        exp_latin_chars as f64 / exp_chars as f64
    } else {
        0.0
    };

    // 1. Пустой ответ ASR при наличии реальной речевой энергии в аудио.
    if heard_raw.is_empty() {
        return if input.has_speech_energy {
            Some(make_verdict(
                QcCode::EmptyAsr,
                input.heard,
                input.meta,
                Some(1.0),
                Some(1.0),
                Some(0.0),
                Vec::new(),
                None,
            ))
        } else {
            None
        };
    }

    // 2. Детектированный язык ASR не совпадает с целевым.
    if let (Some(meta), Some(tgt)) = (input.meta, tgt_norm.as_deref()) {
        if let Some(det_raw) = meta.detected_lang.as_deref() {
            if let Some(det) = normalize_lang_code(det_raw) {
                // Если пользователь намеренно оставил почти весь expected на латинице, не бракуем `en`.
                let intentionally_latin = exp_latin_share >= 0.6 && det == "en";
                if det != tgt && !intentionally_latin {
                    let is_src = src_norm.as_deref() == Some(det.as_str());
                    let is_close = are_close_languages(tgt, &det);
                    let confident = match meta.lang_prob {
                        Some(p) if is_src => p >= ASR_SRC_LANG_MIN_PROB,
                        Some(p) if is_close => p >= WIN_CLOSE_LANG_MIN_PROB,
                        Some(p) if exp_raw.len() >= 4 => p >= ASR_OTHER_LANG_LONG_MIN_PROB,
                        Some(p) => p >= ASR_OTHER_LANG_MIN_PROB,
                        None => (is_src || !is_close) && (exp_raw.len() >= 2 || exp_chars >= 6),
                    };
                    if confident {
                        return Some(make_verdict(
                            QcCode::WrongLang,
                            input.heard,
                            Some(meta),
                            None,
                            None,
                            None,
                            Vec::new(),
                            None,
                        ));
                    }
                }
            }
        }
    }

    // 3. Оконный акустический LangID (ловит и полный, и частичный чужой язык).
    if let Some((code, bad_win)) = evaluate_lang_windows(input.langid_windows, input.tgt_lang, input.src_lang) {
        return Some(make_verdict(
            code,
            input.heard,
            input.meta,
            None,
            None,
            None,
            Vec::new(),
            Some(bad_win),
        ));
    }

    // 4. Скрипт-фильтр: новые латинские слова в нелатинском целевом языке.
    if dub_translate::tgt_expects_non_latin(input.tgt_lang) {
        let foreign_words = find_unexpected_latin_words(&expected_clean, input.heard, input.src_text);
        if !foreign_words.is_empty() {
            return Some(make_verdict(
                QcCode::ForeignScript,
                input.heard,
                input.meta,
                None,
                None,
                None,
                foreign_words,
                None,
            ));
        }
    }

    // 5. Утечка слов/биграмм из оригинала (`src_text`) или референса (`ref_text`).
    let src_leaks = find_source_leak(&exp_raw, &heard_raw, input.src_text, 4);
    if !src_leaks.is_empty() {
        return Some(make_verdict(
            QcCode::SrcLeak,
            input.heard,
            input.meta,
            None,
            None,
            None,
            src_leaks,
            None,
        ));
    }
    if let Some(rt) = input.ref_text {
        let ref_leaks = find_source_leak(&exp_raw, &heard_raw, rt, 4);
        if !ref_leaks.is_empty() {
            return Some(make_verdict(
                QcCode::RefLeak,
                input.heard,
                input.meta,
                None,
                None,
                None,
                ref_leaks,
                None,
            ));
        }
    }

    // 6. CJK / языки без пробелов: посимвольный CER + LCS omission/extra + якоря краёв.
    if is_unspaced_script(input.tgt_lang, &expected_clean) {
        let ac: Vec<char> = expected_clean
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        let bc: Vec<char> = input
            .heard
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if ac.is_empty() {
            return None;
        }
        let dist = levenshtein_by(&ac, &bc, |x, y| x == y);
        let lcs = lcs_len_by(&ac, &bc, |x, y| x == y);
        let cer = dist as f64 / ac.len().max(bc.len()).max(1) as f64;
        let omission = (ac.len().saturating_sub(lcs)) as f64 / ac.len().max(1) as f64;
        let extra = (bc.len().saturating_sub(lcs)) as f64 / ac.len().max(1) as f64;

        let max_cer = if ac.len() <= 4 {
            0.35
        } else if ac.len() <= 10 {
            0.40
        } else {
            0.45
        };

        if extra > 0.45 && omission <= 0.45 {
            return Some(make_verdict(
                QcCode::ExtraSpeech,
                input.heard,
                input.meta,
                Some(cer as f32),
                Some(omission as f32),
                Some(extra as f32),
                Vec::new(),
                None,
            ));
        }
        if cer > max_cer {
            let code = if omission > 0.5 && extra < 0.2 {
                QcCode::Omission
            } else {
                QcCode::LowMatch
            };
            return Some(make_verdict(
                code,
                input.heard,
                input.meta,
                Some(cer as f32),
                Some(omission as f32),
                Some(extra as f32),
                Vec::new(),
                None,
            ));
        }
        if ac.len() >= 6 && bc.len() + 2 <= ac.len() {
            if ac[ac.len() - 2..] != bc[bc.len().saturating_sub(2)..] {
                return Some(make_verdict(
                    QcCode::TruncationEnd,
                    input.heard,
                    input.meta,
                    Some(cer as f32),
                    Some(omission as f32),
                    Some(extra as f32),
                    Vec::new(),
                    None,
                ));
            }
            if ac[..2] != bc[..2.min(bc.len())] {
                return Some(make_verdict(
                    QcCode::TruncationStart,
                    input.heard,
                    input.meta,
                    Some(cer as f32),
                    Some(omission as f32),
                    Some(extra as f32),
                    Vec::new(),
                    None,
                ));
            }
        }
        return None;
    }

    // 7. Пробельные языки: нормализация чисел + адаптивные WER / omission / extra + якоря начала/конца.
    let a = fold_numbers(&exp_raw);
    let b = fold_numbers(&heard_raw);

    if a.len() == 1 {
        let target = &a[0];
        let target_len = target.chars().count();
        let total_b_chars: usize = b.iter().map(|w| w.chars().count()).sum();
        if total_b_chars > target_len * 2 + 4 || b.len() > 2 {
            return Some(make_verdict(
                QcCode::ExtraSpeech,
                input.heard,
                input.meta,
                Some(1.0),
                Some(0.0),
                Some((b.len().saturating_sub(1)) as f32),
                Vec::new(),
                None,
            ));
        }
        let matched = if target_len <= 3 {
            b.len() == 1 && b[0] == *target
        } else {
            b.iter().any(|w| soft_word_eq(target, w))
        };
        if !matched {
            return Some(make_verdict(
                QcCode::LowMatch,
                input.heard,
                input.meta,
                Some(1.0),
                Some(1.0),
                Some(0.0),
                Vec::new(),
                None,
            ));
        }
        if b.len() > 1 {
            return Some(make_verdict(
                QcCode::ExtraSpeech,
                input.heard,
                input.meta,
                Some(0.5),
                Some(0.0),
                Some(1.0),
                Vec::new(),
                None,
            ));
        }
        return None;
    }

    let dist = levenshtein_by(&a, &b, soft_word_eq);
    let lcs = lcs_len_by(&a, &b, soft_word_eq);
    let wer = dist as f64 / a.len().max(b.len()).max(1) as f64;
    let omission = (a.len().saturating_sub(lcs)) as f64 / a.len().max(1) as f64;
    let extra = (b.len().saturating_sub(lcs)) as f64 / a.len().max(1) as f64;

    if a.len() == 2 {
        if extra > 0.50 && omission == 0.0 {
            return Some(make_verdict(
                QcCode::ExtraSpeech,
                input.heard,
                input.meta,
                Some(wer as f32),
                Some(omission as f32),
                Some(extra as f32),
                Vec::new(),
                None,
            ));
        }
        if omission > 0.0 || wer > 0.50 {
            let code = if omission > 0.0 && b.len() < a.len() {
                if !soft_word_eq(&a[1], &b[b.len() - 1]) {
                    QcCode::TruncationEnd
                } else {
                    QcCode::TruncationStart
                }
            } else {
                QcCode::LowMatch
            };
            return Some(make_verdict(
                code,
                input.heard,
                input.meta,
                Some(wer as f32),
                Some(omission as f32),
                Some(extra as f32),
                Vec::new(),
                None,
            ));
        }
        return None;
    }

    let (max_wer, max_omission, max_extra) = match a.len() {
        3..=5 => (0.40, 0.34, 0.40),
        6..=10 => (0.42, 0.35, 0.42),
        _ => (0.45, 0.38, 0.45),
    };

    if wer > 0.70 {
        return Some(make_verdict(
            QcCode::LowMatch,
            input.heard,
            input.meta,
            Some(wer as f32),
            Some(omission as f32),
            Some(extra as f32),
            Vec::new(),
            None,
        ));
    }
    if extra > max_extra && omission <= max_omission {
        return Some(make_verdict(
            QcCode::ExtraSpeech,
            input.heard,
            input.meta,
            Some(wer as f32),
            Some(omission as f32),
            Some(extra as f32),
            Vec::new(),
            None,
        ));
    }

    let first = &a[0];
    let last = &a[a.len() - 1];
    let start_ok = first.chars().count() < 3
        || b.iter().take(2).any(|w| soft_word_eq(first, w));
    let tail_start = b.len().saturating_sub(2);
    let end_ok = last.chars().count() < 3
        || b[tail_start..].iter().any(|w| soft_word_eq(last, w));
    if omission > max_omission {
        let code = if !end_ok && start_ok {
            QcCode::TruncationEnd
        } else if !start_ok && end_ok {
            QcCode::TruncationStart
        } else {
            QcCode::Omission
        };
        return Some(make_verdict(
            code,
            input.heard,
            input.meta,
            Some(wer as f32),
            Some(omission as f32),
            Some(extra as f32),
            Vec::new(),
            None,
        ));
    }
    if wer > max_wer {
        return Some(make_verdict(
            QcCode::LowMatch,
            input.heard,
            input.meta,
            Some(wer as f32),
            Some(omission as f32),
            Some(extra as f32),
            Vec::new(),
            None,
        ));
    }
    if !start_ok {
        return Some(make_verdict(
            QcCode::TruncationStart,
            input.heard,
            input.meta,
            Some(wer as f32),
            Some(omission as f32),
            Some(extra as f32),
            Vec::new(),
            None,
        ));
    }
    if !end_ok {
        return Some(make_verdict(
            QcCode::TruncationEnd,
            input.heard,
            input.meta,
            Some(wer as f32),
            Some(omission as f32),
            Some(extra as f32),
            Vec::new(),
            None,
        ));
    }

    None
}

fn slice_rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let acc: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (acc / samples.len() as f64).sqrt()
}

fn peak_frame_rms(samples: &[f32], sr: usize) -> f64 {
    if samples.is_empty() || sr == 0 {
        return 0.0;
    }
    let win = (sr / 40).max(1); // ~25 мс
    if samples.len() < win {
        return slice_rms(samples);
    }
    let mut peak = 0.0f64;
    for chunk in samples.chunks_exact(win) {
        let r = slice_rms(chunk);
        if r > peak {
            peak = r;
        }
    }
    peak
}

/// Проверка, есть ли в клипе реальная речевая энергия (совпадает с порогом тишины в `synth_defect`).
pub fn has_speech_energy(samples: &[f32], sr: u32) -> bool {
    if samples.is_empty() || sr == 0 {
        return false;
    }
    peak_frame_rms(samples, sr as usize) >= SPEECH_ENERGY_MIN_PEAK_RMS
}

/// Перевести mono-сэмплы в 16 кГц через антиалиасинговый ресемплер проекта.
pub fn to_16k_mono(samples: &[f32], sr: u32) -> Vec<f32> {
    if sr == LANGID_SR as u32 {
        samples.to_vec()
    } else {
        crate::wavio::resample_antialiased(samples, sr, LANGID_SR as u32)
    }
}

/// Спланировать речевые окна `[start_sample, end_sample)` для 16 кГц клипа.
/// Короткие клипы (≤ 2.0 с) проверяются одним окном, длинные — скользящим окном 1.4 с с шагом 0.7 с
/// и обязательным покрытием хвоста; тихие окна отбрасываются.
pub fn plan_lang_windows(samples_16k: &[f32]) -> Vec<(usize, usize)> {
    let min_len = audiocpp::tcpp::LANGID_MIN_SAMPLES;
    let total = samples_16k.len();
    if total < min_len {
        return Vec::new();
    }
    let clip_peak = peak_frame_rms(samples_16k, LANGID_SR);
    if clip_peak < LANGID_MIN_SPEECH_RMS_ABS {
        return Vec::new();
    }
    let energy_thr = LANGID_MIN_SPEECH_RMS_ABS.max(clip_peak * LANGID_MIN_SPEECH_RMS_REL);

    let single_max = (LANGID_SINGLE_MAX_SECS * LANGID_SR as f64).round() as usize;
    if total <= single_max {
        return if slice_rms(samples_16k) >= energy_thr {
            vec![(0, total)]
        } else {
            Vec::new()
        };
    }

    let win_len = (LANGID_WIN_SECS * LANGID_SR as f64).round() as usize;
    let hop_len = (LANGID_HOP_SECS * LANGID_SR as f64).round() as usize;
    let tail_eps = (0.15 * LANGID_SR as f64).round() as usize;

    let mut raw_windows: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start + win_len < total {
        raw_windows.push((start, start + win_len));
        start += hop_len;
    }
    let last_end = raw_windows.last().map(|&(_, e)| e).unwrap_or(0);
    if total > last_end + tail_eps {
        let tail_start = total.saturating_sub(win_len);
        if raw_windows.last().is_none_or(|&(s, _)| s != tail_start) {
            raw_windows.push((tail_start, total));
        }
    }

    raw_windows
        .into_iter()
        .filter(|&(s, e)| e >= s + min_len && slice_rms(&samples_16k[s..e]) >= energy_thr)
        .collect()
}

/// Преобразовать ранжированный ответ VoxLingua107 для одного окна в `LangWindowResult`.
pub fn parse_lang_guess_for_window(
    start: f64,
    end: f64,
    ranked: &[(String, f32)],
    tgt_lang: Option<&str>,
) -> Option<LangWindowResult> {
    let (top_code, top_prob) = ranked.first()?;
    let top_lang = normalize_lang_code(top_code)?;
    let tgt_prob = tgt_lang.and_then(|tgt| {
        ranked.iter().find_map(|(code, p)| {
            normalize_lang_code(code)
                .filter(|c| c.as_str() == tgt)
                .map(|_| *p)
        })
    });
    Some(LangWindowResult {
        start,
        end,
        lang: top_lang,
        prob: *top_prob,
        tgt_prob,
    })
}

/// Выполнить оконный акустический LangID на CPU через кэшированный VoxLingua107 (`audiocpp::tcpp`).
/// При отсутствии DLL или модели возвращает пустой вектор без ошибки.
pub fn analyze_lang_windows_pcm(
    samples: &[f32],
    sr: u32,
    tcpp_dll: &Path,
    langid_model: &Path,
    tgt_lang: &str,
) -> Vec<LangWindowResult> {
    if samples.is_empty() || sr == 0 || !tcpp_dll.is_file() || !langid_model.is_file() {
        return Vec::new();
    }
    let s16 = to_16k_mono(samples, sr);
    let windows = plan_lang_windows(&s16);
    if windows.is_empty() {
        return Vec::new();
    }
    let tgt_norm = normalize_lang_code(tgt_lang);
    let mut out = Vec::with_capacity(windows.len());
    for (start, end) in windows {
        let Ok(guess) = audiocpp::tcpp::detect_language(tcpp_dll, langid_model, &s16[start..end], &[]) else {
            continue;
        };
        let s_sec = start as f64 / LANGID_SR as f64;
        let e_sec = end as f64 / LANGID_SR as f64;
        if let Some(res) = parse_lang_guess_for_window(s_sec, e_sec, &guess.ranked, tgt_norm.as_deref()) {
            out.push(res);
        }
    }
    out
}

/// Прочитать WAV один раз и вернуть `(has_speech_energy, langid_windows)`.
pub fn analyze_lang_windows_wav(
    wav: &Path,
    tcpp_dll: &Path,
    langid_model: &Path,
    tgt_lang: &str,
) -> (bool, Vec<LangWindowResult>) {
    let Ok((samples, sr)) = crate::wavio::read_mono_f32(wav) else {
        return (false, Vec::new());
    };
    let energy = has_speech_energy(&samples, sr);
    let windows = if energy {
        analyze_lang_windows_pcm(&samples, sr, tcpp_dll, langid_model, tgt_lang)
    } else {
        Vec::new()
    };
    (energy, windows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input<'a>(expected: &'a str, heard: &'a str) -> QcInput<'a> {
        QcInput {
            expected,
            src_text: "",
            ref_text: None,
            heard,
            tgt_lang: "ru",
            src_lang: "en",
            meta: None,
            langid_windows: &[],
            has_speech_energy: true,
        }
    }

    #[test]
    fn passes_matching_russian_and_minor_endings() {
        assert_eq!(evaluate(&base_input("Привет как твои дела", "Привет как твои дела")), None);
        assert_eq!(
            evaluate(&base_input(
                "Мы обсудили этот важный вопрос вчера",
                "Мы обсудили этот важную вопрос вчера"
            )),
            None
        );
    }

    #[test]
    fn rejects_full_english_when_russian_expected() {
        let mut inp = base_input("Привет как твои дела", "Hello how are you");
        let meta = BatchItemMeta {
            detected_lang: Some("en".into()),
            lang_prob: Some(0.95),
            ..Default::default()
        };
        inp.meta = Some(&meta);
        let v = evaluate(&inp).expect("must reject English");
        assert_eq!(v.code, QcCode::WrongLang);
        assert!(v.code.is_language_issue());
    }

    #[test]
    fn rejects_mixed_russian_and_english_phrases() {
        // Начало, середина и конец на английском (< 50% слов на английском)
        for heard in [
            "Oh my я пойду домой через пять минут",
            "Я пойду really fast домой через пять минут",
            "Я пойду домой через five minutes",
        ] {
            let v = evaluate(&base_input("Я пойду домой через пять минут", heard))
                .expect("must reject mixed phrase");
            assert_eq!(v.code, QcCode::ForeignScript, "heard={heard}");
            assert!(!v.detail.foreign_words.is_empty());
        }
    }

    #[test]
    fn allows_intentional_latin_brands_from_tgt_text() {
        let inp = base_input("Я купил новый iPhone и подключил Wi-Fi", "Я купил новый iPhone и подключил WiFi");
        assert_eq!(evaluate(&inp), None);

        // Латинское слово, которого не было в tgt_text, должно отклоняться
        let bad = base_input("Я купил новый телефон", "Я купил новый iPhone");
        let v = evaluate(&bad).expect("unexpected brand leak must fail");
        assert_eq!(v.code, QcCode::ForeignScript);
        assert_eq!(v.detail.foreign_words, vec!["iphone".to_string()]);
    }

    #[test]
    fn rejects_src_and_ref_text_leaks() {
        // Односкриптовая утечка оригинала
        let mut inp = base_input("Я пойду домой", "Hello my friend я пойду домой");
        inp.tgt_lang = "es";
        inp.src_lang = "en";
        inp.src_text = "Hello my friend I am going home";
        let v = evaluate(&inp).expect("src leak must fail");
        assert_eq!(v.code, QcCode::SrcLeak);

        // Утечка ref_text на русском
        let mut inp_ref = base_input("Спасибо за помощь", "Доброе утро спасибо за помощь");
        inp_ref.ref_text = Some("Доброе утро всем слушателям");
        let v = evaluate(&inp_ref).expect("ref leak must fail");
        assert_eq!(v.code, QcCode::RefLeak);
    }

    #[test]
    fn handles_numbers_without_false_positive() {
        let inp = base_input(
            "В 2024 году мы продали 5 миллионов копий",
            "В две тысячи двадцать четвертом году мы продали пять миллионов копий",
        );
        assert_eq!(evaluate(&inp), None);
    }

    #[test]
    fn catches_truncation_and_extra_speech() {
        let end_cut = evaluate(&base_input("Привет как твои дела", "Привет как")).expect("end cut");
        assert_eq!(end_cut.code, QcCode::TruncationEnd);

        let start_cut = evaluate(&base_input("Сегодня отличная погода дома", "отличная погода дома"))
            .expect("start cut");
        assert_eq!(start_cut.code, QcCode::TruncationStart);

        let extra = evaluate(&base_input("О", "ООООООООО")).expect("howl/repeat");
        assert_eq!(extra.code, QcCode::ExtraSpeech);

        let bad_short = evaluate(&base_input("Привет", "yes привет okay")).expect("foreign around word");
        assert_eq!(bad_short.code, QcCode::ForeignScript);
    }

    #[test]
    fn catches_empty_asr_when_speech_energy_present() {
        let mut inp = base_input("Да", "");
        inp.has_speech_energy = true;
        assert_eq!(evaluate(&inp).map(|v| v.code), Some(QcCode::EmptyAsr));

        inp.has_speech_energy = false;
        assert_eq!(evaluate(&inp), None);
    }

    #[test]
    fn keeps_parentheses_in_qc_expected_while_stripping_tags() {
        assert_eq!(
            clean_qc_expected("<|emotion:happy|>[whisper] Привет (мой друг)!"),
            "Привет (мой друг)!"
        );
    }

    #[test]
    fn handles_cjk_cer_and_truncation() {
        let mut ok = base_input("我不知道你在说什么", "我不知道你在说什么");
        ok.tgt_lang = "zh";
        assert_eq!(evaluate(&ok), None);

        let mut bad = base_input("我不知道你在说什么", "今天天气很好啊");
        bad.tgt_lang = "zh";
        assert_eq!(evaluate(&bad).map(|v| v.code), Some(QcCode::LowMatch));
    }

    #[test]
    fn evaluates_lang_windows_correctly() {
        let ok = vec![
            LangWindowResult { start: 0.0, end: 1.4, lang: "ru".into(), prob: 0.92, tgt_prob: Some(0.92) },
            LangWindowResult { start: 0.7, end: 2.1, lang: "ru".into(), prob: 0.88, tgt_prob: Some(0.88) },
        ];
        assert_eq!(evaluate_lang_windows(&ok, "ru", "en"), None);

        let mixed = vec![
            LangWindowResult { start: 0.0, end: 1.4, lang: "ru".into(), prob: 0.91, tgt_prob: Some(0.91) },
            LangWindowResult { start: 0.7, end: 2.1, lang: "ru".into(), prob: 0.85, tgt_prob: Some(0.85) },
            LangWindowResult { start: 1.4, end: 2.8, lang: "en".into(), prob: 0.78, tgt_prob: Some(0.12) },
        ];
        let (code, win) = evaluate_lang_windows(&mixed, "ru", "en").expect("mixed");
        assert_eq!(code, QcCode::MixedLang);
        assert_eq!(win.lang, "en");

        let close_noise = vec![
            LangWindowResult { start: 0.0, end: 1.4, lang: "uk".into(), prob: 0.52, tgt_prob: Some(0.40) },
        ];
        assert_eq!(evaluate_lang_windows(&close_noise, "ru", "en"), None);
    }

    #[test]
    fn completely_different_russian_text_fails_low_match() {
        let v = evaluate(&base_input("Привет как твои дела", "Совершенно другой текст тут"))
            .expect("different text");
        assert_eq!(v.code, QcCode::LowMatch);
    }

    fn tone(len_samples: usize, amp: f32) -> Vec<f32> {
        (0..len_samples)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32 / LANGID_SR as f32)).sin() * amp)
            .collect()
    }

    #[test]
    fn plans_windows_for_short_and_long_clips_skipping_silence() {
        // Короче 0.5 с — окон нет.
        assert!(plan_lang_windows(&tone(4_000, 0.2)).is_empty());

        // Полная тишина — окон нет и энергии речи нет.
        let silence = vec![0.0f32; LANGID_SR * 2];
        assert!(!has_speech_energy(&silence, LANGID_SR as u32));
        assert!(plan_lang_windows(&silence).is_empty());

        // 1.5 с речи — одно цельное окно.
        let short = tone(LANGID_SR * 3 / 2, 0.2);
        assert!(has_speech_energy(&short, LANGID_SR as u32));
        assert_eq!(plan_lang_windows(&short), vec![(0, short.len())]);

        // 4.2 с с тихой серединой: речь [0..1.4s], тишина [1.4..2.8s], речь [2.8..4.2s].
        let mut mixed = tone((LANGID_SR as f64 * 1.4) as usize, 0.2);
        mixed.extend(vec![0.0f32; (LANGID_SR as f64 * 1.4) as usize]);
        mixed.extend(tone((LANGID_SR as f64 * 1.4) as usize, 0.2));
        let wins = plan_lang_windows(&mixed);
        assert!(wins.len() >= 2, "expected speech windows at start and end, got {wins:?}");
        assert_eq!(wins.first().unwrap().0, 0);
        assert_eq!(wins.last().unwrap().1, mixed.len());
    }

    #[test]
    fn parses_voxlingua_ranked_list_with_target_prob() {
        let ranked = vec![
            ("en".to_string(), 0.72),
            ("de".to_string(), 0.14),
            ("ru-RU".to_string(), 0.08),
        ];
        let res = parse_lang_guess_for_window(0.7, 2.1, &ranked, Some("ru")).expect("parsed");
        assert_eq!(res.lang, "en");
        assert!((res.prob - 0.72).abs() < 1e-6);
        assert_eq!(res.tgt_prob, Some(0.08));

        let missing = parse_lang_guess_for_window(0.0, 1.4, &[], Some("ru"));
        assert!(missing.is_none());
    }
}
