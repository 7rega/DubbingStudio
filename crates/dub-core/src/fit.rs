//! Подгонка фразы дубляжа под слот: слот и кап ускорения (одна формула у рендера, у прогноза в
//! project_get и у сокращения перевода), оценка длительности перевода по темпу речи и его калибровка по
//! фактическим клипам TTS, бюджет длины строки для промпта перевода.
//!
//! Длина текста везде в `text_units`: символы строки с одиночными пробелами между словами — так же
//! строку видит LLM, когда ей задан лимит символов.

use serde::{Deserialize, Serialize};

/// Длина текста в единицах темпа: символы слов плюс по одному пробелу между словами.
pub fn text_units(text: &str) -> usize {
    let mut n = 0usize;
    for (i, w) in text.split_whitespace().enumerate() {
        if i > 0 {
            n += 1;
        }
        n += w.chars().count();
    }
    n
}

/// Темп речи языка без калибровки, если язык не в таблице.
pub const DEFAULT_CPS: f64 = 13.0;

/// Темп речи дубляжа, единиц `text_units` в секунду, для языка без калибровки: база прогноза, пока у пары
/// (язык, спикер) меньше `CALIB_MIN_SAMPLES` озвученных фраз.
pub fn table_cps(lang: &str) -> f64 {
    let lc = lang.trim().to_ascii_lowercase();
    let code = lc.split(['-', '_']).next().unwrap_or_default();
    match code {
        "en" => 15.0,
        "es" => 15.5,
        "fr" | "it" | "pt" | "ca" | "gl" => 15.0,
        "de" | "nl" | "sv" | "no" | "nn" | "da" | "el" | "af" | "lb" => 14.0,
        "ru" | "uk" | "be" | "pl" | "cs" | "sk" | "bg" | "sr" | "hr" | "bs" | "sl" | "mk" | "fi" | "et" | "lv" | "lt" | "hu" | "ro" => 13.0,
        "tr" | "az" | "kk" | "uz" | "tk" | "tt" | "ba" | "ar" | "he" => 12.0,
        "fa" | "ur" | "ps" | "sd" => 13.0,
        "hi" | "bn" => 17.0,
        "mr" | "gu" | "pa" | "ne" | "as" => 16.0,
        "ta" | "te" | "kn" | "ml" | "si" => 14.0,
        "vi" => 16.0,
        "id" | "ms" | "tl" | "jw" | "su" => 14.0,
        "th" | "lo" | "km" | "my" => 10.0,
        "zh" | "yue" => 5.5,
        "ja" => 7.0,
        "ko" => 7.5,
        _ => DEFAULT_CPS,
    }
}

/// Калибровка засчитывается с этого числа годных клипов: одна странная фраза (выдох, заикание клона)
/// сдвинула бы оценку сильнее ошибки таблицы.
pub const CALIB_MIN_SAMPLES: usize = 3;
/// Короче — в клипе больше тишины и разгона TTS, чем речи.
pub const CALIB_MIN_SECS: f64 = 0.4;
pub const CALIB_MIN_UNITS: usize = 4;

/// Темп речи конкретного голоса по фактическим клипам.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Calib {
    pub cps: f64,
    pub samples: usize,
}

/// Медиана темпа сырых клипов TTS (до подгонки темпа): пары (text_units озвученного текста, секунды клипа).
/// None — годных клипов меньше `CALIB_MIN_SAMPLES`.
pub fn calibrate(samples: impl IntoIterator<Item = (usize, f64)>) -> Option<Calib> {
    let mut rates: Vec<f64> = samples
        .into_iter()
        .filter(|&(units, secs)| units >= CALIB_MIN_UNITS && secs >= CALIB_MIN_SECS && secs.is_finite())
        .map(|(units, secs)| units as f64 / secs)
        .collect();
    if rates.len() < CALIB_MIN_SAMPLES {
        return None;
    }
    rates.sort_by(|a, b| a.total_cmp(b));
    let n = rates.len();
    let median = if n % 2 == 1 { rates[n / 2] } else { (rates[n / 2 - 1] + rates[n / 2]) / 2.0 };
    (median > 0.0).then_some(Calib { cps: median, samples: n })
}

/// Короче слот не бывает для оценки целевой длительности/скорости генерации TTS (`tts_speed`).
pub const MIN_SLOT: f64 = 0.3;
/// Абсолютный минимум жёсткой границы `room` (защита от деления на ноль): позволяет не сдвигать
/// соседнюю фразу даже на ультракоротком зазоре (< 0.3 с).
pub const MIN_HARD_ROOM: f64 = 0.05;
/// Потолок ускорения в режиме `Strict` (жёсткий синхрон).
pub const CAP_STRICT: f64 = 4.0;
/// Безопасный коридор адаптации скорости генерации TTS по языковому темпу (`table_cps`).
pub const NATURAL_SPEED_MIN: f64 = 0.85;
pub const NATURAL_SPEED_MAX: f64 = 1.25;
pub const STRICT_SPEED_MIN: f64 = 0.85;
pub const STRICT_SPEED_MAX: f64 = 1.35;
/// Слоты короче этого получают кап не ниже `SHORT_SLOT_CAP`: на коротком слоте тот же сдвиг в секундах —
/// большой множитель.
pub const SHORT_SLOT: f64 = 1.5;
pub const SHORT_SLOT_CAP: f64 = 1.30;

/// Допуск «фраза попала в тайминг» для Natural: 5% от целевой длительности, но не меньше 40 мс
/// и не больше 150 мс (короткие фразы не дёргаем из-за миллисекунд, длинные — из-за долей секунды).
pub const NATURAL_FIT_TOLERANCE: f64 = 0.05;
pub const NATURAL_TOL_MIN_SECS: f64 = 0.04;
pub const NATURAL_TOL_MAX_SECS: f64 = 0.15;
/// Предел замедления Natural при подгонке к длительности реплики (0.85 = максимум ~1.176× растяжения).
pub const NATURAL_MAX_SLOW: f64 = 0.85;

/// Единая политика подгонки длительности и темпа фразы дубляжа.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimingMode {
    /// Естественный (рекомендуется): цель — длительность оригинальной реплики; в пределах допуска
    /// файл не трогаем. Свободный хвост `room` — только жёсткая граница/запас, а не цель растяжения.
    /// Ускорение — до `max_stretch` (1.30× на коротких), если не влезает; экстренное ускорение сверх
    /// cap допускается лишь чтобы не выйти за `room`. Замедление — не ниже `NATURAL_MAX_SLOW`.
    #[default]
    Natural,
    /// Строгий синхрон: подгонка к оригинальному концу реплики от фактического старта (с учётом
    /// границы `room`, чтобы компенсировать накопленный сдвиг) и ускорение до `4.0×`.
    Strict,
    /// Без ускорения: 100% чистый выход TTS (без адаптации скорости, без сжатия пауз и без `atempo`).
    Free,
}

impl TimingMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "natural" => Some(Self::Natural),
            "strict" => Some(Self::Strict),
            "free" => Some(Self::Free),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Strict => "strict",
            Self::Free => "free",
        }
    }
}

/// Желаемый коэффициент скорости генерации TTS (`speed`) по длине текста и языковому темпу `cps`.
pub fn tts_speed(units: usize, expected_dur: f64, cps: f64, mode: TimingMode) -> f64 {
    if mode == TimingMode::Free || units == 0 || expected_dur <= 0.1 || cps <= 0.0 {
        return 1.0;
    }
    let ideal_dur = units as f64 / cps;
    let ratio = ideal_dur / expected_dur;
    match mode {
        TimingMode::Natural => ratio.clamp(NATURAL_SPEED_MIN, NATURAL_SPEED_MAX),
        TimingMode::Strict => ratio.clamp(STRICT_SPEED_MIN, STRICT_SPEED_MAX),
        TimingMode::Free => 1.0,
    }
}

/// Настройки подгонки, от которых зависят слот и кап.
#[derive(Clone, Copy, Debug)]
pub struct FitRules {
    /// Политика подгонки хронометража (`natural` / `strict` / `free`).
    pub mode: TimingMode,
    /// Штатный предел ускорения для режима `Natural` (EngineOpts::max_stretch).
    pub max_stretch: f64,
}

/// Слот фразы: `room` — жёсткая граница от начала укладки до начала следующей реплики на своей
/// дорожке, `target` — целевая длительность (для Natural/Strict — длительность реплики, для Free —
/// весь room), `cap` — штатный предел ускорения для этого слота.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    pub room: f64,
    pub target: f64,
    pub cap: f64,
}

/// Слот реплики [seg_start, seg_end], укладываемой с момента `at` (не раньше начала реплики), до начала
/// следующей реплики `next_start`.
pub fn slot(seg_start: f64, seg_end: f64, at: f64, next_start: f64, rules: &FitRules) -> Slot {
    let room = (next_start - at).max(MIN_HARD_ROOM);
    let target = match rules.mode {
        // Strict: стремится к оригинальному концу реплики от фактического `at` (компенсируя отставание),
        // но никогда не выходит за жёсткую границу room.
        TimingMode::Strict => (seg_end - at).max(MIN_SLOT).min(room),
        // Natural целится в длительность самой реплики, но никогда не дальше жёсткой границы room.
        TimingMode::Natural => (seg_end - seg_start).max(MIN_SLOT).min(room),
        TimingMode::Free => room,
    };
    let cap = match rules.mode {
        TimingMode::Free => 1.0,
        TimingMode::Strict => CAP_STRICT,
        TimingMode::Natural => {
            if target < SHORT_SLOT {
                rules.max_stretch.max(SHORT_SLOT_CAP)
            } else {
                rules.max_stretch
            }
        }
    };
    Slot { room, target, cap }
}

/// Абсолютный допуск «фраза попала в тайминг» для Natural при целевой длительности `target`.
pub fn natural_tolerance(target: f64) -> f64 {
    (target.abs() * NATURAL_FIT_TOLERANCE).clamp(NATURAL_TOL_MIN_SECS, NATURAL_TOL_MAX_SECS)
}

/// Решение по подгонке одной фразы в Natural.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NaturalFitAction {
    /// Длительность в допуске и не выходит за room — файл не трогаем.
    Untouched,
    /// Реальное превышение тайминга: сначала попробовать сжать внутренние паузы, затем пересчитать.
    SqueezePauses,
    /// Применить atempo с `factor` (>1 — ускорить, <1 — замедлить). `emergency` — ускорение выше
    /// штатного cap, разрешённое только чтобы не выйти за жёсткую границу room.
    Atempo { factor: f64, emergency: bool },
}

/// Решение Natural для текущей длительности `actual` (сырой TTS или уже сжатый по паузам).
///
/// - `target` — длительность оригинальной реплики; `room` — жёсткая граница до следующей фразы на
///   той же дорожке;
/// - в пределах допуска от target и `<= room` — не трогаем (свободный хвост остаётся тишиной);
/// - длиннее допуска — ускоряем к target, но не выше cap; если не влезаем в room — экстренно
///   ускоряем до room (вариант A: соседняя фраза не сдвигается и не перекрывается);
/// - короче допуска — замедляем к target, но не ниже `max_slow`.
pub fn plan_natural_fit(
    actual: f64,
    target: f64,
    room: f64,
    cap: f64,
    max_slow: f64,
    pause_squeeze: bool,
    already_squeezed: bool,
) -> NaturalFitAction {
    let room = room.max(MIN_HARD_ROOM);
    let target = target.max(MIN_HARD_ROOM).min(room);
    if actual <= 0.05 {
        return NaturalFitAction::Untouched;
    }
    let tol = natural_tolerance(target);
    if actual >= target - tol && actual <= target + tol && actual <= room + 1e-9 {
        return NaturalFitAction::Untouched;
    }
    if actual > target + tol {
        if pause_squeeze && !already_squeezed && actual > target * 1.02 {
            return NaturalFitAction::SqueezePauses;
        }
        let needed_factor = actual / target;
        if needed_factor <= cap + 1e-9 {
            return NaturalFitAction::Atempo { factor: needed_factor.max(max_slow), emergency: false };
        }
        let capped_out = actual / cap;
        if capped_out <= room + 1e-9 {
            return NaturalFitAction::Atempo { factor: cap.max(max_slow), emergency: false };
        }
        // Вариант A: даже cap не укладывает в room — ускоряем ровно до room.
        let factor = (actual / room).max(max_slow);
        return NaturalFitAction::Atempo { factor, emergency: factor > cap + 1e-9 };
    }
    // Чуть длиннее target, но в пределах допуска: если мешает только граница room — поджимаем до неё.
    if actual > room + 1e-9 {
        let factor = (actual / room).max(max_slow);
        return NaturalFitAction::Atempo { factor, emergency: factor > cap + 1e-9 };
    }
    if actual < target - tol {
        let ratio = actual / target;
        let factor = ratio.max(max_slow);
        return NaturalFitAction::Atempo { factor, emergency: false };
    }
    NaturalFitAction::Untouched
}

/// Во сколько раз клип длиннее слота.
pub fn needed(raw_secs: f64, target: f64) -> f64 {
    if target > 0.01 {
        raw_secs / target
    } else {
        1.0
    }
}

/// Кап, с которым рендер подгоняет клип:
/// - `Natural`: штатный потолок `cap`; экстренное ускорение сверх него допускается только чтобы
///   не выйти за жёсткую границу `room` (см. [`plan_natural_fit`]);
/// - `Strict`: сколько нужно для попадания в границы реплики, до `CAP_STRICT`;
/// - `Free`: `1.0` (100% чистый выход TTS без `atempo`).
pub fn eff_cap(cap: f64, needed: f64, _drift: f64, rules: &FitRules) -> f64 {
    match rules.mode {
        TimingMode::Free => 1.0,
        TimingMode::Natural => cap,
        TimingMode::Strict => cap.max(needed).min(CAP_STRICT),
    }
}

/// Штатный потолок `eff_cap`: выше него рендер ускоряет только экстренно (Natural — чтобы уложиться
/// в жёсткую границу room; Strict — до `CAP_STRICT`).
pub fn cap_ceiling(cap: f64, drift: f64, rules: &FitRules) -> f64 {
    eff_cap(cap, f64::INFINITY, drift, rules)
}

/// Фраза не влезла: клипу нужно ускорение сильнее `eff_cap`, с которым рендер его подгоняет.
pub fn over(needed: f64, eff_cap: f64) -> bool {
    needed > eff_cap + 1e-9
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    /// Звучит в своём темпе: оценка не длиннее слота.
    Fits,
    /// Рендер уложит её ускорением в пределах своего капа (`cap_ceiling`).
    Tight,
    /// Не уложится и с ним.
    Impossible,
}

/// Прогноз до рендера: отставание дубля неизвестно, кап — как у реплики без отставания.
pub fn verdict(est: f64, slot: &Slot, rules: &FitRules) -> Verdict {
    if est <= slot.target + 1e-9 {
        Verdict::Fits
    } else if !over(needed(est, slot.target), cap_ceiling(slot.cap, 0.0, rules)) {
        Verdict::Tight
    } else {
        Verdict::Impossible
    }
}

/// Оценка звучания текста при темпе `cps`, секунд.
pub fn estimate(text: &str, cps: f64) -> f64 {
    if cps > 0.0 {
        text_units(text) as f64 / cps
    } else {
        0.0
    }
}

/// Лимит длины сокращённой строки: влезть в слот с запасом 5 %.
pub fn shorten_limit(target: f64, cps: f64) -> usize {
    (target * cps * 0.95).floor().max(1.0) as usize
}

/// Пол бюджета промпта перевода: «(≤3)» на междометиях искажает перевод.
pub const MIN_BUDGET: usize = 12;

/// Мягкий лимит длины перевода реплики длительностью `dur` при темпе `cps`; `dur` ≤ 0 (нет таймингов) —
/// без лимита.
pub fn char_budget(dur: f64, cps: f64) -> Option<usize> {
    if dur > 0.0 {
        Some(((dur * cps).round() as usize).max(MIN_BUDGET))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NATURAL: FitRules = FitRules { mode: TimingMode::Natural, max_stretch: 1.25 };
    const STRICT: FitRules = FitRules { mode: TimingMode::Strict, max_stretch: 1.25 };
    const FREE: FitRules = FitRules { mode: TimingMode::Free, max_stretch: 1.25 };

    #[test]
    fn units_count_characters_with_single_spaces() {
        assert_eq!(text_units("  Привет,   мир!  "), 12);
        assert_eq!(text_units("你好，世界"), 5);
        assert_eq!(text_units(""), 0);
    }

    #[test]
    fn table_knows_regional_codes_and_defaults() {
        assert_eq!(table_cps("pt-BR"), table_cps("pt"));
        assert_eq!(table_cps("ZH"), 5.5);
        assert_eq!(table_cps("xx"), DEFAULT_CPS);
        assert!(table_cps("ja") < table_cps("en") && table_cps("zh") < table_cps("ja"));
    }

    #[test]
    fn calibration_is_the_median_of_usable_clips() {
        assert_eq!(calibrate([(20, 2.0), (30, 2.0)]), None);
        let c = calibrate([(20, 2.0), (30, 2.0), (26, 2.0), (3, 0.1), (40, 0.2)]).unwrap();
        assert_eq!(c.samples, 3);
        assert!((c.cps - 13.0).abs() < 1e-9, "{c:?}");
        let even = calibrate([(10, 1.0), (12, 1.0), (14, 1.0), (16, 1.0)]).unwrap();
        assert!((even.cps - 13.0).abs() < 1e-9);
    }

    #[test]
    fn timing_mode_parse_and_roundtrip() {
        assert_eq!(TimingMode::parse("natural"), Some(TimingMode::Natural));
        assert_eq!(TimingMode::parse("STRICT"), Some(TimingMode::Strict));
        assert_eq!(TimingMode::parse(" free "), Some(TimingMode::Free));
        assert_eq!(TimingMode::parse("unlimited"), None);
        assert_eq!(TimingMode::Natural.as_str(), "natural");
        assert_eq!(TimingMode::Strict.as_str(), "strict");
        assert_eq!(TimingMode::Free.as_str(), "free");
    }

    #[test]
    fn tts_speed_uses_language_cps_and_clamps_by_mode() {
        assert_eq!(tts_speed(50, 2.0, 13.0, TimingMode::Free), 1.0);
        assert_eq!(tts_speed(26, 2.0, table_cps("ru"), TimingMode::Natural), 1.0);
        assert_eq!(tts_speed(52, 2.0, table_cps("ru"), TimingMode::Natural), NATURAL_SPEED_MAX);
        assert_eq!(tts_speed(52, 2.0, table_cps("ru"), TimingMode::Strict), STRICT_SPEED_MAX);
        assert_eq!(tts_speed(5, 2.0, table_cps("ru"), TimingMode::Natural), NATURAL_SPEED_MIN);
        assert_eq!(tts_speed(11, 2.0, table_cps("zh"), TimingMode::Natural), 1.0);
    }

    #[test]
    fn slot_follows_the_timing_mode() {
        // Natural targets the original phrase duration and keeps room as a hard boundary (not target).
        let s = slot(1.0, 2.0, 1.2, 4.0, &NATURAL);
        assert!((s.room - 2.8).abs() < 1e-9 && (s.target - 1.0).abs() < 1e-9 && s.cap == SHORT_SLOT_CAP);
        let long_nat = slot(1.0, 3.0, 1.2, 6.0, &NATURAL);
        assert!((long_nat.room - 4.8).abs() < 1e-9 && (long_nat.target - 2.0).abs() < 1e-9 && long_nat.cap == 1.25);
        // target never exceeds the hard room boundary
        let tight_nat = slot(1.0, 5.0, 1.0, 2.5, &NATURAL);
        assert!((tight_nat.room - 1.5).abs() < 1e-9 && (tight_nat.target - 1.5).abs() < 1e-9);
        let short_nat = slot(1.0, 2.0, 1.0, 2.0, &NATURAL);
        assert!((short_nat.target - 1.0).abs() < 1e-9 && short_nat.cap == SHORT_SLOT_CAP);

        // Strict targets original end from actual `at` (catches up on drift), clamped to room, up to CAP_STRICT.
        let st = slot(1.0, 2.0, 1.0, 4.0, &STRICT);
        assert!((st.target - 1.0).abs() < 1e-9 && st.cap == CAP_STRICT);
        let st_delayed = slot(1.0, 2.0, 1.4, 4.0, &STRICT);
        assert!((st_delayed.target - 0.6).abs() < 1e-9 && st_delayed.cap == CAP_STRICT);
        let st_tight = slot(1.0, 5.0, 1.0, 2.5, &STRICT);
        assert!((st_tight.room - 1.5).abs() < 1e-9 && (st_tight.target - 1.5).abs() < 1e-9);

        // Free uses room and never speeds up (cap = 1.0).
        let fr = slot(1.0, 2.0, 1.0, 4.0, &FREE);
        assert!((fr.target - 3.0).abs() < 1e-9 && fr.cap == 1.0);

        // Tight gaps < MIN_SLOT keep actual hard room (>= MIN_HARD_ROOM) to never push the neighbor.
        let tiny = slot(3.0, 3.1, 3.0, 3.1, &NATURAL);
        assert!((tiny.room - 0.1).abs() < 1e-9 && (tiny.target - 0.1).abs() < 1e-9);
        let zero = slot(3.0, 3.0, 3.0, 3.0, &NATURAL);
        assert!((zero.room - MIN_HARD_ROOM).abs() < 1e-9 && (zero.target - MIN_HARD_ROOM).abs() < 1e-9);
    }

    #[test]
    fn natural_fit_enforces_hard_room_on_tiny_gap_without_pushing_neighbor() {
        // room=0.12 < MIN_SLOT (0.3), raw=0.36 -> emergency speedup 3.0x to fit exactly inside room.
        match plan_natural_fit(0.36, 0.12, 0.12, 1.30, 0.85, false, false) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 3.0).abs() < 1e-9, "factor={factor}");
                assert!(emergency);
            }
            other => panic!("expected emergency Atempo, got {other:?}"),
        }
    }

    #[test]
    fn tts_speed_differs_between_text_units_and_alphanumeric_count() {
        let phrase = "Привет, как у тебя дела сегодня?";
        let units = text_units(phrase);
        let alnum = phrase.chars().filter(|c| c.is_alphanumeric()).count();
        assert!(units > alnum);
        let s_units = tts_speed(units, 2.4, table_cps("ru"), TimingMode::Natural);
        let s_alnum = tts_speed(alnum, 2.4, table_cps("ru"), TimingMode::Natural);
        assert!(s_units > s_alnum, "text_units ({s_units}) must not under-bias speed vs alnum ({s_alnum})");
    }

    #[test]
    fn eff_cap_keeps_hard_ceiling_in_natural_and_never_accelerates_in_free() {
        assert_eq!(eff_cap(1.25, 1.8, 0.0, &NATURAL), 1.25);
        assert_eq!(eff_cap(1.25, 1.8, 0.9, &NATURAL), 1.25, "natural must not escalate on drift");
        assert_eq!(eff_cap(1.0, 1.8, 0.9, &FREE), 1.0, "free never stretches");
        assert_eq!(eff_cap(CAP_STRICT, 3.0, 0.0, &STRICT), CAP_STRICT);
        assert_eq!(eff_cap(1.25, 5.0, 0.0, &STRICT), CAP_STRICT);
    }

    #[test]
    fn verdict_bands() {
        let s_nat = Slot { room: 2.0, target: 2.0, cap: 1.25 };
        assert_eq!(verdict(2.0, &s_nat, &NATURAL), Verdict::Fits);
        assert_eq!(verdict(2.5, &s_nat, &NATURAL), Verdict::Tight);
        assert_eq!(verdict(2.51, &s_nat, &NATURAL), Verdict::Impossible);
        assert_eq!(verdict(estimate("a".repeat(26).as_str(), 13.0), &s_nat, &NATURAL), Verdict::Fits);

        let s_str = Slot { room: 2.0, target: 2.0, cap: CAP_STRICT };
        assert_eq!(verdict(2.51, &s_str, &STRICT), Verdict::Tight);
        assert_eq!(verdict(8.0, &s_str, &STRICT), Verdict::Tight);
        assert_eq!(verdict(8.01, &s_str, &STRICT), Verdict::Impossible);

        let s_free = Slot { room: 2.0, target: 2.0, cap: 1.0 };
        assert_eq!(verdict(2.0, &s_free, &FREE), Verdict::Fits);
        assert_eq!(verdict(2.01, &s_free, &FREE), Verdict::Impossible);
    }

    #[test]
    fn over_is_measured_against_the_cap_the_render_applied() {
        assert_eq!(cap_ceiling(1.25, 0.0, &NATURAL), 1.25);
        assert_eq!(cap_ceiling(1.25, 0.9, &NATURAL), 1.25);
        assert_eq!(cap_ceiling(1.25, 0.0, &STRICT), CAP_STRICT);
        assert_eq!(cap_ceiling(1.0, 0.9, &FREE), 1.0);
        for (needed, drift, rules) in [
            (1.3, 0.0, &NATURAL),
            (1.9, 0.7, &NATURAL),
            (1.05, 0.0, &FREE),
            (3.9, 0.0, &STRICT),
            (4.2, 0.0, &STRICT),
        ] {
            let applied = eff_cap(1.25, needed, drift, rules);
            assert_eq!(over(needed, applied), over(needed, cap_ceiling(1.25, drift, rules)), "{needed} {drift}");
        }
        assert!(over(1.3, eff_cap(1.25, 1.3, 0.0, &NATURAL)));
        assert!(over(1.05, eff_cap(1.0, 1.05, 0.0, &FREE)));
        assert!(!over(3.9, eff_cap(CAP_STRICT, 3.9, 0.0, &STRICT)));
        assert!(over(4.2, eff_cap(CAP_STRICT, 4.2, 0.0, &STRICT)));
    }

    #[test]
    fn limits_and_budgets() {
        assert_eq!(shorten_limit(2.0, 13.0), 24);
        assert_eq!(shorten_limit(0.01, 13.0), 1);
        assert_eq!(char_budget(2.0, 14.0), Some(28));
        assert_eq!(char_budget(3.0, 13.0), Some(39));
        assert_eq!(char_budget(0.01, 14.0), Some(MIN_BUDGET));
        assert_eq!(char_budget(0.0, 14.0), None);
        assert_eq!(char_budget(-1.0, 14.0), None);
    }

    #[test]
    fn natural_tolerance_is_5_percent_with_absolute_limits() {
        assert!((natural_tolerance(0.1) - 0.04).abs() < 1e-9);
        assert!((natural_tolerance(2.0) - 0.10).abs() < 1e-9);
        assert!((natural_tolerance(10.0) - 0.15).abs() < 1e-9);
    }

    #[test]
    fn natural_fit_does_not_stretch_phrase_into_free_tail() {
        // target=2.0, room=5.0, raw=2.0 — идеально попала в тайминг, хвост не трогаем.
        assert_eq!(plan_natural_fit(2.0, 2.0, 5.0, 1.25, 0.85, true, false), NaturalFitAction::Untouched);
        // В пределах 5% (2.08 <= 2.10) и <= room — тоже не трогаем.
        assert_eq!(plan_natural_fit(2.08, 2.0, 5.0, 1.25, 0.85, true, false), NaturalFitAction::Untouched);
        // Короче на 2.5% — в допуске, не замедляем.
        assert_eq!(plan_natural_fit(1.95, 2.0, 5.0, 1.25, 0.85, true, false), NaturalFitAction::Untouched);
    }

    #[test]
    fn natural_fit_respects_room_inside_tolerance() {
        // 2.08 в допуске target, но room=2.0 — обязаны поджать до room, не сдвигая соседа.
        match plan_natural_fit(2.08, 2.0, 2.0, 1.25, 0.85, true, false) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 1.04).abs() < 1e-9, "factor={factor}");
                assert!(!emergency);
            }
            other => panic!("expected Atempo, got {other:?}"),
        }
    }

    #[test]
    fn natural_fit_speeds_up_only_when_longer_than_target() {
        // Вне допуска — сначала сжимаем паузы, затем ускоряем к target.
        assert_eq!(
            plan_natural_fit(2.5, 2.0, 5.0, 1.25, 0.85, true, false),
            NaturalFitAction::SqueezePauses
        );
        match plan_natural_fit(2.5, 2.0, 5.0, 1.25, 0.85, true, true) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 1.25).abs() < 1e-9);
                assert!(!emergency);
            }
            other => panic!("expected Atempo, got {other:?}"),
        }
        // Без сжатия пауз сразу atempo.
        match plan_natural_fit(2.5, 2.0, 5.0, 1.25, 0.85, false, false) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 1.25).abs() < 1e-9);
                assert!(!emergency);
            }
            other => panic!("expected Atempo, got {other:?}"),
        }
    }

    #[test]
    fn natural_fit_uses_free_tail_after_cap_and_emergency_only_for_room() {
        // 3.0/2.0 = 1.5 > cap 1.25; capped output 2.4 <= room 5.0 — без экстренного ускорения.
        match plan_natural_fit(3.0, 2.0, 5.0, 1.25, 0.85, false, false) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 1.25).abs() < 1e-9);
                assert!(!emergency);
            }
            other => panic!("expected Atempo, got {other:?}"),
        }
        // 7.0/2.0 = 3.5 > cap; даже с cap 7.0/1.25 = 5.6 > room 5.0 -> экстренно до room.
        match plan_natural_fit(7.0, 2.0, 5.0, 1.25, 0.85, false, false) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 1.4).abs() < 1e-9);
                assert!(emergency);
            }
            other => panic!("expected emergency Atempo, got {other:?}"),
        }
    }

    #[test]
    fn natural_fit_slows_down_short_phrase_with_max_slow_clamp() {
        // 1.5/2.0 = 0.75 < 0.85 -> замедляем только до 0.85 (остаётся короче target).
        match plan_natural_fit(1.5, 2.0, 5.0, 1.25, 0.85, true, false) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 0.85).abs() < 1e-9);
                assert!(!emergency);
            }
            other => panic!("expected Atempo, got {other:?}"),
        }
        // 1.8/2.0 = 0.9 >= 0.85 -> замедляем ровно до target.
        match plan_natural_fit(1.8, 2.0, 5.0, 1.25, 0.85, true, false) {
            NaturalFitAction::Atempo { factor, emergency } => {
                assert!((factor - 0.9).abs() < 1e-9);
                assert!(!emergency);
            }
            other => panic!("expected Atempo, got {other:?}"),
        }
    }
}
