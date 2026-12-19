//! Развязка ASR и диаризации + сверка по перекрытию (задачи #79/#83, порт whisperX
//! `assign_word_speakers`).
//!
//! Идея: транскрибируем и диаризуем НЕЗАВИСИМО, затем каждой реплике ASR назначаем спикера по
//! МАКСИМАЛЬНОМУ суммарному перекрытию по времени с turn'ами диаризации (argmax по спикеру). Это
//! убирает потерю качества Parakeet на коротких turn'ах (diarize-first режет аудио по границам
//! turn'а до ASR) и делает диаризацию сменяемой. Для дыр (реплика без перекрытия) — `fill_nearest`:
//! ближайший по центру turn.
//!
//! Ускорение: turn'ы диаризации держим как отсортированный по `start` `Vec` + бинарный поиск первого
//! потенциально пересекающегося turn'а (аналог IntervalTree-запроса, O(log n + k) на реплику вместо
//! O(n)). Это чистая арифметика над временами — движки не трогаем.

use crate::Turn;

/// Отсортированный по `start` набор turn'ов диаризации с запросом «все turn'ы, пересекающие [a,b)».
/// Тонкая обёртка над `Vec<Turn>`: реализует «дерево интервалов» как sorted-Vec + бинарный поиск.
/// Для корректной работы бинарного поиска дополнительно храним префиксный максимум `end` — turn'ы
/// сортированы по `start`, но `end` не монотонен, поэтому «первый кандидат слева» находим по
/// max_end_prefix (ни один turn левее не может дотянуться до запроса).
#[derive(Debug, Clone)]
pub struct DiarIndex {
    turns: Vec<Turn>,
    /// max_end_prefix[i] = max(turns[0..=i].end) — для отсечения левого хвоста при запросе.
    max_end_prefix: Vec<f64>,
}

impl DiarIndex {
    /// Построить индекс. Копирует turn'ы, сортирует по `start` (стабильно), считает префиксный max end.
    pub fn new(turns: &[Turn]) -> Self {
        let mut t = turns.to_vec();
        t.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));
        let mut max_end_prefix = Vec::with_capacity(t.len());
        let mut run = f64::NEG_INFINITY;
        for turn in &t {
            run = run.max(turn.end);
            max_end_prefix.push(run);
        }
        Self { turns: t, max_end_prefix }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    #[inline]
    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    /// Индекс первого turn'а, который МОЖЕТ пересечь [a, ..) — т.е. первый i с max_end_prefix[i] > a.
    /// Всё левее гарантированно кончается до a. Бинарный поиск по монотонному max_end_prefix.
    fn first_candidate(&self, a: f64) -> usize {
        // ищем наименьший i: max_end_prefix[i] > a
        let mut lo = 0usize;
        let mut hi = self.turns.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.max_end_prefix[mid] > a {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// Спикер для реплики [start,end): argmax суммарного перекрытия по спикеру. Возвращает
    /// `Some(speaker)` при наличии перекрытия, иначе `None` (тогда вызвать [`Self::nearest`]).
    pub fn speaker_by_overlap(&self, start: f64, end: f64) -> Option<i32> {
        if self.turns.is_empty() || end <= start {
            return None;
        }
        use std::collections::HashMap;
        let mut acc: HashMap<i32, f64> = HashMap::new();
        // с первого кандидата идём вправо, пока turn.start < end (дальше пересечений быть не может,
        // т.к. отсортировано по start)
        let from = self.first_candidate(start);
        for t in &self.turns[from..] {
            if t.start >= end {
                break;
            }
            let ov = end.min(t.end) - start.max(t.start);
            if ov > 0.0 {
                *acc.entry(t.speaker).or_insert(0.0) += ov;
            }
        }
        // argmax по перекрытию; тай-брейк — меньший id спикера (детерминизм).
        acc.into_iter()
            .max_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.0.cmp(&a.0)) // при равном перекрытии предпочесть МЕНЬШИЙ id
            })
            .map(|(spk, _)| spk)
    }

    /// Суммарное перекрытие интервала [start, end) с turn'ами целевого спикера `target_spk`.
    pub fn turn_overlap(&self, start: f64, end: f64, target_spk: i32) -> f64 {
        if self.turns.is_empty() || end <= start {
            return 0.0;
        }
        let from = self.first_candidate(start);
        let mut total = 0.0;
        for t in &self.turns[from..] {
            if t.start >= end {
                break;
            }
            if t.speaker == target_spk {
                let ov = end.min(t.end) - start.max(t.start);
                if ov > 0.0 {
                    total += ov;
                }
            }
        }
        total
    }

    /// Ближайший спикер по центру реплики — фолбэк для реплик без перекрытия (fill_nearest).
    pub fn nearest(&self, start: f64, end: f64) -> Option<i32> {
        if self.turns.is_empty() {
            return None;
        }
        let mid = (start + end) / 2.0;
        self.turns
            .iter()
            .min_by(|a, b| {
                let da = (mid - (a.start + a.end) / 2.0).abs();
                let db = (mid - (b.start + b.end) / 2.0).abs();
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|t| t.speaker)
    }

    /// Назначить спикера реплике: max-overlap, при отсутствии перекрытия — ближайший, при пустой
    /// диаризации — 0 (тот же single-speaker контракт, что у ASR/analyze). Замена/дополнение линейного
    /// `speaker_for` в analyze.rs — та же семантика, но O(log n + k) и с fill_nearest для дыр.
    pub fn assign(&self, start: f64, end: f64) -> i32 {
        self.speaker_by_overlap(start, end)
            .or_else(|| self.nearest(start, end))
            .unwrap_or(0)
    }

    /// Найти акустический конец реплики спикера, охватывающей `start`.
    /// Если спикер говорит несколькими turn'ами подряд (с паузами < 0.6с), находит конец всей цепочки.
    pub fn active_turn_end(&self, start: f64, speaker: i32) -> Option<f64> {
        if self.turns.is_empty() {
            return None;
        }
        let from = self.first_candidate((start - 0.5).max(0.0));
        let mut cur_end: Option<f64> = None;
        for t in &self.turns[from..] {
            if t.speaker != speaker {
                continue;
            }
            if let Some(end) = cur_end {
                // Если цепочка реплик этого спикера продолжается с небольшим зазором (до 0.6с)
                if t.start <= end + 0.6 {
                    cur_end = Some(end.max(t.end));
                    continue;
                } else if t.start > end + 0.6 {
                    break;
                }
            } else if t.start <= start + 0.5 && t.end >= (start - 0.3).max(0.0) {
                cur_end = Some(t.end);
            }
        }
        cur_end
    }

    /// Найти самую позднюю границу конца чужого спикера до (или на) `start`.
    /// Используется для ограничения расширения начала реплики влево: если чужой turn закончился
    /// перед `start`, возвращает его `end`; если чужой turn перекрывает `start` (`t.start < start < t.end`),
    /// возвращает `Some(start)`, запрещая сдвиг влево.
    pub fn prev_other_speaker_end(&self, start: f64, speaker: i32) -> Option<f64> {
        if self.turns.is_empty() {
            return None;
        }
        let mut limit: Option<f64> = None;
        for t in &self.turns {
            if t.start >= start {
                break;
            }
            if t.speaker == speaker {
                continue;
            }
            let end_clamped = t.end.min(start);
            limit = Some(limit.map_or(end_clamped, |cur| cur.max(end_clamped)));
        }
        limit
    }

    /// Найти самую раннюю границу начала чужого спикера после (или на) `end`.
    /// Используется для ограничения расширения хвоста реплики вправо: если чужой turn начинается
    /// после `end`, возвращает его `start`; если чужой turn перекрывает `end` (`t.start < end < t.end`),
    /// возвращает `Some(end)`, запрещая сдвиг вправо.
    pub fn next_other_speaker_start(&self, end: f64, speaker: i32) -> Option<f64> {
        if self.turns.is_empty() {
            return None;
        }
        let from = self.first_candidate(end);
        let mut limit: Option<f64> = None;
        for t in &self.turns[from..] {
            if t.speaker == speaker {
                continue;
            }
            if t.end <= end {
                continue;
            }
            let start_clamped = t.start.max(end);
            limit = Some(limit.map_or(start_clamped, |cur| cur.min(start_clamped)));
            if t.start >= end {
                break;
            }
        }
        limit
    }
}

/// Удобный свободный вызов: спикер для одной реплики по срезу turn'ов (строит временный индекс).
/// Для многих реплик предпочитайте [`DiarIndex::new`] один раз + [`DiarIndex::assign`] в цикле.
pub fn speaker_for_overlap(start: f64, end: f64, turns: &[Turn]) -> i32 {
    DiarIndex::new(turns).assign(start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(start: f64, end: f64, speaker: i32) -> Turn {
        Turn { start, end, speaker }
    }

    #[test]
    fn picks_max_overlap_speaker() {
        // реплика [1,4]; спикер 0 покрывает [0,2] (перекрытие 1с), спикер 1 покрывает [2,5] (2с) -> 1
        let turns = vec![t(0.0, 2.0, 0), t(2.0, 5.0, 1)];
        let idx = DiarIndex::new(&turns);
        assert_eq!(idx.assign(1.0, 4.0), 1);
    }

    #[test]
    fn tie_break_prefers_smaller_id() {
        // равное перекрытие 1с каждому -> детерминированно меньший id (0)
        let turns = vec![t(0.0, 2.0, 0), t(2.0, 4.0, 1)];
        let idx = DiarIndex::new(&turns);
        assert_eq!(idx.assign(1.0, 3.0), 0);
    }

    #[test]
    fn fill_nearest_when_no_overlap() {
        // реплика [10,11] не пересекает ни один turn -> ближайший по центру: [8,9](центр8.5) ближе,
        // чем [0,1](центр0.5) -> спикер 1
        let turns = vec![t(0.0, 1.0, 0), t(8.0, 9.0, 1)];
        let idx = DiarIndex::new(&turns);
        assert_eq!(idx.speaker_by_overlap(10.0, 11.0), None);
        assert_eq!(idx.assign(10.0, 11.0), 1);
    }

    #[test]
    fn empty_diar_is_single_speaker_zero() {
        let idx = DiarIndex::new(&[]);
        assert!(idx.is_empty());
        assert_eq!(idx.assign(1.0, 2.0), 0);
    }

    #[test]
    fn binary_search_matches_linear_scan() {
        // случайно-подобный набор turn'ов; сверяем sorted-Vec+binsearch с наивным линейным argmax
        let turns = vec![
            t(0.0, 3.0, 0),
            t(2.5, 4.0, 1),
            t(4.0, 10.0, 2),
            t(9.5, 12.0, 0),
            t(12.0, 20.0, 1),
            t(6.0, 6.2, 3), // короткий turn внутри чужого — end не монотонен
        ];
        let idx = DiarIndex::new(&turns);
        // наивный argmax
        let linear = |s: f64, e: f64| -> i32 {
            use std::collections::HashMap;
            let mut acc: HashMap<i32, f64> = HashMap::new();
            for tt in &turns {
                let ov = e.min(tt.end) - s.max(tt.start);
                if ov > 0.0 {
                    *acc.entry(tt.speaker).or_insert(0.0) += ov;
                }
            }
            acc.into_iter()
                .max_by(|a, b| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(b.0.cmp(&a.0))
                })
                .map(|(spk, _)| spk)
                .unwrap_or(0)
        };
        for &(s, e) in &[(1.0, 3.5), (5.0, 11.0), (6.0, 6.1), (13.0, 19.0), (3.0, 4.5)] {
            assert_eq!(idx.assign(s, e), linear(s, e), "разошлось на [{s},{e}]");
        }
    }

    #[test]
    fn first_candidate_skips_left_tail() {
        // turn'ы, кончающиеся до запроса, не должны попадать в перекрытие
        let turns = vec![t(0.0, 1.0, 0), t(1.0, 2.0, 0), t(50.0, 60.0, 1)];
        let idx = DiarIndex::new(&turns);
        assert_eq!(idx.assign(52.0, 58.0), 1);
    }

    #[test]
    fn active_turn_end_finds_correct_boundary() {
        let turns = vec![t(13.4, 15.3, 0), t(15.5, 15.8, 0), t(24.9, 27.0, 1)];
        let idx = DiarIndex::new(&turns);
        assert_eq!(idx.active_turn_end(13.5, 0), Some(15.8));
        assert_eq!(idx.active_turn_end(24.9, 1), Some(27.0));
        assert_eq!(idx.active_turn_end(18.0, 0), None);
    }

    #[test]
    fn other_speaker_bounds_prevent_bleed_and_handle_overlap() {
        let turns = vec![t(0.0, 2.0, 0), t(2.05, 4.0, 1), t(3.8, 5.0, 2)];
        let idx = DiarIndex::new(&turns);

        // Начало реплики спикера 1: чужой спикер 0 закончился в 2.0
        assert_eq!(idx.prev_other_speaker_end(2.08, 1), Some(2.0));
        // Начало первой реплики спикера 0: чужих спикеров раньше нет
        assert_eq!(idx.prev_other_speaker_end(0.05, 0), None);
        // Перекрытие: чужой спикер 1 ещё говорит на start=3.9 спикера 2 -> запрет сдвига влево
        assert_eq!(idx.prev_other_speaker_end(3.9, 2), Some(3.9));

        // Конец реплики спикера 0: чужой спикер 1 начинается в 2.05
        assert_eq!(idx.next_other_speaker_start(1.98, 0), Some(2.05));
        // Перекрытие: чужой спикер 2 уже начал говорить на end=3.95 спикера 1 -> запрет сдвига вправо
        assert_eq!(idx.next_other_speaker_start(3.95, 1), Some(3.95));
        // Конец последней реплики: чужих спикеров позже нет
        assert_eq!(idx.next_other_speaker_start(4.9, 2), None);
    }
}
