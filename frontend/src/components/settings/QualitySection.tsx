import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { AnimatePresence, motion } from "motion/react";
import {
  AlertTriangle,
  AudioLines,
  Captions,
  Clock,
  Languages,
  Layers,
  Loader2,
  Mic2,
  Scissors,
  ShieldCheck,
  SpellCheck,
  Star,
  Timer,
  VenusAndMars,
  Volume2,
  Wand2,
} from "lucide-react";
import { api } from "../../lib/api";
import { diffSynthSettings, type TimingMode } from "../../lib/synthSettings";
import { useStore } from "../../store";
import SettingSwitch from "./SettingSwitch";

export default function QualitySection() {
  const { t } = useTranslation();
  const [qcAsr, setQcAsr] = useState(false);
  const [timingMode, setTimingMode] = useState<TimingMode>("natural");
  const [qcVoice, setQcVoice] = useState(true);
  const [qcVoiceTimbre, setQcVoiceTimbre] = useState(true);
  const [multitake, setMultitake] = useState(false);
  const [trGender, setTrGender] = useState(true);
  const [trGenderCheck, setTrGenderCheck] = useState(true);
  const [trLatin, setTrLatin] = useState(true);
  const [emoRefOn, setEmoRefOn] = useState(true);
  const [emoRefClean, setEmoRefClean] = useState(false);
  const [emoRefComposite, setEmoRefComposite] = useState(false);
  const [smartRefTrimOn, setSmartRefTrimOn] = useState(true);
  const [pauseSqueezeOn, setPauseSqueezeOn] = useState(true);
  const [voLeadIn, setVoLeadIn] = useState(true);
  const [bench, setBench] = useState(false);
  const [ttsEngine, setTtsEngine] = useState("higgs");
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [markedStaleDone, setMarkedStaleDone] = useState(false);

  const autoCastOn = useStore((s) => s.autoCastOn);
  const setAutoCastOn = useStore((s) => s.setAutoCastOn);
  const activePid = useStore((s) => s.pid);
  const activeProject = useStore((s) => s.project);
  const setProject = useStore((s) => s.setProject);

  useEffect(() => {
    api.capabilities()
      .then((c) => {
        const s = c.selection ?? {};
        setBench(s.bench === "1");
        setQcAsr(s.qc_asr === "1");
        if (s.timing_mode === "natural" || s.timing_mode === "strict" || s.timing_mode === "free") {
          setTimingMode(s.timing_mode);
        } else if (s.qc_duration === "0") {
          setTimingMode("free");
        } else {
          setTimingMode("natural");
        }
        setQcVoice(s.qc_voice !== "0");
        setQcVoiceTimbre(s.qc_voice_timbre !== "0");
        setMultitake(s.multitake === "1");
        setTrGender(s.tr_gender !== "0");
        setTrGenderCheck(s.tr_gender_check !== "0");
        setTrLatin(s.tr_latin !== "0");
        setEmoRefOn(s.emo_ref_on !== "0");
        setEmoRefClean(s.emo_ref_clean === "1");
        setEmoRefComposite(s.emo_ref_composite === "1");
        setSmartRefTrimOn(s.smart_ref_trim !== "0");
        setPauseSqueezeOn(s.pause_squeeze_on !== "0");
        setVoLeadIn(s.vo_lead_in !== "0");
        setTtsEngine(typeof s.tts_engine === "string" && s.tts_engine.trim() ? s.tts_engine.trim() : "higgs");
        if (s.auto_cast_on !== undefined) {
          setAutoCastOn(s.auto_cast_on !== "0");
        }
      })
      .catch(() => {});
  }, [setAutoCastOn]);

  useEffect(() => {
    setMarkedStaleDone(false);
  }, [activePid]);

  const toggle = async (key: string, current: boolean, setter: (v: boolean) => void) => {
    const next = !current;
    setter(next);
    setMarkedStaleDone(false);
    setBusyKey(key);
    try {
      await api.setSelection(key, next ? "1" : "0");
    } catch {
      setter(current); // откат при ошибке
    } finally {
      setBusyKey(null);
    }
  };

  const pickTimingMode = async (next: TimingMode) => {
    if (next === timingMode) return;
    const prev = timingMode;
    setTimingMode(next);
    setMarkedStaleDone(false);
    setBusyKey("timing_mode");
    try {
      await api.setSelection("timing_mode", next);
    } catch {
      setTimingMode(prev); // откат при ошибке
    } finally {
      setBusyKey(null);
    }
  };

  const timingOptions: { id: TimingMode; label: string; recommended?: boolean }[] = [
    { id: "natural", label: t("qc.timingMode.natural", "Естественный"), recommended: true },
    { id: "strict", label: t("qc.timingMode.strict", "Строгий синхрон") },
    { id: "free", label: t("qc.timingMode.free", "Без ускорения") },
  ];

  const timingHint =
    timingMode === "natural"
      ? t(
          "qc.timingMode.naturalHint",
          "Рекомендуется: цель — длительность реплики; фраза в пределах допуска (±5%) не меняется, свободный хвост — только запас. Штатное ускорение до 1.25× (1.30× на коротких), замедление не ниже 0.85×; если реплика не влезает до следующей, применяется экстренное ускорение выше лимита (отмечается значком предупреждения), чтобы не сдвигать соседей."
        )
      : timingMode === "strict"
        ? t(
            "qc.timingMode.strictHint",
            "Точные границы реплики: разрешено ускорение до 4.0× для жёсткого попадания в таймкод (на плотных фразах речь может звучать быстро)."
          )
        : t(
            "qc.timingMode.freeHint",
            "100% чистый выход TTS: без адаптации скорости, без сжатия пауз и без atempo (возможен сдвиг на плотных диалогах)."
          );

  const voicedCount = useMemo(
    () => (activeProject?.segments ?? []).filter((seg) => !seg.dirty && Boolean(seg.ckpt)).length,
    [activeProject],
  );
  const staleKeys = useMemo(() => {
    if (!activePid || !activeProject?.meta?.last_synth_settings || voicedCount === 0) return [];
    return diffSynthSettings(activeProject.meta.last_synth_settings, {
      tts_engine: ttsEngine,
      timing_mode: timingMode,
      emo_ref_on: emoRefOn,
      emo_ref_clean: emoRefClean,
      smart_ref_trim: smartRefTrimOn,
    });
  }, [activePid, activeProject, voicedCount, ttsEngine, timingMode, emoRefOn, emoRefClean, smartRefTrimOn]);

  const markAllForResynth = async () => {
    if (!activePid || !activeProject) return;
    const total = activeProject.segments.length;
    const ok = window.confirm(
      t("qc.timingMode.staleCacheConfirm", {
        count: total,
        defaultValue: `Пометить все фразы проекта (${total}) для повторной озвучки под текущие настройки? Существующий кэш будет пересоздан при следующем запуске озвучки или экспорта.`,
      }),
    );
    if (!ok) return;
    setBusyKey("regen_all");
    try {
      const updated = await api.patch(activePid, { op: "regen_all" });
      setProject(updated);
      setMarkedStaleDone(true);
    } catch {
      // ignore — пользователь увидит прежнее состояние
    } finally {
      setBusyKey(null);
    }
  };

  const groupTitle = "text-[11px] uppercase tracking-[0.14em] text-[var(--color-muted)] font-semibold mb-2";
  const groupCard = "rounded-xl border border-white/[0.08] divide-y divide-white/[0.06] bg-white/[0.035] overflow-hidden";

  return (
    <div className="max-w-3xl space-y-5">
      {/* 1. Контроль и сверка (QC) */}
      <section>
        <div className={groupTitle}>{t("qc.groupQc", "Контроль и сверка (QC)")}</div>
        <div className={groupCard}>
          <SettingSwitch
            icon={Captions}
            label={t("qc.asrTitle", "Проверка текста через ASR (QC)")}
            hint={t("qc.asrDesc", "авто-сверка озвучки через ASR и проверку языка (отключение ускоряет синтез)")}
            tip={t(
              "qc.asrTip",
              "Авто-проверка озвучки относительно текста для озвучки: автодетект языка (ASR + оконный VoxLingua107), чужие слова, утечки оригинала/референса и совпадение текста"
            )}
            on={qcAsr}
            busy={busyKey === "qc_asr"}
            onToggle={() => toggle("qc_asr", qcAsr, setQcAsr)}
          />
          <SettingSwitch
            icon={Star}
            label={t("qc.multitakeTitle", "Multi-take отбор (3 дубля)")}
            hint={t("qc.multitakeDesc", "3 варианта озвучки — выбирается лучший по таймингу (медленнее, но качественнее)")}
            tip="Генерировать 3 варианта озвучки каждой фразы и автоматически выбирать лучший по таймингу"
            on={multitake}
            busy={busyKey === "multitake"}
            onToggle={() => toggle("multitake", multitake, setMultitake)}
          />
        </div>
      </section>

      {/* 2. Перевод (Gemma MT) */}
      <section>
        <div className={groupTitle}>{t("qc.groupTranslation", "Перевод (Gemma MT)")}</div>
        <div className={groupCard}>
          <SettingSwitch
            icon={VenusAndMars}
            label={t("qc.trGender.label", "Пол говорящего для переводчика")}
            hint={t("qc.trGender.hint", "переводчик знает, мужчина или женщина говорит строку")}
            tip={t("qc.trGender.tip")}
            on={trGender}
            busy={busyKey === "tr_gender"}
            onToggle={() => toggle("tr_gender", trGender, setTrGender)}
          />
          <AnimatePresence initial={false}>
            {trGender && (
              <motion.div
                key="tr-gender-check-wrapper"
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                className="overflow-hidden !border-t-0"
              >
                <div className="border-t border-white/[0.06]">
                  <SettingSwitch
                    icon={SpellCheck}
                    label={t("qc.trGenderCheck.label", "Проверять «я сказал / сказала»")}
                    hint={t("qc.trGenderCheck.hint", "строка с формой другого пола уходит на переспрос (русский)")}
                    tip={t("qc.trGenderCheck.tip")}
                    on={trGenderCheck}
                    nested
                    busy={busyKey === "tr_gender_check"}
                    onToggle={() => toggle("tr_gender_check", trGenderCheck, setTrGenderCheck)}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          <SettingSwitch
            icon={Languages}
            label={t("qc.trLatin.label", "Не оставлять английские слова")}
            hint={t("qc.trLatin.hint", "для языков не на латинице: слово исходника латиницей уходит на переспрос")}
            tip={t("qc.trLatin.tip")}
            on={trLatin}
            busy={busyKey === "tr_latin"}
            onToggle={() => toggle("tr_latin", trLatin, setTrLatin)}
          />
        </div>
      </section>

      {/* 2. Интонация и темп речи */}
      <section>
        <div className={groupTitle}>{t("qc.groupVoice", "Интонация и темп речи")}</div>
        <div className={groupCard}>
          <div className="px-3.5 py-3 space-y-2.5">
            <div className="flex items-start gap-3">
              <Clock size={15} className="mt-0.5 shrink-0 text-[var(--color-accent)]" />
              <div className="min-w-0 flex-1">
                <div className="text-[13px] font-medium text-[var(--color-text)]">
                  {t("qc.timingMode.title", "Подгонка хронометража")}
                </div>
                <div className="text-[11px] leading-snug text-[var(--color-muted)]">
                  {t("qc.timingMode.desc", "единая политика темпа речи и укладки фраз в тайминг (рекомендуется «Естественный»)")}
                </div>
              </div>
              {busyKey === "timing_mode" && (
                <Loader2 size={13} className="mt-0.5 shrink-0 animate-spin text-[var(--color-muted)]" />
              )}
            </div>
            <div className="flex flex-wrap gap-1.5 pl-6" role="radiogroup" aria-label={t("qc.timingMode.title", "Подгонка хронометража")}>
              {timingOptions.map((opt) => {
                const active = timingMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    disabled={busyKey === "timing_mode"}
                    onClick={() => pickTimingMode(opt.id)}
                    className={`flex-1 min-w-[120px] px-2.5 py-1.5 rounded-lg text-[12px] font-medium border transition-colors disabled:opacity-50 ${
                      active
                        ? "border-[var(--color-accent)] bg-[color-mix(in_oklab,var(--color-accent)_16%,transparent)] text-[var(--color-text)]"
                        : "border-white/[0.10] bg-white/[0.02] text-[var(--color-muted)] hover:text-[var(--color-text)] hover:border-white/[0.18]"
                    }`}
                  >
                    <span>{opt.label}</span>
                    {opt.recommended && (
                      <span className="ml-1.5 text-[10px] font-semibold uppercase tracking-wide text-[var(--color-accent)]">
                        {t("qc.timingMode.recommended", "рек.")}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
            <div className="pl-6 text-[11px] leading-snug text-[var(--color-muted)]">
              {timingHint}{" "}
              <span className="opacity-75">
                {t(
                  "qc.timingMode.engineNote",
                  "Нативная скорость генерации применяется для Higgs server; для Drama 3 работает политика слота и потолка atempo. Смена режима, Emo-Ref или умной нарезки не сбрасывает готовый кэш озвучки автоматически."
                )}
              </span>
            </div>
            {staleKeys.length > 0 && (
              <div className="ml-6 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-400/25 bg-amber-400/[0.08] px-3 py-2 text-[11px] text-amber-200/95">
                <div className="flex items-start gap-2 min-w-0 flex-1">
                  <AlertTriangle size={13} className="mt-0.5 shrink-0 text-amber-300" />
                  <span className="leading-snug">
                    {t(
                      "qc.timingMode.staleCacheWarn",
                      "Часть озвучки в текущем проекте собрана со старыми настройками ({{keys}}). Кэш не сброшен автоматически — при необходимости пересинтезируйте реплики вручную.",
                      { keys: staleKeys.join(", ") },
                    )}
                  </span>
                </div>
                <button
                  type="button"
                  disabled={busyKey === "regen_all"}
                  onClick={markAllForResynth}
                  className="shrink-0 rounded-md border border-amber-300/35 bg-amber-300/15 px-2.5 py-1 text-[11px] font-medium text-amber-100 hover:bg-amber-300/25 disabled:opacity-50"
                >
                  {busyKey === "regen_all"
                    ? t("common.loading", "…")
                    : t("qc.timingMode.staleCacheResynthBtn", "Пометить к пересинтезу")}
                </button>
              </div>
            )}
            {markedStaleDone && (
              <div className="ml-6 text-[11px] text-emerald-300/90">
                {t(
                  "qc.timingMode.staleCacheDone",
                  "Все фразы помечены к пересинтезу — запустите озвучку или экспорт, чтобы применить новые настройки.",
                )}
              </div>
            )}
          </div>
          <SettingSwitch
            icon={Mic2}
            label={t("qc.emoRefTitle", "Эмоциональный референс сцены (Emo-Ref)")}
            hint={t("qc.emoRefDesc", "копирование интонации, эмоции и подачи оригинала сцены")}
            tip="Перенос эмоций, интонации и подачи прямо из оригинального звука сцены"
            on={emoRefOn}
            busy={busyKey === "emo_ref_on"}
            onToggle={() => toggle("emo_ref_on", emoRefOn, setEmoRefOn)}
          />
          <AnimatePresence initial={false}>
            {emoRefOn && (
              <motion.div
                key="emo-ref-clean-wrapper"
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                className="overflow-hidden !border-t-0"
              >
                <div className="border-t border-white/[0.06]">
                  <SettingSwitch
                    label={t("qc.emoRefCleanTitle", "Умный Emo-Ref (Smart Word-Trim)")}
                    hint={t("qc.emoRefCleanDesc", "чистый срез без вздохов, синхронизация текста при капе и охват восклицаний")}
                    tip="Отсекать предвдохи и фоновый шум по словам Whisper, синхронизировать текст референса при обрезке и сохранять экспрессию коротких восклицаний"
                    on={emoRefClean}
                    nested
                    busy={busyKey === "emo_ref_clean"}
                    onToggle={() => toggle("emo_ref_clean", emoRefClean, setEmoRefClean)}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          <SettingSwitch
            icon={Scissors}
            label={t("settings.smartRefTrim", "Умная нарезка по паузам")}
            hint={t("settings.smartRefTrimHint", "Поиск естественных пауз речи, без обрыва слов")}
            tip="Поиск естественных пауз речи при подготовке голосового референса, предотвращающий обрыв слов на полуслове"
            on={smartRefTrimOn}
            busy={busyKey === "smart_ref_trim"}
            onToggle={() => toggle("smart_ref_trim", smartRefTrimOn, setSmartRefTrimOn)}
          />
          <SettingSwitch
            icon={AudioLines}
            label={t("settings.pauseSqueeze", "Сжатие пауз речи")}
            hint={t("settings.pauseSqueezeDesc", "умное сжатие межсловных пауз перед ускорением")}
            tip={t("settings.pauseSqueezeHint")}
            on={pauseSqueezeOn}
            busy={busyKey === "pause_squeeze_on"}
            onToggle={() => toggle("pause_squeeze_on", pauseSqueezeOn, setPauseSqueezeOn)}
          />
        </div>
      </section>

      {/* Drama 3: контроль голоса и тембра */}
      <section>
        <div className={groupTitle}>{t("qc.groupDrama3", "Drama 3: контроль голоса и тембра")}</div>
        <div className={groupCard}>
          <SettingSwitch
            icon={ShieldCheck}
            label={t("qc.voiceTitle", "Контроль голоса и пола (Voice QC)")}
            hint={t("qc.voiceDesc", "авто-перегенерация при срыве пола (F0) или дрейфе тембра")}
            tip={t("qc.voiceTip", "Проверять стабильность пола по F0 и схожесть тембра через WeSpeaker после синтеза каждой фразы")}
            on={qcVoice}
            busy={busyKey === "qc_voice"}
            onToggle={() => toggle("qc_voice", qcVoice, setQcVoice)}
          />
          <AnimatePresence initial={false}>
            {qcVoice && (
              <motion.div
                key="qc-voice-timbre-wrapper"
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                className="overflow-hidden !border-t-0"
              >
                <div className="border-t border-white/[0.06]">
                  <SettingSwitch
                    label={t("qc.voiceTimbreTitle", "Проверять схожесть тембра (WeSpeaker)")}
                    hint={t("qc.voiceTimbreDesc", "отслеживать дрейф тембра (выкл — проверять только смену пола по F0)")}
                    tip={t("qc.voiceTimbreTip", "Сверять эмбеддинг WeSpeaker с референсом. Отключите, если хотите ловить только смену пола без лишних повторов на характерных голосах.")}
                    on={qcVoiceTimbre}
                    nested
                    busy={busyKey === "qc_voice_timbre"}
                    onToggle={() => toggle("qc_voice_timbre", qcVoiceTimbre, setQcVoiceTimbre)}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          <SettingSwitch
            icon={Layers}
            label={t("qc.emoRefCompositeTitle", "Композитный Emo-Ref (< 3.6 с)")}
            hint={
              emoRefOn
                ? t("qc.emoRefCompositeDesc", "подклеивать длинный чистый якорь перед коротким Emo-Ref для удержания тембра")
                : t("qc.emoRefCompositeDisabledHint", "недоступно при выключенном Emo-Ref")
            }
            tip={t(
              "qc.emoRefCompositeTip",
              "Только для Drama 3: если Emo-Ref короче 3.6 с, перед ним добавляется 4–7 с чистого референса того же голоса (по WeSpeaker + F0). Требует включённого Emo-Ref."
            )}
            on={emoRefComposite}
            disabled={!emoRefOn}
            busy={busyKey === "emo_ref_composite"}
            onToggle={() => {
              if (emoRefOn) {
                toggle("emo_ref_composite", emoRefComposite, setEmoRefComposite);
              }
            }}
          />
        </div>
      </section>

      {/* 3. Звукорежиссура и мастеринг */}
      <section>
        <div className={groupTitle}>{t("qc.groupSound", "Звукорежиссура и мастеринг")}</div>
        <div className={groupCard}>
          <SettingSwitch
            icon={Volume2}
            label={t("settings.voLeadIn", "UN-Закадр: Золотая секунда")}
            hint={t("settings.voLeadInDesc", "задержка вступления диктора после оригинальной фразы")}
            tip={t("settings.voLeadInHint")}
            on={voLeadIn}
            busy={busyKey === "vo_lead_in"}
            onToggle={() => toggle("vo_lead_in", voLeadIn, setVoLeadIn)}
          />
          <SettingSwitch
            icon={Wand2}
            label={t("qc.autoCastTitle", "Автоподбор голосов (Auto-Cast)")}
            hint={t("qc.autoCastDesc", "автоматический подбор голосов из voices/ по тембру и полу персонажей")}
            tip="Автоматический подбор и распределение голосов из voices/ по тембру и полу персонажей"
            on={autoCastOn}
            busy={busyKey === "auto_cast_on"}
            onToggle={() => toggle("auto_cast_on", autoCastOn, setAutoCastOn)}
          />
        </div>
      </section>

      {/* 4. Диагностика */}
      <section>
        <div className={groupTitle}>{t("qc.groupDiag", "Диагностика")}</div>
        <div className={groupCard}>
          <SettingSwitch
            icon={Timer}
            label={t("settings.bench", "Пер-стадийный бенчмарк")}
            hint={t("settings.benchHint", "замер времени каждой стадии (bench.json + журнал)")}
            tip={t("settings.benchHint")}
            on={bench}
            busy={busyKey === "bench"}
            onToggle={() => toggle("bench", bench, setBench)}
          />
        </div>
      </section>
    </div>
  );
}
