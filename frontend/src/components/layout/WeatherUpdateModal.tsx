import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  CloudOff,
  Play,
  ShieldAlert,
  Wind,
  X,
} from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import type { SessionWeatherRecordPoint } from '../../types/fireline';

type ModalTab = 'records' | 'synthetic' | 'policy';

const CONTINUATION_POLICIES = [
  {
    value: 'CONTINUE_FORECAST',
    label: 'CONTINUE_FORECAST',
    hint: 'Use observed records when present, then causal forecast records; pause cleanly if exhausted.',
  },
  {
    value: 'CONTINUE_OBSERVED',
    label: 'CONTINUE_OBSERVED',
    hint: 'Strict observed weather only; pauses immediately when observed steps end.',
  },
  {
    value: 'CONTINUE_SYNTHETIC',
    label: 'CONTINUE_SYNTHETIC',
    hint: 'Generate deterministic synthetic weather beyond observed/forecast coverage (explicit opt-in on Real Ooty).',
  },
  {
    value: 'PAUSE_WEATHER_UNAVAILABLE',
    label: 'PAUSE_WEATHER_UNAVAILABLE',
    hint: 'Halt cleanly whenever observed records do not cover the next step.',
  },
] as const;

function windFromToDeg(fromDeg: number): number {
  return ((fromDeg + 180) % 360 + 360) % 360;
}

export function WeatherUpdateModal() {
  const {
    weatherModalOpen,
    setWeatherModalOpen,
    sessionId,
    sessionStatus,
    sessionProgress,
    sessionMeta,
    sessionBusy,
    terrain,
    dataMode,
    updateSessionWeather,
    togglePlay,
  } = useCommand();

  const cov = sessionMeta.weatherCoverage;
  const missingRep = sessionMeta.weatherMissingReport;
  const isRealDataset = Boolean(cov?.is_real_dataset || dataMode === 'MODE_C_REAL_DEMO_SIM');
  const stepMinutes = terrain?.grid.step_minutes ?? cov?.step_minutes ?? 10;
  const lastWeather =
    terrain && terrain.weather.length > 0
      ? terrain.weather[terrain.weather.length - 1]
      : undefined;

  const defaultStart =
    typeof cov?.first_missing_step === 'number'
      ? cov.first_missing_step
      : terrain?.weather.length ?? sessionProgress.stepsCompleted;
  const defaultEnd = Math.max(
    defaultStart,
    (sessionMeta.operationalHorizonSteps ?? sessionProgress.totalSteps) - 1,
  );

  const [tab, setTab] = useState<ModalTab>('records');
  const [policy, setPolicy] = useState<string>(
    sessionMeta.weatherContinuationPolicy ?? 'CONTINUE_FORECAST',
  );
  const [recordCategory, setRecordCategory] = useState<'FORECAST' | 'OBSERVED'>('FORECAST');
  const [startStep, setStartStep] = useState<number>(defaultStart);
  const [endStep, setEndStep] = useState<number>(defaultEnd);
  const [windSpeedMs, setWindSpeedMs] = useState<number>(
    lastWeather?.wind_speed_m_s ?? 6.5,
  );
  const [windFromDeg, setWindFromDeg] = useState<number>(
    Math.round(lastWeather?.wind_direction_from_deg ?? 245),
  );
  const [temperatureC, setTemperatureC] = useState<number>(
    lastWeather?.temperature_c ?? 26,
  );
  const [relativeHumidityPct, setRelativeHumidityPct] = useState<number>(
    lastWeather?.relative_humidity_pct ?? 32,
  );
  const [windSpeedStdMs, setWindSpeedStdMs] = useState<string>('1.2');
  const [windDirStdDeg, setWindDirStdDeg] = useState<string>('15');
  const [preserveBaseline, setPreserveBaseline] = useState<boolean>(true);
  const [requireHumidity, setRequireHumidity] = useState<boolean>(false);
  const [requireTemperature, setRequireTemperature] = useState<boolean>(false);

  const [synthSeed, setSynthSeed] = useState<number>(42);
  const [synthStartStep, setSynthStartStep] = useState<number>(defaultStart);
  const [synthWindSpeed, setSynthWindSpeed] = useState<number>(
    lastWeather?.wind_speed_m_s ?? 5.5,
  );
  const [synthWindDir, setSynthWindDir] = useState<number>(
    Math.round(lastWeather?.wind_direction_from_deg ?? 240),
  );
  const [allowOnRealDataset, setAllowOnRealDataset] = useState<boolean>(false);

  const [localError, setLocalError] = useState<string | null>(null);
  const [successNote, setSuccessNote] = useState<string | null>(null);

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!weatherModalOpen) return;
    setLocalError(null);
    setSuccessNote(null);
    const nextStart =
      typeof cov?.first_missing_step === 'number'
        ? cov.first_missing_step
        : terrain?.weather.length ?? sessionProgress.stepsCompleted;
    const nextEnd = Math.max(
      nextStart,
      (sessionMeta.operationalHorizonSteps ?? sessionProgress.totalSteps) - 1,
    );
    setStartStep(nextStart);
    setEndStep(nextEnd);
    setSynthStartStep(nextStart);
    setPolicy(sessionMeta.weatherContinuationPolicy ?? 'CONTINUE_FORECAST');
    setAllowOnRealDataset(false);
  }, [
    weatherModalOpen,
    cov?.first_missing_step,
    sessionMeta.operationalHorizonSteps,
    sessionMeta.weatherContinuationPolicy,
    sessionProgress.stepsCompleted,
    sessionProgress.totalSteps,
    terrain?.weather.length,
  ]);

  useEffect(() => {
    if (!weatherModalOpen) return;
    prevFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;

    const raf = window.requestAnimationFrame(() => {
      closeBtnRef.current?.focus();
    });

    const getFocusable = () => {
      const root = dialogRef.current;
      if (!root) return [];
      return Array.from(
        root.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((el) => el.offsetParent !== null);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setWeatherModalOpen(false);
        return;
      }
      if (e.key === 'Tab') {
        const items = getFocusable();
        if (items.length === 0) return;
        const first = items[0];
        const last = items[items.length - 1];
        const active = document.activeElement as HTMLElement | null;
        if (e.shiftKey) {
          if (!active || !dialogRef.current?.contains(active) || active === first) {
            e.preventDefault();
            last.focus();
          }
        } else {
          if (!active || !dialogRef.current?.contains(active) || active === last) {
            e.preventDefault();
            first.focus();
          }
        }
      }
    };

    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('keydown', onKeyDown, true);
      prevFocusRef.current?.focus?.();
    };
  }, [weatherModalOpen, setWeatherModalOpen]);

  if (!weatherModalOpen || !sessionId) return null;

  const buildBaselineRecords = (cutoffStep: number) => {
    if (!preserveBaseline || !terrain) return { observed: [], forecasts: [], uiPoints: [] as SessionWeatherRecordPoint[] };
    const observed: Array<Record<string, unknown>> = [];
    const forecasts: Array<Record<string, unknown>> = [];
    const uiPoints: SessionWeatherRecordPoint[] = [];
    for (const w of terrain.weather) {
      if (w.step >= cutoffStep) continue;
      const rec = {
        step: w.step,
        temperature_c: w.temperature_c,
        relative_humidity_pct: w.relative_humidity_pct,
        wind_speed_m_s: w.wind_speed_m_s,
        wind_direction_from_deg: w.wind_direction_from_deg,
        precipitation_mm_per_10min: w.precipitation_mm_per_10min,
        source: isRealDataset ? 'estimated_dry_season_profile' : 'session_baseline_schedule',
      };
      if (isRealDataset) {
        forecasts.push({ ...rec, issue_step: 0, forecast_id: `baseline_est_${w.step}` });
        uiPoints.push({ ...w, category: 'ESTIMATED', source: rec.source });
      } else {
        observed.push(rec);
        uiPoints.push({ ...w, category: 'OBSERVED', source: rec.source });
      }
    }
    return { observed, forecasts, uiPoints };
  };

  const handleSubmit = async (autoResume: boolean) => {
    setLocalError(null);
    setSuccessNote(null);

    try {
      if (tab === 'records') {
        if (!Number.isInteger(startStep) || !Number.isInteger(endStep) || startStep < 0 || endStep < startStep) {
          setLocalError('Step range must satisfy 0 <= start step <= end step.');
          return;
        }
        if (endStep - startStep > 400) {
          setLocalError('Submit at most 400 steps per update to stay within payload limits.');
          return;
        }
        if (!Number.isFinite(windSpeedMs) || windSpeedMs < 0 || windSpeedMs > 80) {
          setLocalError('Wind speed must be finite and between 0 and 80 m/s.');
          return;
        }
        if (!Number.isFinite(windFromDeg) || windFromDeg < 0 || windFromDeg >= 360) {
          setLocalError('Wind direction FROM must be between 0° and 359°.');
          return;
        }
        if (!Number.isFinite(temperatureC) || temperatureC <= -100 || temperatureC >= 100) {
          setLocalError('Temperature must be strictly between -100°C and 100°C.');
          return;
        }
        if (!Number.isFinite(relativeHumidityPct) || relativeHumidityPct < 0 || relativeHumidityPct > 100) {
          setLocalError('Relative humidity must be between 0% and 100%.');
          return;
        }

        const wsStd = windSpeedStdMs.trim() === '' ? null : Number(windSpeedStdMs);
        const wdStd = windDirStdDeg.trim() === '' ? null : Number(windDirStdDeg);
        if (wsStd !== null && (!Number.isFinite(wsStd) || wsStd < 0)) {
          setLocalError('Wind speed uncertainty std dev must be >= 0.');
          return;
        }
        if (wdStd !== null && (!Number.isFinite(wdStd) || wdStd < 0 || wdStd > 180)) {
          setLocalError('Wind direction uncertainty std dev must be between 0° and 180°.');
          return;
        }

        const base = buildBaselineRecords(startStep);
        const newObs = [...base.observed];
        const newFc = [...base.forecasts];
        const uiPoints: SessionWeatherRecordPoint[] = [...base.uiPoints];
        const issueStep = Math.max(0, Math.min(startStep, sessionProgress.stepsCompleted));

        for (let s = startStep; s <= endStep; s++) {
          const item = {
            step: s,
            temperature_c: temperatureC,
            relative_humidity_pct: relativeHumidityPct,
            wind_speed_m_s: windSpeedMs,
            wind_direction_from_deg: windFromDeg,
            precipitation_mm_per_10min: 0,
            source:
              recordCategory === 'OBSERVED'
                ? 'operator_observed_api'
                : 'operator_forecast_api',
          };
          if (recordCategory === 'OBSERVED') {
            newObs.push(item);
          } else {
            newFc.push({
              ...item,
              issue_step: issueStep,
              forecast_id: `op_fc_s${issueStep}_${s}`,
              uncertainty_wind_speed_std: wsStd ?? undefined,
              uncertainty_wind_dir_std_deg: wdStd ?? undefined,
              uncertainty_note:
                wsStd !== null || wdStd !== null
                  ? `FORECAST_STD_WS_${wsStd ?? 0}_WD_${wdStd ?? 0}`
                  : 'OPERATOR_SUPPLIED_FORECAST',
            });
          }
          uiPoints.push({
            step: s,
            elapsed_minutes: s * stepMinutes,
            temperature_c: temperatureC,
            relative_humidity_pct: relativeHumidityPct,
            wind_speed_m_s: windSpeedMs,
            wind_direction_from_deg: windFromDeg,
            wind_direction_to_deg: windFromToDeg(windFromDeg),
            category: recordCategory,
            uncertainty_wind_speed_std: recordCategory === 'FORECAST' ? wsStd : null,
            uncertainty_wind_dir_std_deg: recordCategory === 'FORECAST' ? wdStd : null,
            source: item.source,
          });
        }

        const effectivePolicy =
          recordCategory === 'FORECAST' && policy === 'CONTINUE_OBSERVED'
            ? 'CONTINUE_FORECAST'
            : policy;

        const resp = await updateSessionWeather(
          {
            timeline: { observed: newObs, forecasts: newFc },
            continuation_policy: effectivePolicy,
            require_humidity: requireHumidity,
            require_temperature: requireTemperature,
          },
          uiPoints,
        );
        if (autoResume && resp.status !== 'PAUSED_WEATHER_UNAVAILABLE' && resp.status !== 'COMPLETED') {
          setWeatherModalOpen(false);
          togglePlay();
          return;
        }
        setSuccessNote(
          `Weather timeline updated (${endStep - startStep + 1} ${recordCategory.toLowerCase()} steps). Session status: ${resp.status}.`,
        );
      } else if (tab === 'synthetic') {
        if (!Number.isFinite(synthWindSpeed) || synthWindSpeed < 0 || synthWindSpeed > 80) {
          setLocalError('Initial wind speed must be between 0 and 80 m/s.');
          return;
        }
        if (!Number.isFinite(synthWindDir) || synthWindDir < 0 || synthWindDir >= 360) {
          setLocalError('Initial wind direction FROM must be between 0° and 359°.');
          return;
        }
        const base = buildBaselineRecords(synthStartStep);
        const uiPoints: SessionWeatherRecordPoint[] = [...base.uiPoints];
        const totalHorizon = sessionMeta.operationalHorizonSteps ?? sessionProgress.totalSteps;
        for (let s = synthStartStep; s < totalHorizon; s++) {
          uiPoints.push({
            step: s,
            elapsed_minutes: s * stepMinutes,
            temperature_c: lastWeather?.temperature_c ?? 26,
            relative_humidity_pct: lastWeather?.relative_humidity_pct ?? 30,
            wind_speed_m_s: synthWindSpeed,
            wind_direction_from_deg: synthWindDir,
            wind_direction_to_deg: windFromToDeg(synthWindDir),
            category: 'SYNTHETIC_FUTURE',
            source: `synthetic_seed_${synthSeed}`,
          });
        }
        const resp = await updateSessionWeather(
          {
            timeline: {
              observed: base.observed,
              forecasts: base.forecasts,
              synthetic_config: {
                seed: synthSeed,
                start_step: synthStartStep,
                initial_wind_speed_m_s: synthWindSpeed,
                initial_wind_direction_from_deg: synthWindDir,
                uncertainty_note: 'SYNTHETIC_UNVALIDATED_FUTURE_WEATHER',
                allow_on_real_dataset: allowOnRealDataset,
              },
            },
            continuation_policy: 'CONTINUE_SYNTHETIC',
            require_humidity: requireHumidity,
            require_temperature: requireTemperature,
          },
          uiPoints,
        );
        if (autoResume && resp.status !== 'PAUSED_WEATHER_UNAVAILABLE' && resp.status !== 'COMPLETED') {
          setWeatherModalOpen(false);
          togglePlay();
          return;
        }
        setSuccessNote(`Synthetic continuation enabled from step ${synthStartStep}. Status: ${resp.status}.`);
      } else {
        const base = buildBaselineRecords(9999);
        const resp = await updateSessionWeather({
          timeline: {
            observed: base.observed,
            forecasts: base.forecasts,
          },
          continuation_policy: policy,
          require_humidity: requireHumidity,
          require_temperature: requireTemperature,
        });
        setSuccessNote(`Continuation policy set to ${policy}. Status: ${resp.status}.`);
      }
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#060A0F]/80 p-3 backdrop-blur-sm sm:p-5"
      role="dialog"
      aria-modal="true"
      aria-labelledby="weather-modal-title"
      onClick={() => setWeatherModalOpen(false)}
    >
      <div
        ref={dialogRef}
        onClick={(e) => e.stopPropagation()}
        className="flex max-h-[92vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-border-strong bg-surface shadow-2xl shadow-black/60"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-border-subtle px-5 py-3.5">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <Wind className="h-4 w-4 text-[#64B0E0]" aria-hidden="true" />
              <h2 id="weather-modal-title" className="text-[17px] font-semibold text-text-primary">
                Session Weather &amp; Horizon Continuity
              </h2>
              {sessionStatus === 'PAUSED_WEATHER_UNAVAILABLE' && (
                <span className="inline-flex items-center gap-1 rounded border border-[#8A5A1E] bg-[#33220E] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#F5C16C]">
                  <CloudOff className="h-3 w-3" aria-hidden="true" />
                  PAUSED
                </span>
              )}
            </div>
            <p className="mt-0.5 text-[12px] text-text-muted">
              Supply explicit observed or causal forecast weather records (`POST /weather`) without silent extrapolation.
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={() => setWeatherModalOpen(false)}
            aria-label="Close weather update modal"
            className="cursor-pointer rounded-lg p-1.5 text-text-muted transition-colors hover:bg-elevated hover:text-text-primary"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-3.5 overflow-y-auto p-4 sm:p-5">
          {/* Weather Coverage Strip */}
          {cov && (
            <div className="grid grid-cols-2 gap-2 rounded-xl border border-border-subtle bg-card p-3 font-mono text-[11px] sm:grid-cols-4 tabular-nums">
              <div>
                <div className="font-sans text-[10.5px] text-text-dim">Covered Until</div>
                <div className="mt-0.5 font-semibold text-text-primary">
                  {cov.covered_until_step !== null ? `Step ${cov.covered_until_step}` : 'None'}
                </div>
              </div>
              <div>
                <div className="font-sans text-[10.5px] text-text-dim">First Missing</div>
                <div className="mt-0.5 font-semibold text-[#F0C46D]">
                  {cov.first_missing_step !== null ? `Step ${cov.first_missing_step}` : 'Covered'}
                </div>
              </div>
              <div>
                <div className="font-sans text-[10.5px] text-text-dim">Obs / Fc / Synth</div>
                <div className="mt-0.5 font-semibold text-text-secondary">
                  {cov.observed_count} / {cov.forecast_count} / {cov.synthetic_count}
                </div>
              </div>
              <div>
                <div className="font-sans text-[10.5px] text-text-dim">Horizon</div>
                <div className="mt-0.5 font-semibold text-accent-bright">
                  {sessionProgress.stepsCompleted}/{sessionProgress.totalSteps} steps
                </div>
              </div>
            </div>
          )}

          {/* Missing Weather Report Banner */}
          {missingRep && (
            <div
              role="note"
              className="flex items-start gap-2 rounded-xl border border-[#8A5A1E] bg-[#261A0B] px-3 py-2.5 text-[12px] text-[#F5C16C]"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div className="min-w-0">
                <div className="font-mono text-[11px] font-semibold">
                  {String(missingRep.reason_code ?? 'WEATHER_INPUT_EXHAUSTED')} · Step{' '}
                  {String(missingRep.step ?? '?')}
                </div>
                <div className="mt-0.5 text-[11.5px] text-[#E6C58D]">
                  {String(missingRep.detail ?? 'No valid weather record covers the next step.')}
                </div>
              </div>
            </div>
          )}

          {/* Tabs */}
          <div
            role="tablist"
            aria-label="Weather update input mode"
            className="grid grid-cols-3 gap-1 rounded-lg border border-border-subtle bg-card p-1 text-[12px] font-medium"
          >
            {(
              [
                { id: 'records', label: 'Forecast / Observed' },
                { id: 'synthetic', label: 'Synthetic Future' },
                { id: 'policy', label: 'Policy Only' },
              ] as Array<{ id: ModalTab; label: string }>
            ).map((t) => {
              const active = tab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => {
                    setTab(t.id);
                    setLocalError(null);
                  }}
                  className={`cursor-pointer rounded-md px-2 py-1.5 text-center transition-colors ${
                    active
                      ? 'bg-accent-soft text-accent-bright ring-1 ring-accent/50'
                      : 'text-text-muted hover:text-text-primary'
                  }`}
                >
                  {t.label}
                </button>
              );
            })}
          </div>

          {/* Tab 1: Forecast / Observed */}
          {tab === 'records' && (
            <div className="space-y-3 rounded-xl border border-border-subtle bg-card p-3.5 text-[12px]">
              <div className="grid gap-3 sm:grid-cols-3">
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Category</span>
                  <select
                    value={recordCategory}
                    onChange={(e) => setRecordCategory(e.target.value as 'FORECAST' | 'OBSERVED')}
                    className="h-9 cursor-pointer rounded-lg border border-border-strong bg-surface px-2.5 text-text-primary"
                  >
                    <option value="FORECAST">FORECAST (Causal Dashed)</option>
                    <option value="OBSERVED">OBSERVED (Solid)</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Start Step</span>
                  <input
                    type="number"
                    min={0}
                    max={1439}
                    value={startStep}
                    onChange={(e) => setStartStep(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">End Step (Inclusive)</span>
                  <input
                    type="number"
                    min={0}
                    max={1439}
                    value={endStep}
                    onChange={(e) => setEndStep(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
              </div>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Wind Speed (m/s)</span>
                  <input
                    type="number"
                    step="0.1"
                    min={0}
                    max={80}
                    value={windSpeedMs}
                    onChange={(e) => setWindSpeedMs(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Wind FROM (°)</span>
                  <input
                    type="number"
                    min={0}
                    max={359}
                    value={windFromDeg}
                    onChange={(e) => setWindFromDeg(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Temp (°C)</span>
                  <input
                    type="number"
                    step="0.5"
                    min={-90}
                    max={90}
                    value={temperatureC}
                    onChange={(e) => setTemperatureC(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Rel. Humidity (%)</span>
                  <input
                    type="number"
                    step="1"
                    min={0}
                    max={100}
                    value={relativeHumidityPct}
                    onChange={(e) => setRelativeHumidityPct(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
              </div>

              {recordCategory === 'FORECAST' && (
                <div className="grid gap-3 rounded-lg border border-border-subtle bg-surface p-2.5 sm:grid-cols-2">
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] font-medium text-text-muted">
                      Wind Speed Uncertainty ±σ (m/s, optional)
                    </span>
                    <input
                      type="number"
                      step="0.1"
                      min={0}
                      max={30}
                      value={windSpeedStdMs}
                      onChange={(e) => setWindSpeedStdMs(e.target.value)}
                      className="h-8 rounded-md border border-border-subtle bg-card px-2 font-mono text-text-primary"
                    />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] font-medium text-text-muted">
                      Wind Dir Uncertainty ±σ (°, optional)
                    </span>
                    <input
                      type="number"
                      step="1"
                      min={0}
                      max={180}
                      value={windDirStdDeg}
                      onChange={(e) => setWindDirStdDeg(e.target.value)}
                      className="h-8 rounded-md border border-border-subtle bg-card px-2 font-mono text-text-primary"
                    />
                  </label>
                </div>
              )}

              <div className="flex flex-wrap gap-x-4 gap-y-2 pt-1 text-[11.5px] text-text-secondary">
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={preserveBaseline}
                    onChange={(e) => setPreserveBaseline(e.target.checked)}
                    className="h-3.5 w-3.5 accent-[#55B7AA]"
                  />
                  <span>Preserve baseline weather steps (0–{Math.max(0, startStep - 1)})</span>
                </label>
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={requireTemperature}
                    onChange={(e) => setRequireTemperature(e.target.checked)}
                    className="h-3.5 w-3.5 accent-[#55B7AA]"
                  />
                  <span>Strict temp validation</span>
                </label>
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={requireHumidity}
                    onChange={(e) => setRequireHumidity(e.target.checked)}
                    className="h-3.5 w-3.5 accent-[#55B7AA]"
                  />
                  <span>Strict RH validation</span>
                </label>
              </div>
            </div>
          )}

          {/* Tab 2: Synthetic Future Continuation */}
          {tab === 'synthetic' && (
            <div className="space-y-3 rounded-xl border border-border-subtle bg-card p-3.5 text-[12px]">
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">RNG Seed</span>
                  <input
                    type="number"
                    min={0}
                    value={synthSeed}
                    onChange={(e) => setSynthSeed(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Start Step</span>
                  <input
                    type="number"
                    min={0}
                    value={synthStartStep}
                    onChange={(e) => setSynthStartStep(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Init Wind (m/s)</span>
                  <input
                    type="number"
                    step="0.1"
                    min={0}
                    max={80}
                    value={synthWindSpeed}
                    onChange={(e) => setSynthWindSpeed(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="font-medium text-text-secondary">Init Dir FROM (°)</span>
                  <input
                    type="number"
                    min={0}
                    max={359}
                    value={synthWindDir}
                    onChange={(e) => setSynthWindDir(Number(e.target.value))}
                    className="h-9 rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-text-primary"
                  />
                </label>
              </div>

              {isRealDataset && (
                <div className="rounded-lg border border-[#8A3531] bg-[#241312] p-3 text-[#F7C7C3]">
                  <div className="flex items-center gap-2 font-semibold">
                    <ShieldAlert className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>Real Ooty Terrain Synthetic Guard</span>
                  </div>
                  <p className="mt-1 text-[11.5px] leading-snug text-[#E6B8B4]">
                    The backend blocks synthetic continuation on real Ooty terrain unless you explicitly opt in for synthetic experimentation.
                  </p>
                  <label className="mt-2 flex cursor-pointer items-center gap-2 text-[11.5px] font-medium text-text-primary">
                    <input
                      type="checkbox"
                      checked={allowOnRealDataset}
                      onChange={(e) => setAllowOnRealDataset(e.target.checked)}
                      className="h-3.5 w-3.5 accent-[#55B7AA]"
                    />
                    <span>Explicit opt-in: allow_on_real_dataset = true</span>
                  </label>
                </div>
              )}
            </div>
          )}

          {/* Tab 3: Policy */}
          {(tab === 'policy' || tab === 'records') && (
            <div className="rounded-xl border border-border-subtle bg-card p-3.5 text-[12px]">
              <label className="flex flex-col gap-1.5">
                <span className="font-medium text-text-secondary">Continuation Policy</span>
                <select
                  value={policy}
                  onChange={(e) => setPolicy(e.target.value)}
                  className="h-9 cursor-pointer rounded-lg border border-border-strong bg-surface px-2.5 font-mono text-[11.5px] text-text-primary"
                >
                  {CONTINUATION_POLICIES.map((p) => (
                    <option key={p.value} value={p.value}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>
              <p className="mt-1.5 text-[11px] text-text-muted">
                {CONTINUATION_POLICIES.find((p) => p.value === policy)?.hint}
              </p>
            </div>
          )}

          {localError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg border border-[#8A3531] bg-[#2B1514] px-3 py-2 text-[12px] text-[#F2A6A2]"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{localError}</span>
            </div>
          )}

          {successNote && (
            <div
              role="status"
              className="flex items-start gap-2 rounded-lg border border-[#2E7563] bg-[#122923] px-3 py-2 text-[12px] text-[#7DD9BE]"
            >
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{successNote}</span>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-border-subtle bg-surface px-5 py-3">
          <button
            type="button"
            onClick={() => setWeatherModalOpen(false)}
            className="cursor-pointer rounded-lg border border-border-strong bg-card px-3.5 py-2 text-[12.5px] font-medium text-text-secondary transition-colors hover:bg-elevated hover:text-text-primary"
          >
            Close
          </button>
          <button
            type="button"
            disabled={sessionBusy}
            onClick={() => void handleSubmit(false)}
            className="cursor-pointer rounded-lg border border-border-strong bg-elevated px-3.5 py-2 text-[12.5px] font-semibold text-text-primary transition-colors hover:border-accent/60 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {sessionBusy ? 'Applying…' : 'Apply Weather'}
          </button>
          {tab !== 'policy' && (
            <button
              type="button"
              disabled={sessionBusy}
              onClick={() => void handleSubmit(true)}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-accent px-4 py-2 text-[12.5px] font-semibold text-[#0A0F15] transition-colors hover:bg-accent-bright disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
              <span>Apply &amp; Resume</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
