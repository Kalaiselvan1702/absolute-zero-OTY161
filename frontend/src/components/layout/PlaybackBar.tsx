import {
  CloudOff,
  FastForward,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Wind,
} from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import { compassLabelFromDeg, formatMinutes } from '../../utils/format';

const SPEEDS = [0.5, 1, 2, 4];

export function PlaybackBar() {
  const {
    activeView,
    currentStep,
    setStep,
    maxStep,
    isPlaying,
    togglePlay,
    resetPlayback,
    advanceLiveStep,
    executeFullSimulation,
    extendHorizon,
    setWeatherModalOpen,
    sessionId,
    sessionStatus,
    sessionMeta,
    sessionBusy,
    sessionProgress,
    backendConnected,
    playbackSpeed,
    setPlaybackSpeed,
    currentFrame,
    terrain,
    scenario,
    activeRun,
    dataMode,
    simulationOverlaysEnabled,
  } = useCommand();

  // Hide Twin simulation timeline on views that do not use simulation playback
  if (activeView === 'blackout' || activeView === 'provenance') {
    return null;
  }

  const weather =
    dataMode !== 'MODE_B_REAL_CONTEXT'
      ? terrain?.weather[Math.min(currentStep, Math.max(0, (terrain?.weather.length ?? 1) - 1))]
      : undefined;
  const windShiftStep = scenario?.wind_shift_step;
  const checkpointStep = activeRun?.dispatch_checkpoint_step;
  const elapsedMin =
    currentFrame?.elapsed_minutes ?? currentStep * (terrain?.grid.step_minutes ?? 10);
  const isWeatherPaused = sessionStatus === 'PAUSED_WEATHER_UNAVAILABLE';
  const isLiveUnfinished = Boolean(sessionId && sessionStatus !== 'COMPLETED' && !isWeatherPaused);
  const weatherGapDetected = Boolean(
    isWeatherPaused ||
      (sessionMeta.weatherCoverage && sessionMeta.weatherCoverage.covers_requested_horizon === false),
  );
  const canExtendHorizon = Boolean(
    sessionId &&
      simulationOverlaysEnabled &&
      backendConnected &&
      !sessionBusy &&
      sessionMeta.terminalStatus !== 'EXTINGUISHED' &&
      sessionMeta.completionReason !== 'EXTINGUISHED_NO_ACTIVE_FIRE' &&
      sessionMeta.maxOperationalHorizonSteps !== null &&
      sessionProgress.totalSteps < sessionMeta.maxOperationalHorizonSteps,
  );
  const handleStepForward = () => {
    if (isLiveUnfinished && currentStep >= maxStep) {
      void advanceLiveStep(1);
    } else {
      setStep(currentStep + 1);
    }
  };
  const speedControlsEnabled = simulationOverlaysEnabled && (maxStep > 0 || isLiveUnfinished);

  return (
    <footer
      aria-label="Simulation timeline and playback controls"
      className="z-20 flex shrink-0 flex-col gap-1.5 border-t border-border-subtle bg-surface px-3 py-2 xl:flex-row xl:items-center xl:gap-3 xl:px-4"
    >
      {/* Transport controls + compact step badge below xl */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={resetPlayback}
            disabled={!simulationOverlaysEnabled || !backendConnected || sessionBusy}
            aria-label="Reset backend simulation to step 0"
            title="Reset authoritative backend session to step 0 (R)"
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border border-border-subtle bg-card text-text-secondary transition-colors hover:border-border-strong hover:text-text-primary disabled:cursor-not-allowed disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => setStep(currentStep - 1)}
            disabled={!simulationOverlaysEnabled || currentStep <= 0 || sessionBusy}
            aria-label="Previous step"
            title="Step back (←)"
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border border-border-subtle bg-card text-text-secondary transition-colors hover:border-border-strong hover:text-text-primary disabled:cursor-not-allowed disabled:opacity-40"
          >
            <SkipBack className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={togglePlay}
            disabled={
              !simulationOverlaysEnabled ||
              !backendConnected ||
              isWeatherPaused ||
              (maxStep <= 0 && !isLiveUnfinished)
            }
            aria-label={isPlaying ? 'Pause simulation playback' : 'Play simulation playback'}
            title={isWeatherPaused ? 'Paused: update weather to resume' : 'Play / Pause (Space)'}
            className={`flex h-8 cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 text-[12px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-40 sm:px-3 ${
              isPlaying
                ? 'border-[#8C6423] bg-[#362916] text-[#F5C975] hover:bg-[#42321B]'
                : 'border-accent bg-accent text-[#0B1117] hover:bg-accent-bright'
            }`}
          >
            {isPlaying ? (
              <>
                <Pause className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                <span>Pause</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                <span>
                  {!isLiveUnfinished && currentStep >= maxStep && maxStep > 0
                    ? 'Replay'
                    : isLiveUnfinished
                      ? 'Step Live'
                      : 'Play'}
                </span>
              </>
            )}
          </button>
          <button
            type="button"
            onClick={handleStepForward}
            disabled={
              !simulationOverlaysEnabled ||
              !backendConnected ||
              sessionBusy ||
              isWeatherPaused ||
              (!isLiveUnfinished && currentStep >= maxStep)
            }
            aria-label={
              isLiveUnfinished && currentStep >= maxStep
                ? 'Advance backend simulation one step'
                : 'Next step'
            }
            title={
              isLiveUnfinished && currentStep >= maxStep
                ? 'Advance live Python engine +1 step (→)'
                : 'Step forward (→)'
            }
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border border-border-subtle bg-card text-text-secondary transition-colors hover:border-border-strong hover:text-text-primary disabled:cursor-not-allowed disabled:opacity-40"
          >
            <SkipForward className="h-3.5 w-3.5" aria-hidden="true" />
          </button>

          {isLiveUnfinished && simulationOverlaysEnabled && (
            <button
              type="button"
              disabled={sessionBusy || !backendConnected}
              onClick={() => void executeFullSimulation()}
              title={`Execute remaining ${sessionProgress.totalSteps - sessionProgress.stepsCompleted} steps and compute comparison on backend`}
              className="inline-flex h-8 cursor-pointer items-center gap-1 rounded-lg border border-[#856124] bg-[#342815] px-2 font-mono text-[10.5px] font-medium text-[#F2C36B] transition-colors hover:bg-[#43331B] disabled:cursor-not-allowed disabled:opacity-40 sm:px-2.5 sm:text-[11px]"
            >
              <FastForward className="h-3 w-3" aria-hidden="true" />
              <span>Run Full</span>
            </button>
          )}
          {canExtendHorizon && (
            <button
              type="button"
              disabled={sessionBusy || !backendConnected}
              onClick={() => void extendHorizon(24)}
              title={`Extend operational horizon (+24 steps, max ${sessionMeta.maxOperationalHorizonSteps ?? 288})`}
              className="inline-flex h-8 cursor-pointer items-center rounded-lg border border-border-subtle bg-card px-2 font-mono text-[10.5px] font-medium text-text-secondary transition-colors hover:border-border-strong hover:text-text-primary disabled:cursor-not-allowed disabled:opacity-40"
            >
              +24
            </button>
          )}
          {sessionId && simulationOverlaysEnabled && (
            <button
              type="button"
              disabled={!backendConnected || sessionBusy}
              onClick={() => setWeatherModalOpen(true)}
              title={
                isWeatherPaused
                  ? 'Weather inputs exhausted — click to supply observed/forecast records and resume'
                  : 'Inspect or update session weather timeline and continuation policy'
              }
              className={`inline-flex h-8 cursor-pointer items-center gap-1 rounded-lg border px-2 font-mono text-[10.5px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                isWeatherPaused
                  ? 'border-[#B87728] bg-[#38250F] text-[#FAD18A] hover:bg-[#473013]'
                  : weatherGapDetected
                    ? 'border-[#8A5A1E] bg-[#2B1D0D] text-[#F2C36B] hover:bg-[#382611]'
                    : 'border-border-subtle bg-card text-text-secondary hover:border-border-strong hover:text-text-primary'
              }`}
            >
              {isWeatherPaused ? (
                <CloudOff className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <Wind className="h-3.5 w-3.5 shrink-0 text-[#64B0E0]" aria-hidden="true" />
              )}
              <span>{isWeatherPaused ? 'Wx Paused' : 'Weather'}</span>
            </button>
          )}
        </div>

        {/* Mobile / Tablet step readout cleanly aligned */}
        <div className="shrink-0 font-mono text-[11px] tabular-nums whitespace-nowrap xl:hidden">
          {simulationOverlaysEnabled ? (
            <>
              <span className="font-semibold text-text-primary">
                Step {String(currentStep).padStart(2, '0')}
              </span>
              <span className="text-text-dim">/{String(maxStep).padStart(2, '0')}</span>
              <span className="ml-1 text-text-muted">({formatMinutes(elapsedMin)})</span>
            </>
          ) : (
            <span className="text-text-muted">Context-Only</span>
          )}
        </div>
      </div>

      {/* Scrubber + desktop step readout + speed/wind */}
      <div className="flex min-w-0 flex-1 flex-col gap-1.5 sm:flex-row sm:items-center sm:gap-3">
        <div className="hidden shrink-0 font-mono text-[12px] tabular-nums whitespace-nowrap xl:block">
          {simulationOverlaysEnabled ? (
            <>
              <span className="font-semibold text-text-primary">
                Step {String(currentStep).padStart(2, '0')}
              </span>
              <span className="text-text-dim">/{String(maxStep).padStart(2, '0')}</span>
              <span className="ml-1.5 text-text-muted">({formatMinutes(elapsedMin)})</span>
            </>
          ) : (
            <span className="text-text-muted">Context-Only (Static)</span>
          )}
        </div>

        <div className="relative flex min-w-0 flex-1 flex-col justify-center">
          {maxStep > 0 && (
            <div className="pointer-events-none relative h-2 w-full">
              {windShiftStep !== null && windShiftStep !== undefined && windShiftStep <= maxStep && (
                <button
                  type="button"
                  aria-label={`Jump to wind shift at Step ${windShiftStep} (${windShiftStep * 10} minutes)`}
                  title={`Wind shift at Step ${windShiftStep} (${windShiftStep * 10} min)`}
                  className="pointer-events-auto absolute bottom-0 -translate-x-1/2 cursor-pointer rounded px-0.5 text-[11px] leading-none text-[#F0B44C] hover:text-[#FDE68A]"
                  style={{ left: `${(windShiftStep / maxStep) * 100}%` }}
                  onClick={() => setStep(windShiftStep)}
                >
                  ▼
                </button>
              )}
              {checkpointStep !== undefined && checkpointStep <= maxStep && (
                <button
                  type="button"
                  aria-label={`Jump to dispatch checkpoint at Step ${checkpointStep} (${checkpointStep * 10} minutes)`}
                  title={`Dispatch checkpoint at Step ${checkpointStep} (${checkpointStep * 10} min)`}
                  className="pointer-events-auto absolute bottom-0 -translate-x-1/2 cursor-pointer rounded px-0.5 text-[11px] leading-none text-accent-bright hover:text-[#A3EFE6]"
                  style={{ left: `${(checkpointStep / maxStep) * 100}%` }}
                  onClick={() => setStep(checkpointStep)}
                >
                  ◆
                </button>
              )}
            </div>
          )}
          <label htmlFor="timeline-scrubber" className="sr-only">
            Simulation step timeline
          </label>
          <input
            id="timeline-scrubber"
            type="range"
            min={0}
            max={Math.max(1, maxStep)}
            step={1}
            value={currentStep}
            disabled={!simulationOverlaysEnabled || maxStep <= 0}
            onChange={(e) => setStep(Number(e.target.value))}
            className="fireline-slider w-full"
          />
          {maxStep > 0 && (
            <div className="hidden flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[10.5px] text-text-dim sm:flex">
              <div className="flex flex-wrap items-center gap-3">
                {windShiftStep !== null && windShiftStep !== undefined && windShiftStep <= maxStep && (
                  <button
                    type="button"
                    onClick={() => setStep(windShiftStep)}
                    className="cursor-pointer font-medium text-[#E6A945] hover:underline"
                  >
                    ▼ Wind shift · Step {windShiftStep}
                  </button>
                )}
                {checkpointStep !== undefined && checkpointStep <= maxStep && (
                  <button
                    type="button"
                    onClick={() => setStep(checkpointStep)}
                    className="cursor-pointer font-medium text-accent-bright hover:underline"
                  >
                    ◆ Dispatch · Step {checkpointStep}
                  </button>
                )}
              </div>
              <span className="font-mono text-[10px] text-text-dim tabular-nums">
                10 min / step
              </span>
            </div>
          )}
        </div>

        {/* Speed + meteorological wind summary */}
        <div className="flex shrink-0 items-center justify-between gap-2.5 sm:justify-end">
          <div
            role="group"
            aria-label="Playback speed"
            className="flex shrink-0 items-center rounded-lg border border-border-subtle bg-card p-0.5"
          >
            {SPEEDS.map((spd) => {
              const active = playbackSpeed === spd;
              return (
                <button
                  key={spd}
                  type="button"
                  disabled={!speedControlsEnabled}
                  onClick={() => setPlaybackSpeed(spd)}
                  aria-pressed={active}
                  className={`rounded-md px-1.5 py-1 font-mono text-[11px] font-medium tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-40 sm:px-2 ${
                    active && speedControlsEnabled
                      ? 'cursor-pointer bg-elevated text-accent-bright'
                      : speedControlsEnabled
                        ? 'cursor-pointer text-text-muted hover:text-text-primary'
                        : 'text-text-dim'
                  }`}
                >
                  {spd}×
                </button>
              );
            })}
          </div>

          {weather ? (
            <div
              className="flex shrink-0 items-center gap-1.5 font-mono text-[11.5px] text-text-secondary tabular-nums whitespace-nowrap"
              title={`${dataMode === 'MODE_C_REAL_DEMO_SIM' ? 'ESTIMATED profile wind — ' : ''}Meteorological wind FROM ${Math.round(weather.wind_direction_from_deg)}° ${compassLabelFromDeg(weather.wind_direction_from_deg)} — fire spreads TO ${Math.round(weather.wind_direction_to_deg)}° ${compassLabelFromDeg(weather.wind_direction_to_deg)}`}
            >
              <Wind className="h-3.5 w-3.5 text-[#64B0E0]" aria-hidden="true" />
              <span>{weather.wind_speed_m_s.toFixed(1)} m/s</span>
              <span className="text-text-muted">
                → {compassLabelFromDeg(weather.wind_direction_to_deg)}
              </span>
              {dataMode === 'MODE_C_REAL_DEMO_SIM' && (
                <span className="rounded border border-[#39728C] bg-[#182E3A] px-1 py-0.5 text-[9px] font-semibold text-[#98D2EB]">
                  EST
                </span>
              )}
            </div>
          ) : (
            <div
              className="flex shrink-0 items-center gap-1.5 font-mono text-[11px] text-text-dim whitespace-nowrap"
              title="No observed weather series is attached in context-only Mode B."
            >
              <Wind className="h-3.5 w-3.5 opacity-60" aria-hidden="true" />
              <span>Wind N/A</span>
            </div>
          )}
        </div>
      </div>
    </footer>
  );
}
