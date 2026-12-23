import { AlertTriangle, Check, Loader2, RefreshCw, ServerOff } from 'lucide-react';

export type FirelineLoaderMode =
  | 'boot'
  | 'scenario'
  | 'simulation'
  | 'blackout_replay'
  | 'forecast'
  | 'transition';

interface FirelineLoaderProps {
  mode: FirelineLoaderMode;
  title?: string;
  subtitle?: string;
  /** Truthful backend-reported completed steps; omit to render indeterminate sweep. */
  stepsCompleted?: number;
  /** Truthful backend-reported total steps; omit to render indeterminate sweep. */
  totalSteps?: number;
  compact?: boolean;
  fullScreen?: boolean;
}

const MODE_META: Record<
  FirelineLoaderMode,
  { eyebrow: string; title: string; subtitle: string; accent: string }
> = {
  boot: {
    eyebrow: 'Wildfire Intelligence Command',
    title: 'Connecting to FIRELINE backend',
    subtitle: 'Checking live engine health and preparing the digital twin workspace.',
    accent: '#EA6A25',
  },
  scenario: {
    eyebrow: 'Scenario Loading',
    title: 'Loading terrain & scenario data',
    subtitle: 'Synchronising elevation, land-cover masks, weather series, and fleet positions.',
    accent: '#F0B44C',
  },
  simulation: {
    eyebrow: 'Simulation Engine',
    title: 'Preparing initial simulation',
    subtitle: 'Executing spread physics, fuel conservation, and containment checks on the backend.',
    accent: '#EA6A25',
  },
  blackout_replay: {
    eyebrow: 'BLACKOUT Intelligence',
    title: 'Replaying causal sensor streams',
    subtitle: 'Filtering thermal and weather packets strictly by arrival time.',
    accent: '#F0B44C',
  },
  forecast: {
    eyebrow: 'Probabilistic Replay',
    title: 'Computing belief & horizon estimates',
    subtitle: 'Updating current-state confidence, +30/+60 min forecasts, and advisory comparison.',
    accent: '#55B7AA',
  },
  transition: {
    eyebrow: 'Geospatial Viewport',
    title: 'Initialising 3D terrain view',
    subtitle: 'Binding authoritative 64×64 backend layers to the renderer.',
    accent: '#55B7AA',
  },
};

/**
 * Domain-crafted FIRELINE loading indicator featuring subtle topographic contours,
 * a fine 64×64 grid reticle, and a restrained ember/sensor sweep.
 * Displays truthful backend progress percentages ONLY when real step counts are supplied.
 */
export function FirelineLoader({
  mode,
  title,
  subtitle,
  stepsCompleted,
  totalSteps,
  compact = false,
  fullScreen = false,
}: FirelineLoaderProps) {
  const meta = MODE_META[mode];
  const hasTruthfulProgress =
    typeof stepsCompleted === 'number' &&
    typeof totalSteps === 'number' &&
    Number.isFinite(stepsCompleted) &&
    Number.isFinite(totalSteps) &&
    totalSteps > 0;
  const clampedPct = hasTruthfulProgress
    ? Math.max(0, Math.min(100, Math.round((stepsCompleted! / totalSteps!) * 100)))
    : null;

  const wrapperCls = fullScreen
    ? 'flex h-dvh w-screen flex-col items-center justify-center bg-[#090E14] px-4 py-8 text-center'
    : compact
      ? 'flex flex-col items-center justify-center gap-3 rounded-xl border border-border-subtle bg-[#0B1117]/92 px-4 py-6 text-center backdrop-blur-sm'
      : 'flex flex-1 flex-col items-center justify-center bg-[#0B1117] px-4 py-10 text-center';

  const svgSize = compact ? 84 : 132;
  const sweepId = `fl-sweep-${mode}`;

  return (
    <div
      role="status"
      aria-live="polite"
      aria-busy="true"
      className={wrapperCls}
    >
      <div className="relative flex flex-col items-center">
        <div
          className="relative flex items-center justify-center rounded-full border border-white/10 bg-[#0D141C] shadow-[0_0_40px_rgba(234,106,37,0.10)]"
          style={{ width: svgSize, height: svgSize }}
        >
          <svg
            width={svgSize}
            height={svgSize}
            viewBox="0 0 120 120"
            className="overflow-visible"
            aria-hidden="true"
          >
            <defs>
              <linearGradient id={sweepId} x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor={meta.accent} stopOpacity="0" />
                <stop offset="100%" stopColor={meta.accent} stopOpacity="0.65" />
              </linearGradient>
              <clipPath id={`${sweepId}-clip`}>
                <circle cx="60" cy="60" r="52" />
              </clipPath>
            </defs>

            {/* Fine 64x64 grid motif inside circular reticle */}
            <g clipPath={`url(#${sweepId}-clip)`} stroke="#233443" strokeWidth="0.6" opacity="0.65">
              {[24, 36, 48, 60, 72, 84, 96].map((pos) => (
                <g key={pos}>
                  <line x1={pos} y1="8" x2={pos} y2="112" />
                  <line x1="8" y1={pos} x2="112" y2={pos} />
                </g>
              ))}
            </g>

            {/* Subtle topographic contour geometry */}
            <g fill="none" stroke="#3B5163" strokeWidth="0.9" opacity="0.65">
              <ellipse cx="60" cy="60" rx="48" ry="44" transform="rotate(-12 60 60)" />
              <ellipse cx="61" cy="58" rx="36" ry="30" transform="rotate(16 61 58)" />
              <ellipse cx="59" cy="62" rx="22" ry="18" transform="rotate(-8 59 62)" stroke="#5C4434" />
            </g>

            {/* Restrained radar / sensor sweep */}
            <g className="fl-radar-sweep">
              <path
                d="M60 60 L60 8 A52 52 0 0 1 104 34 Z"
                fill={`url(#${sweepId})`}
                opacity="0.45"
              />
              <line
                x1="60"
                y1="60"
                x2="60"
                y2="8"
                stroke={meta.accent}
                strokeWidth="1.4"
                strokeLinecap="round"
                opacity="0.9"
              />
            </g>

            {/* Outer tactical tick marks */}
            <circle cx="60" cy="60" r="52" fill="none" stroke="#2D4050" strokeWidth="1" />
            <circle cx="60" cy="60" r="56" fill="none" stroke="#1E2C38" strokeWidth="0.8" strokeDasharray="3 6" />

            {/* Breathing ember core */}
            <circle
              cx="60"
              cy="60"
              r="7"
              fill={meta.accent}
              opacity="0.22"
              className="fl-ember-breathe"
            />
            <circle cx="60" cy="60" r="3" fill={meta.accent} />
          </svg>
        </div>

        <div className={compact ? 'mt-3 max-w-xs' : 'mt-5 max-w-md'}>
          <div className="text-[11px] font-semibold tracking-[0.14em] text-[#F0B44C] uppercase">
            {meta.eyebrow}
          </div>
          <h2 className={`${compact ? 'mt-1 text-[14px]' : 'mt-1.5 text-[19px]'} font-semibold tracking-tight text-text-primary`}>
            {title ?? meta.title}
          </h2>
          <p className="mt-1 text-[13px] leading-relaxed text-text-muted">
            {subtitle ?? meta.subtitle}
          </p>
        </div>

        {/* Truthful stage checklist on full-screen startup */}
        {fullScreen && (mode === 'boot' || mode === 'scenario' || mode === 'simulation') && (
          <ol className="mt-5 w-72 max-w-[84vw] space-y-2 rounded-xl border border-border-subtle bg-surface/90 p-3.5 text-left text-[12px]">
            {[
              { id: 'boot', label: 'Backend health check' },
              { id: 'scenario', label: 'Scenario catalogue & terrain' },
              { id: 'simulation', label: 'Initial simulation session' },
            ].map((stage, idx) => {
              const stageIdx = mode === 'boot' ? 0 : mode === 'scenario' ? 1 : 2;
              const done = idx < stageIdx;
              const active = idx === stageIdx;
              return (
                <li
                  key={stage.id}
                  className={`flex items-center gap-2.5 ${
                    done ? 'text-[#7DD9BE]' : active ? 'text-text-primary font-medium' : 'text-text-dim'
                  }`}
                >
                  <span className="flex h-4 w-4 shrink-0 items-center justify-center">
                    {done ? (
                      <Check className="h-3.5 w-3.5 text-[#55B7AA]" aria-hidden="true" />
                    ) : active ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-[#EA6A25]" aria-hidden="true" />
                    ) : (
                      <span className="h-1.5 w-1.5 rounded-full bg-border-strong" aria-hidden="true" />
                    )}
                  </span>
                  <span>{stage.label}</span>
                </li>
              );
            })}
          </ol>
        )}

        {/* Truthful progress bar (determinate ONLY when backend step counts exist) */}
        <div className={`${compact ? 'mt-3 w-52' : 'mt-4 w-72 max-w-[84vw]'}`}>
          <div className="h-1 w-full overflow-hidden rounded-full bg-elevated">
            {clampedPct !== null ? (
              <div
                className="h-full rounded-full transition-[width] duration-200"
                style={{ width: `${clampedPct}%`, backgroundColor: meta.accent }}
              />
            ) : (
              <div
                className="fl-indeterminate-bar h-full rounded-full"
                style={{
                  background: `linear-gradient(90deg, transparent, ${meta.accent}, #F0B44C, transparent)`,
                }}
              />
            )}
          </div>
          {clampedPct !== null && (
            <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-text-dim tabular-nums">
              <span>Step {stepsCompleted}/{totalSteps}</span>
              <span className="text-text-secondary">{clampedPct}%</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function FirelinePanelSkeleton({ rows = 4 }: { rows?: number }) {
  return (
    <div className="space-y-2.5 rounded-xl border border-border-subtle bg-surface p-3.5" aria-hidden="true">
      <div className="fl-skeleton h-4 w-1/2 rounded" />
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="fl-skeleton h-3 w-full rounded" style={{ opacity: 1 - i * 0.14 }} />
      ))}
    </div>
  );
}

interface BackendDisconnectedPanelProps {
  message: string;
  apiOrigin?: string;
  onRetry?: () => void;
  fullScreen?: boolean;
  retrying?: boolean;
}

export function BackendDisconnectedPanel({
  message,
  apiOrigin,
  onRetry,
  fullScreen = false,
  retrying = false,
}: BackendDisconnectedPanelProps) {
  return (
    <div
      role="alert"
      className={
        fullScreen
          ? 'flex h-dvh w-screen flex-col items-center justify-center bg-[#090E14] p-6 text-center'
          : 'flex flex-1 flex-col items-center justify-center p-6 text-center'
      }
    >
      <div className="w-full max-w-xl rounded-2xl border border-[#8A3531] bg-[#1E1414] p-6 shadow-2xl">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-[#8A3531] bg-[#2D1817]">
          <ServerOff className="h-6 w-6 text-[#F2A6A2]" aria-hidden="true" />
        </div>
        <div className="mt-3 text-[11px] font-semibold tracking-[0.14em] text-[#F2A6A2] uppercase">
          Connection Unavailable
        </div>
        <h1 className="mt-1.5 text-[20px] font-semibold text-text-primary">
          FIRELINE Backend Disconnected
        </h1>
        <p className="mt-2 text-[13px] leading-relaxed text-text-secondary">
          {message}
        </p>
        <div className="mt-4 rounded-xl border border-[#5B322F] bg-[#140E0E] px-3.5 py-2.5 text-left text-[12px] text-[#E6B8B4]">
          <div>No synthetic values or static offline fixtures were substituted.</div>
          {apiOrigin && (
            <div className="mt-1 break-all font-mono text-[11px] text-text-muted">
              Endpoint: {apiOrigin}
            </div>
          )}
          <div className="mt-2 overflow-x-auto rounded-md bg-black/30 px-2 py-1.5 font-mono text-[11px] text-[#F0B44C] whitespace-nowrap">
            .\.venv\Scripts\python.exe -m fireline.api.server --port 8787
          </div>
        </div>
        {onRetry && (
          <button
            type="button"
            disabled={retrying}
            onClick={onRetry}
            className="mt-5 inline-flex cursor-pointer items-center gap-2 rounded-lg border border-accent bg-accent px-4 py-2 text-[13px] font-semibold text-[#0B1117] transition-colors hover:bg-accent-bright disabled:cursor-not-allowed disabled:opacity-60"
          >
            <RefreshCw className={`h-4 w-4 ${retrying ? 'animate-spin' : ''}`} aria-hidden="true" />
            <span>{retrying ? 'Connecting…' : 'Retry Backend Handshake'}</span>
          </button>
        )}
      </div>
    </div>
  );
}

export function BackendDisconnectedBanner({
  message,
  onRetry,
}: {
  message: string;
  onRetry: () => void;
}) {
  return (
    <div
      role="alert"
      className="z-30 flex flex-wrap items-center justify-between gap-2 border-b border-[#8A3531] bg-[#2B1514] px-4 py-2 text-[12px] text-[#F7C7C3]"
    >
      <div className="flex items-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0 text-[#F2A6A2]" aria-hidden="true" />
        <span className="font-mono text-[11px] font-semibold uppercase">Backend Disconnected</span>
        <span className="text-text-secondary">{message}</span>
      </div>
      <button
        type="button"
        onClick={onRetry}
        className="inline-flex cursor-pointer items-center gap-1 rounded border border-[#A44843] bg-[#3D1F1D] px-2.5 py-1 font-mono text-[11px] font-medium text-[#FAD8D5] hover:bg-[#4F2825]"
      >
        <RefreshCw className="h-3 w-3" aria-hidden="true" />
        Retry
      </button>
    </div>
  );
}
