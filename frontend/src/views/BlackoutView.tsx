import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Box,
  ChevronDown,
  ChevronUp,
  EyeOff,
  Grid2X2,
  Info,
  RefreshCw,
  ShieldCheck,
  Wind,
} from 'lucide-react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  BackendUnavailableError,
  FirelineApiError,
  firelineApiClient,
} from '../api/client';
import { OpsAnalystPanel } from '../components/blackout/OpsAnalystPanel';
import {
  BackendDisconnectedPanel,
  FirelineLoader,
} from '../components/shared/FirelineLoader';
import type {
  BlackoutFixtureManifest,
  BlackoutLayerId,
  BlackoutSnapshotPayload,
} from '../types/fireline';
import {
  CONFLICT_RAMP,
  ENTROPY_RAMP,
  PROBABILITY_CIVIDIS_RAMP,
  sampleRamp,
  type RGB,
} from '../utils/colorScales';
import { compassLabelFromDeg } from '../utils/format';

const LAYER_OPTIONS: Array<{
  id: BlackoutLayerId;
  label: string;
  shortLabel: string;
  unit: string;
  maxLabel: string;
  note: string;
}> = [
  {
    id: 'p_burning_now',
    label: 'P(Burning Now)',
    shortLabel: 'Burning',
    unit: 'prob [0,1]',
    maxLabel: '1.00',
    note: 'Reconstructed current active-burning probability.',
  },
  {
    id: 'p_affected_now',
    label: 'P(Affected Now)',
    shortLabel: 'Affected',
    unit: 'prob [0,1]',
    maxLabel: '1.00',
    note: 'Probability the cell is currently affected (burning or previously burned). Always ≥ P(burning now).',
  },
  {
    id: 'p_new_affected_30m',
    label: 'New Affected +30m',
    shortLabel: '+30m New',
    unit: 'prob [0,1]',
    maxLabel: '1.00',
    note: 'Unaffected at checkpoint and newly affected within 3 steps (30 min).',
  },
  {
    id: 'p_new_affected_60m',
    label: 'New Affected +60m',
    shortLabel: '+60m New',
    unit: 'prob [0,1]',
    maxLabel: '1.00',
    note: 'Unaffected at checkpoint and newly affected within 6 steps (60 min); >= +30m.',
  },
  {
    id: 'predictive_entropy_now',
    label: 'Predictive Entropy',
    shortLabel: 'Entropy',
    unit: 'nats [0,1.10]',
    maxLabel: '1.10',
    note: 'Shannon entropy of 3-class predictive distribution — NOT epistemic uncertainty.',
  },
  {
    id: 'thermal_conflict_score',
    label: 'Sensor Conflict',
    shortLabel: 'Conflict',
    unit: 'spread [0,1]',
    maxLabel: '1.00',
    note: 'Inter-source disagreement across valid latest thermal observations.',
  },
  {
    id: 'coverage',
    label: 'Sensor Coverage',
    shortLabel: 'Coverage',
    unit: 'sources [0–4]',
    maxLabel: '4 src',
    note: 'Unobserved cells (0 sources) are NOT zero fire risk.',
  },
];

const ROCK_COLOR: RGB = [52, 58, 66];
const UNOBSERVED_TINT: RGB = [42, 34, 62];
const MAX_ENTROPY = Math.log(3);

function cellColor(
  snap: BlackoutSnapshotPayload,
  layer: BlackoutLayerId,
  idx: number,
  highlightUnobserved: boolean,
): RGB {
  if (snap.burnable[idx] === 0) return ROCK_COLOR;
  const srcCount = snap.thermal_source_count[idx];

  if (layer === 'coverage') {
    if (srcCount <= 0) return [54, 42, 74];
    if (srcCount === 1) return [52, 92, 128];
    if (srcCount === 2) return [64, 146, 134];
    if (srcCount === 3) return [158, 188, 92];
    return [238, 224, 108];
  }

  if (
    highlightUnobserved &&
    srcCount === 0 &&
    (layer === 'thermal_conflict_score' || snap.p_affected_now[idx] < 0.05)
  ) {
    return UNOBSERVED_TINT;
  }

  if (layer === 'thermal_conflict_score') {
    const v = snap.thermal_conflict_score[idx];
    if (v === null || !Number.isFinite(v)) return UNOBSERVED_TINT;
    return sampleRamp(CONFLICT_RAMP, v);
  }

  if (layer === 'predictive_entropy_now') {
    return sampleRamp(ENTROPY_RAMP, snap.predictive_entropy_now[idx] / MAX_ENTROPY);
  }

  return sampleRamp(PROBABILITY_CIVIDIS_RAMP, snap[layer][idx]);
}

function BlackoutCanvas({
  snap,
  layer,
  view3D,
  showAdvisory,
  highlightUnobserved,
  selectedIdx,
  onSelectIdx,
}: {
  snap: BlackoutSnapshotPayload;
  layer: BlackoutLayerId;
  view3D: boolean;
  showAdvisory: 'none' | 'baseline' | 'belief_aware';
  highlightUnobserved: boolean;
  selectedIdx: number | null;
  onSelectIdx: (idx: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const size = 512;
  const N = snap.grid_rows;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#0B1117';
    ctx.fillRect(0, 0, size, size);

    const assignments =
      showAdvisory === 'baseline'
        ? snap.advisory.baseline_assignments
        : showAdvisory === 'belief_aware'
          ? snap.advisory.belief_aware_assignments
          : [];
    const units = snap.units ?? [];

    if (!view3D) {
      const cellPx = size / N;
      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) {
          const idx = r * N + c;
          const [rr, gg, bb] = cellColor(snap, layer, idx, highlightUnobserved);
          ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
          ctx.fillRect(c * cellPx, r * cellPx, cellPx + 0.3, cellPx + 0.3);

          if (snap.burnable[idx] === 0) {
            ctx.fillStyle = 'rgba(255,255,255,0.10)';
            ctx.fillRect(c * cellPx + 1, r * cellPx + 1, 2, 2);
          }
        }
      }

      // Draw unit start markers (exact authoritative coordinates from backend payload)
      for (const u of units) {
        const ux = (u.start_col + 0.5) * cellPx;
        const uy = (u.start_row + 0.5) * cellPx;
        ctx.fillStyle = '#0B1117';
        ctx.fillRect(ux - 5, uy - 5, 10, 10);
        ctx.strokeStyle = '#55B7AA';
        ctx.lineWidth = 1.4;
        ctx.strokeRect(ux - 5, uy - 5, 10, 10);
      }

      if (selectedIdx !== null) {
        const sr = Math.floor(selectedIdx / N);
        const sc = selectedIdx % N;
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.strokeRect(sc * cellPx, sr * cellPx, cellPx, cellPx);
      }

      for (const a of assignments) {
        if (!a.feasible || a.target_row === null || a.target_col === null) continue;
        const tx = (a.target_col + 0.5) * cellPx;
        const ty = (a.target_row + 0.5) * cellPx;
        ctx.beginPath();
        ctx.arc(tx, ty, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = showAdvisory === 'belief_aware' ? '#38BDF8' : '#F59E0B';
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = '#090D12';
        ctx.stroke();
      }
    } else {
      // Unified 3D isometric projection consuming the EXACT same 64x64 backend arrays + DEM elevation!
      const elev = snap.terrain_elevation_m;
      let eMin = Infinity;
      let eMax = -Infinity;
      if (elev && elev.length === N * N) {
        for (let i = 0; i < elev.length; i++) {
          const v = elev[i];
          if (v !== null && Number.isFinite(v)) {
            if (v < eMin) eMin = v;
            if (v > eMax) eMax = v;
          }
        }
      }
      const hasElev = Number.isFinite(eMin) && Number.isFinite(eMax) && eMax > eMin;
      const scale = 5.0;
      const originX = size / 2;
      const originY = hasElev ? 128 : 108;
      const probExag = 24;
      const terrainExag = 18;

      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) {
          const idx = r * N + c;
          const [rr, gg, bb] = cellColor(snap, layer, idx, highlightUnobserved);
          const conflictScore = snap.thermal_conflict_score[idx];
          const rawVal =
            layer === 'coverage'
              ? snap.thermal_source_count[idx] / 4
              : layer === 'thermal_conflict_score'
                ? conflictScore !== null && Number.isFinite(conflictScore)
                  ? conflictScore
                  : 0
                : layer === 'predictive_entropy_now'
                  ? snap.predictive_entropy_now[idx] / MAX_ENTROPY
                  : snap[layer][idx];
          const safeVal = Number.isFinite(rawVal) ? rawVal : 0;
          const tH =
            hasElev && elev![idx] !== null && Number.isFinite(elev![idx])
              ? ((elev![idx]! - eMin) / (eMax - eMin)) * terrainExag
              : 0;
          const pH = snap.burnable[idx] === 0 ? 0 : Math.max(0, Math.min(1, safeVal)) * probExag;
          const h = tH + pH;
          const ix = originX + (c - r) * scale * 0.72;
          const iy = originY + (c + r) * scale * 0.42 - h;
          const w = scale * 0.75;
          const d = scale * 0.45;
          ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
          ctx.beginPath();
          ctx.moveTo(ix, iy - d);
          ctx.lineTo(ix + w, iy);
          ctx.lineTo(ix, iy + d);
          ctx.lineTo(ix - w, iy);
          ctx.closePath();
          ctx.fill();
          if (pH > 1.5) {
            ctx.fillStyle = `rgba(${Math.max(0, rr - 28)},${Math.max(0, gg - 28)},${Math.max(0, bb - 28)},0.85)`;
            ctx.fillRect(ix - w * 0.35, iy, w * 0.7, Math.min(pH, 10));
          }
          if (selectedIdx === idx) {
            ctx.strokeStyle = '#FFFFFF';
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }
        }
      }

      // Draw advisory target markers at the exact same projected cell coordinates
      for (const a of assignments) {
        if (!a.feasible || a.target_row === null || a.target_col === null) continue;
        const r = a.target_row;
        const c = a.target_col;
        const idx = r * N + c;
        const tH =
          hasElev && elev![idx] !== null && Number.isFinite(elev![idx])
            ? ((elev![idx]! - eMin) / (eMax - eMin)) * terrainExag
            : 0;
        const conflictScore = snap.thermal_conflict_score[idx];
        const rawVal =
          layer === 'coverage'
            ? snap.thermal_source_count[idx] / 4
            : layer === 'thermal_conflict_score'
              ? conflictScore !== null && Number.isFinite(conflictScore)
                ? conflictScore
                : 0
              : layer === 'predictive_entropy_now'
                ? snap.predictive_entropy_now[idx] / MAX_ENTROPY
                : snap[layer][idx];
        const safeVal = Number.isFinite(rawVal) ? rawVal : 0;
        const pH = snap.burnable[idx] === 0 ? 0 : Math.max(0, Math.min(1, safeVal)) * probExag;
        const ix = originX + (c - r) * scale * 0.72;
        const iy = originY + (c + r) * scale * 0.42 - (tH + pH);
        ctx.beginPath();
        ctx.arc(ix, iy - 4, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = showAdvisory === 'belief_aware' ? '#38BDF8' : '#F59E0B';
        ctx.fill();
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = '#090D12';
        ctx.stroke();
      }
    }
  }, [snap, layer, view3D, showAdvisory, highlightUnobserved, selectedIdx, N]);

  function handleClick(e: React.MouseEvent<HTMLCanvasElement>) {
    if (view3D) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * N;
    const y = ((e.clientY - rect.top) / rect.height) * N;
    const c = Math.max(0, Math.min(N - 1, Math.floor(x)));
    const r = Math.max(0, Math.min(N - 1, Math.floor(y)));
    onSelectIdx(r * N + c);
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLCanvasElement>) {
    if (view3D) return;
    const curR = selectedIdx !== null ? Math.floor(selectedIdx / N) : Math.floor(N / 2);
    const curC = selectedIdx !== null ? selectedIdx % N : Math.floor(N / 2);
    let nextR = curR;
    let nextC = curC;
    if (e.key === 'ArrowUp') nextR = Math.max(0, curR - 1);
    else if (e.key === 'ArrowDown') nextR = Math.min(N - 1, curR + 1);
    else if (e.key === 'ArrowLeft') nextC = Math.max(0, curC - 1);
    else if (e.key === 'ArrowRight') nextC = Math.min(N - 1, curC + 1);
    else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onSelectIdx(curR * N + curC);
      return;
    } else {
      return;
    }
    e.preventDefault();
    onSelectIdx(nextR * N + nextC);
  }

  return (
    <canvas
      ref={canvasRef}
      width={size}
      height={size}
      onClick={handleClick}
      onKeyDown={handleKeyDown}
      tabIndex={view3D ? undefined : 0}
      role="img"
      aria-label={`THE BLACKOUT ${snap.scenario_id} checkpoint T${snap.checkpoint_step} ${layer} ${view3D ? '3D isometric' : '2D'} map${view3D ? '' : '. Use arrow keys or click to inspect a cell.'}`}
      className={`h-auto w-full max-w-[600px] rounded-lg border border-border-subtle bg-[#0A0F15] ${view3D ? '' : 'cursor-crosshair focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'}`}
    />
  );
}

export function BlackoutView() {
  const [manifest, setManifest] = useState<BlackoutFixtureManifest | null>(null);
  const [scenarioId, setScenarioId] = useState<'CAL01' | 'BLIND01' | 'BLIND02'>('CAL01');
  const [step, setStep] = useState<number>(18);
  const [snapshot, setSnapshot] = useState<BlackoutSnapshotPayload | null>(null);
  const [loadingStage, setLoadingStage] = useState<'blackout_replay' | 'forecast'>('blackout_replay');
  const [loading, setLoading] = useState(true);
  const [layer, setLayer] = useState<BlackoutLayerId>('p_affected_now');
  const [view3D, setView3D] = useState(false);
  const [showAdvisory, setShowAdvisory] = useState<'none' | 'baseline' | 'belief_aware'>('belief_aware');
  const [highlightUnobserved, setHighlightUnobserved] = useState(true);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [showProvenance, setShowProvenance] = useState(false);
  const [err, setErr] = useState<{ kind: 'disconnected' | 'error'; message: string } | null>(null);
  const reqSeqRef = useRef(0);

  const loadCatalogue = useCallback(async () => {
    setErr(null);
    setLoading(true);
    setLoadingStage('blackout_replay');
    try {
      const m = await firelineApiClient.getBlackoutCatalogue('blackout-catalogue');
      setManifest(m);
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return;
      if (e instanceof BackendUnavailableError) {
        setErr({ kind: 'disconnected', message: e.message });
      } else if (e instanceof FirelineApiError && e.errorCode === 'BLACKOUT_DATASET_UNAVAILABLE') {
        setErr({ kind: 'error', message: e.message });
      } else {
        setErr({ kind: 'error', message: e instanceof Error ? e.message : String(e) });
      }
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalogue();
  }, [loadCatalogue]);

  const loadReplay = useCallback(
    async (sid: 'CAL01' | 'BLIND01' | 'BLIND02', cp: number, forceRecompute = false) => {
      const seq = ++reqSeqRef.current;
      setErr(null);
      setLoading(true);
      setLoadingStage(forceRecompute ? 'forecast' : 'blackout_replay');
      try {
        const s = await firelineApiClient.replayBlackoutCheckpoint(sid, cp, {
          forceRecompute,
          cancelKey: 'blackout-replay',
        });
        if (seq !== reqSeqRef.current) return;
        setSnapshot(s);
        setLoading(false);
      } catch (e) {
        if (seq !== reqSeqRef.current) return;
        if (e instanceof DOMException && e.name === 'AbortError') return;
        if (e instanceof BackendUnavailableError) {
          setErr({ kind: 'disconnected', message: e.message });
        } else {
          setErr({ kind: 'error', message: e instanceof Error ? e.message : String(e) });
        }
        setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    if (!manifest) return;
    void loadReplay(scenarioId, step, false);
  }, [manifest, scenarioId, step, loadReplay]);

  if (err?.kind === 'disconnected') {
    return (
      <BackendDisconnectedPanel
        message={err.message}
        apiOrigin={firelineApiClient.apiDisplayOrigin}
        onRetry={() => {
          if (!manifest) void loadCatalogue();
          else void loadReplay(scenarioId, step, false);
        }}
      />
    );
  }

  if (err) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-center">
        <div className="max-w-md rounded-xl border border-[#85403B] bg-[#241615] p-5 text-[13px] text-[#F2B5AF]">
          <AlertTriangle className="mx-auto mb-2 h-6 w-6" aria-hidden="true" />
          <div className="font-semibold">Live BLACKOUT Replay Error</div>
          <div className="mt-1 font-mono text-[11px]">{err.message}</div>
          <button
            type="button"
            onClick={() => (manifest ? void loadReplay(scenarioId, step, true) : void loadCatalogue())}
            className="mt-4 inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-accent bg-accent px-3 py-1.5 font-mono text-[11px] font-semibold text-[#0B1117]"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Retry Live Replay
          </button>
        </div>
      </div>
    );
  }

  if (!manifest || !snapshot) {
    return <FirelineLoader mode={loadingStage} />;
  }

  const activeLayerMeta = LAYER_OPTIONS.find((l) => l.id === layer)!;
  const rockCount = snapshot.burnable.filter((b) => b === 0).length;
  const burnableCount = snapshot.burnable.length - rockCount;
  const unobservedCount = snapshot.thermal_source_count.filter((n) => n === 0).length;
  const observedBurnableCount = snapshot.burnable.reduce(
    (acc, b, i) => acc + (b === 1 && snapshot.thermal_source_count[i] > 0 ? 1 : 0),
    0,
  );
  const covPct = burnableCount > 0 ? (observedBurnableCount / burnableCount) * 100 : 0;
  const conflictCells = snapshot.thermal_conflict_score.filter(
    (v) => v !== null && Number.isFinite(v) && v >= 0.5,
  ).length;
  const advComp = snapshot.advisory.comparison;
  const part = snapshot.advisory.experimental_particle_summary;
  const ws = snapshot.weather_summary;

  let sumBurningNow = 0;
  let sumAffectedNow = 0;
  let sumNew30 = 0;
  let sumNew60 = 0;
  let sumEntropy = 0;
  for (let i = 0; i < snapshot.burnable.length; i++) {
    if (snapshot.burnable[i] !== 1) continue;
    sumBurningNow += snapshot.p_burning_now[i];
    sumAffectedNow += snapshot.p_affected_now[i];
    sumNew30 += snapshot.p_new_affected_30m[i];
    sumNew60 += snapshot.p_new_affected_60m[i];
    sumEntropy += snapshot.predictive_entropy_now[i];
  }
  const meanEntropy = burnableCount > 0 ? sumEntropy / burnableCount : 0;
  const causalHorizonSeries = [
    {
      label: `T${snapshot.checkpoint_step} (Now)`,
      observedAffected: Number(sumAffectedNow.toFixed(1)),
      forecastAffected: Number(sumAffectedNow.toFixed(1)),
      burningNow: Number(sumBurningNow.toFixed(1)),
      spreadRange: [Number(sumAffectedNow.toFixed(1)), Number(sumAffectedNow.toFixed(1))],
    },
    {
      label: `+30m (T${snapshot.checkpoint_step + 3})`,
      observedAffected: null,
      forecastAffected: Number((sumAffectedNow + sumNew30).toFixed(1)),
      burningNow: null,
      spreadRange: [
        Number(sumAffectedNow.toFixed(1)),
        Number((sumAffectedNow + sumNew30 * 1.25).toFixed(1)),
      ],
    },
    {
      label: `+60m (T${snapshot.checkpoint_step + 6})`,
      observedAffected: null,
      forecastAffected: Number((sumAffectedNow + sumNew60).toFixed(1)),
      burningNow: null,
      spreadRange: [
        Number((sumAffectedNow + sumNew30 * 0.8).toFixed(1)),
        Number((sumAffectedNow + sumNew60 * 1.25).toFixed(1)),
      ],
    },
  ];

  return (
    <div className="relative flex flex-1 flex-col gap-4 overflow-y-auto p-4 md:p-5">
      {loading && (
        <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center bg-[#0A0F15]/70 backdrop-blur-[2px]">
          <FirelineLoader mode={loadingStage} compact />
        </div>
      )}

      {/* Clean Executive Header */}
      <header className="flex flex-col gap-3 rounded-xl border border-border-subtle bg-surface p-4 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-[20px] font-semibold tracking-tight text-text-primary">
              BLACKOUT Intelligence
            </h2>
            <span className="inline-flex items-center gap-1 rounded-md border border-[#24594B] bg-[#0F231E] px-2 py-0.5 text-[11px] font-medium text-[#7DD9BE]">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Truth Isolated
            </span>
            {snapshot.is_blind_scenario && (
              <span className="rounded-md border border-[#5D4C85] bg-[#211B33] px-2 py-0.5 text-[11px] font-medium text-[#CBB8F5]">
                Blind Inference · No Labels
              </span>
            )}
          </div>
          <p className="mt-1 text-[12.5px] text-text-muted">
            Synthetic benchmark · Strictly causal replay (packets with{' '}
            <span className="font-mono text-text-secondary">available_step ≤ {snapshot.checkpoint_step}</span>) · Non-mutating advisory
          </p>
        </div>

        {/* Scenario, Checkpoint Selectors & Live Recompute */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex rounded-lg border border-border-subtle bg-elevated p-0.5" role="group" aria-label="BLACKOUT scenario">
            {manifest.scenarios.map((sid) => (
              <button
                key={sid}
                type="button"
                onClick={() => setScenarioId(sid)}
                aria-pressed={scenarioId === sid}
                className={`cursor-pointer rounded-md px-2.5 py-1 font-mono text-[11px] font-medium transition-colors ${
                  scenarioId === sid
                    ? 'bg-accent text-[#0A0F15] font-semibold'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                {sid}
              </button>
            ))}
          </div>
          <div className="flex rounded-lg border border-border-subtle bg-elevated p-0.5" role="group" aria-label="Replay checkpoint">
            {manifest.checkpoints.map((cp) => (
              <button
                key={cp}
                type="button"
                onClick={() => setStep(cp)}
                aria-pressed={step === cp}
                className={`cursor-pointer rounded-md px-2 py-1 font-mono text-[11px] font-medium tabular-nums transition-colors ${
                  step === cp
                    ? 'bg-accent text-[#0A0F15] font-semibold'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                T{cp}
              </button>
            ))}
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={() => void loadReplay(scenarioId, step, true)}
            title="Re-run causal replay on the live Python backend"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-border-subtle bg-elevated px-2.5 py-1.5 text-[12px] font-medium text-text-secondary transition-colors hover:border-accent hover:text-text-primary disabled:opacity-50"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Re-run</span>
          </button>
        </div>
      </header>

      {/* Readiness & Evidence Coverage Ribbon */}
      <section aria-label="Replay readiness and coverage summary" className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6 tabular-nums">
        <div className="rounded-xl border border-[#7C5A21] bg-[#1E170D] px-3 py-2.5">
          <div className="text-[11px] text-text-muted">State Readiness</div>
          <div className="mt-0.5 font-mono text-[13px] font-semibold text-[#F0C46D]">
            {snapshot.current_state_readiness}
          </div>
        </div>
        <div className="rounded-xl border border-[#7C5A21] bg-[#1E170D] px-3 py-2.5">
          <div className="text-[11px] text-text-muted">Forecast Readiness</div>
          <div className="mt-0.5 font-mono text-[13px] font-semibold text-[#F0C46D]">
            {snapshot.readiness_status}
          </div>
        </div>
        <div className="rounded-xl border border-border-subtle bg-surface px-3 py-2.5">
          <div className="text-[11px] text-text-muted">Burnable Coverage</div>
          <div className="mt-0.5 font-mono text-[15px] font-semibold text-[#7DD9BE]">
            {covPct.toFixed(1)}%
          </div>
        </div>
        <div className="rounded-xl border border-border-subtle bg-surface px-3 py-2.5">
          <div className="text-[11px] text-text-muted">Unobserved Cells</div>
          <div className="mt-0.5 font-mono text-[15px] font-semibold text-text-primary">
            {unobservedCount.toLocaleString()}
          </div>
        </div>
        <div className="rounded-xl border border-border-subtle bg-surface px-3 py-2.5">
          <div className="text-[11px] text-text-muted">Late Packets Excl.</div>
          <div className="mt-0.5 font-mono text-[15px] font-semibold text-text-primary">
            {snapshot.late_thermal_excluded.toLocaleString()}
          </div>
        </div>
        <div className="rounded-xl border border-border-subtle bg-surface px-3 py-2.5">
          <div className="text-[11px] text-text-muted">High-Conflict Cells</div>
          <div className="mt-0.5 font-mono text-[15px] font-semibold text-text-primary">
            {conflictCells.toLocaleString()}
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Map & Layer Controls */}
        <div className="flex flex-col gap-3 rounded-xl border border-border-subtle bg-surface p-4 xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {LAYER_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  title={`${opt.label} — ${opt.note}`}
                  onClick={() => setLayer(opt.id)}
                  aria-pressed={layer === opt.id}
                  className={`cursor-pointer rounded-md border px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                    layer === opt.id
                      ? 'border-accent bg-accent/15 text-text-primary'
                      : 'border-border-subtle bg-elevated text-text-muted hover:text-text-secondary'
                  }`}
                >
                  {opt.shortLabel}
                </button>
              ))}
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                onClick={() => setHighlightUnobserved((v) => !v)}
                aria-pressed={highlightUnobserved}
                className={`inline-flex cursor-pointer items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium ${
                  highlightUnobserved
                    ? 'border-[#6D5599] bg-[#261E38] text-[#D8C6F7]'
                    : 'border-border-subtle bg-elevated text-text-muted'
                }`}
              >
                <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                Gaps
              </button>
              <button
                type="button"
                onClick={() => setView3D((v) => !v)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-border-subtle bg-elevated px-2.5 py-1 text-[11px] font-medium text-text-primary hover:bg-muted"
              >
                {view3D ? <Grid2X2 className="h-3.5 w-3.5" aria-hidden="true" /> : <Box className="h-3.5 w-3.5" aria-hidden="true" />}
                {view3D ? '2D Grid' : '3D Iso'}
              </button>
            </div>
          </div>

          <div className="flex flex-col items-center gap-3 md:flex-row md:items-start">
            <BlackoutCanvas
              snap={snapshot}
              layer={layer}
              view3D={view3D}
              showAdvisory={showAdvisory}
              highlightUnobserved={highlightUnobserved}
              selectedIdx={selectedIdx}
              onSelectIdx={setSelectedIdx}
            />
            <div className="flex w-full flex-col gap-2 text-[11px] text-text-secondary md:max-w-[205px]">
              <div className="rounded-lg border border-border-subtle bg-elevated p-2.5">
                <div className="font-semibold text-text-primary">{activeLayerMeta.label}</div>
                <div className="mt-1 font-mono text-[10px] text-text-muted">{activeLayerMeta.unit}</div>
                <div className="mt-2 h-2.5 w-full rounded bg-gradient-to-r from-[#102442] via-[#76766E] to-[#FCE852]" />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-text-dim">
                  <span>0.00</span>
                  <span>{activeLayerMeta.maxLabel}</span>
                </div>
                <p className="mt-2 text-[11px] leading-snug text-text-muted">{activeLayerMeta.note}</p>
              </div>
              {ws && (
                <div className="rounded-lg border border-border-subtle bg-elevated p-2.5 font-mono text-[10px] tabular-nums">
                  <div className="mb-1 flex items-center gap-1 font-sans text-[11px] font-semibold text-text-primary">
                    <Wind className="h-3.5 w-3.5 text-[#64B0E0]" aria-hidden="true" />
                    Causal Weather (≤ T{snapshot.checkpoint_step})
                  </div>
                  <div>
                    Wind: {ws.mean_wind_speed_m_s !== null ? `${ws.mean_wind_speed_m_s.toFixed(1)} m/s` : 'N/A'}{' '}
                    {ws.mean_wind_from_deg !== null ? `FROM ${Math.round(ws.mean_wind_from_deg)}° ${compassLabelFromDeg(ws.mean_wind_from_deg)}` : ''}
                  </div>
                  <div>
                    Temp: {ws.mean_temp_c !== null ? `${ws.mean_temp_c.toFixed(1)}°C` : 'N/A'} · RH:{' '}
                    {ws.mean_humidity_pct !== null ? `${ws.mean_humidity_pct.toFixed(0)}%` : 'N/A'}
                  </div>
                </div>
              )}
              <div className="flex flex-col gap-1 rounded-lg border border-border-subtle bg-elevated p-2.5">
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 rounded-sm border border-white/20 bg-[#343A42]" />
                  <span>Rock / Non-burnable ({rockCount})</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 rounded-sm border border-[#735A9E] bg-[#2A223E]" />
                  <span>Unobserved (0 src: {unobservedCount})</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 rounded-full bg-[#38BDF8]" />
                  <span>Belief-aware advisory</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 rounded-full bg-[#F59E0B]" />
                  <span>Baseline advisory</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 rounded-[2px] border border-[#55B7AA] bg-[#0B1117]" />
                  <span>Unit base ({snapshot.units?.length ?? 0})</span>
                </div>
              </div>
              <div
                role="group"
                aria-label="Advisory marker overlay"
                className="flex flex-wrap gap-1"
              >
                {(['belief_aware', 'baseline', 'none'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    aria-pressed={showAdvisory === m}
                    onClick={() => setShowAdvisory(m)}
                    title={
                      m === 'belief_aware'
                        ? 'Show Belief-Aware non-mutating advisory targets'
                        : m === 'baseline'
                          ? 'Show Baseline advisory targets'
                          : 'Hide advisory target markers'
                    }
                    className={`cursor-pointer rounded border px-2 py-0.5 text-[10.5px] font-medium transition-colors ${
                      showAdvisory === m
                        ? 'border-accent bg-accent/20 text-text-primary'
                        : 'border-border-subtle bg-elevated text-text-muted hover:text-text-secondary'
                    }`}
                  >
                    {m === 'belief_aware' ? 'Belief-Aware' : m === 'baseline' ? 'Baseline' : 'Off'}
                  </button>
                ))}
              </div>
              {view3D && (
                <div className="rounded-lg border border-border-subtle bg-[#141D26] p-2 text-[10px] text-text-muted">
                  3D consumes the exact same backend 64×64 arrays &amp; DEM elevation. Vertical exaggeration is display-only.
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right Panel */}
        <div className="flex flex-col gap-3 xl:col-span-5">
          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-xl border border-border-subtle bg-surface px-3.5 py-2.5">
              <div className="text-[11px] text-text-muted">Eligible Thermal Packets</div>
              <div className="mt-0.5 font-mono text-[17px] font-semibold text-text-primary tabular-nums">
                {snapshot.eligible_thermal_packets.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl border border-border-subtle bg-surface px-3.5 py-2.5">
              <div className="text-[11px] text-text-muted">Eligible Weather Packets</div>
              <div className="mt-0.5 font-mono text-[17px] font-semibold text-text-primary tabular-nums">
                {snapshot.eligible_weather_packets.toLocaleString()}
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-border-subtle bg-surface p-3.5 text-[12px]">
            <div className="mb-2 flex items-center gap-1.5 font-semibold text-text-primary">
              <Info className="h-4 w-4 text-accent-bright" aria-hidden="true" />
              {selectedIdx !== null
                ? `Cell (${Math.floor(selectedIdx / 64)}, ${selectedIdx % 64})`
                : 'Click any 2D cell to inspect probabilities & uncertainty'}
            </div>
            {selectedIdx !== null && (
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[11px] tabular-nums">
                <div>Burnable: <span className="text-text-primary">{snapshot.burnable[selectedIdx] === 1 ? 'YES' : 'NO (rock)'}</span></div>
                <div>Sources: <span className="text-text-primary">{snapshot.thermal_source_count[selectedIdx]}</span></div>
                <div>P(burning): <span className="text-text-primary">{snapshot.p_burning_now[selectedIdx].toFixed(4)}</span></div>
                <div>P(affected): <span className="text-text-primary">{snapshot.p_affected_now[selectedIdx].toFixed(4)}</span></div>
                <div>New +30m: <span className="text-text-primary">{snapshot.p_new_affected_30m[selectedIdx].toFixed(4)}</span></div>
                <div>New +60m: <span className="text-text-primary">{snapshot.p_new_affected_60m[selectedIdx].toFixed(4)}</span></div>
                <div>Entropy: <span className="text-text-primary">{snapshot.predictive_entropy_now[selectedIdx].toFixed(4)} nats</span></div>
                <div>Conflict: <span className="text-text-primary">{snapshot.thermal_conflict_score[selectedIdx]?.toFixed(4) ?? 'N/A'}</span></div>
                {snapshot.terrain_elevation_m && (
                  <div>Elev: <span className="text-text-primary">{snapshot.terrain_elevation_m[selectedIdx]?.toFixed(1) ?? 'N/A'} m</span></div>
                )}
                {snapshot.terrain_slope_deg && (
                  <div>Slope: <span className="text-text-primary">{snapshot.terrain_slope_deg[selectedIdx]?.toFixed(1) ?? 'N/A'}°</span></div>
                )}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-border-subtle bg-surface p-3.5">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-[13px] font-semibold text-text-primary">
                  Causal Belief &amp; Horizon Projection (Expected Burnable Cells)
                </h2>
                <p className="font-mono text-[10.5px] text-text-muted">
                  Solid: causal belief at T{snapshot.checkpoint_step} · Dashed: {snapshot.readiness_status} (+30/+60m) · Mean entropy {meanEntropy.toFixed(3)} nats
                </p>
              </div>
              <span className="rounded border border-[#7C5A21] bg-[#2B2111] px-2 py-0.5 font-mono text-[10px] font-semibold text-[#F0C46D]">
                {snapshot.future_active_burning_status}
              </span>
            </div>
            <div className="h-[170px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={causalHorizonSeries} margin={{ top: 8, right: 14, left: 0, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#243342" />
                  <XAxis dataKey="label" tick={{ fill: '#93A4B0', fontSize: 10.5 }} stroke="#334657" />
                  <YAxis tick={{ fill: '#93A4B0', fontSize: 10.5 }} stroke="#334657" width={46} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#121C25',
                      border: '1px solid #374857',
                      borderRadius: '8px',
                      fontSize: '11.5px',
                      color: '#EDF2F4',
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="spreadRange"
                    fill="#F0B44C"
                    fillOpacity={0.14}
                    stroke="none"
                    name="Forecast Spread Window"
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="observedAffected"
                    stroke="#55B7AA"
                    strokeWidth={2.4}
                    dot={{ r: 3.5, fill: '#55B7AA' }}
                    name="E[Affected] Causal T"
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="forecastAffected"
                    stroke="#F0B44C"
                    strokeWidth={2.2}
                    strokeDasharray="6 4"
                    dot={{ r: 3.5, fill: '#F0B44C' }}
                    name="E[Affected] +30/+60m (Prior)"
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="burningNow"
                    stroke="#EA6A25"
                    strokeWidth={2}
                    dot={{ r: 3.5, fill: '#EA6A25' }}
                    name="E[Burning] Now"
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-border-subtle bg-surface p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-[13px] font-semibold text-text-primary">
                Phase 3 Non-Mutating Advisory Comparison
              </h2>
              <span className="rounded border border-border-subtle bg-elevated px-2 py-0.5 text-[10.5px] font-medium text-text-secondary">
                Advisory only
              </span>
            </div>
            <div className="mt-2 overflow-x-auto">
              <table className="w-full font-mono text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-border-subtle text-left text-text-muted">
                    <th className="py-1 pr-2">Metric</th>
                    <th className="py-1 pr-2">Baseline</th>
                    <th className="py-1 pr-2">Belief-Aware</th>
                    <th className="py-1">Delta</th>
                  </tr>
                </thead>
                <tbody className="text-text-secondary">
                  <tr className="border-b border-border-subtle/50">
                    <td className="py-1 pr-2">Risk covered</td>
                    <td className="py-1 pr-2">{advComp.baseline.total_expected_risk_covered.toFixed(3)}</td>
                    <td className="py-1 pr-2 text-text-primary">{advComp.belief_aware.total_expected_risk_covered.toFixed(3)}</td>
                    <td className="py-1">{advComp.delta_expected_risk_covered >= 0 ? '+' : ''}{advComp.delta_expected_risk_covered.toFixed(3)}</td>
                  </tr>
                  <tr className="border-b border-border-subtle/50">
                    <td className="py-1 pr-2">P(burn) covered</td>
                    <td className="py-1 pr-2">{advComp.baseline.total_p_burning_covered.toFixed(3)}</td>
                    <td className="py-1 pr-2">{advComp.belief_aware.total_p_burning_covered.toFixed(3)}</td>
                    <td className="py-1">{advComp.delta_p_burning_covered >= 0 ? '+' : ''}{advComp.delta_p_burning_covered.toFixed(3)}</td>
                  </tr>
                  <tr className="border-b border-border-subtle/50">
                    <td className="py-1 pr-2">New +30m covered</td>
                    <td className="py-1 pr-2">{advComp.baseline.total_p_new_30m_covered.toFixed(3)}</td>
                    <td className="py-1 pr-2">{advComp.belief_aware.total_p_new_30m_covered.toFixed(3)}</td>
                    <td className="py-1">{advComp.delta_p_new_30m_covered >= 0 ? '+' : ''}{advComp.delta_p_new_30m_covered.toFixed(3)}</td>
                  </tr>
                  <tr>
                    <td className="py-1 pr-2">Travel dist (m)</td>
                    <td className="py-1 pr-2">{advComp.baseline.total_travel_distance_m.toFixed(0)}</td>
                    <td className="py-1 pr-2">{advComp.belief_aware.total_travel_distance_m.toFixed(0)}</td>
                    <td className="py-1">{advComp.delta_travel_distance_m >= 0 ? '+' : ''}{advComp.delta_travel_distance_m.toFixed(0)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div
              title={part.label}
              className="mt-2 rounded-lg border border-border-subtle bg-elevated p-2.5 text-[11px] leading-snug text-text-muted"
            >
              <span className="font-semibold text-[#F2C36B]">
                {part.label.replace(/_/g, ' ').toLowerCase().replace(/^\w/, (c) => c.toUpperCase())}
              </span>
              : {part.n_particles} CRN particles, mean hit delta{' '}
              <span className="font-mono text-text-primary tabular-nums">
                {part.delta_mean_hits >= 0 ? '+' : ''}
                {part.delta_mean_hits.toFixed(3)}
              </span>{' '}
              (p10–p90:{' '}
              <span className="font-mono tabular-nums">
                [{part.delta_p10_p90[0].toFixed(1)}, {part.delta_p10_p90[1].toFixed(1)}]
              </span>
              ).
            </div>
          </div>

          <div className="rounded-xl border border-border-subtle bg-surface">
            <button
              type="button"
              onClick={() => setShowProvenance((v) => !v)}
              aria-expanded={showProvenance}
              className="flex w-full cursor-pointer items-center justify-between gap-2 px-3.5 py-2.5 text-left text-[12.5px] font-semibold text-text-secondary hover:text-text-primary"
            >
              <span>Provenance, Limitations &amp; Audit Hashes</span>
              {showProvenance ? (
                <ChevronUp className="h-4 w-4 text-text-muted" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4 text-text-muted" aria-hidden="true" />
              )}
            </button>
            {showProvenance && (
              <div className="space-y-1.5 border-t border-border-subtle px-3.5 py-3 font-mono text-[10.5px] text-text-secondary">
                <div>Source: {snapshot.source ?? 'LIVE_PYTHON_BACKEND'} · Schema: {snapshot.schema_version}</div>
                <div>Model: {snapshot.model_version} · Replay ID: {snapshot.replay_provenance_id.slice(0, 22)}…</div>
                <div>Mask SHA-256: {snapshot.burnable_mask_sha256.slice(0, 24)}…</div>
                <div>Future active burning: {snapshot.future_active_burning_status}</div>
                <div>Truth exposed: false · State: {snapshot.current_state_readiness} · Forecast: {snapshot.readiness_status}</div>
                <div className="pt-1 font-sans text-[11px] text-text-muted">
                  Protected-region exposure:{' '}
                  <span className="font-mono text-text-secondary" aria-label="Unavailable (not 0)">
                    —
                  </span>
                </div>
                {manifest.limitations.length > 0 && (
                  <ul className="list-disc space-y-0.5 pl-4 pt-1 font-sans text-[11px] text-text-secondary">
                    {manifest.limitations.map((lim, idx) => (
                      <li key={idx}>{lim}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>

          <OpsAnalystPanel
            scenarioId={scenarioId}
            checkpointStep={step}
            selectedCell={selectedIdx !== null ? [Math.floor(selectedIdx / 64), selectedIdx % 64] : null}
          />
        </div>
      </div>
    </div>
  );
}
