import { Layers, Radar, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useCommand } from '../../state/CommandContext';
import type { BaseLayerId, ProvenanceKind } from '../../types/fireline';
import { ProvenanceBadge } from '../shared/Badges';

const BLACKOUT_LIVE_LAYERS = [
  'P(burning) — current state',
  'P(affected) — cumulative',
  'P(new spread +30 / +60 min)',
  'Entropy & sensor conflict',
];

export function LayerControlPanel() {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const {
    dataMode,
    baseLayer,
    setBaseLayer,
    setActiveView,
    showFire,
    setShowFire,
    showGrid,
    setShowGrid,
    showWaterOutline,
    setShowWaterOutline,
    showUnits,
    setShowUnits,
    showRoutes,
    setShowRoutes,
    showIgnitions,
    setShowIgnitions,
    showWindVectors,
    setShowWindVectors,
    smoothFireContours,
    setSmoothFireContours,
    showPredictedFronts,
    setShowPredictedFronts,
    predictionHorizonMin,
    setPredictionHorizonMin,
    simulationOverlaysEnabled,
    mapViewMode,
  } = useCommand();

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    document.addEventListener('mousedown', onPointerDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('mousedown', onPointerDown);
    };
  }, [open]);

  const isReal = dataMode !== 'MODE_A_SYNTHETIC';
  const isModeB = dataMode === 'MODE_B_REAL_CONTEXT';

  const envLayers: Array<{ id: BaseLayerId; label: string; kind: ProvenanceKind }> = [
    {
      id: 'terrain',
      label: isReal ? 'Real Ooty DEM + WC 2021' : 'Elevation + Hillshade',
      kind: isReal ? 'MEASURED' : 'SYNTHETIC',
    },
    {
      id: 'landcover',
      label: 'Landcover (ESA codes)',
      kind: isReal ? 'MEASURED' : 'SYNTHETIC',
    },
    {
      id: 'fuel',
      label: 'Effective Fuel Load',
      kind: isReal ? 'ESTIMATED' : 'DERIVED',
    },
    {
      id: 'moisture',
      label: 'Fuel Moisture %',
      kind: isReal ? 'ESTIMATED' : 'SYNTHETIC',
    },
    {
      id: 'slope',
      label: 'Terrain Slope °',
      kind: 'DERIVED',
    },
  ];

  const maskLayers: Array<{ id: BaseLayerId; label: string; kind: ProvenanceKind; disabled?: boolean; note?: string }> = [
    { id: 'burnable', label: 'Burnable Mask', kind: 'DERIVED' },
    { id: 'partition', label: 'Traversability Partition', kind: 'DERIVED' },
    { id: 'risk', label: 'Heuristic Risk (0–100)', kind: 'DERIVED' },
    {
      id: 'vulnerability',
      label: isReal ? 'Protected-Region Vuln.' : 'Vulnerability Proxy (S01 · Uncalib.)',
      kind: isReal ? 'UNAVAILABLE' : 'DERIVED',
      disabled: isReal,
      note: isReal ? 'Mode A S01 proxy only' : undefined,
    },
  ];

  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls="layer-control-drawer"
        className={`flex h-9 cursor-pointer items-center gap-2 rounded-lg border px-3 text-[12px] font-medium transition-colors ${
          open
            ? 'border-accent bg-accent-soft text-text-primary'
            : 'border-border-strong bg-card text-text-primary hover:border-accent/60'
        }`}
      >
        <Layers className="h-4 w-4 text-accent-bright" aria-hidden="true" />
        <span>Layers</span>
      </button>

      {open && (
        <div
          id="layer-control-drawer"
          role="dialog"
          aria-label="Map layer controls"
          className="absolute left-0 top-11 z-40 max-h-[min(52vh,440px)] w-[308px] max-w-[calc(100vw-24px)] overflow-y-auto rounded-xl border border-border-strong bg-surface p-3.5 shadow-xl shadow-black/50 sm:max-h-[min(72vh,600px)]"
        >
          <div className="mb-3 flex items-center justify-between border-b border-border-subtle pb-2">
            <div className="flex items-center gap-2 text-[13px] font-semibold text-text-primary">
              <Layers className="h-4 w-4 text-accent-bright" aria-hidden="true" />
              <span>Map Layers</span>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close layer controls"
              className="cursor-pointer rounded-md p-1 text-text-muted hover:bg-elevated hover:text-text-primary"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          {/* Base Environment */}
          <div className="mb-3">
            <div className="mb-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-text-muted">
              Base Environment
            </div>
            <div className="flex flex-col gap-1">
              {envLayers.map((l) => {
                const active = baseLayer === l.id;
                return (
                  <button
                    key={l.id}
                    type="button"
                    onClick={() => setBaseLayer(l.id)}
                    aria-pressed={active}
                    className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-left text-[12px] transition-colors ${
                      active
                        ? 'border-accent/70 bg-accent-soft text-text-primary'
                        : 'border-transparent text-text-secondary hover:bg-elevated'
                    }`}
                  >
                    <span className="truncate">{l.label}</span>
                    <ProvenanceBadge kind={l.kind} compact />
                  </button>
                );
              })}
            </div>
            {showPredictedFronts && simulationOverlaysEnabled && mapViewMode === '2D' && (
              <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-border-subtle bg-card px-2.5 py-1.5">
                <span className="text-[11px] text-text-muted">Forecast horizon</span>
                <div className="flex items-center gap-1 font-mono text-[10.5px]">
                  {([30, 60, 90] as const).map((h) => (
                    <button
                      key={h}
                      type="button"
                      onClick={() => setPredictionHorizonMin(h)}
                      aria-pressed={predictionHorizonMin === h}
                      className={`cursor-pointer rounded px-1.5 py-0.5 transition-colors ${
                        predictionHorizonMin === h
                          ? 'bg-[#342815] text-[#F2C36B] ring-1 ring-[#856124]'
                          : 'text-text-muted hover:text-text-primary'
                      }`}
                    >
                      +{h}m
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Masks & Derived Indices */}
          <div className="mb-3 border-t border-border-subtle pt-3">
            <div className="mb-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-text-muted">
              Masks &amp; Derived Risk
            </div>
            <div className="flex flex-col gap-1">
              {maskLayers.map((l) => {
                const active = baseLayer === l.id;
                return (
                  <button
                    key={l.id}
                    type="button"
                    disabled={l.disabled}
                    onClick={() => setBaseLayer(l.id)}
                    aria-pressed={active}
                    className={`flex items-start justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-left text-[12px] transition-colors ${
                      l.disabled
                        ? 'cursor-not-allowed border-transparent text-text-secondary opacity-75'
                        : active
                          ? 'cursor-pointer border-accent/70 bg-accent-soft text-text-primary'
                          : 'cursor-pointer border-transparent text-text-secondary hover:bg-elevated'
                    }`}
                  >
                    <span className="min-w-0 flex-1">
                      <span className="block truncate">{l.label}</span>
                      {l.note && (
                        <span className="mt-0.5 block text-[10px] leading-snug text-text-muted">
                          {l.note}
                        </span>
                      )}
                    </span>
                    {l.kind === 'UNAVAILABLE' ? (
                      <span
                        className="shrink-0 font-mono text-[11px] text-text-muted"
                        aria-label="Unavailable (not 0)"
                      >
                        —
                      </span>
                    ) : (
                      <ProvenanceBadge kind={l.kind} compact />
                    )}
                  </button>
                );
              })}
            </div>
            {showPredictedFronts && simulationOverlaysEnabled && mapViewMode === '2D' && (
              <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-border-subtle bg-card px-2.5 py-1.5">
                <span className="text-[11px] text-text-muted">Forecast horizon</span>
                <div className="flex items-center gap-1 font-mono text-[10.5px]">
                  {([30, 60, 90] as const).map((h) => (
                    <button
                      key={h}
                      type="button"
                      onClick={() => setPredictionHorizonMin(h)}
                      aria-pressed={predictionHorizonMin === h}
                      className={`cursor-pointer rounded px-1.5 py-0.5 transition-colors ${
                        predictionHorizonMin === h
                          ? 'bg-[#342815] text-[#F2C36B] ring-1 ring-[#856124]'
                          : 'text-text-muted hover:text-text-primary'
                      }`}
                    >
                      +{h}m
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Tactical Overlays */}
          <div className="mb-3 border-t border-border-subtle pt-3">
            <div className="mb-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-text-muted">
              Tactical Overlays
            </div>
            <div className="grid grid-cols-1 gap-1 text-[12px]">
              {[
                { label: 'Active Fire & Burned', checked: showFire, onChange: setShowFire, simOnly: true },
                {
                  label: 'Thermal Glow (display-only)',
                  checked: smoothFireContours,
                  onChange: setSmoothFireContours,
                  simOnly: true,
                  disabledIn3D: true,
                },
                { label: 'Firefighting Units', checked: showUnits, onChange: setShowUnits, simOnly: true },
                { label: 'Planned Routes', checked: showRoutes, onChange: setShowRoutes, simOnly: true },
                {
                  label: `Predicted Fronts (+${predictionHorizonMin}m) & Interception`,
                  checked: showPredictedFronts,
                  onChange: setShowPredictedFronts,
                  simOnly: true,
                  disabledIn3D: true,
                },
                { label: 'Ignition Markers', checked: showIgnitions, onChange: setShowIgnitions, simOnly: true },
                { label: 'Wind Vector Field', checked: showWindVectors, onChange: setShowWindVectors, simOnly: false, disabledIn3D: true, disabledInModeB: true },
                { label: 'Water Shoreline Edge', checked: showWaterOutline, onChange: setShowWaterOutline, simOnly: false },
                { label: '64×64 Cell Grid', checked: showGrid, onChange: setShowGrid, simOnly: false },
              ].map((o) => {
                const disabled =
                  (o.simOnly && !simulationOverlaysEnabled) ||
                  (o.disabledIn3D && mapViewMode === '3D') ||
                  ('disabledInModeB' in o && o.disabledInModeB && isModeB);
                return (
                  <label
                    key={o.label}
                    className={`flex items-center gap-2.5 rounded-md px-2 py-1 ${
                      disabled
                        ? 'cursor-not-allowed text-text-dim opacity-60'
                        : 'cursor-pointer text-text-secondary hover:bg-elevated'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={o.checked}
                      disabled={disabled}
                      onChange={(e) => o.onChange(e.target.checked)}
                      className="h-3.5 w-3.5 accent-[#55B7AA]"
                    />
                    <span>{o.label}</span>
                  </label>
                );
              })}
            </div>
            {showPredictedFronts && simulationOverlaysEnabled && mapViewMode === '2D' && (
              <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-border-subtle bg-card px-2.5 py-1.5">
                <span className="text-[11px] text-text-muted">Forecast horizon</span>
                <div className="flex items-center gap-1 font-mono text-[10.5px]">
                  {([30, 60, 90] as const).map((h) => (
                    <button
                      key={h}
                      type="button"
                      onClick={() => setPredictionHorizonMin(h)}
                      aria-pressed={predictionHorizonMin === h}
                      className={`cursor-pointer rounded px-1.5 py-0.5 transition-colors ${
                        predictionHorizonMin === h
                          ? 'bg-[#342815] text-[#F2C36B] ring-1 ring-[#856124]'
                          : 'text-text-muted hover:text-text-primary'
                      }`}
                    >
                      +{h}m
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Link to live BLACKOUT probabilistic belief layers */}
          <div className="border-t border-border-subtle pt-3">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-text-muted">
                BLACKOUT Belief Layers
              </span>
              <span className="rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-semibold text-accent-bright">
                Live in Intel
              </span>
            </div>
            <ul className="mb-2 space-y-1 text-[11px] text-text-muted">
              {BLACKOUT_LIVE_LAYERS.map((lbl) => (
                <li key={lbl} className="flex items-center gap-2 px-1 py-0.5">
                  <span className="h-1 w-1 rounded-full bg-accent/80" aria-hidden="true" />
                  <span>{lbl}</span>
                </li>
              ))}
            </ul>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                setActiveView('blackout');
              }}
              className="flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-accent/40 bg-accent-soft/70 px-2.5 py-1.5 text-[12px] font-medium text-accent-bright transition-colors hover:bg-accent-soft"
            >
              <Radar className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Open BLACKOUT Intel</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
