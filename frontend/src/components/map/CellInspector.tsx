import { MapPin, X } from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import { CellState, type ProvenanceKind } from '../../types/fireline';
import { cellToLatLon } from '../../utils/format';
import { ProvenanceBadge } from '../shared/Badges';

const CELL_STATE_LABEL: Record<number, { text: string; color: string; symbol: string }> = {
  [CellState.NON_BURNABLE]: { text: 'NON-BURNABLE', color: 'text-[#8AC8EE]', symbol: '⊘' },
  [CellState.UNBURNED]: { text: 'UNBURNED', color: 'text-[#7DD9BE]', symbol: '○' },
  [CellState.BURNING]: { text: 'BURNING', color: 'text-[#F29049]', symbol: '▲' },
  [CellState.BURNED]: { text: 'BURNED', color: 'text-[#E39B94]', symbol: '■' },
  [CellState.SUPPRESSED]: { text: 'SUPPRESSED', color: 'text-[#7CE2D6]', symbol: '◆' },
};

export function CellInspector() {
  const {
    terrain,
    currentCellState,
    selectedCell,
    setSelectedCell,
    simulationOverlaysEnabled,
    dataMode,
    setActiveView,
  } = useCommand();
  if (!terrain || !selectedCell) return null;

  const [row, col] = selectedCell;
  const { rows, cols, extent_lonlat } = terrain.grid;
  const idx = row * cols + col;
  const burnable = terrain.layers.burnable_mask[idx] === 1;
  const stateCode =
    simulationOverlaysEnabled && currentCellState
      ? currentCellState[idx]
      : burnable
        ? CellState.UNBURNED
        : CellState.NON_BURNABLE;
  const stateInfo = CELL_STATE_LABEL[stateCode] ?? CELL_STATE_LABEL[0];
  const lcCode = terrain.layers.landcover_code[idx];
  const lcLabel = terrain.landcover_labels[String(lcCode)] ?? `Code ${lcCode}`;
  const isWater = lcCode === 80;
  const part = terrain.layers.partition_mask[idx];
  const elev = terrain.layers.elevation_m[idx];
  const slope = terrain.layers.slope_deg[idx];
  const fuel = terrain.layers.effective_fuel_load_kg_m2[idx];
  const moist = terrain.layers.fuel_moisture_pct[idx];
  const risk = terrain.layers.heuristic_ignition_risk_score[idx];
  const vuln = terrain.layers.vulnerability_score_s01_proxy[idx];
  const { lat, lon } = cellToLatLon(row, col, extent_lonlat, rows, cols);

  const terrainProv: ProvenanceKind = dataMode === 'MODE_A_SYNTHETIC' ? 'SYNTHETIC' : 'MEASURED';
  const simParamProv: ProvenanceKind =
    dataMode === 'MODE_A_SYNTHETIC'
      ? 'SYNTHETIC'
      : 'ESTIMATED';

  const partitionLabel = isWater
    ? 'WATER BARRIER'
    : !burnable
      ? 'NON-BURNABLE (MASKED)'
      : dataMode === 'MODE_A_SYNTHETIC'
        ? part === 1
          ? 'WEST'
          : part === 2
            ? 'EAST'
            : 'BARRIER'
        : 'MAIN';

  return (
    <aside
      aria-label="Selected grid cell inspector"
      className="max-h-[min(56vh,360px)] w-full max-w-[340px] overflow-y-auto rounded-xl border border-border-strong bg-surface p-3.5 text-[12px] shadow-xl shadow-black/40 sm:max-h-[calc(100vh-300px)] sm:w-[276px]"
    >
      <div className="mb-2.5 flex items-start justify-between gap-2 border-b border-border-subtle pb-2">
        <div>
          <div className="flex items-center gap-1.5 text-[13px] font-semibold text-text-primary tabular-nums">
            <MapPin className="h-4 w-4 text-accent-bright" aria-hidden="true" />
            <span>
              Cell ({row}, {col})
            </span>
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-text-muted tabular-nums">
            {lat.toFixed(4)}°N, {lon.toFixed(4)}°E
          </div>
        </div>
        <button
          type="button"
          onClick={() => setSelectedCell(null)}
          aria-label="Close cell inspector"
          className="cursor-pointer rounded-md p-1 text-text-muted hover:bg-elevated hover:text-text-primary"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      {/* State & burnability */}
      <div className="mb-3 flex items-center justify-between rounded-lg border border-border-subtle bg-card px-2.5 py-2">
        <span className="text-text-muted">State</span>
        <span className={`font-mono text-[12px] font-semibold ${stateInfo.color}`}>
          <span aria-hidden="true" className="mr-1">
            {stateInfo.symbol}
          </span>
          {stateInfo.text}
        </span>
      </div>

      {/* Terrain & Masks */}
      <div className="mb-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-text-dim">
            Terrain &amp; Mask
          </span>
          <ProvenanceBadge kind={terrainProv} compact />
        </div>
        <dl className="space-y-1.5 tabular-nums">
          <div className="flex justify-between gap-2">
            <dt className="text-text-muted">Landcover</dt>
            <dd className="text-right font-mono text-text-primary">
              {lcLabel} ({lcCode})
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt className="text-text-muted">Burnable</dt>
            <dd className={`font-mono font-medium ${burnable ? 'text-[#7DD9BE]' : 'text-[#8AC8EE]'}`}>
              {burnable ? 'YES' : 'NO (masked)'}
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt className="text-text-muted">Partition</dt>
            <dd className="font-mono text-text-secondary">{partitionLabel}</dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt className="text-text-muted">Elevation</dt>
            <dd className="font-mono text-text-primary">
              {Number.isFinite(elev) ? `${elev.toFixed(1)} m` : '—'}
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt className="text-text-muted">Slope (derived)</dt>
            <dd className="font-mono text-text-primary">
              {Number.isFinite(slope) ? `${slope.toFixed(1)}°` : '—'}
            </dd>
          </div>
        </dl>
      </div>

      {/* Fuel & Derived Risk */}
      <div className="border-t border-border-subtle pt-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-text-dim">
            Fuel &amp; Indices
          </span>
          <ProvenanceBadge kind={simParamProv} compact />
        </div>
        <dl className="space-y-1.5 tabular-nums">
          <div className="flex justify-between gap-2">
            <dt className="text-text-muted">Eff. Fuel Load</dt>
            <dd className="font-mono text-text-primary">
              {Number.isFinite(fuel) ? `${fuel.toFixed(2)} kg/m²` : '—'}
            </dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt className="text-text-muted">Fuel Moisture</dt>
            <dd className="font-mono text-text-primary">
              {Number.isFinite(moist) ? `${moist.toFixed(1)}%` : '—'}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-2">
            <dt
              className="text-text-muted"
              title="Heuristic ignition-risk index (0–100) — proxy only"
            >
              Risk Index
            </dt>
            <dd className="font-mono text-[#F2C36B]">
              {Number.isFinite(risk) ? `${risk.toFixed(1)} / 100` : '—'}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-2">
            <dt
              className="text-text-muted"
              title={
                dataMode === 'MODE_A_SYNTHETIC'
                  ? 'Scenario-conditional S01 environmental proxy (0–100)'
                  : 'Protected-region vulnerability exposure is unavailable; see Scientific scope and limitations'
              }
            >
              {dataMode === 'MODE_A_SYNTHETIC' ? 'S01 Vuln. Proxy' : 'Protected-Region Vuln.'}
            </dt>
            <dd className="font-mono text-[#C5BDF2]">
              {dataMode === 'MODE_A_SYNTHETIC' && Number.isFinite(vuln) ? (
                <span>{vuln.toFixed(1)} / 100</span>
              ) : (
                <span
                  className="text-text-muted"
                  title="Protected-region vulnerability exposure is unavailable; see Scientific scope and limitations"
                  aria-label="Protected-region vulnerability unavailable"
                >
                  —
                </span>
              )}
            </dd>
          </div>
        </dl>
        {dataMode === 'MODE_B_REAL_CONTEXT' && (
          <p className="mt-1.5 text-[11px] leading-snug text-text-dim">
            Fuel/moisture values reflect the dry-season estimate profile (not simulated in Mode B).
          </p>
        )}
      </div>

      {/* Link to live BLACKOUT probabilistic state */}
      <div className="mt-2.5 flex items-center justify-between gap-2 rounded-lg border border-border-subtle bg-card px-2.5 py-2 text-[11px]">
        <span className="text-text-muted">Causal beliefs</span>
        <button
          type="button"
          onClick={() => setActiveView('blackout')}
          className="cursor-pointer font-medium text-accent-bright hover:underline"
        >
          Open Intel →
        </button>
      </div>

      <div className="mt-2.5 flex items-center justify-between border-t border-border-subtle pt-2 font-mono text-[11px] text-text-dim tabular-nums">
        <span>Mask SHA-256</span>
        <span>{terrain.dataset_identity?.burnable_mask_sha256?.slice(0, 10) ?? '—'}</span>
      </div>
    </aside>
  );
}
