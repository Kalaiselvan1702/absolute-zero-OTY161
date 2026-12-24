/** Decode run-length encoded [value, count, ...] array into a Uint8Array of length totalLen. */
export function decodeRleU8(rle: number[], totalLen: number): Uint8Array {
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (let i = 0; i < rle.length; i += 2) {
    const val = rle[i];
    const cnt = rle[i + 1];
    out.fill(val, pos, Math.min(pos + cnt, totalLen));
    pos += cnt;
  }
  return out;
}

/** Decode nullable numeric array into Float32Array (NaN for null/undefined/non-finite). */
export function toFloat32(arr: (number | null)[] | null | undefined): Float32Array {
  if (!Array.isArray(arr)) return new Float32Array(0);
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    out[i] = typeof v === 'number' && Number.isFinite(v) ? v : NaN;
  }
  return out;
}

/** Return true if an array-like numeric buffer contains at least one finite value. */
export function hasFiniteValues(arr: ArrayLike<number> | null | undefined): boolean {
  if (!arr) return false;
  for (let i = 0; i < arr.length; i++) {
    if (Number.isFinite(arr[i])) return true;
  }
  return false;
}

/** Compute finite min/max range of a Float32Array, or [NaN, NaN] when none are finite. */
export function finiteRange(arr: Float32Array): [number, number] {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (Number.isFinite(v)) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [NaN, NaN];
  return [min, max === min ? min + 1 : max];
}

export function formatMinutes(totalMin: number | null | undefined): string {
  if (totalMin === null || totalMin === undefined || !Number.isFinite(totalMin)) return '—';
  const h = Math.floor(totalMin / 60);
  const m = Math.round(totalMin % 60);
  if (h === 0) return `${m} min`;
  return `${h}h ${String(m).padStart(2, '0')}m`;
}

export function formatHa(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)} ha`;
}

export function formatMeters(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  if (val >= 1000) return `${(val / 1000).toFixed(2)} km`;
  return `${Math.round(val)} m`;
}

export function compassLabelFromDeg(deg: number): string {
  const dirs = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  const norm = ((deg % 360) + 360) % 360;
  return dirs[Math.round(norm / 22.5) % 16];
}

export function cellToLatLon(
  row: number,
  col: number,
  extent: { west: number; south: number; east: number; north: number },
  rows: number,
  cols: number,
): { lat: number; lon: number } {
  const lon = extent.west + ((col + 0.5) / cols) * (extent.east - extent.west);
  const lat = extent.north - ((row + 0.5) / rows) * (extent.north - extent.south);
  return { lat, lon };
}

/** Return full readable scenario label (avoids truncated short names like "S04 Multi-Ign"). */
export function formatScenarioName(
  scenario: { display_name?: string; short_name?: string } | null | undefined,
  includeDetails = false,
): string {
  if (!scenario) return '—';
  const raw = (scenario.display_name ?? scenario.short_name ?? '').trim();
  if (!raw) return '—';
  const normalized = raw.replace(/\s*·\s*/g, ' ');
  if (includeDetails) return normalized;
  const compact = normalized.replace(/\s*\([^)]*\)\s*$/g, '').trim();
  return compact || normalized;
}

import type { DataModeId } from '../types/fireline';

/** Human-readable provenance summary distinguishing terrain context from fire conditions. */
export interface ProvenanceSummary {
  headline: string;
  secondary: string;
  shortLabel: string;
  compactMobile: string;
  explanation: string;
  tone: 'real' | 'mixed' | 'synthetic';
  badgeClasses: string;
}

export function getProvenanceSummary(mode: DataModeId): ProvenanceSummary {
  if (mode === 'MODE_B_REAL_CONTEXT') {
    return {
      headline: 'Real Terrain Context',
      secondary: 'No Simulation Attached',
      shortLabel: 'Real Terrain Context',
      compactMobile: 'Real Terrain',
      explanation:
        'Uses real Copernicus DEM GLO-30 elevation and ESA WorldCover 2021 masks. No synthetic wildfire or weather simulation is attached in this view.',
      tone: 'real',
      badgeClasses: 'border-[#2E7563] bg-[#122923] text-[#83DEC2]',
    };
  }
  if (mode === 'MODE_C_REAL_DEMO_SIM') {
    return {
      headline: 'Real Terrain Context',
      secondary: 'Estimated Fire Conditions',
      shortLabel: 'Real Terrain · Est. Conditions',
      compactMobile: 'Real + Est.',
      explanation:
        'Uses real Copernicus DEM GLO-30 and ESA WorldCover 2021 layers for terrain and non-burnable masks, while fuel load, moisture, and weather conditions are estimated.',
      tone: 'mixed',
      badgeClasses: 'border-[#336982] bg-[#132631] text-[#94CFE9]',
    };
  }
  return {
    headline: 'Synthetic Benchmark Simulation',
    secondary: 'Not an Observed Wildfire',
    shortLabel: 'Synthetic Simulation',
    compactMobile: 'Synthetic',
    explanation:
      'Generated on the synthetic 64×64 benchmark terrain and weather schedule to demonstrate spread physics, containment planning, and resource routing.',
    tone: 'synthetic',
    badgeClasses: 'border-[#7C5A21] bg-[#2B2111] text-[#F0C46D]',
  };
}

/** Humanize simulation completion reason enum while keeping wording scientifically accurate. */
export function formatCompletionReason(raw: string): string {
  if (raw === 'EXTINGUISHED_NO_ACTIVE_FIRE') return 'no active fire remaining';
  if (raw === 'HORIZON_REACHED') return 'horizon reached';
  if (raw === 'WEATHER_INPUT_EXHAUSTED') return 'weather inputs exhausted (paused cleanly)';
  return raw.replace(/_/g, ' ').toLowerCase();
}
