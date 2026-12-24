import type { ProvenanceKind, UnitStatus } from '../types/fireline';

export type RGB = [number, number, number];

/** Neutral slate RGB used when a cell value is NaN/unavailable (never coerced to 0 or max). */
export const UNAVAILABLE_CELL_RGB: RGB = [32, 38, 46];

export function lerpRgb(a: RGB, b: RGB, t: number): RGB {
  const c = Math.max(0, Math.min(1, t));
  return [
    Math.round(a[0] + (b[0] - a[0]) * c),
    Math.round(a[1] + (b[1] - a[1]) * c),
    Math.round(a[2] + (b[2] - a[2]) * c),
  ];
}

export function sampleRamp(stops: Array<[number, RGB]>, t: number): RGB {
  if (!Number.isFinite(t)) return UNAVAILABLE_CELL_RGB;
  const c = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (c >= t0 && c <= t1) {
      return lerpRgb(c0, c1, (c - t0) / (t1 - t0 || 1));
    }
  }
  return stops[stops.length - 1][1];
}

/** Desaturated topographic elevation ramp so fire, units & water remain unmistakably legible */
export const ELEVATION_RAMP: Array<[number, RGB]> = [
  [0.0, [24, 38, 42]],
  [0.28, [34, 52, 48]],
  [0.55, [52, 68, 58]],
  [0.78, [78, 84, 72]],
  [1.0, [118, 114, 106]],
];

/** Sequential slope gradient ramp (cool slate -> muted ochre -> burnt sienna) */
export const SLOPE_RAMP: Array<[number, RGB]> = [
  [0.0, [20, 31, 41]],
  [0.38, [44, 71, 92]],
  [0.72, [136, 108, 66]],
  [1.0, [196, 92, 56]],
];

/** Fuel load proxy (kg/m2) — slate -> sage -> olive -> amber-brown */
export const FUEL_RAMP: Array<[number, RGB]> = [
  [0.0, [24, 34, 43]],
  [0.28, [40, 62, 52]],
  [0.62, [84, 106, 62]],
  [0.85, [152, 120, 54]],
  [1.0, [188, 98, 46]],
];

/** Fuel moisture (%) — dry terracotta -> olive -> moist teal-blue */
export const MOISTURE_RAMP: Array<[number, RGB]> = [
  [0.0, [174, 82, 44]],
  [0.35, [142, 118, 58]],
  [0.65, [52, 104, 92]],
  [1.0, [36, 112, 134]],
];

/** Heuristic ignition risk index (0-100) — blue-slate -> teal -> amber -> orange -> crimson */
export const RISK_RAMP: Array<[number, RGB]> = [
  [0.0, [22, 36, 48]],
  [0.3, [44, 92, 88]],
  [0.55, [168, 132, 44]],
  [0.78, [212, 102, 38]],
  [1.0, [212, 58, 50]],
];

/** Vulnerability proxy (0-1) — slate -> steel -> plum -> amber -> crimson */
export const VULNERABILITY_RAMP: Array<[number, RGB]> = [
  [0.0, [20, 32, 44]],
  [0.35, [54, 78, 118]],
  [0.65, [138, 92, 148]],
  [0.85, [214, 112, 52]],
  [1.0, [220, 62, 54]],
];

/** Perceptually ordered, color-blind-safe sequential ramp (cividis-inspired) for probabilities */
export const PROBABILITY_CIVIDIS_RAMP: Array<[number, RGB]> = [
  [0.0, [16, 36, 66]],
  [0.25, [54, 78, 108]],
  [0.5, [118, 118, 110]],
  [0.75, [196, 166, 66]],
  [1.0, [252, 232, 82]],
];

/** Sequential predictive-entropy ramp (nats, 0 to log(3)) */
export const ENTROPY_RAMP: Array<[number, RGB]> = [
  [0.0, [18, 30, 46]],
  [0.35, [48, 76, 118]],
  [0.7, [120, 102, 164]],
  [1.0, [224, 152, 198]],
];

/** Sensor conflict / disagreement sequential ramp (0 to 1) */
export const CONFLICT_RAMP: Array<[number, RGB]> = [
  [0.0, [20, 46, 52]],
  [0.35, [62, 128, 112]],
  [0.7, [210, 146, 54]],
  [1.0, [218, 72, 62]],
];

/** ESA WorldCover 2021 muted tactical palette */
export const LANDCOVER_COLORS: Record<number, RGB> = {
  10: [38, 70, 56],   // Tree cover
  20: [64, 82, 54],   // Shrubland
  30: [92, 100, 60],  // Grassland
  40: [118, 108, 62], // Cropland
  50: [94, 103, 114], // Built-up
  60: [88, 82, 76],   // Bare / sparse
  80: [28, 74, 112],  // Permanent water
};

export const UNIT_STATUS_COLORS: Record<
  UnitStatus,
  { hex: string; bg: string; text: string; border: string; label: string }
> = {
  AVAILABLE: {
    hex: '#55B7AA',
    bg: 'bg-[#173234]',
    text: 'text-[#89DDD2]',
    border: 'border-[#3A7E78]',
    label: 'Available',
  },
  DISPATCHED: {
    hex: '#64B0E0',
    bg: 'bg-[#182E3F]',
    text: 'text-[#9AD0F0]',
    border: 'border-[#3A6D91]',
    label: 'Dispatched',
  },
  MOVING: {
    hex: '#7ABDF0',
    bg: 'bg-[#1A3144]',
    text: 'text-[#A8D8FA]',
    border: 'border-[#457EA8]',
    label: 'Moving',
  },
  SUPPRESSING: {
    hex: '#6BD3C7',
    bg: 'bg-[#153B3C]',
    text: 'text-[#A0ECE3]',
    border: 'border-[#55B7AA]',
    label: 'Suppressing',
  },
  COOLDOWN: {
    hex: '#E6A945',
    bg: 'bg-[#362916]',
    text: 'text-[#F5C975]',
    border: 'border-[#8C6423]',
    label: 'Cooldown',
  },
  UNAVAILABLE: {
    hex: '#8494A0',
    bg: 'bg-[#212D37]',
    text: 'text-[#B2C0CA]',
    border: 'border-[#465664]',
    label: 'Unavailable',
  },
};

export const PROVENANCE_STYLES: Record<
  ProvenanceKind,
  { bg: string; text: string; border: string; label: string; glyph: string }
> = {
  MEASURED: {
    bg: 'bg-[#15312A]',
    text: 'text-[#7DD9BE]',
    border: 'border-[#2E7563]',
    label: 'MEASURED',
    glyph: '■',
  },
  OBSERVED: {
    bg: 'bg-[#172C3D]',
    text: 'text-[#92CAF0]',
    border: 'border-[#32658A]',
    label: 'OBSERVED',
    glyph: '●',
  },
  DERIVED: {
    bg: 'bg-[#25243D]',
    text: 'text-[#C5BDF2]',
    border: 'border-[#575091]',
    label: 'DERIVED',
    glyph: '◆',
  },
  ESTIMATED: {
    bg: 'bg-[#182E3A]',
    text: 'text-[#98D2EB]',
    border: 'border-[#39728C]',
    label: 'ESTIMATED',
    glyph: '◐',
  },
  SYNTHETIC: {
    bg: 'bg-[#342815]',
    text: 'text-[#F2C36B]',
    border: 'border-[#856124]',
    label: 'SYNTHETIC',
    glyph: '△',
  },
  EVALUATION_ONLY: {
    bg: 'bg-[#34202F]',
    text: 'text-[#EAB1D4]',
    border: 'border-[#85466C]',
    label: 'EVAL ONLY',
    glyph: '⊘',
  },
  UNKNOWN: {
    bg: 'bg-[#202C36]',
    text: 'text-[#B0BEC8]',
    border: 'border-[#465664]',
    label: 'UNKNOWN',
    glyph: '?',
  },
  UNAVAILABLE: {
    bg: 'bg-[#202C36]',
    text: 'text-[#B8C6D0]',
    border: 'border-[#5A6E7F]',
    label: 'UNAVAILABLE',
    glyph: '⊘',
  },
};
