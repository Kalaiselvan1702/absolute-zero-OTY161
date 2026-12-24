import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { Compass, Info, RotateCcw, Wind, ZoomIn, ZoomOut } from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import { CellState } from '../../types/fireline';
import { compassLabelFromDeg } from '../../utils/format';
import {
  ELEVATION_RAMP,
  FUEL_RAMP,
  LANDCOVER_COLORS,
  MOISTURE_RAMP,
  RISK_RAMP,
  SLOPE_RAMP,
  UNAVAILABLE_CELL_RGB,
  UNIT_STATUS_COLORS,
  VULNERABILITY_RAMP,
  sampleRamp,
  type RGB,
} from '../../utils/colorScales';

interface RouteLike {
  key: string;
  unit_id: string;
  waypoints: [number, number][];
  engagement_cell: [number, number] | null;
  color: string;
  isPreview: boolean;
}

interface Props {
  hillshade: Float32Array;
  activeRoutes: RouteLike[];
  onSwitchTo2D: () => void;
}

interface ProjectedQuad {
  r: number;
  c: number;
  depth: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  x3: number;
  y3: number;
}

function pointInQuad(px: number, py: number, q: ProjectedQuad): boolean {
  const xs = [q.x0, q.x1, q.x2, q.x3];
  const ys = [q.y0, q.y1, q.y2, q.y3];
  let inside = false;
  for (let i = 0, j = 3; i < 4; j = i++) {
    const xi = xs[i];
    const yi = ys[i];
    const xj = xs[j];
    const yj = ys[j];
    const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi || 1e-6) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Zero-dependency offline 3D terrain heightfield renderer (Canvas 2D painter's algorithm).
 * Visualizes the EXACT canonical 64×64 elevation grid, burnable_mask, fire state, units, and routes.
 * No WebGL required, zero network calls, lazy-loaded only when the user selects 3D mode.
 */
export default function DigitalTwin3DCanvas({ hillshade, activeRoutes, onSwitchTo2D }: Props) {
  const {
    terrain,
    scenario,
    dataMode,
    currentFrame,
    currentCellState,
    currentStep,
    simulationOverlaysEnabled,
    baseLayer,
    showFire,
    showGrid,
    showWaterOutline,
    showUnits,
    showIgnitions,
    selectedCell,
    setSelectedCell,
  } = useCommand();

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const quadsRef = useRef<ProjectedQuad[]>([]);

  const [yawDeg, setYawDeg] = useState(-32);
  const [pitchDeg, setPitchDeg] = useState(38);
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [exaggeration, setExaggeration] = useState(2.0);
  const [hoverCell, setHoverCell] = useState<[number, number] | null>(null);
  const [infoOpen, setInfoOpen] = useState(false);
  const [size, setSize] = useState({ w: 800, h: 600 });

  const dragRef = useRef({
    active: false,
    panMode: false,
    x: 0,
    y: 0,
    yaw: 0,
    pitch: 0,
    px: 0,
    py: 0,
    moved: false,
  });

  // Native non-passive wheel listener to prevent browser scroll without console warnings
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      setZoom((z) => Math.max(0.65, Math.min(2.6, Number((z * factor).toFixed(2)))));
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const obs = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 50 && rect.height > 50) {
        setSize({ w: Math.round(rect.width), h: Math.round(rect.height) });
      }
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const cellColors = useMemo(() => {
    if (!terrain) return [];
    const { rows, cols } = terrain.grid;
    const {
      elevation_m,
      slope_deg,
      landcover_code,
      burnable_mask,
      partition_mask,
      effective_fuel_load_kg_m2,
      fuel_moisture_pct,
      heuristic_ignition_risk_score,
      vulnerability_score_s01_proxy,
    } = terrain.layers;
    const [eMin, eMax] = terrain.elevationRange;
    const [sMin, sMax] = terrain.slopeRange;
    const [fMin, fMax] = terrain.fuelRange;
    const [mMin, mMax] = terrain.moistureRange;

    const out: RGB[] = new Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const lc = landcover_code[idx];
        const isWater = lc === 80;
        const hs = hillshade[idx] ?? 1;
        let rgb: RGB;
        let isUnavailableCell = false;

        if (isWater && baseLayer !== 'partition') {
          rgb = [28, 78, 120];
        } else {
          switch (baseLayer) {
            case 'landcover':
              rgb = LANDCOVER_COLORS[lc] ?? [68, 76, 86];
              break;
            case 'burnable':
              rgb = burnable_mask[idx] === 1 ? [40, 88, 66] : [62, 72, 86];
              break;
            case 'partition': {
              const p = partition_mask[idx];
              rgb = p === 0 ? [28, 88, 138] : p === 1 ? [42, 78, 96] : [68, 74, 58];
              break;
            }
            case 'fuel': {
              const val = effective_fuel_load_kg_m2[idx];
              if (burnable_mask[idx] !== 1) {
                rgb = [30, 38, 48];
              } else if (Number.isFinite(val) && Number.isFinite(fMin) && Number.isFinite(fMax)) {
                rgb = sampleRamp(FUEL_RAMP, (val - fMin) / (fMax - fMin || 1));
              } else {
                rgb = UNAVAILABLE_CELL_RGB;
                isUnavailableCell = true;
              }
              break;
            }
            case 'moisture': {
              const val = fuel_moisture_pct[idx];
              if (Number.isFinite(val) && Number.isFinite(mMin) && Number.isFinite(mMax)) {
                rgb = sampleRamp(MOISTURE_RAMP, (val - mMin) / (mMax - mMin || 1));
              } else {
                rgb = UNAVAILABLE_CELL_RGB;
                isUnavailableCell = true;
              }
              break;
            }
            case 'slope': {
              const val = slope_deg[idx];
              if (Number.isFinite(val) && Number.isFinite(sMin) && Number.isFinite(sMax)) {
                rgb = sampleRamp(SLOPE_RAMP, (val - sMin) / (sMax - sMin || 1));
              } else {
                rgb = UNAVAILABLE_CELL_RGB;
                isUnavailableCell = true;
              }
              break;
            }
            case 'risk': {
              const val = heuristic_ignition_risk_score[idx];
              if (burnable_mask[idx] !== 1) {
                rgb = [26, 36, 46];
              } else if (Number.isFinite(val)) {
                rgb = sampleRamp(RISK_RAMP, val / 100);
              } else {
                rgb = UNAVAILABLE_CELL_RGB;
                isUnavailableCell = true;
              }
              break;
            }
            case 'vulnerability': {
              const val = vulnerability_score_s01_proxy[idx];
              if (
                dataMode === 'MODE_A_SYNTHETIC' &&
                burnable_mask[idx] === 1 &&
                Number.isFinite(val)
              ) {
                rgb = sampleRamp(VULNERABILITY_RAMP, val / 100);
              } else if (dataMode === 'MODE_A_SYNTHETIC' && burnable_mask[idx] !== 1) {
                rgb = [26, 36, 46];
              } else {
                rgb = UNAVAILABLE_CELL_RGB;
                isUnavailableCell = true;
              }
              break;
            }
            case 'terrain':
            default: {
              const val = elevation_m[idx];
              if (lc === 50) rgb = [86, 94, 106];
              else if (lc === 60) rgb = [90, 86, 78];
              else if (Number.isFinite(val) && Number.isFinite(eMin) && Number.isFinite(eMax)) {
                rgb = sampleRamp(ELEVATION_RAMP, (val - eMin) / (eMax - eMin || 1));
              } else {
                rgb = UNAVAILABLE_CELL_RGB;
                isUnavailableCell = true;
              }
              break;
            }
          }
          if (!isUnavailableCell && Number.isFinite(hs)) {
            rgb = [
              Math.min(255, Math.round(rgb[0] * hs)),
              Math.min(255, Math.round(rgb[1] * hs)),
              Math.min(255, Math.round(rgb[2] * hs)),
            ];
          }
        }
        out[idx] = rgb;
      }
    }
    return out;
  }, [terrain, hillshade, baseLayer, dataMode]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !terrain) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);

    const { rows, cols } = terrain.grid;
    const { elevation_m, burnable_mask, landcover_code } = terrain.layers;
    const [eMin, eMax] = terrain.elevationRange;
    const hasElevRange = Number.isFinite(eMin) && Number.isFinite(eMax);
    const elevSpan = hasElevRange ? (eMax - eMin || 1) : 1;
    // True scale relative to 6400m side: keep base modest, scale explicitly by user exaggeration
    const worldHalf = 1;
    const maxHeightWorld = (elevSpan / (cols * terrain.grid.cell_size_m)) * 2.0 * exaggeration;

    const yaw = (yawDeg * Math.PI) / 180;
    const pitch = (pitchDeg * Math.PI) / 180;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const scale = Math.min(size.w, size.h) * 0.43 * zoom;
    const cx = size.w / 2 + pan.x;
    const cy = size.h / 2 + size.h * 0.04 + pan.y;

    const project = (nx: number, ny: number, nz: number): [number, number, number] => {
      // Rotate around vertical Z axis (yaw), then tilt by pitch
      const rx = nx * cosY - ny * sinY;
      const ry = nx * sinY + ny * cosY;
      const py = ry * sinP - nz * cosP;
      const depth = ry * cosP + nz * sinP;
      return [cx + rx * scale, cy + py * scale, depth];
    };

    // Build vertex height grid (rows+1 x cols+1) averaged from neighboring cell elevations
    const vH = new Float32Array((rows + 1) * (cols + 1));
    for (let vr = 0; vr <= rows; vr++) {
      for (let vc = 0; vc <= cols; vc++) {
        let sum = 0;
        let cnt = 0;
        for (let dr = -1; dr <= 0; dr++) {
          for (let dc = -1; dc <= 0; dc++) {
            const rr = vr + dr;
            const cc = vc + dc;
            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
              const e = elevation_m[rr * cols + cc];
              if (Number.isFinite(e)) {
                sum += e;
                cnt++;
              }
            }
          }
        }
        const elev = cnt > 0 ? sum / cnt : (hasElevRange ? eMin : 0);
        vH[vr * (cols + 1) + vc] = hasElevRange ? ((elev - eMin) / elevSpan) * maxHeightWorld : 0;
      }
    }

    const vX = new Float32Array((rows + 1) * (cols + 1));
    const vY = new Float32Array((rows + 1) * (cols + 1));
    const vD = new Float32Array((rows + 1) * (cols + 1));
    for (let vr = 0; vr <= rows; vr++) {
      const ny = (vr / rows) * 2 - 1;
      for (let vc = 0; vc <= cols; vc++) {
        const nx = (vc / cols) * 2 - 1;
        const i = vr * (cols + 1) + vc;
        const [sx, sy, sd] = project(nx * worldHalf, ny * worldHalf, vH[i]);
        vX[i] = sx;
        vY[i] = sy;
        vD[i] = sd;
      }
    }

    // Subtle dark base skirt walls (drawn in back-to-front depth order)
    const baseZ = -0.06;
    const cornerEdges: Array<[number, number, number, number]> = [
      [0, 0, 0, cols],
      [0, cols, rows, cols],
      [rows, cols, rows, 0],
      [rows, 0, 0, 0],
    ];
    const sortedEdges = cornerEdges
      .map((edge) => {
        const i1 = edge[0] * (cols + 1) + edge[1];
        const i2 = edge[2] * (cols + 1) + edge[3];
        return { edge, depth: (vD[i1] + vD[i2]) * 0.5 };
      })
      .sort((a, b) => a.depth - b.depth);
    ctx.strokeStyle = '#293743';
    ctx.fillStyle = '#0F1820';
    ctx.lineWidth = 1;
    for (const { edge: [r1, c1, r2, c2] } of sortedEdges) {
      const i1 = r1 * (cols + 1) + c1;
      const i2 = r2 * (cols + 1) + c2;
      const [bx1, by1] = project((c1 / cols) * 2 - 1, (r1 / rows) * 2 - 1, baseZ);
      const [bx2, by2] = project((c2 / cols) * 2 - 1, (r2 / rows) * 2 - 1, baseZ);
      ctx.beginPath();
      ctx.moveTo(vX[i1], vY[i1]);
      ctx.lineTo(vX[i2], vY[i2]);
      ctx.lineTo(bx2, by2);
      ctx.lineTo(bx1, by1);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    const quads: ProjectedQuad[] = new Array(rows * cols);
    let qi = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i0 = r * (cols + 1) + c;
        const i1 = r * (cols + 1) + c + 1;
        const i2 = (r + 1) * (cols + 1) + c + 1;
        const i3 = (r + 1) * (cols + 1) + c;
        quads[qi++] = {
          r,
          c,
          depth: (vD[i0] + vD[i1] + vD[i2] + vD[i3]) * 0.25,
          x0: vX[i0],
          y0: vY[i0],
          x1: vX[i1],
          y1: vY[i1],
          x2: vX[i2],
          y2: vY[i2],
          x3: vX[i3],
          y3: vY[i3],
        };
      }
    }

    // Back-to-front painter's sort (smaller depth drawn first)
    quads.sort((a, b) => a.depth - b.depth);
    quadsRef.current = quads;

    for (let i = 0; i < quads.length; i++) {
      const q = quads[i];
      const idx = q.r * cols + q.c;
      const isBurnable = burnable_mask[idx] === 1;
      const isWater = landcover_code[idx] === 80;
      const st = showFire && simulationOverlaysEnabled && currentCellState ? currentCellState[idx] : CellState.UNBURNED;

      let fill = `rgb(${cellColors[idx][0]},${cellColors[idx][1]},${cellColors[idx][2]})`;
      let stroke = showGrid ? 'rgba(237,242,244,0.16)' : fill;
      let lw = showGrid ? 0.6 : 0.7;

      // STRICT burnable_mask enforcement: water & non-burnable NEVER show fire, burned, or suppressed!
      if (isBurnable && showFire && simulationOverlaysEnabled && currentCellState) {
        if (st === CellState.BURNING) {
          fill = '#EA6A25';
          stroke = '#F0B44C';
          lw = 1.0;
        } else if (st === CellState.BURNED) {
          fill = '#6C2824';
          stroke = '#8F3932';
          lw = 0.6;
        } else if (st === CellState.SUPPRESSED) {
          fill = '#3AA99C';
          stroke = '#7CE2D6';
          lw = 0.9;
        }
      } else if (showWaterOutline && isWater) {
        stroke = 'rgba(96, 169, 216, 0.85)';
        lw = 0.85;
      }

      ctx.beginPath();
      ctx.moveTo(q.x0, q.y0);
      ctx.lineTo(q.x1, q.y1);
      ctx.lineTo(q.x2, q.y2);
      ctx.lineTo(q.x3, q.y3);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw;
      ctx.stroke();

      // Highlight selected / hovered cell
      if (selectedCell && selectedCell[0] === q.r && selectedCell[1] === q.c) {
        ctx.strokeStyle = '#70CFC2';
        ctx.lineWidth = 2.4;
        ctx.stroke();
      } else if (hoverCell && hoverCell[0] === q.r && hoverCell[1] === q.c) {
        ctx.strokeStyle = '#EDF2F4';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    }

    const projectCell = (r: number, c: number, zOff = 0): [number, number] => {
      const rr = Math.max(0, Math.min(rows - 1, Math.round(r)));
      const cc = Math.max(0, Math.min(cols - 1, Math.round(c)));
      const elev = elevation_m[rr * cols + cc];
      const nz = hasElevRange
        ? (((Number.isFinite(elev) ? elev : eMin) - eMin) / elevSpan) * maxHeightWorld + zOff
        : zOff;
      const nx = ((c + 0.5) / cols) * 2 - 1;
      const ny = ((r + 0.5) / rows) * 2 - 1;
      const [sx, sy] = project(nx * worldHalf, ny * worldHalf, nz);
      return [sx, sy];
    };

    // Draped routes
    if (activeRoutes.length > 0) {
      for (const rt of activeRoutes) {
        if (rt.waypoints.length < 2) continue;
        ctx.beginPath();
        rt.waypoints.forEach(([r, c], idx) => {
          const [sx, sy] = projectCell(r, c, 0.03);
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.strokeStyle = 'rgba(11, 17, 23, 0.85)';
        ctx.lineWidth = 4.2;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.stroke();

        ctx.strokeStyle = rt.color;
        ctx.lineWidth = 2.2;
        ctx.setLineDash(rt.isPreview ? [6, 4] : [4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        if (rt.engagement_cell) {
          const [ex, ey] = projectCell(rt.engagement_cell[0], rt.engagement_cell[1], 0.035);
          ctx.beginPath();
          ctx.arc(ex, ey, 5.5, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(11, 17, 23, 0.78)';
          ctx.fill();
          ctx.strokeStyle = rt.color;
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }
      }
    }

    // Ignition markers
    if (showIgnitions && simulationOverlaysEnabled && scenario?.ignitions) {
      scenario.ignitions.forEach((ig, idx) => {
        const [sx, sy] = projectCell(ig.row, ig.col, 0.06);
        const active = currentStep >= ig.step;
        ctx.save();
        ctx.globalAlpha = active ? 1 : 0.45;
        ctx.beginPath();
        ctx.moveTo(sx, sy - 8);
        ctx.lineTo(sx + 7, sy + 4);
        ctx.lineTo(sx - 7, sy + 4);
        ctx.closePath();
        ctx.fillStyle = '#F0B44C';
        ctx.strokeStyle = '#0B1117';
        ctx.lineWidth = 1.4;
        ctx.fill();
        ctx.stroke();
        ctx.font = 'bold 11px monospace';
        ctx.textAlign = 'center';
        ctx.fillStyle = '#FDE68A';
        ctx.fillText(`I${idx + 1}`, sx, sy - 11);
        ctx.restore();
      });
    }

    // Firefighting Units
    const units = currentFrame?.units ?? [];
    if (showUnits && simulationOverlaysEnabled && units.length > 0) {
      for (const u of units) {
        const [gx, gy] = projectCell(u.row, u.col, 0);
        const [sx, sy] = projectCell(u.row, u.col, 0.09);
        const st = UNIT_STATUS_COLORS[u.status];
        ctx.beginPath();
        ctx.moveTo(gx, gy);
        ctx.lineTo(sx, sy);
        ctx.strokeStyle = st.hex;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(sx, sy, 12, 0, Math.PI * 2);
        ctx.fillStyle = '#121C25';
        ctx.fill();
        ctx.strokeStyle = st.hex;
        ctx.lineWidth = 2.4;
        ctx.stroke();

        ctx.font = 'bold 10px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = '#EDF2F4';
        ctx.fillText(u.unit_id, sx, sy);
      }
    }

    // North arrow indicator in terrain space (elevated above northern edge ridge, label offset along vector)
    const northZ = vH[Math.floor(cols / 2)] + 0.04;
    const [n0x, n0y] = project(0, -1.03, northZ);
    const [n1x, n1y] = project(0, -1.17, northZ);
    const ndx = n1x - n0x;
    const ndy = n1y - n0y;
    const nLen = Math.hypot(ndx, ndy) || 1;
    ctx.beginPath();
    ctx.moveTo(n0x, n0y);
    ctx.lineTo(n1x, n1y);
    ctx.strokeStyle = '#70CFC2';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.font = 'bold 12px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#70CFC2';
    ctx.fillText('N', n1x + (ndx / nLen) * 11, n1y + (ndy / nLen) * 11);
  }, [
    terrain,
    size,
    yawDeg,
    pitchDeg,
    zoom,
    pan,
    exaggeration,
    cellColors,
    showFire,
    showGrid,
    showWaterOutline,
    showUnits,
    showIgnitions,
    simulationOverlaysEnabled,
    currentCellState,
    currentFrame,
    currentStep,
    scenario,
    activeRoutes,
    selectedCell,
    hoverCell,
  ]);

  const pickCell = (e: MouseEvent<HTMLCanvasElement>): [number, number] | null => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const quads = quadsRef.current;
    // Reverse painter order (front-most first)
    for (let i = quads.length - 1; i >= 0; i--) {
      if (pointInQuad(px, py, quads[i])) {
        return [quads[i].r, quads[i].c];
      }
    }
    return null;
  };

  const handleDown = (e: MouseEvent<HTMLCanvasElement>) => {
    const panMode = e.shiftKey || e.button === 2 || e.button === 1;
    dragRef.current = {
      active: true,
      panMode,
      x: e.clientX,
      y: e.clientY,
      yaw: yawDeg,
      pitch: pitchDeg,
      px: pan.x,
      py: pan.y,
      moved: false,
    };
  };

  const handleMove = (e: MouseEvent<HTMLCanvasElement>) => {
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.x;
      const dy = e.clientY - dragRef.current.y;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) dragRef.current.moved = true;
      if (dragRef.current.panMode) {
        setPan({ x: dragRef.current.px + dx, y: dragRef.current.py + dy });
      } else {
        setYawDeg(dragRef.current.yaw - dx * 0.45);
        setPitchDeg(Math.max(16, Math.min(82, dragRef.current.pitch + dy * 0.35)));
      }
    } else {
      setHoverCell(pickCell(e));
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLCanvasElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setYawDeg((y) => y - 6);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setYawDeg((y) => y + 6);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setPitchDeg((p) => Math.min(82, p + 4));
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setPitchDeg((p) => Math.max(16, p - 4));
    } else if (e.key === '+' || e.key === '=') {
      e.preventDefault();
      setZoom((z) => Math.min(2.6, Number((z + 0.15).toFixed(2))));
    } else if (e.key === '-') {
      e.preventDefault();
      setZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))));
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      setYawDeg(-32);
      setPitchDeg(38);
      setZoom(1.0);
      setPan({ x: 0, y: 0 });
    }
  };

  const handleUp = (e: MouseEvent<HTMLCanvasElement>) => {
    const wasMoved = dragRef.current.moved;
    const wasPan = dragRef.current.panMode;
    dragRef.current.active = false;
    if (!wasMoved && !wasPan) {
      const cell = pickCell(e);
      if (cell) setSelectedCell(cell);
    }
  };

  return (
    <div ref={containerRef} className="relative h-full w-full overflow-hidden bg-[#090F15]">
      <canvas
        ref={canvasRef}
        tabIndex={0}
        data-3d-canvas="true"
        onContextMenu={(e) => e.preventDefault()}
        onMouseDown={handleDown}
        onMouseMove={handleMove}
        onMouseUp={handleUp}
        onKeyDown={handleKeyDown}
        onMouseLeave={() => {
          dragRef.current.active = false;
          setHoverCell(null);
        }}
        className="block h-full w-full cursor-grab active:cursor-grabbing"
        aria-label="3D terrain heightfield visualization. Drag to orbit, Shift-drag or right-drag to pan, use arrow keys to rotate, plus or minus to zoom, R to reset."
      />

      {/* Top-left scientific honesty notice for 3D (collapsible on compact viewports) */}
      <div className="pointer-events-auto absolute left-2.5 top-2.5 max-w-[260px] rounded-lg border border-border-strong bg-surface/95 px-2.5 py-1.5 text-[11px] text-text-secondary sm:left-3 sm:top-3 sm:max-w-[330px] sm:px-3 sm:py-2">
        <div className="flex items-center justify-between gap-2 font-mono font-semibold text-accent-bright">
          <span>3D Heightfield ({exaggeration.toFixed(1)}×)</span>
          <button
            type="button"
            onClick={() => setInfoOpen((v) => !v)}
            aria-expanded={infoOpen}
            aria-label="Toggle 3D vertical relief note"
            className="cursor-pointer rounded p-0.5 text-text-muted hover:text-text-primary sm:hidden"
          >
            <Info className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
        <p className={`${infoOpen ? 'block' : 'hidden'} mt-0.5 leading-snug text-text-muted sm:block`}>
          Exact 64×64 elevation mesh &amp; mask clipping. Vertical relief is exaggerated{' '}
          <strong className="text-text-primary">{exaggeration.toFixed(1)}×</strong> for legibility —
          does not alter data or improve scientific accuracy. Drag to orbit · Shift-drag to pan.
        </p>
      </div>

      {/* Compact 3D Wind indicator when floating WindCompass is hidden (< xl) */}
      {dataMode !== 'MODE_B_REAL_CONTEXT' && terrain?.weather[Math.min(currentStep, Math.max(0, terrain.weather.length - 1))] && (
        <div className="pointer-events-none absolute right-2.5 top-2.5 flex items-center gap-1.5 rounded-lg border border-border-strong bg-surface/95 px-2.5 py-1 font-mono text-[10.5px] text-text-secondary tabular-nums xl:hidden">
          <Wind className="h-3.5 w-3.5 text-[#64B0E0]" aria-hidden="true" />
          <span>
            {terrain.weather[Math.min(currentStep, terrain.weather.length - 1)].wind_speed_m_s.toFixed(1)} m/s →{' '}
            {compassLabelFromDeg(
              terrain.weather[Math.min(currentStep, terrain.weather.length - 1)].wind_direction_to_deg,
            )}
          </span>
        </div>
      )}

      {/* Bottom-left compact camera & exaggeration controls */}
      <div className="absolute bottom-2.5 left-2.5 right-2.5 flex flex-wrap items-center justify-between gap-2 sm:bottom-3 sm:left-3 sm:right-auto">
        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-border-strong bg-surface/95 px-2.5 py-1.5 font-mono text-[11px] sm:px-3 sm:py-2">
          <label className="flex items-center gap-1.5 text-text-muted">
            <span>Relief {exaggeration.toFixed(1)}×</span>
            <input
              type="range"
              min={1}
              max={4}
              step={0.5}
              value={exaggeration}
              onChange={(e) => setExaggeration(Number(e.target.value))}
              aria-label="Vertical exaggeration factor"
              className="w-16 accent-[#55B7AA] sm:w-20"
            />
          </label>
          <div className="flex items-center gap-1 border-l border-border-subtle pl-2">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))))}
              aria-label="Zoom out 3D view"
              className="cursor-pointer rounded p-1 text-text-secondary hover:bg-elevated hover:text-text-primary"
            >
              <ZoomOut className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2.6, Number((z + 0.15).toFixed(2))))}
              aria-label="Zoom in 3D view"
              className="cursor-pointer rounded p-1 text-text-secondary hover:bg-elevated hover:text-text-primary"
            >
              <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => {
                setYawDeg(0);
                setPitchDeg(82);
                setZoom(1.0);
                setPan({ x: 0, y: 0 });
              }}
              title="Top-down North view"
              aria-label="Reset to north top-down view"
              className="flex cursor-pointer items-center gap-1 rounded px-1.5 py-1 text-text-secondary hover:bg-elevated hover:text-text-primary"
            >
              <Compass className="h-3.5 w-3.5" aria-hidden="true" />
              <span>North</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setYawDeg(-32);
                setPitchDeg(38);
                setZoom(1.0);
                setPan({ x: 0, y: 0 });
              }}
              title="Reset orbit angle"
              aria-label="Reset 3D orbit angle"
              className="cursor-pointer rounded p-1 text-text-secondary hover:bg-elevated hover:text-text-primary"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
          <button
            type="button"
            onClick={onSwitchTo2D}
            className="cursor-pointer rounded border border-border-strong bg-elevated px-2 py-0.5 text-text-primary hover:border-accent"
          >
            2D
          </button>
        </div>

        {hoverCell && terrain && (
          <div className="pointer-events-none rounded-md border border-border-strong bg-surface/95 px-2.5 py-1 font-mono text-[11px] text-text-secondary tabular-nums sm:hidden">
            r{hoverCell[0]}, c{hoverCell[1]} ·{' '}
            {(() => {
              const elevVal = terrain.layers.elevation_m[hoverCell[0] * terrain.grid.cols + hoverCell[1]];
              return Number.isFinite(elevVal) ? `${elevVal.toFixed(0)} m` : 'N/A';
            })()}
          </div>
        )}
      </div>

      {hoverCell && terrain && (
        <div className="pointer-events-none absolute bottom-3 right-3 hidden rounded-md border border-border-strong bg-surface px-2.5 py-1 font-mono text-[11px] text-text-secondary tabular-nums sm:block">
          r{hoverCell[0]}, c{hoverCell[1]} ·{' '}
          {(() => {
            const elevVal = terrain.layers.elevation_m[hoverCell[0] * terrain.grid.cols + hoverCell[1]];
            return Number.isFinite(elevVal) ? `${elevVal.toFixed(0)} m` : 'N/A';
          })()}
        </div>
      )}
    </div>
  );
}
