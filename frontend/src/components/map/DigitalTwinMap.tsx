import {
  Suspense,
  lazy,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent,
} from 'react';
import {
  Box,
  Globe2,
  Map as MapIcon,
  Maximize2,
  ShieldAlert,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { FirelineLoader } from '../shared/FirelineLoader';
import { useCommand } from '../../state/CommandContext';
import { CellState, type DataModeId } from '../../types/fireline';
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
import { CellInspector } from './CellInspector';
import { LayerControlPanel } from './LayerControlPanel';
import { MapLegend } from './MapLegend';
import { WindCompass } from './WindCompass';

const DigitalTwin3DCanvas = lazy(() => import('./DigitalTwin3DCanvas'));

const CELL_PX = 10; // Exact 640x640 display texture matching 64x64 @ 100m/cell (6.4x6.4 km)

function computeHillshade(
  elev: Float32Array,
  rows: number,
  cols: number,
  cellSizeM: number,
): Float32Array {
  const shade = new Float32Array(rows * cols);
  const az = (315 * Math.PI) / 180;
  const alt = (42 * Math.PI) / 180;
  const zen = Math.PI / 2 - alt;
  for (let r = 0; r < rows; r++) {
    const rN = Math.max(0, r - 1);
    const rS = Math.min(rows - 1, r + 1);
    for (let c = 0; c < cols; c++) {
      const eC = elev[r * cols + c];
      if (!Number.isFinite(eC)) {
        shade[r * cols + c] = 1.0;
        continue;
      }
      const cW = Math.max(0, c - 1);
      const cE = Math.min(cols - 1, c + 1);
      const eW = Number.isFinite(elev[r * cols + cW]) ? elev[r * cols + cW] : eC;
      const eE = Number.isFinite(elev[r * cols + cE]) ? elev[r * cols + cE] : eC;
      const eN = Number.isFinite(elev[rN * cols + c]) ? elev[rN * cols + c] : eC;
      const eS = Number.isFinite(elev[rS * cols + c]) ? elev[rS * cols + c] : eC;
      const dzdx = (eE - eW) / (2 * cellSizeM);
      const dzdy = (eS - eN) / (2 * cellSizeM);
      const slope = Math.atan(Math.sqrt(dzdx * dzdx + dzdy * dzdy) * 2.1);
      const aspect = Math.atan2(dzdy, -dzdx);
      const val =
        Math.cos(zen) * Math.cos(slope) +
        Math.sin(zen) * Math.sin(slope) * Math.cos(az - aspect);
      shade[r * cols + c] = 0.62 + 0.56 * Math.max(0, Math.min(1, val));
    }
  }
  return shade;
}

export function DigitalTwinMap() {
  const {
    terrain,
    evidence,
    scenario,
    activeRun,
    currentFrame,
    currentCellState,
    currentStep,
    dataMode,
    selectDataMode,
    compatibility,
    simulationOverlaysEnabled,
    baseLayer,
    showFire,
    showGrid,
    showWaterOutline,
    showUnits,
    showRoutes,
    showIgnitions,
    showWindVectors,
    showRealContext,
    smoothFireContours,
    showPredictedFronts,
    setShowPredictedFronts,
    predictionHorizonMin,
    setPredictionHorizonMin,
    policyMode,
    hcmapcState,
    mapViewMode,
    setMapViewMode,
    selectedCell,
    setSelectedCell,
    selectedCandidateId,
    previewCandidateRoutes,
    setPreviewCandidateRoutes,
  } = useCommand();

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mapStageRef = useRef<HTMLDivElement | null>(null);
  const [realImg, setRealImg] = useState<HTMLImageElement | null>(null);
  const [hoverCell, setHoverCell] = useState<[number, number] | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragRef = useRef<{
    active: boolean;
    x: number;
    y: number;
    px: number;
    py: number;
    moved: boolean;
  }>({
    active: false,
    x: 0,
    y: 0,
    px: 0,
    py: 0,
    moved: false,
  });

  const rows = terrain?.grid.rows ?? 64;
  const cols = terrain?.grid.cols ?? 64;
  const canvasW = cols * CELL_PX;
  const canvasH = rows * CELL_PX;

  // Preload local offline Copernicus DEM + ESA WorldCover 2021 basemap PNG
  useEffect(() => {
    if (!evidence?.real_imagery_layer.file) return;
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (!cancelled) setRealImg(img);
    };
    img.onerror = () => {
      if (!cancelled) setRealImg(null);
    };
    img.src = `${import.meta.env.BASE_URL}${evidence.real_imagery_layer.file}`;
    return () => {
      cancelled = true;
    };
  }, [evidence]);

  // Native non-passive wheel listener to avoid passive-listener preventDefault warnings
  useEffect(() => {
    const el = mapStageRef.current;
    if (!el || mapViewMode !== '2D') return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      setZoom((z) => Math.max(0.85, Math.min(4.0, Number((z * factor).toFixed(2)))));
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [mapViewMode]);

  const hillshade = useMemo(() => {
    if (!terrain) return null;
    return computeHillshade(
      terrain.layers.elevation_m,
      terrain.grid.rows,
      terrain.grid.cols,
      terrain.grid.cell_size_m,
    );
  }, [terrain]);

  // Paint canonical 2D geospatial raster + real Ooty context (terrain base only!) + fire overlays
  useEffect(() => {
    if (mapViewMode !== '2D') return;
    const canvas = canvasRef.current;
    if (!canvas || !terrain || !hillshade) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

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

    if (showRealContext && realImg && baseLayer === 'terrain') {
      // Draw real georeferenced Copernicus DEM GLO-30 + ESA WorldCover 2021 ONLY when terrain base is selected
      ctx.drawImage(realImg, 0, 0, canvasW, canvasH);
    } else {
      const img = ctx.createImageData(canvasW, canvasH);
      const data = img.data;
      const [eMin, eMax] = terrain.elevationRange;
      const [sMin, sMax] = terrain.slopeRange;
      const [fMin, fMax] = terrain.fuelRange;
      const [mMin, mMax] = terrain.moistureRange;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c;
          const lc = landcover_code[idx];
          const isWater = lc === 80;
          const hs = hillshade[idx];

          let rgb: RGB;
          let isUnavailableCell = false;
          if (isWater && baseLayer !== 'partition') {
            rgb = (r + c) % 2 === 0 ? [24, 68, 108] : [28, 76, 118];
          } else {
            switch (baseLayer) {
              case 'landcover':
                rgb = LANDCOVER_COLORS[lc] ?? [64, 72, 84];
                break;
              case 'burnable':
                rgb = burnable_mask[idx] === 1 ? [38, 84, 62] : [58, 68, 82];
                break;
              case 'partition': {
                const p = partition_mask[idx];
                rgb = p === 0 ? [26, 86, 136] : p === 1 ? [40, 76, 94] : [64, 72, 56];
                break;
              }
              case 'fuel': {
                const val = effective_fuel_load_kg_m2[idx];
                if (burnable_mask[idx] !== 1) {
                  rgb = [26, 35, 44];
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
                  rgb = [24, 33, 44];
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
                  rgb = [24, 33, 44];
                } else {
                  rgb = UNAVAILABLE_CELL_RGB;
                  isUnavailableCell = true;
                }
                break;
              }
              case 'terrain':
              default: {
                const val = elevation_m[idx];
                if (lc === 50) rgb = [84, 92, 104];
                else if (lc === 60) rgb = [88, 84, 78];
                else if (Number.isFinite(val) && Number.isFinite(eMin) && Number.isFinite(eMax)) {
                  rgb = sampleRamp(ELEVATION_RAMP, (val - eMin) / (eMax - eMin || 1));
                } else {
                  rgb = UNAVAILABLE_CELL_RGB;
                  isUnavailableCell = true;
                }
                break;
              }
            }
            if (
              !isUnavailableCell &&
              Number.isFinite(hs) &&
              (baseLayer === 'terrain' || baseLayer === 'landcover' || baseLayer === 'fuel')
            ) {
              rgb = [
                Math.min(255, Math.round(rgb[0] * hs)),
                Math.min(255, Math.round(rgb[1] * hs)),
                Math.min(255, Math.round(rgb[2] * hs)),
              ];
            }
          }

          for (let dy = 0; dy < CELL_PX; dy++) {
            const py = r * CELL_PX + dy;
            for (let dx = 0; dx < CELL_PX; dx++) {
              const px = c * CELL_PX + dx;
              const o = (py * canvasW + px) * 4;
              data[o] = rgb[0];
              data[o + 1] = rgb[1];
              data[o + 2] = rgb[2];
              data[o + 3] = 255;
            }
          }
        }
      }
      ctx.putImageData(img, 0, 0);
    }

    // Authoritative water-body shoreline delineation (ALWAYS from the matching dataset's landcover_code === 80)
    if (showWaterOutline) {
      ctx.strokeStyle = showRealContext
        ? 'rgba(96, 169, 216, 0.90)'
        : 'rgba(96, 169, 216, 0.62)';
      ctx.lineWidth = showRealContext ? 1.5 : 1.1;
      ctx.beginPath();
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (landcover_code[r * cols + c] !== 80) continue;
          const x = c * CELL_PX;
          const y = r * CELL_PX;
          if (r > 0 && landcover_code[(r - 1) * cols + c] !== 80) {
            ctx.moveTo(x, y);
            ctx.lineTo(x + CELL_PX, y);
          }
          if (r < rows - 1 && landcover_code[(r + 1) * cols + c] !== 80) {
            ctx.moveTo(x, y + CELL_PX);
            ctx.lineTo(x + CELL_PX, y + CELL_PX);
          }
          if (c > 0 && landcover_code[r * cols + (c - 1)] !== 80) {
            ctx.moveTo(x, y);
            ctx.lineTo(x, y + CELL_PX);
          }
          if (c < cols - 1 && landcover_code[r * cols + (c + 1)] !== 80) {
            ctx.moveTo(x + CELL_PX, y);
            ctx.lineTo(x + CELL_PX, y + CELL_PX);
          }
        }
      }
      ctx.stroke();
    }

    // Evolving fire-state visualization — STRICTLY gated on fail-closed dataset compatibility
    // AND pixel-clipped to authoritative burnable_mask === 1
    if (showFire && simulationOverlaysEnabled && currentCellState) {
      ctx.save();
      ctx.beginPath();
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (burnable_mask[r * cols + c] === 1) {
            ctx.rect(c * CELL_PX, r * CELL_PX, CELL_PX, CELL_PX);
          }
        }
      }
      ctx.clip();

      // 1. Burned scar (dark crimson matching MapLegend swatch!)
      ctx.fillStyle = 'rgba(108, 40, 36, 0.78)';
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c;
          if (burnable_mask[idx] === 1 && currentCellState[idx] === CellState.BURNED) {
            ctx.fillRect(c * CELL_PX, r * CELL_PX, CELL_PX, CELL_PX);
          }
        }
      }
      ctx.strokeStyle = 'rgba(185, 74, 64, 0.65)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (currentCellState[r * cols + c] !== CellState.BURNED) continue;
          const x = c * CELL_PX;
          const y = r * CELL_PX;
          if (r > 0 && currentCellState[(r - 1) * cols + c] === CellState.UNBURNED) {
            ctx.moveTo(x, y);
            ctx.lineTo(x + CELL_PX, y);
          }
          if (r < rows - 1 && currentCellState[(r + 1) * cols + c] === CellState.UNBURNED) {
            ctx.moveTo(x, y + CELL_PX);
            ctx.lineTo(x + CELL_PX, y + CELL_PX);
          }
          if (c > 0 && currentCellState[r * cols + (c - 1)] === CellState.UNBURNED) {
            ctx.moveTo(x, y);
            ctx.lineTo(x, y + CELL_PX);
          }
          if (c < cols - 1 && currentCellState[r * cols + (c + 1)] === CellState.UNBURNED) {
            ctx.moveTo(x + CELL_PX, y);
            ctx.lineTo(x + CELL_PX, y + CELL_PX);
          }
        }
      }
      ctx.stroke();

      // 2. Display-only restrained thermal glow strictly clipped inside burnable_mask === 1
      if (smoothFireContours) {
        ctx.save();
        ctx.globalCompositeOperation = 'lighter';
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const idx = r * cols + c;
            if (burnable_mask[idx] !== 1 || currentCellState[idx] !== CellState.BURNING) continue;
            const cx = (c + 0.5) * CELL_PX;
            const cy = (r + 0.5) * CELL_PX;
            const grad = ctx.createRadialGradient(cx, cy, 1.5, cx, cy, CELL_PX * 1.35);
            grad.addColorStop(0, 'rgba(240, 180, 76, 0.50)');
            grad.addColorStop(0.55, 'rgba(220, 62, 54, 0.22)');
            grad.addColorStop(1, 'rgba(220, 62, 54, 0.0)');
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(cx, cy, CELL_PX * 1.35, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      }

      // 3. Exact categorical active BURNING cell cores & SUPPRESSED containment cells
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c;
          if (burnable_mask[idx] !== 1) continue;
          const st = currentCellState[idx];
          const x = c * CELL_PX;
          const y = r * CELL_PX;
          if (st === CellState.BURNING) {
            if (smoothFireContours) {
              ctx.fillStyle = '#EA6A25';
              ctx.beginPath();
              ctx.roundRect(x + 0.5, y + 0.5, CELL_PX - 1, CELL_PX - 1, 2);
              ctx.fill();
              ctx.fillStyle = '#F0B44C';
              ctx.beginPath();
              ctx.roundRect(x + 2.5, y + 2.5, CELL_PX - 5, CELL_PX - 5, 1.5);
              ctx.fill();
            } else {
              ctx.fillStyle = '#EA6A25';
              ctx.fillRect(x, y, CELL_PX, CELL_PX);
              ctx.fillStyle = '#F0B44C';
              ctx.fillRect(x + 2, y + 2, CELL_PX - 4, CELL_PX - 4);
            }
          } else if (st === CellState.SUPPRESSED) {
            ctx.fillStyle = 'rgba(58, 169, 156, 0.90)';
            ctx.fillRect(x + 0.5, y + 0.5, CELL_PX - 1, CELL_PX - 1);
            ctx.strokeStyle = 'rgba(124, 226, 214, 0.95)';
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 0.5, y + 0.5, CELL_PX - 1, CELL_PX - 1);
          }
        }
      }

      ctx.restore();
    }

    // Optional 64×64 mesh
    if (showGrid) {
      ctx.strokeStyle = 'rgba(237, 242, 244, 0.14)';
      ctx.lineWidth = 0.6;
      ctx.beginPath();
      for (let i = 1; i < 64; i++) {
        ctx.moveTo(i * CELL_PX, 0);
        ctx.lineTo(i * CELL_PX, canvasH);
        ctx.moveTo(0, i * CELL_PX);
        ctx.lineTo(canvasW, i * CELL_PX);
      }
      ctx.stroke();
    }

    // Subtle 1.6 km reference ticks
    ctx.strokeStyle = 'rgba(237, 242, 244, 0.16)';
    ctx.lineWidth = 0.8;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    for (let i = 16; i < 64; i += 16) {
      ctx.moveTo(i * CELL_PX, 0);
      ctx.lineTo(i * CELL_PX, canvasH);
      ctx.moveTo(0, i * CELL_PX);
      ctx.lineTo(canvasW, i * CELL_PX);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }, [
    mapViewMode,
    terrain,
    hillshade,
    realImg,
    showRealContext,
    smoothFireContours,
    simulationOverlaysEnabled,
    currentCellState,
    baseLayer,
    showFire,
    showGrid,
    showWaterOutline,
    canvasW,
    canvasH,
    rows,
    cols,
    dataMode,
  ]);

  const hcmapcLiveMatch = Boolean(
    hcmapcState && hcmapcState.current_step === currentStep,
  );

  const predictedOverlayData = useMemo(() => {
    if (
      !showPredictedFronts ||
      !simulationOverlaysEnabled ||
      mapViewMode !== '2D' ||
      !hcmapcState?.predicted_fire_fronts
    ) {
      return null;
    }
    const pf = hcmapcState.predicted_fire_fronts;
    if (!pf.available || pf.decision_step !== currentStep) {
      return {
        available: false as const,
        reason:
          pf.decision_step !== currentStep
            ? `Live prediction at Step ${pf.decision_step} (scrubbed to Step ${currentStep})`
            : pf.reason === 'PRE_DETECTION_CAUSAL_HOLD'
              ? 'Pre-detection causal hold active'
              : 'No active fire forecast at current checkpoint',
      };
    }
    const snap = pf.horizons[String(predictionHorizonMin)];
    if (!snap || !snap.available) {
      return {
        available: false as const,
        reason: snap?.unavailable_reason ?? `No +${predictionHorizonMin}m horizon forecast`,
      };
    }
    const recommendedCells = new Set<string>();
    for (const opp of Object.values(pf.interception_opportunities.recommended_assignments_by_unit)) {
      recommendedCells.add(`${opp.engagement_cell[0]},${opp.engagement_cell[1]}`);
    }
    const interceptionMarkers = new Map<
      string,
      { row: number; col: number; recommended: boolean; unitId: string; etaMin: number }
    >();
    for (const opp of pf.interception_opportunities.safe_opportunities) {
      const key = `${opp.engagement_cell[0]},${opp.engagement_cell[1]}`;
      const isRec = recommendedCells.has(key);
      if (!interceptionMarkers.has(key) || isRec) {
        interceptionMarkers.set(key, {
          row: opp.engagement_cell[0],
          col: opp.engagement_cell[1],
          recommended: isRec,
          unitId: opp.unit_id,
          etaMin: opp.resource_eta_minutes,
        });
      }
    }
    for (const opp of Object.values(pf.interception_opportunities.recommended_assignments_by_unit)) {
      const key = `${opp.engagement_cell[0]},${opp.engagement_cell[1]}`;
      interceptionMarkers.set(key, {
        row: opp.engagement_cell[0],
        col: opp.engagement_cell[1],
        recommended: true,
        unitId: opp.unit_id,
        etaMin: opp.resource_eta_minutes,
      });
    }
    const spotCoords = new Map<string, [number, number]>();
    for (const sp of pf.spot_fire_risk_cells) {
      spotCoords.set(`${sp.cell[0]},${sp.cell[1]}`, sp.cell);
    }
    for (const c of snap.spot_fire_risk_cells) {
      spotCoords.set(`${c[0]},${c[1]}`, c);
    }
    return {
      available: true as const,
      perimeterCells: snap.predicted_perimeter_cells,
      burningCells: snap.predicted_burning_cells ?? [],
      spotCells: Array.from(spotCoords.values()),
      interceptions: Array.from(interceptionMarkers.values()),
      growthRate: snap.expected_perimeter_growth_ha_per_step,
      predictedAreaHa: snap.predicted_affected_area_ha,
    };
  }, [showPredictedFronts, simulationOverlaysEnabled, mapViewMode, hcmapcState, currentStep, predictionHorizonMin]);

  const activeRoutes = useMemo(() => {
    if (!showRoutes || !simulationOverlaysEnabled) return [];
    if (previewCandidateRoutes && scenario?.optimization && selectedCandidateId) {
      const cand = scenario.optimization.ranked_candidates.find(
        (c) => c.candidate_id === selectedCandidateId,
      );
      if (cand) {
        return cand.assignments
          .filter((a) => a.waypoints.length >= 2)
          .map((a) => ({
            key: `cand-${a.unit_id}`,
            unit_id: a.unit_id,
            waypoints: a.waypoints,
            engagement_cell: a.engagement_cell,
            fire_cell: a.fire_cell,
            color: '#F0B44C',
            isPreview: true,
            isReserve: false,
            isCoalition: false,
          }));
      }
    }
    if (policyMode === 'hcmapc' && hcmapcLiveMatch && hcmapcState) {
      return hcmapcState.active_units
        .filter((u) => u.planned_route.length >= 2)
        .map((u) => ({
          key: `hc-${u.unit_id}`,
          unit_id: u.unit_id,
          waypoints: u.planned_route,
          engagement_cell: u.destination,
          fire_cell: u.target_fire_cell,
          color: u.is_reserve_mobilised || u.lifecycle_state === 'MOBILISING'
            ? '#F0B44C'
            : u.is_coalition_member
              ? '#70CFC2'
              : '#64B0E0',
          isPreview: false,
          isReserve: u.is_reserve_mobilised || u.lifecycle_state === 'MOBILISING',
          isCoalition: u.is_coalition_member,
        }));
    }
    if (!activeRun) return [];
    const byUnit = new Map<
      string,
      {
        start_step: number;
        waypoints: [number, number][];
        engagement_cell: [number, number];
        fire_cell: [number, number] | null;
      }
    >();
    for (const rt of Object.values(activeRun.routes)) {
      if (rt.start_step <= currentStep && rt.waypoints.length >= 2) {
        const prev = byUnit.get(rt.unit_id);
        if (!prev || rt.start_step >= prev.start_step) {
          byUnit.set(rt.unit_id, rt);
        }
      }
    }
    return Array.from(byUnit.entries()).map(([unit_id, rt]) => ({
      key: `run-${unit_id}`,
      unit_id,
      waypoints: rt.waypoints,
      engagement_cell: rt.engagement_cell,
      fire_cell: rt.fire_cell,
      color: '#64B0E0',
      isPreview: false,
      isReserve: false,
      isCoalition: false,
    }));
  }, [
    showRoutes,
    simulationOverlaysEnabled,
    previewCandidateRoutes,
    scenario,
    selectedCandidateId,
    policyMode,
    hcmapcLiveMatch,
    hcmapcState,
    activeRun,
    currentStep,
  ]);

  const weather =
    dataMode !== 'MODE_B_REAL_CONTEXT'
      ? terrain?.weather[Math.min(currentStep, Math.max(0, (terrain?.weather.length ?? 1) - 1))]
      : undefined;
  const windArrowAngleDeg = weather ? weather.wind_direction_to_deg : 0;
  const windFieldCoords = useMemo(() => {
    const pts: Array<[number, number]> = [];
    for (let r = 8; r < 64; r += 16) {
      for (let c = 8; c < 64; c += 16) pts.push([r, c]);
    }
    return pts;
  }, []);

  const toGridCell = (clientX: number, clientY: number): [number, number] | null => {
    const el = canvasRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    const x = (clientX - rect.left) / rect.width;
    const y = (clientY - rect.top) / rect.height;
    if (x < 0 || x >= 1 || y < 0 || y >= 1) return null;
    return [
      Math.max(0, Math.min(rows - 1, Math.floor(y * rows))),
      Math.max(0, Math.min(cols - 1, Math.floor(x * cols))),
    ];
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    try {
      e.currentTarget.setPointerCapture?.(e.pointerId);
    } catch {
      // Ignore synthetic/non-active pointer IDs
    }
    dragRef.current = {
      active: true,
      x: e.clientX,
      y: e.clientY,
      px: pan.x,
      py: pan.y,
      moved: false,
    };
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const cell = toGridCell(e.clientX, e.clientY);
    setHoverCell(cell);
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.x;
      const dy = e.clientY - dragRef.current.y;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) dragRef.current.moved = true;
      setPan({ x: dragRef.current.px + dx, y: dragRef.current.py + dy });
    }
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    const wasDrag = dragRef.current.moved;
    dragRef.current.active = false;
    try {
      if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore synthetic/non-active pointer IDs
    }
    if (!wasDrag) {
      const cell = toGridCell(e.clientX, e.clientY);
      if (cell) setSelectedCell(cell);
    }
  };

  const units = currentFrame?.units ?? [];

  return (
    <div className="flex w-full flex-col bg-void lg:h-full lg:overflow-hidden">
      {/* Docked Workspace Toolbar — z-30 keeps LayerControlPanel drawer above the z-10 legend strip */}
      <div className="z-30 flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border-subtle bg-surface px-2.5 py-1.5 sm:px-3 sm:py-2">
        <div className="order-1 sm:order-1">
          <LayerControlPanel />
        </div>

        {/* Mutually consistent 3-mode geospatial switcher */}
        <div
          role="group"
          aria-label="Geospatial dataset mode"
          className="order-3 flex w-full items-center rounded-lg border border-border-subtle bg-card p-0.5 text-[11px] font-medium sm:order-2 sm:mr-auto sm:w-auto sm:text-[12px]"
        >
          {(
            [
              {
                id: 'MODE_A_SYNTHETIC',
                label: 'Synthetic',
                tip: 'Mode A: Synthetic 64×64 benchmark terrain and simulation',
              },
              {
                id: 'MODE_B_REAL_CONTEXT',
                label: 'Real Terrain',
                tip: 'Mode B: Real Ooty Copernicus DEM + ESA WorldCover 2021 only (no simulation)',
              },
              {
                id: 'MODE_C_REAL_DEMO_SIM',
                label: 'Real + Est. Sim',
                tip: 'Mode C: Real Ooty terrain & masks paired with estimated fuel, moisture, and weather conditions',
              },
            ] as Array<{ id: DataModeId; label: string; tip: string }>
          ).map((m) => {
            const active = dataMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                title={m.tip}
                onClick={() => void selectDataMode(m.id)}
                aria-pressed={active}
                className={`flex-1 cursor-pointer rounded-md px-2.5 py-1 text-center whitespace-nowrap transition-colors sm:flex-initial sm:px-3 ${
                  active
                    ? m.id === 'MODE_A_SYNTHETIC'
                      ? 'bg-[#2B2111] text-[#F0C46D] ring-1 ring-[#7C5A21]'
                      : m.id === 'MODE_B_REAL_CONTEXT'
                        ? 'bg-[#122923] text-[#83DEC2] ring-1 ring-[#2E7563]'
                        : 'bg-[#132631] text-[#94CFE9] ring-1 ring-[#336982]'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        {/* Right: Predicted Front Toggle + Optional 2D / 3D View Switcher */}
        <div className="order-2 flex flex-wrap items-center gap-2 sm:order-3">
          {simulationOverlaysEnabled && mapViewMode === '2D' && (
            <div className="flex items-center gap-1 rounded-lg border border-border-subtle bg-card p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setShowPredictedFronts(!showPredictedFronts)}
                aria-pressed={showPredictedFronts}
                title="Opt-in predicted fire fronts (+30/+60/+90m) and safe interception markers (strictly distinct from observed fire)"
                className={`cursor-pointer rounded-md px-2 py-1 font-medium transition-colors whitespace-nowrap ${
                  showPredictedFronts
                    ? 'bg-[#342815] text-[#F2C36B] ring-1 ring-[#856124]'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                Pred. Fronts
              </button>
              {showPredictedFronts &&
                ([30, 60, 90] as const).map((h) => (
                  <button
                    key={h}
                    type="button"
                    onClick={() => setPredictionHorizonMin(h)}
                    aria-pressed={predictionHorizonMin === h}
                    className={`cursor-pointer rounded px-1.5 py-0.5 font-mono text-[10.5px] transition-colors ${
                      predictionHorizonMin === h
                        ? 'bg-elevated text-[#F5C975]'
                        : 'text-text-dim hover:text-text-secondary'
                    }`}
                  >
                    +{h}m
                  </button>
                ))}
            </div>
          )}

          {previewCandidateRoutes && selectedCandidateId && (
            <div className="flex items-center gap-1.5 rounded-md border border-[#856124] bg-[#342815] px-2.5 py-1 font-mono text-[11px] text-[#F2C36B]">
              <span>Route Preview ({selectedCandidateId.slice(0, 10)})</span>
              <button
                type="button"
                onClick={() => setPreviewCandidateRoutes(false)}
                aria-label="Clear candidate route preview"
                className="cursor-pointer rounded p-0.5 hover:bg-black/20"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}

          <div
            role="group"
            aria-label="Map view dimension"
            className="flex items-center rounded-lg border border-border-strong bg-card p-0.5 font-mono text-[12px]"
          >
            <button
              type="button"
              onClick={() => setMapViewMode('2D')}
              aria-pressed={mapViewMode === '2D'}
              className={`flex cursor-pointer items-center gap-1 rounded-md px-2.5 py-1 transition-colors ${
                mapViewMode === '2D'
                  ? 'bg-accent-soft text-accent-bright ring-1 ring-accent/60'
                  : 'text-text-muted hover:text-text-primary'
              }`}
            >
              <MapIcon className="h-3.5 w-3.5" aria-hidden="true" />
              <span>2D</span>
            </button>
            <button
              type="button"
              onClick={() => setMapViewMode('3D')}
              aria-pressed={mapViewMode === '3D'}
              title="Offline 3D terrain heightfield (same exact 64×64 dataset)"
              className={`flex cursor-pointer items-center gap-1 rounded-md px-2.5 py-1 transition-colors ${
                mapViewMode === '3D'
                  ? 'bg-accent-soft text-accent-bright ring-1 ring-accent/60'
                  : 'text-text-muted hover:text-text-primary'
              }`}
            >
              <Box className="h-3.5 w-3.5" aria-hidden="true" />
              <span>3D</span>
            </button>
          </div>
        </div>
      </div>

      {/* Slim inline Mode / Integrity Notice Bar (NEVER covers map cells!) */}
      {(dataMode === 'MODE_B_REAL_CONTEXT' ||
        dataMode === 'MODE_C_REAL_DEMO_SIM' ||
        !compatibility.compatible) && (
        <div
          role={dataMode !== 'MODE_B_REAL_CONTEXT' && !compatibility.compatible ? 'alert' : 'note'}
          className={`flex shrink-0 items-start gap-2 border-b px-3 py-1.5 text-[12px] sm:items-center ${
            dataMode !== 'MODE_B_REAL_CONTEXT' && !compatibility.compatible
              ? 'border-[#8A3531] bg-[#2B1514] text-[#F2A6A2]'
              : dataMode === 'MODE_B_REAL_CONTEXT'
                ? 'border-[#2E7563]/70 bg-[#112420] text-[#9BE3CD]'
                : 'border-[#39728C]/70 bg-[#11222B] text-[#A8D7ED]'
          }`}
        >
          {dataMode !== 'MODE_B_REAL_CONTEXT' && !compatibility.compatible ? (
            <>
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#DF4E46] sm:mt-0" aria-hidden="true" />
              <span className="min-w-0 flex-1 leading-snug">
                <strong>Fail-closed overlay block:</strong> {compatibility.reasons.join(' ')}
              </span>
            </>
          ) : dataMode === 'MODE_B_REAL_CONTEXT' ? (
            <>
              <Globe2 className="mt-0.5 h-4 w-4 shrink-0 text-[#4CC0A0] sm:mt-0" aria-hidden="true" />
              <span className="min-w-0 flex-1 leading-snug">
                <strong className="font-semibold">Real Terrain Context:</strong> Real Copernicus DEM
                GLO-30 elevation and ESA WorldCover 2021 masks. Simulation overlays are disabled in
                this static view.
              </span>
            </>
          ) : (
            <>
              <Globe2 className="mt-0.5 h-4 w-4 shrink-0 text-[#74B8D8] sm:mt-0" aria-hidden="true" />
              <span className="min-w-0 flex-1 leading-snug">
                <strong className="font-semibold">Real Terrain Context</strong> (DEM &amp; land-cover masks) ·{' '}
                <strong className="font-semibold text-[#94CFE9]">Estimated Fire Conditions</strong> (fuel,
                moisture &amp; weather) · Synthetic ignition &amp; fleet.
              </span>
            </>
          )}
        </div>
      )}

      {/* Primary Map Canvas Area */}
      <div className="relative aspect-square w-full shrink-0 overflow-hidden bg-[#090F15] sm:aspect-auto sm:h-[420px] lg:h-auto lg:min-h-0 lg:flex-1">
        {mapViewMode === '3D' && hillshade ? (
          <Suspense
            fallback={<FirelineLoader mode="transition" compact />}
          >
            <DigitalTwin3DCanvas
              hillshade={hillshade}
              activeRoutes={activeRoutes}
              onSwitchTo2D={() => setMapViewMode('2D')}
            />
          </Suspense>
        ) : (
          <div
            ref={mapStageRef}
            className="relative flex h-full w-full cursor-crosshair items-center justify-center p-2 touch-none select-none sm:p-4"
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={() => {
              dragRef.current.active = false;
            }}
            onPointerLeave={() => {
              if (!dragRef.current.active) setHoverCell(null);
            }}
          >
            {/* Pinned dynamic partition labels (never hardcoded to WEST/EAST or 4 units) */}
            {terrain && Object.keys(terrain.partition_stats).length > 0 && (
              <div className="pointer-events-none absolute left-4 right-4 top-2 z-10 hidden flex-wrap items-center justify-between gap-2 font-mono text-[10px] font-medium uppercase tracking-wider text-text-dim sm:flex xl:right-[212px]">
                {Object.entries(terrain.partition_stats).map(([partName, pstat]) => (
                  <span key={partName} className="rounded bg-[#090F15]/85 px-1.5 py-0.5">
                    {partName} · {pstat.units.length > 0 ? pstat.units.join(', ') : '—'}
                  </span>
                ))}
              </div>
            )}
            {predictedOverlayData && !predictedOverlayData.available && (
              <div className="pointer-events-none absolute bottom-2 left-3 z-10 rounded-md border border-[#856124] bg-[#090F15]/90 px-2 py-1 font-mono text-[10.5px] text-[#F2C36B]">
                {predictedOverlayData.reason}
              </div>
            )}
            <div
              className="relative aspect-square h-[min(97%,780px)] max-h-full max-w-[97%] rounded-lg border border-border-strong shadow-xl shadow-black/50 sm:h-[min(95%,780px)] sm:max-w-[95%]"
              style={{
                transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                transformOrigin: 'center center',
                transition: dragRef.current.active ? 'none' : 'transform 120ms ease-out',
              }}
            >
              <canvas
                ref={canvasRef}
                width={canvasW}
                height={canvasH}
                className="block h-full w-full rounded-md"
                aria-label="FIRELINE 64 by 64 geospatial wildfire digital twin grid"
              />

              <svg
                viewBox={`0 0 ${canvasW} ${canvasH}`}
                className="pointer-events-none absolute inset-0 h-full w-full"
              >
                <defs>
                  <pattern
                    id="predicted-front-hatch"
                    width="4"
                    height="4"
                    patternTransform="rotate(45 0 0)"
                    patternUnits="userSpaceOnUse"
                  >
                    <line
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="4"
                      stroke="rgba(240, 180, 76, 0.52)"
                      strokeWidth="1.4"
                    />
                  </pattern>
                </defs>

                {/* Opt-in Predicted Front (+30/+60/+90m), Spot Risk & Interception Overlay */}
                {predictedOverlayData?.available && (
                  <g>
                    {predictedOverlayData.perimeterCells.map(([r, c]) => (
                      <rect
                        key={`pred-perim-${r}-${c}`}
                        x={c * CELL_PX + 0.5}
                        y={r * CELL_PX + 0.5}
                        width={CELL_PX - 1}
                        height={CELL_PX - 1}
                        fill="rgba(240, 180, 76, 0.12)"
                        stroke="#F0B44C"
                        strokeWidth="0.9"
                        strokeDasharray="2.5 2"
                      />
                    ))}
                    {predictedOverlayData.burningCells.map(([r, c]) => (
                      <rect
                        key={`pred-burn-${r}-${c}`}
                        x={c * CELL_PX + 0.5}
                        y={r * CELL_PX + 0.5}
                        width={CELL_PX - 1}
                        height={CELL_PX - 1}
                        fill="url(#predicted-front-hatch)"
                        stroke="#F59E0B"
                        strokeWidth="1"
                        strokeDasharray="3 1.5"
                      />
                    ))}
                    {predictedOverlayData.spotCells.map(([r, c]) => (
                      <rect
                        key={`spot-risk-${r}-${c}`}
                        x={c * CELL_PX + 0.75}
                        y={r * CELL_PX + 0.75}
                        width={CELL_PX - 1.5}
                        height={CELL_PX - 1.5}
                        fill="rgba(234, 177, 212, 0.14)"
                        stroke="#EAB1D4"
                        strokeWidth="1.3"
                        strokeDasharray="1.5 2"
                      />
                    ))}
                    {predictedOverlayData.interceptions.map((m) => {
                      const ix = (m.col + 0.5) * CELL_PX;
                      const iy = (m.row + 0.5) * CELL_PX;
                      return (
                        <g key={`int-${m.row}-${m.col}`} transform={`translate(${ix} ${iy})`}>
                          <circle
                            r={m.recommended ? 6.2 : 5}
                            fill="rgba(9, 15, 21, 0.65)"
                            stroke={m.recommended ? '#70CFC2' : '#55B7AA'}
                            strokeWidth={m.recommended ? '1.5' : '1.1'}
                          />
                          <polygon
                            points="0,-3.8 3.8,0 0,3.8 -3.8,0"
                            fill={m.recommended ? '#70CFC2' : '#55B7AA'}
                          />
                        </g>
                      );
                    })}
                  </g>
                )}

                {/* Wind propagation vectors */}
                {showWindVectors &&
                  weather &&
                  windFieldCoords.map(([r, c]) => (
                    <g
                      key={`w-${r}-${c}`}
                      transform={`translate(${(c + 0.5) * CELL_PX} ${(r + 0.5) * CELL_PX}) rotate(${windArrowAngleDeg})`}
                      opacity={showRealContext ? 0.55 : 0.45}
                    >
                      <line x1="0" y1="10" x2="0" y2="-10" stroke="#8AC8EE" strokeWidth="1.25" />
                      <polygon points="0,-13 -3.5,-6 3.5,-6" fill="#8AC8EE" />
                    </g>
                  ))}

                {/* Planned unit routes */}
                {activeRoutes.map((rt) => {
                  const pts = rt.waypoints
                    .map(([r, c]) => `${(c + 0.5) * CELL_PX},${(r + 0.5) * CELL_PX}`)
                    .join(' ');
                  return (
                    <g key={rt.key}>
                      <polyline
                        points={pts}
                        fill="none"
                        stroke="rgba(11,17,23,0.88)"
                        strokeWidth="4.4"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                      <polyline
                        points={pts}
                        fill="none"
                        stroke={rt.color}
                        strokeWidth="2.1"
                        strokeDasharray={rt.isPreview ? '6 4' : rt.isReserve ? '4 3' : undefined}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                      {rt.engagement_cell && (
                        <circle
                          cx={(rt.engagement_cell[1] + 0.5) * CELL_PX}
                          cy={(rt.engagement_cell[0] + 0.5) * CELL_PX}
                          r="5.5"
                          fill="none"
                          stroke={rt.color}
                          strokeWidth="1.6"
                          strokeDasharray={rt.isReserve || rt.isPreview ? '2.5 2' : undefined}
                        />
                      )}
                    </g>
                  );
                })}

                {/* Raw S04 water-cell ignition anomaly marker (offset cleanly to left of river) */}
                {showIgnitions && scenario?.raw_anomaly && (
                  <g
                    transform={`translate(${(scenario.raw_anomaly.raw_cell[1] + 0.5) * CELL_PX} ${(scenario.raw_anomaly.raw_cell[0] + 0.5) * CELL_PX})`}
                  >
                    <circle
                      r="8.5"
                      fill="rgba(230,169,69,0.16)"
                      stroke="#E6A945"
                      strokeWidth="1.3"
                      strokeDasharray="3 2"
                    />
                    <line x1="-3.5" y1="-3.5" x2="3.5" y2="3.5" stroke="#E6A945" strokeWidth="1.6" />
                    <line x1="3.5" y1="-3.5" x2="-3.5" y2="3.5" stroke="#E6A945" strokeWidth="1.6" />
                    <line x1="-8.5" y1="0" x2="-22" y2="0" stroke="#E6A945" strokeWidth="0.9" />
                    <rect
                      x="-118"
                      y="-8"
                      width="96"
                      height="16"
                      rx="3"
                      fill="rgba(18,28,37,0.92)"
                      stroke="rgba(230,169,69,0.55)"
                      strokeWidth="0.9"
                    />
                    <text
                      x="-70"
                      y="3.5"
                      textAnchor="middle"
                      fill="#F5C975"
                      fontSize="8.5"
                      fontFamily="monospace"
                      fontWeight="600"
                    >
                      RAW S04 (WATER)
                    </text>
                  </g>
                )}

                {/* Scenario Ignition Origins */}
                {showIgnitions &&
                  simulationOverlaysEnabled &&
                  scenario?.ignitions.map((ig, i) => {
                    const cx = (ig.col + 0.5) * CELL_PX;
                    const cy = (ig.row + 0.5) * CELL_PX;
                    const active = currentStep >= ig.step;
                    return (
                      <g
                        key={`ig-${i}`}
                        transform={`translate(${cx} ${cy})`}
                        opacity={active ? 1 : 0.45}
                      >
                        {active && (
                          <circle
                            r="11"
                            fill="none"
                            stroke="#F0B44C"
                            strokeWidth="1.4"
                            className="pulse-ring"
                          />
                        )}
                        <polygon
                          points="0,-7 6,4 -6,4"
                          fill="#F0B44C"
                          stroke="#0B1117"
                          strokeWidth="1.2"
                        />
                        <text
                          x="0"
                          y="14"
                          textAnchor="middle"
                          fill="#F5C975"
                          fontSize="8.5"
                          fontFamily="monospace"
                          fontWeight="700"
                        >
                          I{i + 1} S{ig.step}
                        </text>
                      </g>
                    );
                  })}

                {/* Firefighting Units: solid physical units vs dashed mobilising reserves */}
                {showUnits &&
                  simulationOverlaysEnabled &&
                  (policyMode === 'hcmapc' && hcmapcLiveMatch && hcmapcState
                    ? hcmapcState.active_units.map((u) => {
                        const cx = (u.col + 0.5) * CELL_PX;
                        const cy = (u.row + 0.5) * CELL_PX;
                        const st = UNIT_STATUS_COLORS[u.status] ?? UNIT_STATUS_COLORS.AVAILABLE;
                        const isReserveStaging =
                          u.lifecycle_state === 'MOBILISING' ||
                          u.location_kind === 'STAGING_DEPOT' ||
                          (u.is_reserve_mobilised && u.actual_arrival_step === null);
                        const capPct =
                          u.total_capacity_units && u.total_capacity_units > 0 && u.remaining_capacity_units !== null
                            ? Math.max(0, Math.min(1, u.remaining_capacity_units / u.total_capacity_units))
                            : 0;
                        const rArc = 12;
                        const circ = 2 * Math.PI * rArc;
                        return (
                          <g key={u.unit_id} transform={`translate(${cx} ${cy})`}>
                            {u.status === 'SUPPRESSING' && !isReserveStaging && (
                              <circle
                                r="17"
                                fill="none"
                                stroke="#6BD3C7"
                                strokeWidth="1.6"
                                className="pulse-ring"
                              />
                            )}
                            {isReserveStaging ? (
                              <>
                                <circle
                                  r="11.5"
                                  fill="rgba(18, 28, 37, 0.78)"
                                  stroke="#F0B44C"
                                  strokeWidth="1.8"
                                  strokeDasharray="3 2"
                                />
                                <text
                                  y="3.3"
                                  textAnchor="middle"
                                  fill="#F5C975"
                                  fontSize="8"
                                  fontFamily="monospace"
                                  fontWeight="700"
                                >
                                  {u.unit_id}
                                </text>
                                {u.eta_step !== null && (
                                  <text
                                    y="19"
                                    textAnchor="middle"
                                    fill="#F2C36B"
                                    fontSize="7.5"
                                    fontFamily="monospace"
                                    fontWeight="600"
                                  >
                                    ETA S{u.eta_step}
                                  </text>
                                )}
                              </>
                            ) : (
                              <>
                                <circle
                                  r="11"
                                  fill="#121C25"
                                  stroke={u.is_coalition_member ? '#70CFC2' : '#374857'}
                                  strokeWidth={u.is_coalition_member ? '2' : '1.5'}
                                />
                                <circle
                                  r={rArc}
                                  fill="none"
                                  stroke={st.hex}
                                  strokeWidth="2.4"
                                  strokeDasharray={`${circ * capPct} ${circ}`}
                                  transform="rotate(-90)"
                                />
                                <text
                                  y="3.3"
                                  textAnchor="middle"
                                  fill="#EDF2F4"
                                  fontSize="8.5"
                                  fontFamily="monospace"
                                  fontWeight="700"
                                >
                                  {u.unit_id}
                                </text>
                              </>
                            )}
                          </g>
                        );
                      })
                    : units.map((u) => {
                        const cx = (u.col + 0.5) * CELL_PX;
                        const cy = (u.row + 0.5) * CELL_PX;
                        const st = UNIT_STATUS_COLORS[u.status];
                        const capPct =
                          u.total_capacity_units > 0
                            ? Math.max(0, Math.min(1, u.remaining_capacity_units / u.total_capacity_units))
                            : 0;
                        const rArc = 12;
                        const circ = 2 * Math.PI * rArc;
                        return (
                          <g key={u.unit_id} transform={`translate(${cx} ${cy})`}>
                            {u.status === 'SUPPRESSING' && (
                              <circle
                                r="17"
                                fill="none"
                                stroke="#6BD3C7"
                                strokeWidth="1.6"
                                className="pulse-ring"
                              />
                            )}
                            <circle r="11" fill="#121C25" stroke="#374857" strokeWidth="1.5" />
                            <circle
                              r={rArc}
                              fill="none"
                              stroke={st.hex}
                              strokeWidth="2.4"
                              strokeDasharray={`${circ * capPct} ${circ}`}
                              transform="rotate(-90)"
                            />
                            <text
                              y="3.3"
                              textAnchor="middle"
                              fill="#EDF2F4"
                              fontSize="8.5"
                              fontFamily="monospace"
                              fontWeight="700"
                            >
                              {u.unit_id}
                            </text>
                          </g>
                        );
                      }))}

                {/* Hovered cell */}
                {hoverCell && (
                  <rect
                    x={hoverCell[1] * CELL_PX}
                    y={hoverCell[0] * CELL_PX}
                    width={CELL_PX}
                    height={CELL_PX}
                    fill="none"
                    stroke="rgba(237, 242, 244, 0.78)"
                    strokeWidth="1.5"
                  />
                )}

                {/* Selected cell */}
                {selectedCell && (
                  <rect
                    x={selectedCell[1] * CELL_PX - 0.5}
                    y={selectedCell[0] * CELL_PX - 0.5}
                    width={CELL_PX + 1}
                    height={CELL_PX + 1}
                    fill="none"
                    stroke="#70CFC2"
                    strokeWidth="2.2"
                  />
                )}
              </svg>
            </div>
          </div>
        )}

        {/* Right-edge floating WindCompass (xl+ only to keep 1024/1280 map spotless) + CellInspector */}
        <div className="pointer-events-none absolute right-3 top-3 z-10 hidden flex-col items-end gap-2 sm:flex">
          <div className="pointer-events-auto hidden xl:block">
            <WindCompass />
          </div>
          {selectedCell && (
            <div className="pointer-events-auto">
              <CellInspector />
            </div>
          )}
        </div>
      </div>

      {/* Non-occluding Mobile CellInspector cleanly docked below the 64×64 map square on < sm */}
      {selectedCell && (
        <div className="flex justify-center border-t border-border-subtle bg-void px-3 py-2.5 sm:hidden">
          <CellInspector />
        </div>
      )}

      {/* Docked Bottom Map Legend + Scale Bar + Zoom Strip (z-10 stays beneath open LayerControlPanel drawer) */}
      <div className="z-10 flex shrink-0 flex-wrap items-center justify-between gap-x-2 gap-y-1.5 border-t border-border-subtle bg-surface px-2.5 py-1.5 sm:px-3 sm:py-2">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          <MapLegend />
          <div
            className="hidden items-center gap-3 font-mono text-[11px] text-text-muted tabular-nums lg:flex lg:border-l lg:border-border-subtle lg:pl-3.5"
            title="Canonical spatial contract: 64×64 cells, 100 m/cell, 6.4×6.4 km, EPSG:32643"
          >
            <span className="whitespace-nowrap">EPSG:32643 · 100 m</span>
            <div className="flex flex-col items-center">
              <div className="flex w-[72px] justify-between text-[9px] leading-none text-text-secondary">
                <span>0</span>
                <span>1</span>
                <span>2 km</span>
              </div>
              <div className="mt-0.5 flex h-1.5 w-[72px] overflow-hidden border border-text-dim">
                <span className="w-1/2 bg-text-primary" />
                <span className="w-1/2 bg-void" />
              </div>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {mapViewMode === '2D' && hoverCell && terrain && (
            <span className="hidden font-mono text-[11px] text-text-secondary tabular-nums md:inline">
              Cell ({hoverCell[0]}, {hoverCell[1]}) ·{' '}
              {(() => {
                const elevVal = terrain.layers.elevation_m[hoverCell[0] * cols + hoverCell[1]];
                return Number.isFinite(elevVal) ? `${elevVal.toFixed(0)} m` : 'N/A';
              })()}
            </span>
          )}
          {mapViewMode === '2D' && (
            <div className="flex items-center gap-1 rounded-lg border border-border-subtle bg-card p-0.5">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.85, Number((z - 0.25).toFixed(2))))}
                aria-label="Zoom out"
                className="cursor-pointer rounded p-1 text-text-secondary hover:bg-elevated hover:text-text-primary"
              >
                <ZoomOut className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <span className="min-w-[40px] text-center font-mono text-[11px] text-text-muted tabular-nums">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))))}
                aria-label="Zoom in"
                className="cursor-pointer rounded p-1 text-text-secondary hover:bg-elevated hover:text-text-primary"
              >
                <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
                aria-label="Reset map zoom and pan"
                title="Fit 64×64 grid"
                className="cursor-pointer rounded border-l border-border-subtle py-1 pl-1.5 pr-1 text-text-secondary hover:bg-elevated hover:text-text-primary"
              >
                <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
