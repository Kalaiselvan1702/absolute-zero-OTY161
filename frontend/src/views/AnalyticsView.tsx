import { Globe2, Lock, Wind } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useCommand } from '../state/CommandContext';
import { ProvenanceBadge } from '../components/shared/Badges';
import { compassLabelFromDeg, formatCompletionReason, formatScenarioName } from '../utils/format';

const TOOLTIP_STYLE = {
  backgroundColor: '#121C25',
  border: '1px solid #374857',
  borderRadius: '8px',
  fontSize: '12px',
  color: '#EDF2F4',
};

const LANDCOVER_SHORT_COLOR: Record<number, string> = {
  10: '#2E6A52',
  20: '#557046',
  30: '#7B8A4E',
  40: '#A39450',
  50: '#7B8794',
  60: '#786E65',
  80: '#2E72A6',
};

const RISK_SEMANTICS_LABELS: Record<string, string> = {
  HEURISTIC_IGNITION_RISK_INDEX_NOT_CALIBRATED_PROBABILITY:
    'Heuristic ignition-risk index (0–100) — proxy only',
  ESTIMATED_SLOPE_FUEL_PROXY_NOT_CALIBRATED_PROBABILITY:
    'Estimated slope and fuel proxy (0–100) — proxy only',
};

const RISK_WEIGHT_LABELS: Record<string, string> = {
  fuel_moisture_pct: 'Fuel moisture',
  fuel_load_kg_m2: 'Fuel load',
  slope_deg: 'Slope',
  wind_speed_m_s: 'Wind speed',
  temperature_c: 'Temperature',
  relative_humidity_pct: 'Rel. humidity',
  precipitation_mm_per_10min: 'Precipitation',
  estimated_fuel: 'Est. fuel',
  real_slope: 'Slope (DEM)',
  dry_baseline: 'Dry baseline',
};

function formatRiskSemantics(raw: string): string {
  if (RISK_SEMANTICS_LABELS[raw]) return RISK_SEMANTICS_LABELS[raw];
  const human = raw
    .replace(/_/g, ' ')
    .toLowerCase()
    .replace(/^\w/, (c) => c.toUpperCase());
  return /not.*calibrated.*probability/i.test(human)
    ? human
    : `${human} — NOT a calibrated wildfire probability.`;
}

export function AnalyticsView() {
  const {
    terrain,
    scenario,
    activeRun,
    currentStep,
    dataMode,
    setBaseLayer,
    setActiveView,
    sessionWeatherSteps,
    sessionMeta,
    sessionId,
    setWeatherModalOpen,
  } = useCommand();

  if (!terrain) return null;

  const isModeB = dataMode === 'MODE_B_REAL_CONTEXT' || !activeRun;
  const isReal = dataMode !== 'MODE_A_SYNTHETIC';
  const totalCells = terrain.grid.rows * terrain.grid.cols;
  const windShiftStep = scenario?.wind_shift_step ?? null;

  // Detect abrupt wind direction shifts (>= 45 deg) directly from the weather forcing series
  const detectedWindShift = (() => {
    const ws = terrain.weather;
    for (let i = 1; i < ws.length; i++) {
      const prev = ws[i - 1].wind_direction_from_deg;
      const curr = ws[i].wind_direction_from_deg;
      const diff = Math.abs(((curr - prev + 540) % 360) - 180);
      if (diff >= 45) {
        return {
          step: ws[i].step,
          fromDeg: prev,
          toDeg: curr,
          deltaDeg: diff,
        };
      }
    }
    return null;
  })();
  const effectiveWindShiftStep = windShiftStep ?? detectedWindShift?.step ?? null;

  // Merge baseline terrain.weather with live sessionWeatherSteps (observed vs forecast/synthetic)
  const mergedWeatherPoints = (() => {
    const byStep = new Map<
      number,
      {
        step: number;
        elapsedMin: number;
        tempC: number;
        rh: number;
        wind: number;
        windFromDeg: number;
        isForecast: boolean;
        windStd: number | null;
        dirStd: number | null;
      }
    >();
    const defaultIsEst = dataMode === 'MODE_C_REAL_DEMO_SIM';
    for (const w of terrain.weather) {
      byStep.set(w.step, {
        step: w.step,
        elapsedMin: w.elapsed_minutes,
        tempC: w.temperature_c,
        rh: w.relative_humidity_pct,
        wind: w.wind_speed_m_s,
        windFromDeg: w.wind_direction_from_deg,
        isForecast: defaultIsEst,
        windStd: null,
        dirStd: null,
      });
    }
    for (const sw of sessionWeatherSteps) {
      const isFc =
        sw.category === 'FORECAST' ||
        sw.category === 'SYNTHETIC_FUTURE' ||
        sw.category === 'ESTIMATED';
      byStep.set(sw.step, {
        step: sw.step,
        elapsedMin: sw.elapsed_minutes,
        tempC: sw.temperature_c,
        rh: sw.relative_humidity_pct,
        wind: sw.wind_speed_m_s,
        windFromDeg: sw.wind_direction_from_deg,
        isForecast: isFc,
        windStd:
          typeof sw.uncertainty_wind_speed_std === 'number' &&
          Number.isFinite(sw.uncertainty_wind_speed_std)
            ? sw.uncertainty_wind_speed_std
            : null,
        dirStd:
          typeof sw.uncertainty_wind_dir_std_deg === 'number' &&
          Number.isFinite(sw.uncertainty_wind_dir_std_deg)
            ? sw.uncertainty_wind_dir_std_deg
            : null,
      });
    }
    return Array.from(byStep.values()).sort((a, b) => a.step - b.step);
  })();

  const maxWeatherStep =
    mergedWeatherPoints.length > 0
      ? mergedWeatherPoints[mergedWeatherPoints.length - 1].step
      : 0;
  const weatherTicks = Array.from(
    new Set([
      0,
      24,
      48,
      72,
      96,
      120,
      maxWeatherStep,
    ]),
  ).filter((t) => t <= maxWeatherStep);

  // Risk distribution (computed for BOTH Mode B context & active sim modes)
  const riskCounts = [0, 0, 0, 0, 0];
  for (let i = 0; i < terrain.layers.risk_category.length; i++) {
    const c = terrain.layers.risk_category[i];
    if (c >= 0 && c <= 4) riskCounts[c]++;
  }

  // Landcover breakdown (dynamic for all modes)
  const lcCounts = new Map<number, number>();
  for (let i = 0; i < terrain.layers.landcover_code.length; i++) {
    const code = terrain.layers.landcover_code[i];
    lcCounts.set(code, (lcCounts.get(code) ?? 0) + 1);
  }
  const landcoverData = Array.from(lcCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .map(([code, count]) => ({
      code,
      label: terrain.landcover_labels[String(code)] ?? `Code ${code}`,
      cells: count,
      pct: Number(((count / totalCells) * 100).toFixed(1)),
      color: LANDCOVER_SHORT_COLOR[code] ?? '#64748B',
    }));

  const forecastStartStep = (() => {
    const firstFc = mergedWeatherPoints.find((p) => p.isForecast);
    return firstFc ? firstFc.step : null;
  })();

  const hasWindBand = mergedWeatherPoints.some((p) => p.windStd !== null && p.windStd > 0);
  const hasDirBand = mergedWeatherPoints.some((p) => p.dirStd !== null && p.dirStd > 0);

  const weatherData = mergedWeatherPoints.map((w, idx) => {
    const nextPt = mergedWeatherPoints[idx + 1];
    const isHandoff = !w.isForecast && Boolean(nextPt?.isForecast);
    const windBand =
      w.windStd !== null && w.windStd > 0
        ? [
            Number(Math.max(0, w.wind - w.windStd).toFixed(2)),
            Number((w.wind + w.windStd).toFixed(2)),
          ]
        : null;
    const dirBand =
      w.dirStd !== null && w.dirStd > 0
        ? [
            Number(Math.max(0, w.windFromDeg - w.dirStd).toFixed(1)),
            Number(Math.min(360, w.windFromDeg + w.dirStd).toFixed(1)),
          ]
        : null;
    return {
      step: w.step,
      elapsedMin: w.elapsedMin,
      obsTempC: !w.isForecast ? w.tempC : null,
      fcTempC: w.isForecast || isHandoff ? w.tempC : null,
      obsRh: !w.isForecast ? w.rh : null,
      fcRh: w.isForecast || isHandoff ? w.rh : null,
      obsWind: !w.isForecast ? w.wind : null,
      fcWind: w.isForecast || isHandoff ? w.wind : null,
      obsWindFromDeg: !w.isForecast ? w.windFromDeg : null,
      fcWindFromDeg: w.isForecast || isHandoff ? w.windFromDeg : null,
      windBand,
      dirBand,
    };
  });

  const progressionData = activeRun
    ? activeRun.frames.map((f) => ({
        step: f.step,
        burning: f.burning_cells * terrain.grid.cell_area_ha,
        burned: f.burned_area_ha,
        suppressed: f.suppressed_area_ha,
      }))
    : [];

  // Real strategy comparison curves across all simulation runs in the scenario
  const runs = scenario?.runs ?? [];
  const hasStrategyComparison = !isModeB && runs.length > 1;
  const strategyComparisonData = (() => {
    if (!hasStrategyComparison) return [];
    const maxLen = Math.max(...runs.map((r) => r.frames.length));
    const rows: Array<Record<string, number>> = [];
    for (let i = 0; i < maxLen; i++) {
      const pt: Record<string, number> = { step: i };
      for (const r of runs) {
        const f = r.frames[i];
        if (f) pt[r.run_id] = Number(f.affected_area_ha.toFixed(2));
      }
      rows.push(pt);
    }
    return rows;
  })();

  // Real per-unit resource utilisation (% remaining capacity) from activeRun.frames
  const unitIds =
    activeRun && activeRun.frames.length > 0
      ? activeRun.frames[0].units.map((u) => u.unit_id)
      : [];
  const unitUtilData =
    !isModeB && activeRun && unitIds.length > 0
      ? activeRun.frames.map((f) => {
          const pt: Record<string, number> = { step: f.step };
          for (const u of f.units) {
            pt[u.unit_id] =
              u.total_capacity_units > 0
                ? Number(((u.remaining_capacity_units / u.total_capacity_units) * 100).toFixed(1))
                : 0;
          }
          return pt;
        })
      : [];
  const UNIT_LINE_COLORS = ['#55B7AA', '#64B0E0', '#F0B44C', '#C5BDF2'];
  const STRATEGY_COLORS = ['#55B7AA', '#E6A945', '#64B0E0', '#C5BDF2'];

  const isDiscreteRun = !!activeRun && activeRun.frames.length <= 12;
  const dispatchStep = activeRun?.dispatch_checkpoint_step;
  const maxFrameStep = activeRun ? Math.max(0, activeRun.frames.length - 1) : 0;
  const isEarlyStoppedBeforeWeatherEnd =
    !!activeRun &&
    activeRun.completion_reason !== 'HORIZON_REACHED' &&
    activeRun.frames.length < terrain.weather.length;
  const dispatchLabelOnLeft =
    dispatchStep !== undefined &&
    dispatchStep > 8 &&
    (currentStep >= dispatchStep || dispatchStep >= maxFrameStep - 8);

  const mainProv =
    dataMode === 'MODE_B_REAL_CONTEXT'
      ? 'MEASURED'
      : dataMode === 'MODE_C_REAL_DEMO_SIM'
        ? 'ESTIMATED'
        : 'SYNTHETIC';

  return (
    <div className="min-h-0 flex-1 overflow-y-auto bg-void p-4 md:p-6">
      <div className="mx-auto max-w-[1400px] space-y-4">
        {/* Header */}
        <header className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-[22px] font-semibold tracking-tight text-text-primary">
                Simulation Analytics
              </h2>
              <ProvenanceBadge kind={mainProv} compact />
            </div>
            <p className="mt-1 text-[13px] text-text-muted">
              {isModeB
                ? 'Real Ooty terrain composition & baseline heuristic risk (no simulation attached).'
                : `${formatScenarioName(scenario, true)} · ${activeRun.label} · Step ${currentStep} (${currentStep * 10} min)`}
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => {
                setBaseLayer('risk');
                setActiveView('twin');
              }}
              className="cursor-pointer rounded-lg border border-[#7C5A21] bg-[#241B0E] px-3 py-1.5 text-[12px] font-medium text-[#F0C46D] transition-colors hover:bg-[#312413]"
            >
              Risk Layer on Twin →
            </button>
            <button
              type="button"
              disabled={isReal}
              title={
                isReal
                  ? 'Scenario-conditional vulnerability proxy is only exported for synthetic Mode A (S01).'
                  : 'Open Vulnerability Proxy layer (0–100 scale) on Twin'
              }
              onClick={() => {
                setBaseLayer('vulnerability');
                setActiveView('twin');
              }}
              className={`rounded-lg border px-3 py-1.5 text-[12px] font-medium ${
                isReal
                  ? 'cursor-not-allowed border-border-subtle bg-elevated/40 text-text-dim opacity-60'
                  : 'cursor-pointer border-[#575091] bg-[#25243D] text-[#C5BDF2] hover:bg-[#2F2D4D]'
              }`}
            >
              Vulnerability Proxy{isReal ? ' (Synthetic only)' : ' →'}
            </button>
          </div>
        </header>

        {/* Mode B Honest Context-Only Notice (instead of blank page!) */}
        {isModeB && (
          <section className="flex items-start gap-3 rounded-xl border border-[#2E7563] bg-[#122623] p-4 text-[13px] text-[#B8EDE0]">
            <Globe2 className="mt-0.5 h-5 w-5 shrink-0 text-[#4CC0A0]" aria-hidden="true" />
            <div className="space-y-1">
              <strong className="text-text-primary">Context-Only Mode B Active:</strong>
              <p className="leading-relaxed">
                Fire progression charts are withheld because no simulation run is attached to
                real-context Mode B. Terrain landcover composition and baseline heuristic risk
                distribution are shown below.
              </p>
            </div>
          </section>
        )}

        {/* Fire Progression Chart (only when simulation attached) */}
        {!isModeB && activeRun && (
          <section className="rounded-xl border border-border-subtle bg-card p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-[16px] font-semibold text-text-primary">
                  Fire State Progression (ha)
                </h3>
                <p className="font-mono text-[12px] text-text-muted">
                  {formatScenarioName(scenario)} · Window: 0–{(activeRun.frames.length - 1) * 10} min (1
                  cell = {terrain.grid.cell_area_ha.toFixed(1)} ha)
                  {isDiscreteRun ? ' · Discrete step transitions' : ''}
                </p>
              </div>
              <ProvenanceBadge kind="DERIVED" compact />
            </div>
            {isEarlyStoppedBeforeWeatherEnd && activeRun && (
              <p
                title={activeRun.completion_reason}
                className="mb-3 rounded-lg border border-[#856124] bg-[#2C2213] px-3 py-2 font-mono text-[11px] text-[#F5C975]"
              >
                Early stop: simulation ended after {activeRun.steps_executed}{' '}
                {activeRun.steps_executed === 1 ? 'step' : 'steps'} (
                {formatCompletionReason(activeRun.completion_reason)}). Only{' '}
                {activeRun.frames.length} discrete{' '}
                {activeRun.frames.length === 1 ? 'frame exists' : 'frames exist'} (
                {activeRun.frames.length > 1 ? `S0–S${activeRun.frames.length - 1}` : 'S0'}) for this run.
              </p>
            )}
            <div className="h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                {isDiscreteRun ? (
                  <BarChart
                    data={progressionData.map((d) => ({
                      ...d,
                      stepLabel: `S${d.step} (${d.step * 10}m)`,
                    }))}
                    margin={{ top: 24, right: 24, left: 2, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#293743" />
                    <XAxis
                      dataKey="stepLabel"
                      tick={{ fill: '#93A4B0', fontSize: 11 }}
                      stroke="#374857"
                    />
                    <YAxis
                      tick={{ fill: '#93A4B0', fontSize: 12 }}
                      stroke="#374857"
                      unit=" ha"
                      width={62}
                    />
                    <Tooltip
                      contentStyle={TOOLTIP_STYLE}
                      formatter={(val: unknown, name: unknown) => [
                        `${Number(val).toFixed(1)} ha`,
                        String(name),
                      ]}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px', color: '#B4C1CA' }} />
                    <ReferenceLine
                      x={`S${currentStep} (${currentStep * 10}m)`}
                      stroke="#EDF2F4"
                      strokeOpacity={0.55}
                      strokeWidth={1.25}
                      label={({ viewBox }: { viewBox?: { x?: number; y?: number } }) => {
                        const x = viewBox?.x ?? 0;
                        const y = viewBox?.y ?? 0;
                        const anchor =
                          currentStep === 0
                            ? 'start'
                            : currentStep >= maxFrameStep
                              ? 'end'
                              : 'middle';
                        return (
                          <text
                            x={x}
                            y={y - 8}
                            textAnchor={anchor}
                            fill="#EDF2F4"
                            fontSize={10}
                            fontFamily="monospace"
                          >
                            {`Now S${currentStep}`}
                          </text>
                        );
                      }}
                    />
                    <Bar
                      dataKey="burned"
                      stackId="1"
                      fill="#6C2824"
                      stroke="#B94A40"
                      strokeWidth={1.5}
                      name="Burned (ha)"
                      maxBarSize={120}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="burning"
                      stackId="1"
                      fill="#EA6A25"
                      stroke="#F0B44C"
                      strokeWidth={1.5}
                      name="Active Burning (ha)"
                      maxBarSize={120}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="suppressed"
                      stackId="1"
                      fill="#3AA99C"
                      stroke="#7CE2D6"
                      strokeWidth={1.5}
                      name="Suppressed (ha)"
                      maxBarSize={120}
                      isAnimationActive={false}
                    />
                  </BarChart>
                ) : (
                  <AreaChart data={progressionData} margin={{ top: 24, right: 24, left: 2, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#293743" />
                    <XAxis
                      dataKey="step"
                      tick={{ fill: '#93A4B0', fontSize: 12 }}
                      stroke="#374857"
                      ticks={[0, 12, 24, 36, 48, 60, 72].filter((t) => t < activeRun.frames.length)}
                      tickFormatter={(s) => `S${s} (${s * 10}m)`}
                    />
                    <YAxis
                      tick={{ fill: '#93A4B0', fontSize: 12 }}
                      stroke="#374857"
                      unit=" ha"
                      width={62}
                    />
                    <Tooltip
                      contentStyle={TOOLTIP_STYLE}
                      labelFormatter={(s) => `Step ${s} (${Number(s) * 10} min)`}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px', color: '#B4C1CA' }} />
                    {dispatchStep !== undefined && (
                      <ReferenceLine
                        x={dispatchStep}
                        stroke="#55B7AA"
                        strokeDasharray="4 4"
                        label={({ viewBox }: { viewBox?: { x?: number; y?: number } }) => {
                          const x = viewBox?.x ?? 0;
                          const y = viewBox?.y ?? 0;
                          return (
                            <text
                              x={dispatchLabelOnLeft ? x - 6 : x + 6}
                              y={y + 14}
                              textAnchor={dispatchLabelOnLeft ? 'end' : 'start'}
                              fill="#70CFC2"
                              fontSize={11}
                              fontFamily="monospace"
                            >
                              {`Dispatch S${dispatchStep}`}
                            </text>
                          );
                        }}
                      />
                    )}
                    <ReferenceLine
                      x={currentStep}
                      stroke="#EDF2F4"
                      strokeOpacity={0.65}
                      strokeWidth={1.25}
                      label={({ viewBox }: { viewBox?: { x?: number; y?: number } }) => {
                        const x = viewBox?.x ?? 0;
                        const y = viewBox?.y ?? 0;
                        const anchor =
                          currentStep === 0
                            ? 'start'
                            : currentStep >= maxFrameStep
                              ? 'end'
                              : 'middle';
                        return (
                          <text
                            x={x}
                            y={y - 8}
                            textAnchor={anchor}
                            fill="#EDF2F4"
                            fontSize={10}
                            fontFamily="monospace"
                          >
                            {`Now S${currentStep}`}
                          </text>
                        );
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="burned"
                      stackId="1"
                      stroke="#B94A40"
                      fill="#6C2824"
                      name="Burned (ha)"
                      isAnimationActive={false}
                    />
                    <Area
                      type="monotone"
                      dataKey="burning"
                      stackId="1"
                      stroke="#F0B44C"
                      fill="#EA6A25"
                      name="Active Burning (ha)"
                      isAnimationActive={false}
                    />
                    <Area
                      type="monotone"
                      dataKey="suppressed"
                      stackId="1"
                      stroke="#7CE2D6"
                      fill="#3AA99C"
                      name="Suppressed (ha)"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                )}
              </ResponsiveContainer>
            </div>
          </section>
        )}

        {/* Strategy Comparison & Resource Utilisation (real simulation outputs) */}
        {!isModeB && (hasStrategyComparison || unitUtilData.length > 1) && (
          <div className={`grid gap-4 ${hasStrategyComparison && unitUtilData.length > 1 ? 'lg:grid-cols-2' : ''}`}>
            {hasStrategyComparison && (
              <section className="rounded-xl border border-border-subtle bg-card p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-[15px] font-semibold text-text-primary">
                      Strategy Comparison — Affected Area (ha)
                    </h3>
                    <p className="text-[12px] text-text-muted">
                      Comparing {runs.length} simulation runs across the same scenario timeline
                      {(() => {
                        const optRun = runs.find((r) => r.run_id === 'dispatch_from_checkpoint');
                        const holdRun =
                          runs.find((r) =>
                            /no_new_dispatch|no_dispatch|baseline|unmitigated|hold/i.test(r.run_id),
                          ) ?? runs.find((r) => /baseline|hold/i.test(r.label));
                        if (
                          optRun &&
                          holdRun &&
                          optRun.run_id !== holdRun.run_id &&
                          optRun.frames.length > 0 &&
                          holdRun.frames.length > 0
                        ) {
                          const oEnd = optRun.frames[optRun.frames.length - 1].affected_area_ha;
                          const hEnd = holdRun.frames[holdRun.frames.length - 1].affected_area_ha;
                          const d = oEnd - hEnd;
                          return ` · End: ${oEnd.toFixed(0)} vs ${hEnd.toFixed(0)} ha (${d > 0 ? '+' : ''}${d.toFixed(0)} ha)`;
                        }
                        return '';
                      })()}
                    </p>
                  </div>
                  <ProvenanceBadge kind="DERIVED" compact />
                </div>
                <div className="h-[220px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={strategyComparisonData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#243342" />
                      <XAxis
                        dataKey="step"
                        tick={{ fill: '#93A4B0', fontSize: 11 }}
                        stroke="#334657"
                        tickFormatter={(s) => `S${s}`}
                      />
                      <YAxis
                        tick={{ fill: '#93A4B0', fontSize: 11 }}
                        stroke="#334657"
                        unit=" ha"
                        width={58}
                      />
                      <Tooltip
                        contentStyle={TOOLTIP_STYLE}
                        labelFormatter={(s) => `Step ${s} (${Number(s) * 10} min)`}
                        formatter={(val: unknown, name: unknown) => [
                          `${Number(val).toFixed(1)} ha`,
                          String(name),
                        ]}
                      />
                      <Legend wrapperStyle={{ fontSize: '11.5px', color: '#B4C1CA' }} />
                      <ReferenceLine x={currentStep} stroke="#EDF2F4" strokeOpacity={0.5} strokeWidth={1.2} />
                      {runs.map((r, i) => (
                        <Line
                          key={r.run_id}
                          type="monotone"
                          dataKey={r.run_id}
                          name={r.label}
                          stroke={STRATEGY_COLORS[i % STRATEGY_COLORS.length]}
                          strokeWidth={r.run_id === 'dispatch_from_checkpoint' ? 2.4 : 1.75}
                          strokeDasharray={r.run_id === 'dispatch_from_checkpoint' ? undefined : '5 3'}
                          dot={false}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>
            )}

            {unitUtilData.length > 1 && (
              <section className="rounded-xl border border-border-subtle bg-card p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-[15px] font-semibold text-text-primary">
                      Resource Utilisation — Remaining Capacity (%)
                    </h3>
                    <p className="text-[12px] text-text-muted">
                      Per-unit suppression capacity over time ({unitIds.join(', ')})
                    </p>
                  </div>
                  <ProvenanceBadge kind={dataMode === 'MODE_C_REAL_DEMO_SIM' ? 'ESTIMATED' : 'SYNTHETIC'} compact />
                </div>
                <div className="h-[220px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={unitUtilData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#243342" />
                      <XAxis
                        dataKey="step"
                        tick={{ fill: '#93A4B0', fontSize: 11 }}
                        stroke="#334657"
                        tickFormatter={(s) => `S${s}`}
                      />
                      <YAxis
                        tick={{ fill: '#93A4B0', fontSize: 11 }}
                        stroke="#334657"
                        unit="%"
                        domain={[0, 100]}
                        width={46}
                      />
                      <Tooltip
                        contentStyle={TOOLTIP_STYLE}
                        labelFormatter={(s) => `Step ${s} (${Number(s) * 10} min)`}
                        formatter={(val: unknown, name: unknown) => [
                          `${Number(val).toFixed(1)}%`,
                          String(name),
                        ]}
                      />
                      <Legend wrapperStyle={{ fontSize: '11.5px', color: '#B4C1CA' }} />
                      <ReferenceLine x={currentStep} stroke="#EDF2F4" strokeOpacity={0.5} strokeWidth={1.2} />
                      {unitIds.map((uid, i) => (
                        <Line
                          key={uid}
                          type="stepAfter"
                          dataKey={uid}
                          name={uid}
                          stroke={UNIT_LINE_COLORS[i % UNIT_LINE_COLORS.length]}
                          strokeWidth={2}
                          dot={false}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>
            )}
          </div>
        )}

        {/* Separated Single-Unit Regional Weather Charts (Observed solid vs Forecast/Estimated dashed + Uncertainty Bands) */}
        {!isModeB && (
          <section className="rounded-xl border border-border-subtle bg-card p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-[16px] font-semibold text-text-primary">
                  {mergedWeatherPoints.length}-Step Weather Forcing ({(((maxWeatherStep + 1) * 10) / 60).toFixed(0)}h)
                </h3>
                <p className="font-mono text-[12px] text-text-muted">
                  Solid = Observed · Dashed = Forecast / Estimated / Synthetic ·{' '}
                  {hasWindBand || hasDirBand
                    ? 'Shaded ±1σ uncertainty band from forecast records'
                    : 'Deterministic schedule (no uncertainty band)'}
                  {' · '}
                  {windShiftStep !== null
                    ? `Scenario wind shift at Step ${windShiftStep} (${windShiftStep * 10} min)`
                    : detectedWindShift
                      ? `Regional forcing wind shift at Step ${detectedWindShift.step} (${Math.round(detectedWindShift.fromDeg)}° ${compassLabelFromDeg(detectedWindShift.fromDeg)} → ${Math.round(detectedWindShift.toDeg)}° ${compassLabelFromDeg(detectedWindShift.toDeg)})`
                      : 'Uniform / no abrupt direction shift'}
                </p>
                {isEarlyStoppedBeforeWeatherEnd && activeRun && (
                  <p className="mt-1 font-mono text-[11px] text-[#E6A945]">
                    Full {(((maxWeatherStep + 1) * 10) / 60).toFixed(0)}h regional forcing schedule
                    shown — independent of this run&apos;s {activeRun.steps_executed}-step early stop.
                  </p>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {sessionId && (
                  <button
                    type="button"
                    onClick={() => setWeatherModalOpen(true)}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-border-strong bg-surface px-2.5 py-1 text-[11.5px] font-medium text-text-primary hover:border-accent"
                  >
                    <Wind className="h-3.5 w-3.5 text-[#64B0E0]" aria-hidden="true" />
                    <span>Update Weather</span>
                  </button>
                )}
                <ProvenanceBadge
                  kind={dataMode === 'MODE_C_REAL_DEMO_SIM' ? 'ESTIMATED' : 'SYNTHETIC'}
                  compact
                />
              </div>
            </div>

            {sessionMeta.weatherCoverage && (
              <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg border border-border-subtle bg-surface px-3 py-2 font-mono text-[11px] text-text-secondary tabular-nums">
                <span>
                  Policy:{' '}
                  <strong className="text-text-primary">
                    {sessionMeta.weatherCoverage.continuation_policy}
                  </strong>
                </span>
                <span>
                  Covered until:{' '}
                  <strong className="text-text-primary">
                    {sessionMeta.weatherCoverage.covered_until_step !== null
                      ? `S${sessionMeta.weatherCoverage.covered_until_step}`
                      : 'None'}
                  </strong>
                </span>
                <span>
                  Obs {sessionMeta.weatherCoverage.observed_count} · Fc{' '}
                  {sessionMeta.weatherCoverage.forecast_count} · Synth{' '}
                  {sessionMeta.weatherCoverage.synthetic_count}
                </span>
                {sessionMeta.weatherCoverage.first_missing_step !== null && (
                  <span className="text-[#F0C46D]">
                    First missing: S{sessionMeta.weatherCoverage.first_missing_step}
                  </span>
                )}
              </div>
            )}

            <div className="grid gap-4 md:grid-cols-2">
              {[
                {
                  obsKey: 'obsTempC',
                  fcKey: 'fcTempC',
                  bandKey: null as string | null,
                  hasBand: false,
                  title: 'Temperature (°C)',
                  unit: '°C',
                  color: '#EA6A25',
                  domain: [0, 'auto'] as [number, 'auto'],
                },
                {
                  obsKey: 'obsRh',
                  fcKey: 'fcRh',
                  bandKey: null as string | null,
                  hasBand: false,
                  title: 'Relative Humidity (%)',
                  unit: '%',
                  color: '#64B0E0',
                  domain: [0, 100] as [number, number],
                },
                {
                  obsKey: 'obsWind',
                  fcKey: 'fcWind',
                  bandKey: 'windBand',
                  hasBand: hasWindBand,
                  title: 'Wind Speed (m/s)',
                  unit: ' m/s',
                  color: '#55B7AA',
                  domain: [0, 'auto'] as [number, 'auto'],
                },
                {
                  obsKey: 'obsWindFromDeg',
                  fcKey: 'fcWindFromDeg',
                  bandKey: 'dirBand',
                  hasBand: hasDirBand,
                  title: 'Wind Direction FROM (°)',
                  unit: '°',
                  color: '#F0B44C',
                  domain: [0, 360] as [number, number],
                },
              ].map((series) => (
                <div key={series.obsKey} className="rounded-lg border border-border-subtle bg-surface p-3">
                  <div className="mb-2 flex items-center justify-between font-mono text-[12px] font-semibold text-text-primary">
                    <span>{series.title}</span>
                    <div className="flex items-center gap-2 text-[10px] font-normal">
                      {series.hasBand && (
                        <span className="rounded border border-border-subtle bg-card px-1.5 py-0.5 text-text-secondary">
                          ±1σ band
                        </span>
                      )}
                      {series.obsKey === 'obsWindFromDeg' && effectiveWindShiftStep !== null && (
                        <span className="text-[#F0B44C]">Shift S{effectiveWindShiftStep}</span>
                      )}
                    </div>
                  </div>
                  <div className="h-[175px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={weatherData} margin={{ top: 6, right: 14, left: 0, bottom: 2 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#293743" />
                        <XAxis
                          dataKey="step"
                          tick={{ fill: '#93A4B0', fontSize: 11 }}
                          stroke="#374857"
                          ticks={weatherTicks}
                          tickFormatter={(s) => `S${s}`}
                        />
                        <YAxis
                          tick={{ fill: '#93A4B0', fontSize: 11 }}
                          stroke="#374857"
                          width={46}
                          domain={series.domain}
                        />
                        <Tooltip
                          contentStyle={TOOLTIP_STYLE}
                          labelFormatter={(s) => `Step ${s} (${Number(s) * 10} min)`}
                          formatter={(val: unknown, name: unknown) => {
                            if (Array.isArray(val)) {
                              return [
                                `${Number(val[0]).toFixed(1)} – ${Number(val[1]).toFixed(1)}${series.unit}`,
                                '±1σ Uncertainty',
                              ];
                            }
                            return series.obsKey === 'obsWindFromDeg'
                              ? [
                                  `${Number(val).toFixed(0)}° ${compassLabelFromDeg(Number(val))}`,
                                  String(name),
                                ]
                              : [`${Number(val).toFixed(1)}${series.unit}`, String(name)];
                          }}
                        />
                        {effectiveWindShiftStep !== null && (
                          <ReferenceLine
                            x={effectiveWindShiftStep}
                            stroke="#F0B44C"
                            strokeDasharray="4 4"
                          />
                        )}
                        {forecastStartStep !== null && forecastStartStep > 0 && (
                          <ReferenceLine
                            x={forecastStartStep}
                            stroke="#70CFC2"
                            strokeDasharray="3 3"
                          />
                        )}
                        <ReferenceLine
                          x={currentStep}
                          stroke="#EDF2F4"
                          strokeOpacity={0.6}
                          strokeWidth={1.2}
                        />
                        {series.hasBand && series.bandKey && (
                          <Area
                            type="monotone"
                            dataKey={series.bandKey}
                            fill={series.color}
                            fillOpacity={0.16}
                            stroke="none"
                            name="Forecast ±1σ"
                            isAnimationActive={false}
                          />
                        )}
                        <Line
                          type="monotone"
                          dataKey={series.obsKey}
                          stroke={series.color}
                          dot={false}
                          strokeWidth={2}
                          name="Observed"
                          connectNulls={false}
                          isAnimationActive={false}
                        />
                        <Line
                          type="monotone"
                          dataKey={series.fcKey}
                          stroke={series.color}
                          strokeDasharray="6 4"
                          dot={false}
                          strokeWidth={2}
                          name="Forecast / Est."
                          connectNulls={false}
                          isAnimationActive={false}
                        />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Landcover Composition + Heuristic Risk Distribution */}
        <div className="grid gap-4 lg:grid-cols-2">
          <section className="rounded-xl border border-border-subtle bg-card p-5">
            <div className="mb-3 flex items-center justify-between gap-2">
              <div>
                <h3 className="text-[16px] font-semibold text-text-primary">
                  Landcover Composition (ESA Codes)
                </h3>
                <p className="font-mono text-[12px] text-text-muted">
                  Total grid: {totalCells} cells (64×64 @ 100 m)
                </p>
              </div>
              <ProvenanceBadge
                kind={dataMode === 'MODE_A_SYNTHETIC' ? 'SYNTHETIC' : 'MEASURED'}
                compact
              />
            </div>
            <div className="h-[230px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={landcoverData}
                  layout="vertical"
                  margin={{ top: 4, right: 44, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#293743" horizontal={false} />
                  <XAxis
                    type="number"
                    tick={{ fill: '#93A4B0', fontSize: 12 }}
                    stroke="#374857"
                    unit="%"
                  />
                  <YAxis
                    type="category"
                    dataKey="label"
                    width={108}
                    tick={{ fill: '#B4C1CA', fontSize: 12 }}
                    stroke="#374857"
                  />
                  <Tooltip
                    contentStyle={TOOLTIP_STYLE}
                    formatter={(val: unknown, _name, item) => [
                      `${val}% (${item?.payload?.cells ?? 0} cells)`,
                      'Share',
                    ]}
                  />
                  <Bar dataKey="pct" radius={[0, 4, 4, 0]}>
                    {landcoverData.map((d) => (
                      <Cell key={d.code} fill={d.color} />
                    ))}
                    <LabelList
                      dataKey="pct"
                      position="right"
                      formatter={(v: unknown) => `${Number(v).toFixed(1)}%`}
                      style={{ fill: '#B4C1CA', fontSize: 11, fontFamily: 'monospace' }}
                    />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="rounded-xl border border-border-subtle bg-card p-5">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[16px] font-semibold text-text-primary">
                Heuristic Ignition Risk (Step 0)
              </h3>
              <ProvenanceBadge kind="DERIVED" compact />
            </div>
            <div
              title={terrain.risk_semantics}
              className="mb-3 rounded-lg border border-border-subtle bg-surface px-3 py-2 text-[12px] leading-snug text-text-secondary"
            >
              {formatRiskSemantics(terrain.risk_semantics)}
            </div>
            <div className="space-y-2.5 font-mono text-[12px] tabular-nums">
              {[
                { label: 'Very High', count: riskCounts[4], color: '#DC3E36' },
                { label: 'High', count: riskCounts[3], color: '#EA6A25' },
                { label: 'Moderate', count: riskCounts[2], color: '#E6A945' },
                { label: 'Low', count: riskCounts[1], color: '#55B7AA' },
                { label: 'Non-Burnable', count: riskCounts[0], color: '#5A6B7A' },
              ].map((b) => {
                const pct = (b.count / totalCells) * 100;
                return (
                  <div key={b.label}>
                    <div className="flex justify-between">
                      <span className="text-text-secondary">{b.label}</span>
                      <span className="text-text-primary">
                        {b.count} cells ({pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="mt-1 h-2 overflow-hidden rounded-full bg-elevated">
                      <div
                        className="h-full rounded-full"
                        style={{ width: `${pct}%`, backgroundColor: b.color }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="mt-3.5 border-t border-border-subtle pt-2.5">
              <div className="mb-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-text-dim">
                Active Weights
              </div>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(terrain.risk_active_weights).map(([k, v]) => (
                  <span
                    key={k}
                    title={k}
                    className="inline-flex items-center gap-1 rounded border border-border-subtle bg-surface px-2 py-0.5 text-[11px] text-text-secondary"
                  >
                    <span>{RISK_WEIGHT_LABELS[k] ?? k.replace(/_/g, ' ')}</span>
                    <span className="font-mono font-semibold text-text-primary tabular-nums">
                      {(v * 100).toFixed(0)}%
                    </span>
                  </span>
                ))}
              </div>
            </div>
          </section>
        </div>

        {/* Forecast Uncertainty Note & Link to BLACKOUT Intel */}
        <section className="rounded-xl border border-[#2B5870] bg-[#101E28] p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-3">
              <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[#8FD4F5]" aria-hidden="true" />
              <div className="space-y-1">
                <div className="text-[13px] font-semibold text-text-primary">
                  Forecast Confidence &amp; Causal Replay (+30 / +60 min)
                </div>
                <p className="text-[12px] text-text-secondary">
                  {isModeB
                    ? 'Static terrain context carries no forecast or confidence bands. '
                    : 'Deterministic progression and strategy curves carry no confidence bands. '}
                  View probabilistic spread beliefs and sensor uncertainty in BLACKOUT Intel (marked{' '}
                  <span className="font-mono text-[#F0C46D]">LOW_CONFIDENCE</span> /{' '}
                  <span className="font-mono text-[#F0C46D]">PRIOR_ONLY</span>).
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setActiveView('blackout')}
              className="cursor-pointer rounded-lg border border-[#336982] bg-[#132631] px-3 py-1.5 text-[12px] font-medium text-[#94CFE9] transition-colors hover:bg-[#193342]"
            >
              Open Intel →
            </button>
          </div>
        </section>
      </div>
    </div>
  );
}
