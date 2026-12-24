import { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRightLeft,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Flame,
  RefreshCw,
  ShieldCheck,
  Truck,
  Wind,
} from 'lucide-react';
import { useCommand } from '../state/CommandContext';
import {
  formatCompletionReason,
  formatHa,
  formatMeters,
  getProvenanceSummary,
} from '../utils/format';
import { DigitalTwinMap } from '../components/map/DigitalTwinMap';
import { WindCompass } from '../components/map/WindCompass';
import { ProvenanceBadge, UnitStatusPill } from '../components/shared/Badges';
import {
  FleetInventoryLedgerPanel,
  HcmapcAgentRosterPanel,
  OperationalCostsAndPackagePanel,
  PolicySwitcherBar,
  ShortfallAlertBanner,
} from '../components/shared/HcmapcOperationalPanels';
import {
  TERMINAL_STATUS_META,
  TerminalStatusBadge,
  VerifiedExtinctionBadge,
} from '../components/shared/TerminalStatusBadge';

export function CommandOverviewView() {
  const {
    terrain,
    scenario,
    activeRun,
    currentFrame,
    currentStep,
    dataMode,
    simulationOverlaysEnabled,
    selectDataMode,
    setActiveView,
    setSelectedCell,
    selectedRunId,
    selectRun,
    sessionId,
    engineSimulationId,
    sessionStatus,
    sessionMeta,
    sessionBusy,
    scenarioLoading,
    policyMode,
    selectPolicyMode,
    useSyntheticReserves,
    setUseSyntheticReserves,
    verifiedExtinctionStatus,
    syntheticReservesStatus,
    hcmapcState,
    setWeatherModalOpen,
    extinctionDecision,
    logisticsSnapshot,
    diagnosticsLoading,
    fetchDiagnostics,
  } = useCommand();
  const [diagOpen, setDiagOpen] = useState(false);

  const effectiveTerminalStatus =
    hcmapcState?.terminal_status ??
    extinctionDecision?.terminal_status ??
    sessionMeta.terminalStatus ??
    'ACTIVE';
  const effectiveVerifiedStatus =
    hcmapcState?.verified_extinction_status ?? verifiedExtinctionStatus ?? null;
  const effectiveTerminalDetail =
    extinctionDecision?.terminal_reason_detail ?? sessionMeta.terminalReasonDetail;
  const terminalMeta = TERMINAL_STATUS_META[effectiveTerminalStatus];
  const isRealTerrain =
    dataMode === 'MODE_C_REAL_DEMO_SIM' ||
    scenario?.dataset_id === 'real_ooty_public_v1';
  const isHcmapc = policyMode === 'hcmapc' || policyMode === 'cooperative_predictive';

  const units = currentFrame?.units ?? [];
  const cellAreaHa = terrain?.grid.cell_area_ha ?? 1;
  const prov = getProvenanceSummary(dataMode);

  // Dynamic landcover count for static Real Terrain Context mode
  const builtUpCount = (() => {
    if (!terrain) return 0;
    let n = 0;
    const lc = terrain.layers.landcover_code;
    for (let i = 0; i < lc.length; i++) if (lc[i] === 50) n++;
    return n;
  })();

  // Live baseline vs optimised comparison derived strictly from backend runs
  const runs = scenario?.runs ?? [];
  const optimisedRun =
    runs.find((r) => r.run_id === activeRun?.run_id && !/no_new_dispatch|no_dispatch|baseline|unmitigated|hold/i.test(r.run_id)) ??
    runs.find((r) => r.run_id === 'rolling_horizon') ??
    runs.find((r) => r.run_id === 'rolling_horizon_fixed') ??
    runs.find((r) => r.run_id === 'dispatch_from_checkpoint') ??
    runs[0];
  const baselineRun =
    runs.find((r) => /no_new_dispatch|no_dispatch|baseline|unmitigated|hold/i.test(r.run_id)) ??
    runs.find((r) => r.run_id !== optimisedRun?.run_id);
  const hasComparison =
    simulationOverlaysEnabled &&
    Boolean(baselineRun && optimisedRun && baselineRun.run_id !== optimisedRun.run_id);

  const compBaselineFrame = hasComparison
    ? baselineRun!.frames[Math.min(currentStep, baselineRun!.frames.length - 1)]
    : null;
  const compOptimisedFrame = hasComparison
    ? optimisedRun!.frames[Math.min(currentStep, optimisedRun!.frames.length - 1)]
    : null;
  const compBaselineEnd = hasComparison
    ? baselineRun!.frames[baselineRun!.frames.length - 1]
    : null;
  const compOptimisedEnd = hasComparison
    ? optimisedRun!.frames[optimisedRun!.frames.length - 1]
    : null;
  const compDeltaEnd =
    compBaselineEnd && compOptimisedEnd
      ? compOptimisedEnd.affected_area_ha - compBaselineEnd.affected_area_ha
      : null;

  const activeAlerts: Array<{
    level: 'warn' | 'info';
    tag: string;
    title: string;
    detail: string;
  }> = [];

  if (scenario?.raw_anomaly) {
    activeAlerts.push({
      level: 'warn',
      tag: 'Data Note',
      title: 'Adjusted ignition cell',
      detail: `Original cell (${scenario.raw_anomaly.raw_cell[0]}, ${scenario.raw_anomaly.raw_cell[1]}) sits on water; using corrected burnable variant.`,
    });
  }
  if (
    scenario?.wind_shift_step !== null &&
    scenario?.wind_shift_step !== undefined &&
    currentStep >= scenario.wind_shift_step
  ) {
    activeAlerts.push({
      level: 'warn',
      tag: `Step ${scenario.wind_shift_step}+`,
      title: 'Wind shift active',
      detail: 'Spread direction updated from the regional weather schedule.',
    });
  }
  if (
    activeRun?.dispatch_checkpoint_step !== undefined &&
    currentStep >= activeRun.dispatch_checkpoint_step
  ) {
    activeAlerts.push({
      level: 'info',
      tag: `Step ${activeRun.dispatch_checkpoint_step}`,
      title: 'Containment dispatch active',
      detail:
        dataMode === 'MODE_A_SYNTHETIC'
          ? 'Ground units route around the permanent water corridor.'
          : 'Ground units route across burnable terrain avoiding water and built-up areas.',
    });
  }
  if (
    activeRun &&
    activeRun.completion_reason === 'EXTINGUISHED_NO_ACTIVE_FIRE' &&
    currentStep === activeRun.steps_executed
  ) {
    activeAlerts.push({
      level: 'info',
      tag: 'Complete',
      title: 'No active fire remaining',
      detail: `Ended at step ${activeRun.steps_executed} (${formatCompletionReason(activeRun.completion_reason)}).`,
    });
  }
  if (
    sessionStatus === 'PAUSED_WEATHER_UNAVAILABLE' ||
    activeRun?.completion_reason === 'WEATHER_INPUT_EXHAUSTED' ||
    sessionMeta.terminalStatus === 'WEATHER_INPUT_EXHAUSTED'
  ) {
    activeAlerts.push({
      level: 'warn',
      tag: 'Weather Paused',
      title: 'Weather inputs exhausted — paused cleanly',
      detail:
        sessionMeta.terminalReasonDetail ??
        'Future observed/forecast weather inputs unavailable; simulation halted without silent extrapolation.',
    });
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      {/* PRIMARY WORKSPACE: Dominant Geospatial Wildfire Digital Twin */}
      <section
        aria-label="Geospatial wildfire digital twin map"
        className="relative shrink-0 lg:min-h-0 lg:flex-1"
      >
        <DigitalTwinMap />
      </section>

      {/* Compact Operational Side Rail */}
      <aside
        aria-label="Simulation summary and fleet status"
        className="flex w-full shrink-0 flex-col gap-3 border-t border-border-subtle bg-surface p-3 lg:w-[308px] lg:overflow-y-auto lg:border-l lg:border-t-0 xl:w-[328px]"
      >
        {/* Wind compass docked in rail below xl so it never overlaps the map canvas */}
        <div className="xl:hidden">
          <WindCompass />
        </div>

        {/* Policy Switcher (Rolling Horizon / Adaptive / HC-MAPC) */}
        {dataMode !== 'MODE_B_REAL_CONTEXT' && (
          <section className="rounded-xl border border-border-subtle bg-card p-2.5">
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-text-secondary">
                Dispatch Policy
              </span>
              {isHcmapc && (
                <span className="rounded bg-accent-soft px-1.5 py-0.5 font-mono text-[10px] font-semibold text-accent-bright">
                  Cooperative Predictive
                </span>
              )}
            </div>
            <PolicySwitcherBar
              policyMode={policyMode}
              onSelectPolicy={(m) => void selectPolicyMode(m)}
              useSyntheticReserves={useSyntheticReserves}
              onToggleSyntheticReserves={(v) => void setUseSyntheticReserves(v)}
              syntheticReservesStatus={
                hcmapcState?.synthetic_reserves_status ?? syntheticReservesStatus
              }
              isRealTerrain={isRealTerrain}
              disabled={sessionBusy || scenarioLoading}
              compact
            />
          </section>
        )}

        {/* Real Terrain Context Summary OR Compact Fire Telemetry */}
        {dataMode === 'MODE_B_REAL_CONTEXT' && terrain?.dataset_identity ? (
          <section className="rounded-xl border border-[#2A6355] bg-card p-3.5">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h2 className="text-[13px] font-semibold text-[#92E3CC]">
                Real Terrain Context
              </h2>
              <ProvenanceBadge kind="MEASURED" compact />
            </div>
            <p className="mb-3 text-[12px] leading-relaxed text-text-secondary">
              Copernicus DEM GLO-30 elevation and ESA WorldCover 2021 masks. Simulation overlays are
              disabled to keep observed terrain isolated from estimated fire inputs.
            </p>
            <dl className="grid grid-cols-2 gap-2 tabular-nums">
              <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-2">
                <dt className="text-[11px] text-text-muted">Burnable</dt>
                <dd className="mt-0.5 font-mono text-[16px] font-semibold text-[#7DD9BE]">
                  {terrain.dataset_identity.burnable_count}
                </dd>
              </div>
              <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-2">
                <dt className="text-[11px] text-text-muted">Non-Burnable</dt>
                <dd className="mt-0.5 font-mono text-[16px] font-semibold text-text-primary">
                  {terrain.dataset_identity.non_burnable_count}
                </dd>
              </div>
              <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-2">
                <dt className="text-[11px] text-text-muted">Water</dt>
                <dd className="mt-0.5 font-mono text-[16px] font-semibold text-[#8AC8EE]">
                  {terrain.dataset_identity.water_count}
                </dd>
              </div>
              <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-2">
                <dt className="text-[11px] text-text-muted">Built-up</dt>
                <dd className="mt-0.5 font-mono text-[16px] font-semibold text-text-secondary">
                  {builtUpCount}
                </dd>
              </div>
            </dl>
            <div className="mt-2.5 flex items-center justify-between gap-2 rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 text-[11px]">
              <span className="text-text-muted">Protected-region exposure</span>
              <span
                className="font-mono text-text-muted"
                title="Protected-region vulnerability exposure is unavailable; see Scientific scope and limitations"
                aria-label="Unavailable (not 0)"
              >
                —
              </span>
            </div>
            <button
              type="button"
              onClick={() => void selectDataMode('MODE_C_REAL_DEMO_SIM')}
              className="mt-3 flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#336982] bg-[#132631] px-3 py-2 text-[12px] font-medium text-[#A4D6EE] transition-colors hover:bg-[#193342]"
            >
              <span>Run with Estimated Conditions</span>
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </section>
        ) : (
          <section className="rounded-xl border border-border-subtle bg-card p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-1.5">
              <h2 className="text-[12px] font-semibold tracking-tight text-text-primary">
                Fire Status
                <span className="ml-1.5 font-mono text-[11px] font-normal text-text-muted tabular-nums">
                  Step {currentStep}
                </span>
              </h2>
              <div className="flex flex-wrap items-center gap-1">
                {effectiveVerifiedStatus ? (
                  <VerifiedExtinctionBadge
                    status={effectiveVerifiedStatus}
                    detail={effectiveTerminalDetail}
                    compact
                  />
                ) : (
                  <TerminalStatusBadge
                    status={effectiveTerminalStatus}
                    detail={effectiveTerminalDetail}
                    compact
                  />
                )}
                <span
                  className={`rounded-md border px-1.5 py-0.5 text-[10px] font-medium ${prov.badgeClasses}`}
                  title={`${prov.headline} — ${prov.secondary}. ${prov.explanation}`}
                >
                  {prov.compactMobile}
                </span>
              </div>
            </div>

            {isHcmapc && hcmapcState && !hcmapcState.incident_detected && (
              <div className="mb-2 rounded-lg border border-[#7C5A21] bg-[#241B0E] px-2.5 py-1.5 text-[11px] leading-snug text-[#F5C975]">
                <strong>Pre-detection causal hold:</strong> Fire unrevealed until detection at Step{' '}
                {hcmapcState.earliest_detection_step ?? '—'}.
              </div>
            )}

            {effectiveTerminalStatus === 'CONTAINED' && (
              <div className="mb-2 rounded-lg border border-[#39728C] bg-[#11202A] px-2.5 py-1.5 text-[11px] leading-snug text-[#B9E2F5]">
                <strong>Contained ≠ Extinguished:</strong> Zero reachable unburned fuel outside perimeter,
                but interior fire or persisting fronts remain active.
              </div>
            )}

            <div className="grid grid-cols-2 gap-2 tabular-nums">
              <div className="rounded-lg border border-[#7C3B1C] bg-[#231610] px-2.5 py-2">
                <div className="flex items-center gap-1 text-[11px] font-medium text-[#F5B076]">
                  <Flame className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>Burning</span>
                </div>
                <div className="mt-0.5 font-mono text-[22px] font-semibold leading-tight text-[#F9C692]">
                  {formatHa((currentFrame?.burning_cells ?? 0) * cellAreaHa, 0)}
                </div>
                <div className="text-[10.5px] text-text-muted">
                  {currentFrame?.burning_cells ?? 0}{' '}
                  {(currentFrame?.burning_cells ?? 0) === 1 ? 'cell' : 'cells'}
                </div>
              </div>

              <div className="rounded-lg border border-[#26615B] bg-[#102422] px-2.5 py-2">
                <div className="flex items-center gap-1 text-[11px] font-medium text-[#7CE2D6]">
                  <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>Suppressed</span>
                </div>
                <div className="mt-0.5 font-mono text-[22px] font-semibold leading-tight text-[#A3EFE6]">
                  {formatHa(currentFrame?.suppressed_area_ha ?? 0, 0)}
                </div>
                <div className="text-[10.5px] text-text-muted">
                  {currentFrame?.suppressed_cells ?? 0}{' '}
                  {(currentFrame?.suppressed_cells ?? 0) === 1 ? 'cell' : 'cells'}
                </div>
              </div>

              <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5">
                <div className="text-[10.5px] text-text-muted">Burned</div>
                <div className="font-mono text-[15px] font-semibold text-text-primary">
                  {formatHa(currentFrame?.burned_area_ha ?? 0, 0)}
                </div>
              </div>

              <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5">
                <div className="text-[10.5px] text-text-muted">Total Affected</div>
                <div className="font-mono text-[15px] font-semibold text-text-primary">
                  {formatHa(currentFrame?.affected_area_ha ?? 0, 0)}
                </div>
              </div>
            </div>

            <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 text-[11px]">
              <span className="text-text-muted">Protected-region exposure</span>
              <span
                className="font-mono text-text-muted"
                title="Protected-region vulnerability exposure is unavailable; see Scientific scope and limitations"
                aria-label="Unavailable (not 0)"
              >
                —
              </span>
            </div>

            {scenario?.demonstration_objective && (
              <p
                className="mt-2 border-t border-border-subtle/70 pt-2 text-[11.5px] leading-snug text-text-muted"
                title={engineSimulationId ? `Engine Sim: ${engineSimulationId} · Session: ${sessionId ?? ''}` : undefined}
              >
                {scenario.demonstration_objective}
              </p>
            )}
          </section>
        )}

        {/* Baseline vs Optimised Comparison (derived from live backend runs) */}
        {hasComparison && baselineRun && optimisedRun && compBaselineFrame && compOptimisedFrame && (
          <section className="rounded-xl border border-border-subtle bg-card p-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h2 className="flex items-center gap-1.5 text-[12px] font-semibold text-text-primary">
                <ArrowRightLeft className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
                <span>Baseline vs Optimised</span>
              </h2>
              {compDeltaEnd !== null && (
                <span
                  className={`rounded-md px-1.5 py-0.5 font-mono text-[10.5px] font-semibold tabular-nums ${
                    compDeltaEnd <= 0
                      ? 'bg-[#122923] text-[#7DD9BE]'
                      : 'bg-[#2B2111] text-[#F0C46D]'
                  }`}
                  title="End-of-horizon total affected area difference (Optimised minus Baseline)"
                >
                  {compDeltaEnd > 0 ? '+' : ''}
                  {compDeltaEnd.toFixed(0)} ha end
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              {[
                {
                  run: baselineRun,
                  label: 'Baseline',
                  nowHa: compBaselineFrame.affected_area_ha,
                  endHa: compBaselineEnd?.affected_area_ha,
                  accent: 'border-[#7C5A21] bg-[#241B0E] text-[#F0C46D]',
                },
                {
                  run: optimisedRun,
                  label: 'Optimised',
                  nowHa: compOptimisedFrame.affected_area_ha,
                  endHa: compOptimisedEnd?.affected_area_ha,
                  accent: 'border-[#2E7563] bg-[#102420] text-[#7DD9BE]',
                },
              ].map((item) => {
                const isSelected = activeRun?.run_id === item.run.run_id;
                return (
                  <button
                    key={item.run.run_id}
                    type="button"
                    onClick={() => selectRun(item.run.run_id)}
                    aria-pressed={isSelected}
                    title={`Switch Twin map to: ${item.run.label}`}
                    className={`cursor-pointer rounded-lg border px-2.5 py-2 text-left transition-colors ${
                      isSelected
                        ? item.accent
                        : 'border-border-subtle bg-surface text-text-secondary hover:border-border-strong'
                    }`}
                  >
                    <div className="flex items-center justify-between text-[10.5px] font-medium opacity-90">
                      <span>{item.label}</span>
                      {isSelected && <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />}
                    </div>
                    <div className="mt-0.5 font-mono text-[15px] font-semibold leading-tight text-text-primary tabular-nums">
                      {formatHa(item.nowHa, 0)}
                    </div>
                    {item.endHa !== undefined && (
                      <div className="mt-0.5 font-mono text-[10px] text-text-muted tabular-nums">
                        End: {formatHa(item.endHa, 0)}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </section>
        )}

        {/* Fallback Run Switcher when >1 run but not matching comparison */}
        {!hasComparison && scenario && scenario.runs.length > 1 && (
          <section className="rounded-xl border border-border-subtle bg-card p-3">
            <label
              htmlFor="side-run-select"
              className="mb-1.5 block text-[11px] font-semibold text-text-muted"
            >
              Active Simulation Run
            </label>
            <select
              id="side-run-select"
              value={selectedRunId}
              onChange={(e) => selectRun(e.target.value)}
              className="h-9 w-full cursor-pointer rounded-lg border border-border-strong bg-surface px-2.5 text-[12px] text-text-primary"
            >
              {scenario.runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.label}
                </option>
              ))}
            </select>
          </section>
        )}

        {/* Operational Alerts (promoted above long fleet list when active!) */}
        {activeAlerts.length > 0 && (
          <section className="rounded-xl border border-border-subtle bg-card p-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h2 className="flex items-center gap-1.5 text-[12px] font-semibold text-text-primary">
                <AlertTriangle className="h-3.5 w-3.5 text-[#E6A945]" aria-hidden="true" />
                <span>Events</span>
              </h2>
              <span className="font-mono text-[11px] text-text-dim tabular-nums">
                {activeAlerts.length}
              </span>
            </div>
            <div className="space-y-1.5">
              {activeAlerts.map((a, i) => (
                <div
                  key={i}
                  className={`rounded-lg border px-2.5 py-1.5 text-[11.5px] leading-snug ${
                    a.level === 'warn'
                      ? 'border-[#7C5A21] bg-[#241B0E] text-[#F5C975]'
                      : 'border-border-strong bg-surface text-text-secondary'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 font-medium">
                    <span>{a.title}</span>
                    <span className="text-[10px] opacity-80">{a.tag}</span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-text-secondary">{a.detail}</div>
                  {a.tag === 'Weather Paused' && sessionId && (
                    <button
                      type="button"
                      onClick={() => setWeatherModalOpen(true)}
                      className="mt-2 inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#B87728] bg-[#38250F] px-2.5 py-1 font-mono text-[11px] font-semibold text-[#FAD18A] hover:bg-[#473013]"
                    >
                      <Wind className="h-3 w-3" aria-hidden="true" />
                      <span>Update Weather &amp; Resume</span>
                    </button>
                  )}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Honest Resource Shortfall / Infeasibility Alert */}
        {isHcmapc && hcmapcState?.resource_shortfall.has_shortfall && (
          <ShortfallAlertBanner shortfall={hcmapcState.resource_shortfall} />
        )}

        {/* Compact Fleet Status / HC-MAPC 10-Bucket Ledger + Per-Agent Roster */}
        {isHcmapc && hcmapcState ? (
          <>
            <FleetInventoryLedgerPanel ledger={hcmapcState.fleet_inventory_ledger} compact />
            <HcmapcAgentRosterPanel
              units={hcmapcState.active_units}
              onSelectCell={(c) => setSelectedCell(c)}
              compact
            />
            <OperationalCostsAndPackagePanel
              costs={hcmapcState.operational_costs}
              minFleet={hcmapcState.minimum_feasible_fleet}
              compact
            />
          </>
        ) : (
          <section className="rounded-xl border border-border-subtle bg-card p-3">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h2 className="flex items-center gap-1.5 text-[12px] font-semibold text-text-primary">
              <Truck className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
              <span>Fleet Units</span>
            </h2>
            <span className="text-[11px] text-text-dim tabular-nums">
              {units.length} active
            </span>
          </div>

          {units.length === 0 ? (
            <p className="rounded-lg border border-dashed border-border-subtle bg-surface px-3 py-2 text-[12px] text-text-muted">
              No units dispatched in static terrain view.
            </p>
          ) : (
            <div className="space-y-1.5">
              {units.map((u) => {
                const spec = terrain?.units.find((s) => s.unit_id === u.unit_id);
                const pct =
                  u.total_capacity_units > 0
                    ? Math.round((u.remaining_capacity_units / u.total_capacity_units) * 100)
                    : 0;
                return (
                  <button
                    key={u.unit_id}
                    type="button"
                    onClick={() => setSelectedCell([u.row, u.col])}
                    className="w-full cursor-pointer rounded-lg border border-border-subtle bg-surface px-2.5 py-2 text-left transition-colors hover:border-border-strong"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono text-[12.5px] font-semibold text-text-primary">
                          {u.unit_id}
                        </span>
                        {spec?.partition && (
                          <span className="text-[10.5px] text-text-dim">
                            {spec.partition}
                          </span>
                        )}
                        <span className="rounded border border-border-subtle bg-elevated px-1 py-0.2 text-[9.5px] text-text-dim">
                          {u.is_abstract_legacy === false && u.resource_category
                            ? u.resource_category.replace(/_/g, ' ')
                            : 'Abstract'}
                        </span>
                        {u.personnel_headcount != null && (
                          <span className="text-[10px] text-text-dim">
                            {u.personnel_headcount}p
                          </span>
                        )}
                        {u.water_tank_capacity_litres != null && (
                          <span className="text-[10px] text-text-dim">
                            {Math.round(u.remaining_water_litres ?? u.water_tank_capacity_litres)}L
                          </span>
                        )}
                      </div>
                      <UnitStatusPill status={u.status} />
                    </div>

                    <div className="mt-1.5 flex items-center gap-2 text-[11px] text-text-muted tabular-nums">
                      <div
                        className="h-1.5 flex-1 overflow-hidden rounded-full bg-elevated"
                        role="progressbar"
                        aria-valuenow={pct}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-label={`${u.unit_id} remaining suppression capacity`}
                      >
                        <div
                          className="h-full rounded-full transition-all duration-200"
                          style={{
                            width: `${pct}%`,
                            backgroundColor: pct > 40 ? '#55B7AA' : '#E6A945',
                          }}
                        />
                      </div>
                      <span className="shrink-0 font-mono text-[10.5px] font-medium text-text-secondary">
                        {pct}%
                      </span>
                    </div>

                    <div className="mt-1 flex items-center justify-between font-mono text-[10.5px] text-text-dim tabular-nums">
                      <span>
                        ({u.row}, {u.col}) · {formatMeters(u.accumulated_travel_distance_m)}
                      </span>
                      <span>
                        {u.remaining_cooldown_minutes > 0
                          ? `Cooldown ${Math.round(u.remaining_cooldown_minutes)}m`
                          : `${u.targets_suppressed_count} supp.`}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>
        )}

        {/* On-Demand 8-State Extinction & Logistics Diagnostics */}
        {sessionId && simulationOverlaysEnabled && (
          <section className="rounded-xl border border-border-subtle bg-card">
            <button
              type="button"
              onClick={() => {
                const next = !diagOpen;
                setDiagOpen(next);
                if (next && !extinctionDecision && !diagnosticsLoading) {
                  void fetchDiagnostics();
                }
              }}
              aria-expanded={diagOpen}
              className="flex w-full cursor-pointer items-center justify-between gap-2 px-3 py-2.5 text-left text-[12px] font-semibold text-text-primary hover:bg-elevated/40"
            >
              <span className="flex items-center gap-1.5">
                <Activity className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
                <span>8-State &amp; Logistics</span>
              </span>
              {diagOpen ? (
                <ChevronUp className="h-4 w-4 text-text-muted" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4 text-text-muted" aria-hidden="true" />
              )}
            </button>
            {diagOpen && (
              <div className="space-y-2 border-t border-border-subtle p-3 text-[11.5px]">
                <div className="flex items-center justify-between gap-2">
                  <TerminalStatusBadge
                    status={effectiveTerminalStatus}
                    detail={effectiveTerminalDetail}
                  />
                  <button
                    type="button"
                    disabled={diagnosticsLoading}
                    onClick={() => void fetchDiagnostics()}
                    className="inline-flex cursor-pointer items-center gap-1 rounded border border-border-strong bg-surface px-2 py-0.5 font-mono text-[10.5px] text-text-secondary hover:text-text-primary disabled:opacity-50"
                  >
                    <RefreshCw
                      className={`h-3 w-3 ${diagnosticsLoading ? 'animate-spin' : ''}`}
                      aria-hidden="true"
                    />
                    <span>Refresh</span>
                  </button>
                </div>
                <p className="leading-snug text-text-muted">
                  {effectiveTerminalDetail || terminalMeta.description}
                </p>
                {extinctionDecision && (
                  <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-2 font-mono text-[10.5px] text-text-secondary">
                    <div>
                      Extinction feasible:{' '}
                      <strong className="text-text-primary">
                        {extinctionDecision.extinction_feasible ? 'YES' : 'NO'}
                      </strong>
                    </div>
                    <div className="mt-0.5 text-text-muted">
                      Trigger: {extinctionDecision.replan_trigger.summary}
                    </div>
                  </div>
                )}
                {logisticsSnapshot && (
                  <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-2 font-mono text-[10.5px] text-text-secondary tabular-nums">
                    <div>
                      Depots: {logisticsSnapshot.depots.length} · Water pts:{' '}
                      {logisticsSnapshot.water_access_points.length} · Resources:{' '}
                      {logisticsSnapshot.resources.length}
                    </div>
                  </div>
                )}
                <div className="flex items-center justify-between gap-2 rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 text-[11px]">
                  <span className="text-text-muted">Protected-region exposure</span>
                  <span
                    className="font-mono text-text-muted"
                    title="Protected-region vulnerability exposure is unavailable; see Scientific scope and limitations"
                    aria-label="Unavailable (not 0)"
                  >
                    —
                  </span>
                </div>
              </div>
            )}
          </section>
        )}

        {/* Quick Jump to Containment Plan */}
        {(scenario?.optimization || (isHcmapc && hcmapcState)) && (
          <button
            type="button"
            onClick={() => setActiveView('containment')}
            className="flex cursor-pointer items-center justify-between rounded-xl border border-[#2F6A64] bg-[#112825] px-3.5 py-2.5 text-left transition-colors hover:bg-[#153430]"
          >
            <div>
              <div className="text-[12.5px] font-semibold text-accent-bright">
                View Containment Plan
              </div>
              <div className="text-[11.5px] text-text-muted">
                {scenario?.optimization
                  ? `${scenario.optimization.ranked_candidates.length} ranked dispatch options`
                  : 'HC-MAPC fleet ledger, predictions & costs'}
              </div>
            </div>
            <ChevronRight className="h-4 w-4 shrink-0 text-accent-bright" aria-hidden="true" />
          </button>
        )}

        <div className="mt-auto flex flex-wrap items-center justify-between gap-1 pt-0.5 text-[11px] text-text-dim">
          <span>
            {simulationOverlaysEnabled ? 'Space play · ←/→ step · R reset' : 'Static context'}
          </span>
          <span>Click cell to inspect</span>
        </div>
      </aside>
    </div>
  );
}
