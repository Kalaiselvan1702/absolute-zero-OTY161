import {
  AlertTriangle,
  ArrowRightLeft,
  ChevronRight,
  Flame,
  ShieldCheck,
  Truck,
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
  } = useCommand();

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
        aria-label="Live operational summary and fleet status"
        className="flex w-full shrink-0 flex-col gap-3 border-t border-border-subtle bg-surface p-3 lg:w-[308px] lg:overflow-y-auto lg:border-l lg:border-t-0 xl:w-[328px]"
      >
        {/* Wind compass docked in rail below xl so it never overlaps the map canvas */}
        <div className="xl:hidden">
          <WindCompass />
        </div>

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
            <div className="mb-2 flex items-center justify-between gap-2">
              <h2 className="text-[12px] font-semibold tracking-tight text-text-primary">
                Fire Status
                <span className="ml-1.5 font-mono text-[11px] font-normal text-text-muted tabular-nums">
                  Step {currentStep}
                </span>
              </h2>
              <span
                className={`rounded-md border px-1.5 py-0.5 text-[10px] font-medium ${prov.badgeClasses}`}
                title={`${prov.headline} — ${prov.secondary}. ${prov.explanation}`}
              >
                {prov.compactMobile}
              </span>
            </div>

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
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Compact Fleet Status */}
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

        {/* Quick Jump to Containment Plan */}
        {scenario?.optimization && (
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
                {scenario.optimization.ranked_candidates.length} ranked dispatch options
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
