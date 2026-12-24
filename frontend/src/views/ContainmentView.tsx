import { useState } from 'react';
import {
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Map as MapIcon,
  ShieldAlert,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useCommand } from '../state/CommandContext';
import { formatHa, formatMeters, formatMinutes, formatScenarioName } from '../utils/format';
import { ProvenanceBadge } from '../components/shared/Badges';
import {
  FleetInventoryLedgerPanel,
  HcmapcAgentRosterPanel,
  OperationalCostsAndPackagePanel,
  PolicySwitcherBar,
  ShortfallAlertBanner,
} from '../components/shared/HcmapcOperationalPanels';
import {
  TerminalStatusBadge,
  VerifiedExtinctionBadge,
} from '../components/shared/TerminalStatusBadge';

const LEX_TIERS = [
  {
    idx: 1,
    key: 'asset_exposure',
    name: 'Tier 1 · Asset Exposure',
    note: 'Disabled honestly when protected asset data is unavailable.',
  },
  {
    idx: 2,
    key: 'fire_spread',
    name: 'Tier 2 · Fire Spread',
    note: 'Minimise newly ignited area during rollout (ha).',
  },
  {
    idx: 3,
    key: 'containment',
    name: 'Tier 3 · Containment',
    note: 'Prefer containment within horizon, then shorter containment time (min).',
  },
  {
    idx: 4,
    key: 'residual_active_fire',
    name: 'Tier 4 · Residual Active Fire',
    note: 'Minimise active burning area at rollout end (ha).',
  },
  {
    idx: 5,
    key: 'operational_costs',
    name: 'Tier 5 · Operational Costs',
    note: 'Tie-breakers: capacity consumed, then travel distance (m).',
  },
];

function formatNullMetric(val: number | null | undefined, formatter: (v: number) => string): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return 'N/A';
  return formatter(val);
}

const METRIC_LABELS: Record<string, string> = {
  new_ignited_area_ha: 'New ignited area (ha)',
  containment_time_minutes: 'Containment time (min)',
  non_containment_rate: 'Non-containment rate',
  final_active_burning_area_ha: 'Active burning area (ha)',
  capacity_consumed_units: 'Capacity consumed',
  travel_distance_m: 'Travel distance (m)',
  new_exposed_criticality_sum: 'Asset criticality exposure',
  new_exposed_assets_count: 'Exposed assets count',
};

const RELATION_LABELS: Record<string, string> = {
  DETERMINISTIC_STRICTLY_BETTER: 'Strictly better (deterministic)',
  DETERMINISTIC_STRICTLY_WORSE: 'Strictly worse (deterministic)',
  IDENTICAL_TO_BASELINE: 'Identical to baseline',
  BASELINE_ANCHOR: 'Baseline anchor',
};

const SEARCH_MODE_LABELS: Record<string, string> = {
  EXACT_ENUMERATION: 'Exact enumeration',
};

const CRN_MODE_LABELS: Record<string, string> = {
  DETERMINISTIC_PHYSICS_NO_RNG: 'Deterministic (no RNG)',
};

const SUPPRESSION_REASON_LABELS: Record<string, string> = {
  INFERENCE_NOT_APPLICABLE: 'deterministic run (statistical inference not applicable)',
};

function formatEnumLabel(
  raw: string | null | undefined,
  dict: Record<string, string>,
  fallback: string,
): string {
  const key = raw ?? fallback;
  return dict[key] ?? key.replace(/_/g, ' ').toLowerCase();
}

function formatDecidingFactor(
  tierKey: string | null | undefined,
  metricKey: string | null | undefined,
): { tier: string; metric: string | null } {
  if (!tierKey) return { tier: 'Baseline anchor', metric: null };
  const tier = LEX_TIERS.find((t) => t.key === tierKey);
  const tierShort = tier ? `Tier ${tier.idx}` : tierKey;
  const metricLabel = metricKey ? (METRIC_LABELS[metricKey] ?? metricKey.replace(/_/g, ' ')) : null;
  return { tier: tierShort, metric: metricLabel };
}

export function ContainmentView() {
  const {
    scenario,
    evidence,
    dataMode,
    selectedCandidateId,
    setSelectedCandidateId,
    setPreviewCandidateRoutes,
    setActiveView,
    openScientificScope,
    setShowRoutes,
    setShowPredictedFronts,
    setStep,
    selectScenario,
    executeFullSimulation,
    sessionId,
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
    extinctionDecision,
  } = useCommand();
  const [showTechDetails, setShowTechDetails] = useState(false);

  const opt = scenario?.optimization;
  const isHcmapc = policyMode === 'hcmapc' || policyMode === 'cooperative_predictive';
  const isRealTerrain =
    dataMode === 'MODE_C_REAL_DEMO_SIM' ||
    scenario?.dataset_id === 'real_ooty_public_v1';

  if (!opt && !(isHcmapc && hcmapcState)) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
        <ShieldAlert className="h-10 w-10 text-[#E6A945]" strokeWidth={1.5} aria-hidden="true" />
        <h2 className="mt-3 text-[20px] font-semibold text-text-primary">
          No Containment Plan Available{scenario ? ` for ${formatScenarioName(scenario)}` : ''}
        </h2>
        <p className="mt-2 max-w-lg text-[13.5px] leading-relaxed text-text-muted">
          {scenario
            ? 'Run the full simulation in the timeline bar to generate checkpoint-ranked containment candidates, or switch to HC-MAPC Cooperative Predictive.'
            : 'The static Real Terrain view has no simulation attached. Select a curated scenario to inspect containment recommendations.'}
        </p>
        {dataMode !== 'MODE_B_REAL_CONTEXT' && (
          <div className="mt-4 w-full max-w-md rounded-xl border border-border-subtle bg-card p-3 text-left">
            <div className="mb-1.5 text-[11px] font-semibold text-text-secondary">
              Dispatch Policy
            </div>
            <PolicySwitcherBar
              policyMode={policyMode}
              onSelectPolicy={(m) => void selectPolicyMode(m)}
              useSyntheticReserves={useSyntheticReserves}
              onToggleSyntheticReserves={(v) => void setUseSyntheticReserves(v)}
              syntheticReservesStatus={syntheticReservesStatus}
              isRealTerrain={isRealTerrain}
              disabled={sessionBusy || scenarioLoading}
            />
          </div>
        )}
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2.5">
          {scenario && sessionId && sessionStatus !== 'COMPLETED' && (
            <button
              type="button"
              disabled={sessionBusy}
              onClick={() => void executeFullSimulation()}
              className="cursor-pointer rounded-lg bg-accent px-4 py-2 text-[13px] font-semibold text-[#0A0F15] transition-colors hover:bg-accent-bright disabled:cursor-not-allowed disabled:opacity-50"
            >
              {sessionBusy ? 'Running Simulation…' : 'Run Full Simulation'}
            </button>
          )}
          <button
            type="button"
            onClick={() => void selectScenario('RESOURCE_CONTAINMENT')}
            className="cursor-pointer rounded-lg border border-border-strong bg-card px-4 py-2 text-[13px] font-semibold text-text-primary transition-colors hover:bg-elevated"
          >
            Open Resource-Constrained Containment
          </button>
        </div>
      </div>
    );
  }

  const cands = opt?.ranked_candidates ?? [];
  const winner = cands.find((c) => c.is_official_winner) ?? cands[0];
  const selected = cands.find((c) => c.candidate_id === selectedCandidateId) ?? winner;
  const holdAnchor = cands.find((c) => c.mandatory_anchor_roles.includes('no_new_dispatch'));
  const nearestAnchor = cands.find((c) => c.mandatory_anchor_roles.includes('nearest_feasible'));

  const chartData = cands.map((c) => ({
    id: c.candidate_id,
    name: c.mandatory_anchor_roles.includes('no_new_dispatch')
      ? 'Hold'
      : c.mandatory_anchor_roles.includes('nearest_feasible')
        ? 'Nearest'
        : `#${c.objective_rank}`,
    fullLabel: c.label,
    newIgnitedHa: c.metrics.new_ignited_area_ha,
    travelKm:
      c.metrics.travel_distance_m !== null && Number.isFinite(c.metrics.travel_distance_m)
        ? Number((c.metrics.travel_distance_m / 1000).toFixed(2))
        : null,
    isWinner: c.is_official_winner,
    isSelected: c.candidate_id === selected?.candidate_id,
  }));

  const handlePreviewOnMap = () => {
    if (!opt || !selected) return;
    setSelectedCandidateId(selected.candidate_id);
    setPreviewCandidateRoutes(true);
    setShowRoutes(true);
    setStep(opt.checkpoint_step);
    setActiveView('twin');
  };

  const handleInspectPredictedOnTwin = () => {
    setShowRoutes(true);
    setShowPredictedFronts(true);
    if (hcmapcState) {
      setStep(hcmapcState.current_step);
    }
    setActiveView('twin');
  };

  const deltaVsHold =
    winner?.metrics.new_ignited_area_ha !== null &&
    winner?.metrics.new_ignited_area_ha !== undefined &&
    holdAnchor?.metrics.new_ignited_area_ha !== null &&
    holdAnchor?.metrics.new_ignited_area_ha !== undefined
      ? winner.metrics.new_ignited_area_ha - holdAnchor.metrics.new_ignited_area_ha
      : null;

  const deltaPctVsHold =
    deltaVsHold !== null &&
    holdAnchor?.metrics.new_ignited_area_ha &&
    holdAnchor.metrics.new_ignited_area_ha > 0
      ? (deltaVsHold / holdAnchor.metrics.new_ignited_area_ha) * 100
      : null;

  const chartProvKind = dataMode === 'MODE_C_REAL_DEMO_SIM' ? 'ESTIMATED' : 'SYNTHETIC';
  const effectiveVerifiedStatus =
    hcmapcState?.verified_extinction_status ?? verifiedExtinctionStatus ?? null;
  const effectiveTerminalStatus =
    hcmapcState?.terminal_status ??
    extinctionDecision?.terminal_status ??
    sessionMeta.terminalStatus;
  const safeOpps =
    hcmapcState?.predicted_fire_fronts.interception_opportunities.safe_opportunities ?? [];
  const recAssignments =
    hcmapcState?.predicted_fire_fronts.interception_opportunities.recommended_assignments_by_unit ??
    {};
  const unassignedReasons =
    hcmapcState?.predicted_fire_fronts.interception_opportunities.unassigned_unit_reasons ?? {};

  return (
    <div className="min-h-0 flex-1 overflow-y-auto bg-void p-4 md:p-6">
      <div className="mx-auto max-w-[1360px] space-y-4">
        {/* Clean Header */}
        <header className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-[22px] font-semibold tracking-tight text-text-primary">
                Containment Strategy
              </h2>
              <ProvenanceBadge kind="DERIVED" compact />
              {effectiveVerifiedStatus ? (
                <VerifiedExtinctionBadge
                  status={effectiveVerifiedStatus}
                  detail={extinctionDecision?.terminal_reason_detail ?? sessionMeta.terminalReasonDetail}
                  compact
                />
              ) : (
                effectiveTerminalStatus && (
                  <TerminalStatusBadge
                    status={effectiveTerminalStatus}
                    detail={extinctionDecision?.terminal_reason_detail ?? sessionMeta.terminalReasonDetail}
                    compact
                  />
                )
              )}
            </div>
            <p className="mt-1 text-[13px] text-text-muted">
              {formatScenarioName(scenario, true)}
              {opt
                ? ` · Decision at Step ${opt.checkpoint_step} (${opt.checkpoint_elapsed_minutes} min) · ${opt.rollout_horizon_steps * 10} min rollout`
                : hcmapcState
                  ? ` · Step ${hcmapcState.current_step} (${hcmapcState.elapsed_minutes} min) · Cooperative Predictive HC-MAPC`
                  : ''}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {isHcmapc && hcmapcState && (
              <button
                type="button"
                onClick={handleInspectPredictedOnTwin}
                className="flex cursor-pointer items-center gap-2 rounded-lg border border-accent/60 bg-accent-soft px-3.5 py-2 text-[12.5px] font-semibold text-accent-bright transition-colors hover:bg-accent-soft/80"
              >
                <MapIcon className="h-4 w-4" aria-hidden="true" />
                <span>Overlay Predictions on Twin</span>
              </button>
            )}
            {opt && (
              <button
                type="button"
                onClick={handlePreviewOnMap}
                className="flex cursor-pointer items-center gap-2 rounded-lg bg-accent px-4 py-2 text-[13px] font-semibold text-[#0A0F15] transition-colors hover:bg-accent-bright"
              >
                <MapIcon className="h-4 w-4" aria-hidden="true" />
                <span>Preview Routes on Twin</span>
              </button>
            )}
          </div>
        </header>

        {/* Policy Switcher */}
        <section className="rounded-xl border border-border-subtle bg-card p-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="text-[12px] font-semibold text-text-primary">
              Dispatch Policy &amp; Reserve Configuration
            </div>
            {sessionId && sessionStatus !== 'COMPLETED' && (
              <button
                type="button"
                disabled={sessionBusy}
                onClick={() => void executeFullSimulation()}
                className="cursor-pointer rounded-lg border border-[#856124] bg-[#342815] px-3 py-1 font-mono text-[11px] font-semibold text-[#F2C36B] hover:bg-[#43331B] disabled:opacity-50"
              >
                {sessionBusy ? 'Running…' : 'Run Full Simulation'}
              </button>
            )}
          </div>
          <div className="mt-2">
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
            />
          </div>
        </section>

        {/* Phase 10 HC-MAPC Cooperative Predictive Operational Dashboard */}
        {isHcmapc && hcmapcState && (
          <div className="min-w-0 space-y-4">
            {hcmapcState.resource_shortfall.has_shortfall && (
              <ShortfallAlertBanner shortfall={hcmapcState.resource_shortfall} />
            )}

            {!hcmapcState.incident_detected && (
              <div className="rounded-xl border border-[#7C5A21] bg-[#241B0E] px-4 py-3 text-[12.5px] text-[#F5C975]">
                <strong>Pre-detection causal hold:</strong> Incident has not reached detection step (earliest detection: Step {hcmapcState.earliest_detection_step ?? '—'}). Future ignitions remain hidden under CAUSAL_ONLY discipline.
              </div>
            )}

            <div className="grid gap-4 lg:grid-cols-2">
              <div className="min-w-0">
                <FleetInventoryLedgerPanel ledger={hcmapcState.fleet_inventory_ledger} />
              </div>
              <div className="min-w-0">
                <OperationalCostsAndPackagePanel
                  costs={hcmapcState.operational_costs}
                  minFleet={hcmapcState.minimum_feasible_fleet}
                />
              </div>
            </div>

            <HcmapcAgentRosterPanel
              units={hcmapcState.active_units}
              onSelectCell={() => setActiveView('twin')}
            />

            {/* Predicted Fire Fronts (+30/+60/+90m) & Interception Opportunities */}
            <section className="rounded-xl border border-border-subtle bg-card p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-[15px] font-semibold text-text-primary">
                    Causal Predicted Fire Fronts (+30 / +60 / +90 min) &amp; Safe Interceptions
                  </h3>
                  <p className="text-[12px] text-text-muted">
                    Decision step {hcmapcState.predicted_fire_fronts.decision_step} ({hcmapcState.predicted_fire_fronts.causal_mode}) · Observed burning: {hcmapcState.predicted_fire_fronts.observed_cells.burning_count} cells ({formatHa(hcmapcState.predicted_fire_fronts.observed_cells.affected_area_ha, 1)} affected)
                  </p>
                </div>
                <ProvenanceBadge kind="DERIVED" compact />
              </div>

              {hcmapcState.predicted_fire_fronts.available ? (
                <>
                  <div className="grid gap-3 md:grid-cols-3 tabular-nums">
                    {(['30', '60', '90'] as const).map((hKey) => {
                      const snap = hcmapcState.predicted_fire_fronts.horizons[hKey];
                      return (
                        <div
                          key={hKey}
                          className="rounded-lg border border-border-subtle bg-surface p-3"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-[12px] font-semibold text-[#F2C36B]">
                              +{hKey} min Horizon
                            </span>
                            <span className="font-mono text-[10.5px] text-text-dim">
                              {snap?.available ? `${snap.horizon_steps} steps` : 'Unavailable'}
                            </span>
                          </div>
                          {snap?.available ? (
                            <dl className="mt-2 grid grid-cols-2 gap-1.5 text-[11.5px]">
                              <div>
                                <dt className="text-text-muted">Pred. Affected</dt>
                                <dd className="font-mono font-semibold text-text-primary">
                                  {formatHa(snap.predicted_affected_area_ha, 1)}
                                </dd>
                              </div>
                              <div>
                                <dt className="text-text-muted">Pred. New Ignited</dt>
                                <dd className="font-mono font-semibold text-[#F5B076]">
                                  {formatHa(snap.predicted_new_ignited_area_ha, 1)}
                                </dd>
                              </div>
                              <div>
                                <dt className="text-text-muted">Perimeter Cells</dt>
                                <dd className="font-mono text-text-secondary">
                                  {snap.predicted_perimeter_count}
                                </dd>
                              </div>
                              <div>
                                <dt className="text-text-muted">Spot Risk Cells</dt>
                                <dd className="font-mono text-[#EAB1D4]">
                                  {snap.spot_fire_risk_cells.length}
                                </dd>
                              </div>
                            </dl>
                          ) : (
                            <p className="mt-2 text-[11.5px] text-text-muted">
                              {snap?.unavailable_reason ?? 'Forecast unavailable for this horizon.'}
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {/* Safe Interception Opportunities & Active Tasks */}
                  <div className="grid gap-4 lg:grid-cols-2">
                    <div className="min-w-0 rounded-lg border border-border-subtle bg-surface p-3">
                      <div className="mb-2 flex items-center justify-between">
                        <h4 className="text-[12.5px] font-semibold text-text-primary">
                          Safe Interception Opportunities ({safeOpps.length})
                        </h4>
                        <span className="font-mono text-[10.5px] text-text-dim tabular-nums">
                          {hcmapcState.predicted_fire_fronts.interception_opportunities.rejected_count} unsafe/late rejected
                        </span>
                      </div>
                      {safeOpps.length === 0 ? (
                        <p className="text-[11.5px] text-text-muted">
                          No safe interception windows identified at current step.
                        </p>
                      ) : (
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-[11.5px] tabular-nums">
                            <thead>
                              <tr className="border-b border-border-subtle text-[10px] uppercase text-text-dim">
                                <th className="py-1.5 pr-2">Unit</th>
                                <th className="py-1.5 pr-2">Engage</th>
                                <th className="py-1.5 pr-2">Sector</th>
                                <th className="py-1.5 pr-2 text-right">ETA / Fire Arr.</th>
                                <th className="py-1.5 text-right">Window</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-border-subtle/60">
                              {safeOpps.slice(0, 8).map((opp, idx) => {
                                const isRec =
                                  recAssignments[opp.unit_id]?.engagement_cell[0] ===
                                    opp.engagement_cell[0] &&
                                  recAssignments[opp.unit_id]?.engagement_cell[1] ===
                                    opp.engagement_cell[1];
                                return (
                                  <tr key={`${opp.unit_id}-${idx}`}>
                                    <td className="py-1.5 pr-2 font-mono font-semibold text-text-primary">
                                      {opp.unit_id}
                                      {isRec && (
                                        <span className="ml-1 rounded bg-accent-soft px-1 text-[9.5px] text-accent-bright">
                                          REC
                                        </span>
                                      )}
                                    </td>
                                    <td className="py-1.5 pr-2 font-mono text-text-secondary">
                                      ({opp.engagement_cell[0]},{opp.engagement_cell[1]})
                                    </td>
                                    <td className="py-1.5 pr-2 text-text-muted">
                                      {opp.sector_role ?? '—'}
                                    </td>
                                    <td className="py-1.5 pr-2 text-right font-mono text-text-secondary">
                                      {opp.resource_eta_minutes.toFixed(0)}m /{' '}
                                      {opp.predicted_fire_arrival_minutes.toFixed(0)}m
                                    </td>
                                    <td className="py-1.5 text-right font-mono text-[#7DD9BE]">
                                      +{opp.conservative_intervention_window_minutes.toFixed(0)}m
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                      {Object.keys(unassignedReasons).length > 0 && (
                        <div className="mt-2 border-t border-border-subtle pt-2 text-[10.5px] text-text-muted [overflow-wrap:anywhere]">
                          Unassigned units:{' '}
                          {Object.entries(unassignedReasons)
                            .map(([uid, rsn]) => `${uid} (${String(rsn).replace(/;/g, '; ')})`)
                            .join(', ')}
                        </div>
                      )}
                    </div>

                    <div className="min-w-0 rounded-lg border border-border-subtle bg-surface p-3">
                      <div className="mb-2 flex items-center justify-between">
                        <h4 className="text-[12.5px] font-semibold text-text-primary">
                          Active Sector Tasks ({hcmapcState.active_tasks.length})
                        </h4>
                        <span className="font-mono text-[10.5px] text-text-dim tabular-nums">
                          {hcmapcState.coalition_cells.length} coalition cells
                        </span>
                      </div>
                      {hcmapcState.active_tasks.length === 0 ? (
                        <p className="text-[11.5px] text-text-muted">
                          No open tactical tasks at this step.
                        </p>
                      ) : (
                        <div className="space-y-1.5">
                          {hcmapcState.active_tasks.slice(0, 6).map((t) => (
                            <div
                              key={t.task_id}
                              className="flex flex-wrap items-center justify-between gap-2 rounded border border-border-subtle bg-card px-2.5 py-1.5 text-[11px] tabular-nums"
                            >
                              <div className="min-w-0">
                                <span className="font-mono font-semibold text-text-primary">
                                  {t.task_id}
                                </span>
                                <span className="ml-1.5 rounded bg-elevated px-1 py-0.2 font-mono text-[9.5px] text-accent-bright">
                                  {t.tactic}
                                </span>
                                <span className="ml-1.5 text-text-muted">
                                  ({t.fire_cell[0]},{t.fire_cell[1]}) · {t.sector_type}
                                </span>
                              </div>
                              <div className="font-mono text-[10.5px] text-text-secondary">
                                Effort {t.remaining_effort_units.toFixed(1)}/{t.required_effort_units.toFixed(1)} ·{' '}
                                {Math.round(t.predicted_intensity_kw_per_m)} kW/m
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                <p className="text-[12px] text-text-muted">
                  Predictive fronts unavailable: {hcmapcState.predicted_fire_fronts.reason ?? 'inactive'}.
                </p>
              )}
            </section>
          </div>
        )}

        {/* Lexicographic Candidate Ranking (when optimization payload is present) */}
        {opt && (
          <>

        {/* Recommended Strategy Summary */}
        {winner && (
          <section
            aria-label="Recommended containment strategy"
            className="rounded-xl border border-[#2A6355] bg-[#10221D] p-5"
          >
            <div className="flex flex-wrap items-start justify-between gap-5">
              <div className="max-w-2xl">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-[#7DD9BE] uppercase">
                  <Award className="h-4 w-4" aria-hidden="true" />
                  <span>Top-Ranked Recommendation</span>
                </div>
                <h3 className="mt-1.5 text-[19px] font-semibold text-text-primary">
                  {winner.label}
                </h3>
                <p className="mt-1.5 text-[13px] leading-relaxed text-text-secondary">
                  {winner.deciding_tier_name ? (
                    <>
                      Ranked first by{' '}
                      <strong className="font-medium text-text-primary">
                        {LEX_TIERS.find((t) => t.key === winner.deciding_tier_name)?.name ??
                          winner.deciding_tier_name}
                      </strong>
                      {winner.deciding_metric_name && (
                        <>
                          {' '}
                          ({METRIC_LABELS[winner.deciding_metric_name] ??
                            winner.deciding_metric_name.replace(/_/g, ' ')})
                        </>
                      )}
                      .
                    </>
                  ) : (
                    'Matches the baseline reference anchor.'
                  )}{' '}
                  Candidates are ordered strictly by priority tiers without an arbitrary weighted score.
                </p>

                {winner.assignments.length > 0 && (
                  <div className="mt-3 flex flex-wrap items-center gap-2 text-[12px]">
                    <span className="text-text-muted">Resource allocation:</span>
                    {winner.assignments.map((a) => (
                      <span
                        key={a.unit_id}
                        className="rounded-md border border-[#2E7563] bg-surface px-2 py-0.5 font-mono text-[11.5px] text-[#9BE3CD]"
                      >
                        {a.unit_id}
                        {a.engagement_cell ? ` → (${a.engagement_cell[0]}, ${a.engagement_cell[1]})` : ''}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* Impact KPIs */}
              <div className="grid grid-cols-3 gap-2.5 tabular-nums">
                <div className="rounded-lg border border-border-subtle bg-surface px-3.5 py-2.5 text-right">
                  <div className="text-[11px] text-text-muted">New Ignited</div>
                  <div className="mt-0.5 font-mono text-[19px] font-semibold text-text-primary">
                    {formatNullMetric(winner.metrics.new_ignited_area_ha, (v) => formatHa(v, 1))}
                  </div>
                </div>
                <div className="rounded-lg border border-[#2A6355] bg-surface px-3.5 py-2.5 text-right">
                  <div className="text-[11px] text-text-muted">vs Hold</div>
                  <div className="mt-0.5 font-mono text-[19px] font-semibold text-[#7DD9BE]">
                    {deltaVsHold !== null ? `${deltaVsHold > 0 ? '+' : ''}${deltaVsHold.toFixed(1)} ha` : 'N/A'}
                  </div>
                  {deltaPctVsHold !== null && (
                    <div className="font-mono text-[10px] text-text-muted">
                      {deltaPctVsHold > 0 ? '+' : ''}
                      {deltaPctVsHold.toFixed(1)}%
                    </div>
                  )}
                </div>
                <div className="rounded-lg border border-border-subtle bg-surface px-3.5 py-2.5 text-right">
                  <div className="text-[11px] text-text-muted">Travel</div>
                  <div className="mt-0.5 font-mono text-[19px] font-semibold text-text-primary">
                    {formatNullMetric(winner.metrics.travel_distance_m, formatMeters)}
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* Main 2-column Grid: Ranking Table + Selected Comparison */}
        <div className="grid items-start gap-4 xl:grid-cols-[1.55fr_1fr]">
          {/* Candidate Ranking Table */}
          <section className="min-w-0 rounded-xl border border-border-subtle bg-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border-subtle px-4 py-3">
              <div>
                <h3 className="text-[15px] font-semibold text-text-primary">
                  Candidate Ranking ({cands.length})
                </h3>
                <span className="text-[12px] text-text-muted">
                  Select any row to compare with baselines
                </span>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[660px] text-left text-[12.5px] tabular-nums">
                <thead>
                  <tr className="border-b border-border-subtle bg-surface text-[11px] font-medium uppercase tracking-wider text-text-muted">
                    <th className="px-3.5 py-2.5 whitespace-nowrap">Rank</th>
                    <th className="min-w-[210px] px-3.5 py-2.5">Strategy</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">New Ignited</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Containment</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Capacity</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Travel</th>
                    <th className="px-3.5 py-2.5 whitespace-nowrap">Deciding Factor</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle">
                  {cands.map((c) => {
                    const active = selected?.candidate_id === c.candidate_id;
                    const factor = formatDecidingFactor(
                      c.deciding_tier_name,
                      c.deciding_metric_name,
                    );
                    const unitCount = c.assignments.length;
                    return (
                      <tr
                        key={c.candidate_id}
                        tabIndex={0}
                        aria-selected={active}
                        onClick={() => setSelectedCandidateId(c.candidate_id)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedCandidateId(c.candidate_id);
                          }
                        }}
                        className={`cursor-pointer transition-colors ${
                          active ? 'bg-accent-soft/75' : 'hover:bg-elevated/60'
                        }`}
                      >
                        <td className="px-3.5 py-3 font-mono font-semibold text-text-primary whitespace-nowrap">
                          #{c.objective_rank}
                        </td>
                        <td className="px-3.5 py-3" title={`ID: ${c.candidate_id}`}>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-medium text-text-primary">{c.label}</span>
                            {c.is_official_winner && (
                              <span className="inline-flex items-center gap-1 rounded-md border border-[#2E7563] bg-[#122923] px-1.5 py-0.5 text-[10px] font-semibold text-[#7DD9BE] whitespace-nowrap">
                                Recommended
                              </span>
                            )}
                            {c.is_mandatory_anchor && (
                              <span className="rounded-md border border-[#32658A] bg-[#152838] px-1.5 py-0.5 text-[10px] font-semibold text-[#92CAF0] whitespace-nowrap">
                                Baseline
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 text-[11px] text-text-dim">
                            {unitCount === 0
                              ? 'Hold idle (no new dispatch)'
                              : `${unitCount} ${unitCount === 1 ? 'unit' : 'units'} dispatched`}
                          </div>
                        </td>
                        <td className="px-3.5 py-3 text-right font-mono text-text-primary whitespace-nowrap">
                          {formatNullMetric(c.metrics.new_ignited_area_ha, (v) => formatHa(v, 1))}
                        </td>
                        <td className="px-3.5 py-3 text-right font-mono text-text-secondary whitespace-nowrap">
                          {c.metrics.containment_time_minutes !== null
                            ? formatMinutes(c.metrics.containment_time_minutes)
                            : 'N/A'}
                        </td>
                        <td className="px-3.5 py-3 text-right font-mono text-accent-bright whitespace-nowrap">
                          {formatNullMetric(c.metrics.capacity_consumed_units, (v) => v.toFixed(1))}
                        </td>
                        <td className="px-3.5 py-3 text-right font-mono text-text-secondary whitespace-nowrap">
                          {c.metrics.travel_distance_m !== null
                            ? formatMeters(c.metrics.travel_distance_m)
                            : 'N/A'}
                        </td>
                        <td
                          className="px-3.5 py-3 text-[12px] text-text-secondary"
                          title={
                            c.deciding_tier_name
                              ? `${c.deciding_tier_name}.${c.deciding_metric_name}`
                              : 'Baseline reference anchor'
                          }
                        >
                          {c.deciding_tier_name ? (
                            <div className="leading-tight">
                              <div className="font-medium text-text-primary whitespace-nowrap">
                                {factor.tier}
                              </div>
                              {factor.metric && (
                                <div className="mt-0.5 text-[11px] text-text-muted whitespace-nowrap">
                                  {factor.metric}
                                </div>
                              )}
                            </div>
                          ) : (
                            <span className="text-text-dim whitespace-nowrap">Baseline anchor</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Selected Candidate vs Baselines */}
          {selected && (
            <section className="min-w-0 flex flex-col rounded-xl border border-border-subtle bg-card p-4">
              <div className="mb-3 flex items-start justify-between gap-2">
                <div>
                  <div className="text-[11px] font-medium uppercase tracking-wider text-text-dim">
                    Selected vs Baselines
                  </div>
                  <h3 className="mt-0.5 text-[16px] font-semibold text-text-primary">
                    {selected.label}
                  </h3>
                </div>
                {selected.is_official_winner && (
                  <CheckCircle2 className="h-5 w-5 shrink-0 text-[#4CC0A0]" aria-hidden="true" />
                )}
              </div>

              <div className="grid grid-cols-3 gap-2 tabular-nums">
                <div className="rounded-lg border border-accent/50 bg-surface p-2.5">
                  <div className="text-[11px] text-text-dim">Selected</div>
                  <div className="mt-1 font-mono text-[16px] font-semibold text-text-primary whitespace-nowrap">
                    {formatNullMetric(selected.metrics.new_ignited_area_ha, (v) =>
                      formatHa(v, 1),
                    )}
                  </div>
                  <div className="font-mono text-[10.5px] text-accent-bright">
                    {formatNullMetric(selected.metrics.capacity_consumed_units, (v) =>
                      `${v.toFixed(1)} cap`,
                    )}
                  </div>
                </div>
                <div className="rounded-lg border border-border-subtle bg-surface p-2.5">
                  <div className="text-[11px] text-text-dim">Hold</div>
                  <div className="mt-1 font-mono text-[16px] font-semibold text-[#F0C46D] whitespace-nowrap">
                    {formatNullMetric(holdAnchor?.metrics.new_ignited_area_ha, (v) =>
                      formatHa(v, 1),
                    )}
                  </div>
                  <div className="font-mono text-[10.5px] text-text-muted">
                    {formatNullMetric(holdAnchor?.metrics.capacity_consumed_units, (v) =>
                      `${v.toFixed(1)} cap`,
                    )}
                  </div>
                </div>
                <div className="rounded-lg border border-border-subtle bg-surface p-2.5">
                  <div className="text-[11px] text-text-dim">Nearest</div>
                  <div className="mt-1 font-mono text-[16px] font-semibold text-[#92CAF0] whitespace-nowrap">
                    {formatNullMetric(nearestAnchor?.metrics.new_ignited_area_ha, (v) =>
                      formatHa(v, 1),
                    )}
                  </div>
                  <div className="font-mono text-[10.5px] text-text-muted">
                    {formatNullMetric(nearestAnchor?.metrics.capacity_consumed_units, (v) =>
                      `${v.toFixed(1)} cap`,
                    )}
                  </div>
                </div>
              </div>

              <dl className="mt-3 space-y-2 rounded-lg border border-border-subtle bg-surface px-3 py-2.5 text-[12px]">
                <div className="flex justify-between gap-2">
                  <dt className="text-text-muted">Comparison</dt>
                  <dd className="text-right font-medium text-text-primary">
                    {formatEnumLabel(
                      selected.empirical_relation,
                      RELATION_LABELS,
                      'BASELINE_ANCHOR',
                    )}
                  </dd>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <dt className="text-text-muted">Tier 1 Protected-Region Exposure</dt>
                  <dd className="text-right font-mono tabular-nums">
                    {opt.effective_asset_tier_enabled &&
                    selected.metrics.new_exposed_assets_count !== null &&
                    Number.isFinite(selected.metrics.new_exposed_assets_count) ? (
                      <span className="text-text-primary">
                        {selected.metrics.new_exposed_assets_count.toFixed(0)} assets
                        {selected.metrics.new_exposed_criticality_sum !== null &&
                        Number.isFinite(selected.metrics.new_exposed_criticality_sum)
                          ? ` (${selected.metrics.new_exposed_criticality_sum.toFixed(1)} crit.)`
                          : ''}
                      </span>
                    ) : (
                      <span
                        className="text-text-muted"
                        title="Protected-region vulnerability exposure is unavailable; see Scientific scope and limitations"
                        aria-label="Unavailable (not 0)"
                      >
                        —
                      </span>
                    )}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-text-muted">Active fire at end</dt>
                  <dd className="font-mono text-text-primary tabular-nums">
                    {formatNullMetric(selected.metrics.final_active_burning_area_ha, (v) =>
                      formatHa(v, 1),
                    )}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-text-muted">Travel distance</dt>
                  <dd className="font-mono text-text-primary tabular-nums">
                    {formatNullMetric(selected.metrics.travel_distance_m, formatMeters)}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-text-muted">Assigned units</dt>
                  <dd className="text-right font-mono text-[11.5px] text-text-secondary">
                    {selected.assignments.length === 0
                      ? 'None (hold)'
                      : selected.assignments
                          .map((a) =>
                            a.engagement_cell
                              ? `${a.unit_id}→(${a.engagement_cell[0]},${a.engagement_cell[1]})`
                              : a.unit_id,
                          )
                          .join(', ')}
                  </dd>
                </div>
              </dl>

              {/* Compact Δ vs Baselines comparison bars derived strictly from rollout metrics */}
              {(holdAnchor || nearestAnchor) && (
                <div className="mt-3 space-y-2 rounded-lg border border-border-subtle bg-surface px-3 py-2.5 text-[11.5px] tabular-nums">
                  <div className="text-[10.5px] font-semibold uppercase tracking-wider text-text-dim">
                    New Ignited Delta vs Baselines
                  </div>
                  {[
                    { label: 'vs Hold Idle', anchor: holdAnchor },
                    { label: 'vs Nearest Feasible', anchor: nearestAnchor },
                  ]
                    .filter((x) => x.anchor)
                    .map(({ label, anchor }) => {
                      const sVal = selected.metrics.new_ignited_area_ha;
                      const aVal = anchor?.metrics.new_ignited_area_ha;
                      const delta =
                        sVal !== null && sVal !== undefined && aVal !== null && aVal !== undefined
                          ? sVal - aVal
                          : null;
                      const pct =
                        delta !== null && aVal && aVal > 0 ? (delta / aVal) * 100 : null;
                      const better = delta !== null && delta < -0.01;
                      const worse = delta !== null && delta > 0.01;
                      return (
                        <div key={label} className="flex items-center justify-between gap-2">
                          <span className="text-text-muted">{label}</span>
                          <span
                            className={`font-mono font-semibold ${
                              better
                                ? 'text-[#7DD9BE]'
                                : worse
                                  ? 'text-[#F2A6A2]'
                                  : 'text-text-secondary'
                            }`}
                          >
                            {delta === null
                              ? 'N/A'
                              : `${delta > 0 ? '+' : ''}${delta.toFixed(1)} ha${
                                  pct !== null ? ` (${pct > 0 ? '+' : ''}${pct.toFixed(1)}%)` : ''
                                }`}
                          </span>
                        </div>
                      );
                    })}
                  <div className="border-t border-border-subtle/70 pt-2 text-[11px] leading-snug text-text-dim">
                    {selected.deciding_tier_name
                      ? (() => {
                          const df = formatDecidingFactor(
                            selected.deciding_tier_name,
                            selected.deciding_metric_name,
                          );
                          return `Ranked by ${df.tier}${df.metric ? ` · ${df.metric}` : ''}.`;
                        })()
                      : 'Serves as a mandatory baseline reference anchor.'}
                  </div>
                </div>
              )}

              <div className="mt-3 pt-1">
                <button
                  type="button"
                  onClick={handlePreviewOnMap}
                  className="flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-border-strong bg-elevated px-3 py-2 text-[12.5px] font-medium text-text-primary transition-colors hover:border-accent/60 hover:bg-muted"
                >
                  <MapIcon className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
                  <span>Inspect This Option on Map</span>
                </button>
              </div>
            </section>
          )}
        </div>

        {/* Visual Comparison Charts (separate single-unit axes) */}
        <div className="grid gap-4 lg:grid-cols-2">
          <section className="rounded-xl border border-border-subtle bg-card p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-[15px] font-semibold text-text-primary">
                  New Ignited Area by Strategy (ha)
                </h3>
                <p className="text-[12px] text-text-muted">
                  Lower is better · Rollout from Step {opt.checkpoint_step}
                </p>
              </div>
              <ProvenanceBadge kind={chartProvKind} compact />
            </div>
            <div className="h-[220px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#243342" />
                  <XAxis dataKey="name" tick={{ fill: '#93A4B0', fontSize: 12 }} stroke="#334657" />
                  <YAxis
                    tick={{ fill: '#93A4B0', fontSize: 12 }}
                    stroke="#334657"
                    unit=" ha"
                    width={58}
                  />
                  <Tooltip
                    formatter={(value: unknown) => [`${Number(value).toFixed(1)} ha`, 'New Ignited']}
                    labelFormatter={(_label, payload) => payload?.[0]?.payload?.fullLabel ?? ''}
                    contentStyle={{
                      backgroundColor: '#101822',
                      border: '1px solid #334657',
                      borderRadius: '8px',
                      fontSize: '12px',
                      color: '#EDF2F4',
                    }}
                  />
                  <Bar dataKey="newIgnitedHa" radius={[4, 4, 0, 0]}>
                    {chartData.map((d) => (
                      <Cell
                        key={d.id}
                        fill={d.isWinner ? '#55B7AA' : d.isSelected ? '#F0B44C' : '#EA6A25'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="rounded-xl border border-border-subtle bg-card p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-[15px] font-semibold text-text-primary">
                  Fleet Travel Distance by Strategy (km)
                </h3>
                <p className="text-[12px] text-text-muted">
                  Lower operational effort · Used as tie-breaker
                </p>
              </div>
              <ProvenanceBadge kind={chartProvKind} compact />
            </div>
            <div className="h-[220px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#243342" />
                  <XAxis dataKey="name" tick={{ fill: '#93A4B0', fontSize: 12 }} stroke="#334657" />
                  <YAxis
                    tick={{ fill: '#93A4B0', fontSize: 12 }}
                    stroke="#334657"
                    unit=" km"
                    width={58}
                  />
                  <Tooltip
                    formatter={(value: unknown) => [`${Number(value).toFixed(2)} km`, 'Travel Dist']}
                    labelFormatter={(_label, payload) => payload?.[0]?.payload?.fullLabel ?? ''}
                    contentStyle={{
                      backgroundColor: '#101822',
                      border: '1px solid #334657',
                      borderRadius: '8px',
                      fontSize: '12px',
                      color: '#EDF2F4',
                    }}
                  />
                  <Bar dataKey="travelKm" radius={[4, 4, 0, 0]}>
                    {chartData.map((d) => (
                      <Cell
                        key={d.id}
                        fill={d.isWinner ? '#55B7AA' : d.isSelected ? '#7ABDF0' : '#4A7C9E'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>

        {/* Concise Method Scope Note */}
        <section className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border-subtle bg-card px-4 py-3 text-[12.5px]">
          <p className="min-w-0 flex-1 leading-relaxed text-text-secondary">
            Evaluates bounded first-step dispatch candidates on a deterministic rollout (confirmatory inference:{' '}
            <span className="font-mono text-text-primary">{opt.confirmatory_inference}</span>
            {opt.confirmatory_suppression_reasons.length > 0
              ? ` · ${opt.confirmatory_suppression_reasons
                  .map((r) => formatEnumLabel(r, SUPPRESSION_REASON_LABELS, r))
                  .join(', ')}`
              : ''}
            ).
          </p>
          <button
            type="button"
            onClick={openScientificScope}
            className="shrink-0 cursor-pointer text-[12px] font-medium text-accent-bright hover:underline"
          >
            Scientific Scope &amp; Limitations →
          </button>
        </section>

        {/* Collapsible Technical & Audit Details */}
        <section className="rounded-xl border border-border-subtle bg-card">
          <button
            type="button"
            onClick={() => setShowTechDetails((v) => !v)}
            aria-expanded={showTechDetails}
            className="flex w-full cursor-pointer items-center justify-between gap-2 px-4 py-3 text-left text-[13px] font-semibold text-text-secondary transition-colors hover:text-text-primary"
          >
            <span>Ranking Method, Comparison Contract &amp; Benchmark Details</span>
            {showTechDetails ? (
              <ChevronUp className="h-4 w-4 text-text-muted" aria-hidden="true" />
            ) : (
              <ChevronDown className="h-4 w-4 text-text-muted" aria-hidden="true" />
            )}
          </button>

          {showTechDetails && (
            <div className="space-y-4 border-t border-border-subtle p-4">
              {/* Contract strip */}
              <div className="grid grid-cols-2 gap-2.5 text-[12px] sm:grid-cols-3 lg:grid-cols-6 tabular-nums">
                {[
                  ['Search Mode', formatEnumLabel(opt.search_mode, SEARCH_MODE_LABELS, 'UNKNOWN')],
                  ['CRN Mode', formatEnumLabel(opt.spread_model_crn_mode, CRN_MODE_LABELS, 'UNKNOWN')],
                  ['Moisture Mult.', `×${(scenario?.fuel_moisture_multiplier ?? 1).toFixed(2)}`],
                  ['Batch Status', opt.batch_completeness],
                ].map(([lbl, val]) => (
                  <div key={lbl} className="rounded-lg border border-border-subtle bg-surface px-3 py-2">
                    <div className="text-[11px] text-text-dim">{lbl}</div>
                    <div className="mt-0.5 font-mono text-[12px] font-semibold text-text-primary">
                      {val}
                    </div>
                  </div>
                ))}
                <div className="rounded-lg border border-border-subtle bg-surface px-3 py-2">
                  <div className="text-[11px] text-text-dim">Tier 1 Assets</div>
                  <div className="mt-1">
                    {opt.effective_asset_tier_enabled ? (
                      <span className="font-mono text-[12px] font-semibold text-[#7DD9BE]">
                        EVALUATED
                      </span>
                    ) : (
                      <span
                        className="font-mono text-[12px] font-semibold text-text-muted"
                        aria-label="Unavailable (not 0)"
                      >
                        —
                      </span>
                    )}
                  </div>
                </div>
                <div className="rounded-lg border border-border-subtle bg-surface px-3 py-2">
                  <div className="text-[11px] text-text-dim">Op. Certification</div>
                  <div className="mt-0.5 font-mono text-[12px] font-semibold text-text-primary">
                    FALSE
                  </div>
                </div>
              </div>

              {/* 5-Tier Hierarchy */}
              <div>
                <div className="mb-2 flex items-center justify-between">
                  <h4 className="text-[13px] font-semibold text-text-primary">
                    5-Tier Lexicographic Priority Order
                  </h4>
                  <span className="font-mono text-[11px] text-text-dim">phase7_2_1_lex_v1</span>
                </div>
                <ol className="grid gap-1.5 text-[12px] md:grid-cols-2 lg:grid-cols-5">
                  {LEX_TIERS.map((t) => {
                    const isDisabled =
                      (t.idx === 1 && !opt.effective_asset_tier_enabled) ||
                      (t.idx === 5 && !opt.effective_cost_tier_enabled);
                    const isDeciding = selected?.deciding_tier_name === t.key;
                    return (
                      <li
                        key={t.key}
                        className={`rounded-lg border px-3 py-2 ${
                          isDeciding
                            ? 'border-[#7C5A21] bg-[#241B0E] text-[#F7D794]'
                            : isDisabled
                              ? 'border-border-subtle bg-surface/50 text-text-dim'
                              : 'border-border-subtle bg-surface text-text-secondary'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1 font-semibold">
                          <span>{t.name}</span>
                        </div>
                        <div className="mt-1 text-[11px] text-text-muted">{t.note}</div>
                      </li>
                    );
                  })}
                </ol>
              </div>

              {/* Offline Benchmark Evidence */}
              {evidence?.benchmark_phase_7_2_4 && (
                <div>
                  <h4 className="mb-1 text-[13px] font-semibold text-text-primary">
                    Offline Benchmark Verification ({evidence.benchmark_phase_7_2_4.suite_version})
                  </h4>
                  <p className="mb-2 text-[12px] text-text-muted">
                    {evidence.benchmark_phase_7_2_4.note}
                  </p>
                  <div className="grid grid-cols-2 gap-2 font-mono text-[12px] sm:grid-cols-3 lg:grid-cols-6">
                    {[
                      { label: 'Det. Repeat', val: evidence.benchmark_phase_7_2_4.deterministic_repeat_identical },
                      { label: 'CRN Repeat', val: evidence.benchmark_phase_7_2_4.stochastic_crn_repeat_identical },
                      { label: 'Order Invariant', val: evidence.benchmark_phase_7_2_4.input_order_invariant },
                      { label: 'Trunc. Gate', val: evidence.benchmark_phase_7_2_4.budget_truncated_rejected_default },
                      { label: 'Zero-Fire Gate', val: evidence.benchmark_phase_7_2_4.zero_fire_rejected_default },
                      { label: 'Disjoint R=4', val: evidence.benchmark_phase_7_2_4.disjoint_r4_seed_sets_agree },
                    ].map((g) => (
                      <div
                        key={g.label}
                        className="rounded-lg border border-border-subtle bg-surface px-3 py-2"
                      >
                        <div className="font-sans text-[11px] text-text-muted">{g.label}</div>
                        <div
                          className={`mt-0.5 font-semibold ${
                            g.val === true
                              ? 'text-[#7DD9BE]'
                              : g.val === false
                                ? 'text-[#F0C46D]'
                                : 'text-text-dim'
                          }`}
                        >
                          {g.val === null || g.val === undefined ? 'N/A' : g.val ? 'TRUE' : 'FALSE'}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
          </>
        )}
      </div>
    </div>
  );
}
