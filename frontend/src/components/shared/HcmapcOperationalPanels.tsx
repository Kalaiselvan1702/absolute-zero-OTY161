import { AlertTriangle, CheckCircle2, Droplets, Layers, Package, ShieldAlert, Truck } from 'lucide-react';
import type {
  HcmapcActiveUnit,
  HcmapcFleetInventoryLedger,
  HcmapcMinimumFeasibleFleet,
  HcmapcOperationalCosts,
  HcmapcResourceShortfall,
  PolicyMode,
  SyntheticReservesStatus,
} from '../../types/fireline';
import { formatMeters } from '../../utils/format';
import { UnitStatusPill } from './Badges';

const POLICY_OPTIONS: Array<{ id: PolicyMode; label: string; shortLabel: string; tip: string }> = [
  {
    id: 'rolling_horizon',
    label: 'Rolling Horizon',
    shortLabel: 'Rolling H.',
    tip: 'Phase 7.3 rolling-horizon lexicographic replanning',
  },
  {
    id: 'adaptive_multi_agent',
    label: 'Adaptive Multi-Agent',
    shortLabel: 'Adaptive',
    tip: 'Event-triggered adaptive multi-agent coordinator',
  },
  {
    id: 'hcmapc',
    label: 'HC-MAPC (Cooperative Predictive)',
    shortLabel: 'HC-MAPC',
    tip: 'Phase 10 Hierarchical Cooperative Multi-Agent Predictive Control with dynamic fleet & reserve logistics',
  },
];

function fmtOptNum(val: number | null | undefined, formatter: (n: number) => string): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return formatter(val);
}

export function PolicySwitcherBar({
  policyMode,
  onSelectPolicy,
  useSyntheticReserves,
  onToggleSyntheticReserves,
  syntheticReservesStatus,
  isRealTerrain,
  disabled,
  compact = false,
}: {
  policyMode: PolicyMode;
  onSelectPolicy: (mode: PolicyMode) => void;
  useSyntheticReserves: boolean;
  onToggleSyntheticReserves: (enabled: boolean) => void;
  syntheticReservesStatus?: SyntheticReservesStatus | string | null;
  isRealTerrain: boolean;
  disabled?: boolean;
  compact?: boolean;
}) {
  const effectivePolicy: PolicyMode =
    policyMode === 'cooperative_predictive' ? 'hcmapc' : policyMode;

  return (
    <div className="space-y-2">
      <div
        role="group"
        aria-label="Containment dispatch policy"
        className="flex flex-wrap items-center gap-1 rounded-lg border border-border-subtle bg-surface p-0.5 text-[11px]"
      >
        {POLICY_OPTIONS.map((opt) => {
          const active = effectivePolicy === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              disabled={disabled}
              title={opt.tip}
              onClick={() => onSelectPolicy(opt.id)}
              aria-pressed={active}
              className={`flex-1 cursor-pointer rounded-md px-2 py-1 text-center font-medium whitespace-nowrap transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                active
                  ? opt.id === 'hcmapc'
                    ? 'bg-accent-soft text-accent-bright ring-1 ring-accent/60'
                    : 'bg-elevated text-text-primary ring-1 ring-border-strong'
                  : 'text-text-muted hover:text-text-primary'
              }`}
            >
              {compact ? opt.shortLabel : opt.label}
            </button>
          );
        })}
      </div>

      {effectivePolicy === 'hcmapc' && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 text-[11px]">
          <div className="min-w-0">
            <span className="font-medium text-text-secondary">Synthetic Reserves</span>
            {isRealTerrain ? (
              <span className="ml-1.5 font-mono text-[10px] text-[#F2A6A2]">
                UNAVAILABLE (Real Ooty)
              </span>
            ) : (
              syntheticReservesStatus && (
                <span className="ml-1.5 font-mono text-[10px] text-text-dim">
                  {syntheticReservesStatus}
                </span>
              )
            )}
          </div>
          <button
            type="button"
            disabled={disabled || isRealTerrain}
            onClick={() => onToggleSyntheticReserves(!useSyntheticReserves)}
            aria-pressed={!isRealTerrain && useSyntheticReserves}
            title={
              isRealTerrain
                ? 'Disabled on Real Ooty: zero synthetic stations, roads, or water sources are fabricated.'
                : 'Toggle synthetic staging depot reserves (uncalibrated)'
            }
            className={`cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10.5px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-55 ${
              isRealTerrain
                ? 'border-border-subtle bg-elevated text-text-muted'
                : useSyntheticReserves
                  ? 'border-[#2E7563] bg-[#122923] text-[#7DD9BE]'
                  : 'border-border-strong bg-card text-text-muted hover:text-text-primary'
            }`}
          >
            {isRealTerrain ? 'UNAVAILABLE' : useSyntheticReserves ? 'ENABLED' : 'DISABLED'}
          </button>
        </div>
      )}
    </div>
  );
}

export function ShortfallAlertBanner({
  shortfall,
}: {
  shortfall: HcmapcResourceShortfall;
}) {
  if (!shortfall.has_shortfall) return null;

  return (
    <div
      role="alert"
      className="rounded-xl border border-[#8A3531] bg-[#2B1514] p-3 text-[12px] text-[#F7C7C3]"
    >
      <div className="flex items-start gap-2">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#DF4E46]" aria-hidden="true" />
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-[#FBE0DD]">
              Resource Shortfall / Infeasibility Detected
            </span>
            <span className="font-mono text-[10.5px] text-[#F2A6A2] tabular-nums">
              {shortfall.unfulfilled_external_requests} unfulfilled req · {shortfall.unclaimed_tasks_count} unclaimed tasks
            </span>
          </div>
          {shortfall.refusal_reason && (
            <p className="text-[11.5px] leading-snug text-[#F4B8B4]">
              {shortfall.refusal_reason}
            </p>
          )}
          {shortfall.shortfall_reports.length > 0 && (
            <ul className="space-y-1 pt-1 font-mono text-[10.5px] text-[#F2A6A2]">
              {shortfall.shortfall_reports.slice(0, 3).map((rep) => (
                <li
                  key={rep.request_id}
                  className="rounded border border-[#8A3531]/60 bg-[#1F0F0E] px-2 py-1"
                >
                  [{rep.request_id}] Step {rep.requested_step} · Shortfall {rep.shortfall}/
                  {rep.requested_count} ({rep.missing_category}) — {rep.infeasible_reason}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}

export function FleetInventoryLedgerPanel({
  ledger,
  compact = false,
}: {
  ledger: HcmapcFleetInventoryLedger;
  compact?: boolean;
}) {
  const buckets: Array<{ label: string; value: number; tone?: string }> = [
    { label: 'Total', value: ledger.total_configured, tone: 'text-text-primary' },
    { label: 'Initial', value: ledger.initial_active, tone: 'text-[#7DD9BE]' },
    { label: 'Reserves', value: ledger.deployable_reserves, tone: 'text-[#94CFE9]' },
    { label: 'Mobilising', value: ledger.mobilising, tone: 'text-[#F2C36B]' },
    { label: 'Travelling', value: ledger.travelling, tone: 'text-[#7ABDF0]' },
    { label: 'Committed', value: ledger.committed, tone: 'text-[#7CE2D6]' },
    { label: 'Resting', value: ledger.fatigued_resting, tone: 'text-[#F5C975]' },
    { label: 'Refilling', value: ledger.refilling_maintenance, tone: 'text-[#8AC8EE]' },
    { label: 'Unavail.', value: ledger.unavailable, tone: 'text-text-muted' },
    {
      label: 'Shortfall',
      value: ledger.unfulfilled_external_requests,
      tone: ledger.unfulfilled_external_requests > 0 ? 'text-[#F2A6A2]' : 'text-text-muted',
    },
  ];

  return (
    <section className="rounded-xl border border-border-subtle bg-card p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <h3 className="flex items-center gap-1.5 text-[12px] font-semibold text-text-primary">
          <Layers className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
          <span>10-Bucket Fleet Inventory Ledger</span>
        </h3>
        <span className="font-mono text-[10.5px] text-text-dim tabular-nums">
          {ledger.total_configured} configured
        </span>
      </div>
      <dl
        className={`grid gap-1.5 tabular-nums ${
          compact ? 'grid-cols-2 sm:grid-cols-5 lg:grid-cols-2' : 'grid-cols-2 sm:grid-cols-5'
        }`}
      >
        {buckets.map((b) => (
          <div
            key={b.label}
            className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5"
          >
            <dt className="text-[10px] text-text-muted">{b.label}</dt>
            <dd className={`mt-0.5 font-mono text-[14px] font-semibold ${b.tone ?? 'text-text-primary'}`}>
              {Number.isFinite(b.value) ? b.value : '—'}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

export function HcmapcAgentRosterPanel({
  units,
  onSelectCell,
  compact = false,
}: {
  units: HcmapcActiveUnit[];
  onSelectCell?: (cell: [number, number]) => void;
  compact?: boolean;
}) {
  return (
    <section className="rounded-xl border border-border-subtle bg-card p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <h3 className="flex items-center gap-1.5 text-[12px] font-semibold text-text-primary">
          <Truck className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
          <span>Per-Agent Operational Roster</span>
        </h3>
        <span className="font-mono text-[10.5px] text-text-dim tabular-nums">
          {units.length} units
        </span>
      </div>

      {units.length === 0 ? (
        <p className="rounded-lg border border-dashed border-border-subtle bg-surface px-3 py-2 text-[11.5px] text-text-muted">
          No active or mobilising units recorded at this step.
        </p>
      ) : compact ? (
        <div className="space-y-1.5">
          {units.map((u) => {
            const fatiguePct =
              u.fatigue_fraction !== null && Number.isFinite(u.fatigue_fraction)
                ? `${Math.round(u.fatigue_fraction * 100)}%`
                : '—';
            const waterTxt =
              u.water_remaining_litres !== null &&
              Number.isFinite(u.water_remaining_litres) &&
              u.water_capacity_litres !== null &&
              Number.isFinite(u.water_capacity_litres)
                ? `${Math.round(u.water_remaining_litres)}/${Math.round(u.water_capacity_litres)}L`
                : '—';
            const arrivalTxt =
              u.actual_arrival_step !== null
                ? `Arr S${u.actual_arrival_step}`
                : u.eta_step !== null
                  ? `ETA S${u.eta_step}`
                  : '—';
            return (
              <button
                key={u.unit_id}
                type="button"
                onClick={() => onSelectCell?.([u.row, u.col])}
                className="w-full cursor-pointer rounded-lg border border-border-subtle bg-surface px-2.5 py-2 text-left transition-colors hover:border-border-strong"
              >
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                    <span className="font-mono text-[12px] font-semibold text-text-primary">
                      {u.unit_id}
                    </span>
                    <span className="rounded bg-elevated px-1 py-0.2 font-mono text-[9.5px] text-text-secondary">
                      {u.current_tactic}
                    </span>
                    {u.is_reserve_mobilised && (
                      <span className="rounded border border-[#7C5A21] bg-[#241B0E] px-1 py-0.2 font-mono text-[9.5px] text-[#F2C36B]">
                        RESERVE
                      </span>
                    )}
                    {u.is_coalition_member && (
                      <span className="rounded border border-[#2E7563] bg-[#122923] px-1 py-0.2 font-mono text-[9.5px] text-[#7DD9BE]">
                        COALITION
                      </span>
                    )}
                  </div>
                  <UnitStatusPill status={u.status} />
                </div>

                <div className="mt-1 flex flex-wrap items-center justify-between gap-1 text-[10.5px] text-text-muted">
                  <span className="truncate">
                    {u.category.replace(/_/g, ' ')}
                    {u.apparatus_type ? ` · ${u.apparatus_type}` : ''}
                  </span>
                  <span className="font-mono text-text-secondary tabular-nums">{arrivalTxt}</span>
                </div>

                <div className="mt-1 flex flex-wrap items-center justify-between gap-1.5 font-mono text-[10.5px] text-text-dim tabular-nums">
                  <span>
                    ({u.row},{u.col})
                    {u.destination ? ` → (${u.destination[0]},${u.destination[1]})` : ''}
                  </span>
                  <span>
                    Fatigue {fatiguePct} · H₂O {waterTxt}
                  </span>
                </div>

                {(u.task_id || u.refill_state.is_refilling) && (
                  <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[10px] text-text-secondary tabular-nums">
                    <span className="truncate">
                      {u.task_id ? `Task ${u.task_id}` : 'No task'}
                    </span>
                    {u.refill_state.is_refilling && (
                      <span className="inline-flex items-center gap-1 text-[#8AC8EE]">
                        <Droplets className="h-3 w-3" aria-hidden="true" />
                        Refill {Math.round(u.refill_state.refill_remaining_minutes)}m
                      </span>
                    )}
                  </div>
                )}
              </button>
            );
          })}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] text-left text-[12px] tabular-nums">
            <thead>
              <tr className="border-b border-border-subtle bg-surface text-[10.5px] font-medium uppercase tracking-wider text-text-muted">
                <th className="px-3 py-2">Unit</th>
                <th className="px-3 py-2">Category</th>
                <th className="px-3 py-2">State &amp; Tactic</th>
                <th className="px-3 py-2">Loc → Dest</th>
                <th className="px-3 py-2">ETA / Arrival</th>
                <th className="px-3 py-2 text-right">Fatigue</th>
                <th className="px-3 py-2 text-right">Water (L)</th>
                <th className="px-3 py-2">Task</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle">
              {units.map((u) => {
                const fatiguePct =
                  u.fatigue_fraction !== null && Number.isFinite(u.fatigue_fraction)
                    ? `${Math.round(u.fatigue_fraction * 100)}%`
                    : '—';
                const waterTxt =
                  u.water_remaining_litres !== null &&
                  Number.isFinite(u.water_remaining_litres) &&
                  u.water_capacity_litres !== null &&
                  Number.isFinite(u.water_capacity_litres)
                    ? `${Math.round(u.water_remaining_litres)} / ${Math.round(u.water_capacity_litres)}`
                    : '—';
                return (
                  <tr key={u.unit_id} className="hover:bg-elevated/40">
                    <td className="px-3 py-2 font-mono font-semibold text-text-primary whitespace-nowrap">
                      <div className="flex items-center gap-1.5">
                        <span>{u.unit_id}</span>
                        {u.is_reserve_mobilised && (
                          <span className="rounded border border-[#7C5A21] bg-[#241B0E] px-1 py-0.2 text-[9.5px] text-[#F2C36B]">
                            RES
                          </span>
                        )}
                        {u.is_coalition_member && (
                          <span className="rounded border border-[#2E7563] bg-[#122923] px-1 py-0.2 text-[9.5px] text-[#7DD9BE]">
                            COAL
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2 text-text-secondary">
                      <div>{u.category.replace(/_/g, ' ')}</div>
                      {u.apparatus_type && (
                        <div className="text-[10.5px] text-text-dim">{u.apparatus_type}</div>
                      )}
                    </td>
                    <td className="px-3 py-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <UnitStatusPill status={u.status} />
                        <span className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[10.5px] text-text-secondary">
                          {u.current_tactic}
                        </span>
                      </div>
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-text-secondary whitespace-nowrap">
                      ({u.row},{u.col})
                      {u.destination ? ` → (${u.destination[0]},${u.destination[1]})` : ''}
                      {u.distance_remaining_m !== null && u.distance_remaining_m > 0
                        ? ` · ${formatMeters(u.distance_remaining_m)}`
                        : ''}
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-text-secondary whitespace-nowrap">
                      <span>{u.eta_step !== null ? `ETA S${u.eta_step}` : 'ETA —'}</span>
                      <span className="mx-1 text-text-dim">/</span>
                      <span className="text-text-primary">
                        {u.actual_arrival_step !== null ? `Arr S${u.actual_arrival_step}` : '—'}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-text-secondary">
                      {fatiguePct}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-text-secondary whitespace-nowrap">
                      {waterTxt}
                      {u.refill_state.is_refilling && (
                        <div className="text-[10px] text-[#8AC8EE]">
                          Refill {Math.round(u.refill_state.refill_remaining_minutes)}m
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-text-muted">
                      {u.task_id ?? '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function OperationalCostsAndPackagePanel({
  costs,
  minFleet,
  compact = false,
}: {
  costs: HcmapcOperationalCosts;
  minFleet: HcmapcMinimumFeasibleFleet | null;
  compact?: boolean;
}) {
  return (
    <section className="rounded-xl border border-border-subtle bg-card p-3 space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="flex items-center gap-1.5 text-[12px] font-semibold text-text-primary">
          <Package className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
          <span>Operational Costs &amp; Package</span>
        </h3>
        <span className="font-mono text-[12px] font-semibold text-text-primary tabular-nums">
          Total {fmtOptNum(costs.total_estimated_cost, (n) => n.toFixed(1))}
        </span>
      </div>

      <dl
        className={`grid gap-1.5 text-[11px] tabular-nums ${
          compact ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-5'
        }`}
      >
        <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5">
          <dt className="text-[10px] text-text-muted">Personnel-h</dt>
          <dd className="mt-0.5 font-mono font-semibold text-text-primary">
            {fmtOptNum(costs.personnel_hours, (n) => `${n.toFixed(2)} h`)}
          </dd>
        </div>
        <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5">
          <dt className="text-[10px] text-text-muted">Apparatus-h</dt>
          <dd className="mt-0.5 font-mono font-semibold text-text-primary">
            {fmtOptNum(costs.apparatus_hours, (n) => `${n.toFixed(2)} h`)}
          </dd>
        </div>
        <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5">
          <dt className="text-[10px] text-text-muted">Water Used / Refill</dt>
          <dd className="mt-0.5 font-mono font-semibold text-[#8AC8EE]">
            {fmtOptNum(costs.water_consumed_litres, (n) => `${Math.round(n)}L`)} /{' '}
            {fmtOptNum(costs.water_replenished_litres, (n) => `${Math.round(n)}L`)}
          </dd>
        </div>
        <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5">
          <dt className="text-[10px] text-text-muted">Travel</dt>
          <dd className="mt-0.5 font-mono font-semibold text-text-primary">
            {formatMeters(costs.travel_distance_m)}
          </dd>
        </div>
        <div
          className={`rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 ${
            compact ? 'col-span-2' : ''
          }`}
        >
          <dt className="text-[10px] text-text-muted">Total Est. Cost</dt>
          <dd className="mt-0.5 font-mono font-semibold text-accent-bright">
            {fmtOptNum(costs.total_estimated_cost, (n) => n.toFixed(2))}
          </dd>
        </div>
      </dl>

      {minFleet ? (
        <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-2 text-[11px] space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-medium text-text-primary">
              {minFleet.feasible ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-[#4CC0A0]" aria-hidden="true" />
              ) : (
                <AlertTriangle className="h-3.5 w-3.5 text-[#F0C46D]" aria-hidden="true" />
              )}
              <span>
                Min. Feasible Package:{' '}
                <strong className="font-mono">
                  {minFleet.selected_package_id ?? 'None verified feasible'}
                </strong>
              </span>
            </span>
            <span className="font-mono text-[10px] text-text-muted tabular-nums">
              {minFleet.evaluated_packages.length} evaluated
            </span>
          </div>
          {minFleet.evaluated_packages.length > 0 && (
            <div className="flex flex-wrap gap-1.5 font-mono text-[10px] text-text-secondary">
              {minFleet.evaluated_packages.map((pkg) => (
                <span
                  key={pkg.package_id}
                  className="rounded border border-border-subtle bg-card px-1.5 py-0.5"
                >
                  {pkg.package_id}: {pkg.initial_units_count}+{pkg.reserves_mobilised_count} res ·{' '}
                  {pkg.verified_status} · cost {pkg.total_estimated_cost.toFixed(1)}
                </span>
              ))}
            </div>
          )}
          <p className="text-[10.5px] leading-snug text-text-dim">
            Evaluated alternatives only ({minFleet.optimality_scope.replace(/_/g, ' ').toLowerCase()}) — does not claim global optimality.
          </p>
        </div>
      ) : (
        <div className="rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 text-[11px] text-text-muted">
          Minimum feasible fleet package summary populates upon run completion (`—` while active).
        </div>
      )}
    </section>
  );
}
