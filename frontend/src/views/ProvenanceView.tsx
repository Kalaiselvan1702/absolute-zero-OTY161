import { useEffect, useState, type ReactNode } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Database,
  EyeOff,
  Globe2,
  Info,
  Layers,
  ShieldCheck,
  ShieldOff,
} from 'lucide-react';
import { useCommand } from '../state/CommandContext';
import type { ComplianceStatus, LayerProvenanceRow, ProvenanceKind } from '../types/fireline';
import { formatScenarioName, getProvenanceSummary } from '../utils/format';
import { ProvenanceBadge } from '../components/shared/Badges';
import { ScientificScopeExplorer } from '../components/shared/ScientificDisclosure';

const STATUS_STYLE: Record<ComplianceStatus, string> = {
  IMPLEMENTED: 'border-[#2E7563] bg-[#122923] text-[#7DD9BE]',
  'PARTIALLY IMPLEMENTED': 'border-[#7C5A21] bg-[#2B2111] text-[#F0C46D]',
  'NOT IMPLEMENTED': 'border-border-strong bg-elevated text-text-secondary',
  'NOT AVAILABLE / BLOCKED': 'border-[#8A3531] bg-[#2B1514] text-[#F2A6A2]',
};

const PROVENANCE_CLASSES: Array<{ kind: ProvenanceKind; desc: string }> = [
  { kind: 'MEASURED', desc: 'Direct physical raster or instrument measurement (e.g., Copernicus DEM).' },
  { kind: 'OBSERVED', desc: 'Time-stamped sensor observation packet (BLACKOUT replay contract).' },
  { kind: 'DERIVED', desc: 'Computed deterministically from input layers (slope, masks, rankings).' },
  { kind: 'ESTIMATED', desc: 'Modelled proxy where local ground truth is absent (fuel, moisture, weather).' },
  { kind: 'SYNTHETIC', desc: 'Benchmark generator input — not observed Ooty wildfire truth.' },
  { kind: 'EVALUATION_ONLY', desc: 'Held-out truth (CAL01) strictly excluded from runtime inference.' },
  { kind: 'UNAVAILABLE', desc: 'Authoritative input or protected-region exposure is absent offline (never coerced to 0).' },
  { kind: 'UNKNOWN', desc: 'Missing, unverified, or not-yet-exported provenance.' },
];

function AuditAccordion({
  id,
  title,
  subtitle,
  badge,
  icon,
  open,
  onToggle,
  children,
}: {
  id: string;
  title: string;
  subtitle: string;
  badge?: ReactNode;
  icon: ReactNode;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  return (
    <section className="overflow-hidden rounded-xl border border-border-subtle bg-card">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        aria-controls={`audit-panel-${id}`}
        className="flex w-full cursor-pointer items-center justify-between gap-3 px-4 py-3.5 text-left transition-colors hover:bg-elevated/40"
      >
        <div className="flex min-w-0 items-center gap-3">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-border-subtle bg-surface">
            {icon}
          </span>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[14px] font-semibold text-text-primary">{title}</span>
              {badge}
            </div>
            <p className="truncate text-[12px] text-text-muted">{subtitle}</p>
          </div>
        </div>
        {open ? (
          <ChevronUp className="h-4 w-4 shrink-0 text-text-muted" aria-hidden="true" />
        ) : (
          <ChevronDown className="h-4 w-4 shrink-0 text-text-muted" aria-hidden="true" />
        )}
      </button>
      {open && (
        <div id={`audit-panel-${id}`} className="border-t border-border-subtle bg-surface/40 p-4">
          {children}
        </div>
      )}
    </section>
  );
}

function isUnavailableProvenanceRow(row: LayerProvenanceRow): boolean {
  return (
    row.kind === 'UNAVAILABLE' ||
    row.provenance === 'UNAVAILABLE' ||
    row.coverage_status === 'UNAVAILABLE'
  );
}

export function ProvenanceView() {
  const { terrain, manifest, evidence, scenario, dataMode, provenanceFocusNonce } = useCommand();
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (provenanceFocusNonce <= 0) return;
    const raf = window.requestAnimationFrame(() => {
      const el = document.getElementById('scientific-scope-limitations');
      if (!el) return;
      const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      el.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'start' });
      el.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(raf);
  }, [provenanceFocusNonce]);

  if (!terrain || !manifest) return null;

  const toggle = (key: string) =>
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));

  const jumpToAuditSection = (sectionKey: 'missing-features' | 'non-claims') => {
    setOpenSections((prev) => ({ ...prev, [sectionKey]: true }));
    window.requestAnimationFrame(() => {
      const el = document.getElementById(`audit-section-${sectionKey}`);
      if (!el) return;
      const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      el.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'start' });
    });
  };

  const prov = getProvenanceSummary(dataMode);
  const errorCount = terrain.validation_findings.filter((f) => f.severity === 'ERROR').length;
  const warningCount = terrain.validation_findings.filter((f) => f.severity === 'WARNING').length;
  const infoCount = terrain.validation_findings.filter((f) => f.severity === 'INFO').length;
  const missingFeatureEntries = Object.entries(terrain.risk_missing_features);

  const coverageValues = terrain.layer_provenance
    .filter((r) => !isUnavailableProvenanceRow(r))
    .map((r) => r.coverage_pct)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const avgCoverage =
    coverageValues.length > 0
      ? coverageValues.reduce((a, b) => a + b, 0) / coverageValues.length
      : null;
  const fullCoverageCount = coverageValues.filter((v) => v >= 99.9).length;

  const topWarnings = terrain.validation_findings
    .filter((f) => f.severity === 'ERROR' || f.severity === 'WARNING')
    .slice(0, 3);

  const isRealTerrain = dataMode !== 'MODE_A_SYNTHETIC';
  const implementedCount =
    evidence?.mission01_compliance_matrix.filter((r) => r.status === 'IMPLEMENTED').length ?? 0;
  const totalMatrix = evidence?.mission01_compliance_matrix.length ?? 0;

  return (
    <div className="min-h-0 flex-1 overflow-y-auto bg-void p-4 md:p-6">
      <div className="mx-auto max-w-[1280px] space-y-5">
        {/* Clean Overview Header */}
        <header className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="text-[22px] font-semibold tracking-tight text-text-primary">
                Data &amp; Provenance
              </h2>
              <span
                className={`rounded-md border px-2 py-0.5 text-[11px] font-semibold ${prov.badgeClasses}`}
              >
                {prov.shortLabel}
              </span>
            </div>
            <p className="mt-1 max-w-2xl text-[13px] text-text-muted">
              Summary of source data reliability, coverage, and material limitations for the active
              workspace. Expand any audit section below for full verification evidence.
            </p>
          </div>
          <span className="rounded-md border border-border-subtle bg-surface px-2.5 py-1 font-mono text-[11px] text-text-dim">
            fireline v{manifest.fireline_version}
          </span>
        </header>

        {/* DEFAULT DATA OVERVIEW — Clean, Scannable Summary Cards */}
        <section
          aria-label="Data provenance overview"
          className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-6"
        >
          {/* 1. Selected Scenario Provenance */}
          <div className="rounded-xl border border-border-subtle bg-card p-4 lg:col-span-2">
            <div className="mb-1.5 flex items-center gap-2 text-[11.5px] font-medium text-text-muted">
              <Database className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
              <span>Selected Scenario Provenance</span>
            </div>
            <div className="text-[15px] font-semibold text-text-primary">
              {scenario ? formatScenarioName(scenario) : 'Real Ooty Terrain (Static)'}
            </div>
            <div className="mt-1 text-[12px] font-medium text-text-secondary">
              {prov.headline} · {prov.secondary}
            </div>
            <p className="mt-1.5 text-[12px] leading-snug text-text-muted">
              {prov.explanation}
            </p>
          </div>

          {/* 2. Terrain Source */}
          <div className="rounded-xl border border-border-subtle bg-card p-4 lg:col-span-2">
            <div className="mb-1.5 flex items-center gap-2 text-[11.5px] font-medium text-text-muted">
              <Globe2 className="h-3.5 w-3.5 text-[#7DD9BE]" aria-hidden="true" />
              <span>Terrain Source</span>
            </div>
            <div className="text-[15px] font-semibold text-text-primary">
              {isRealTerrain ? 'Copernicus DEM & ESA WorldCover' : 'Synthetic Development Grid'}
            </div>
            <div className="mt-1 text-[12px] text-text-secondary">
              {isRealTerrain
                ? 'Measured elevation (30 m) & 2021 land-cover masks (10 m) resampled to 100 m.'
                : 'Generated 64×64 benchmark terrain (not observed Ooty geography).'}
            </div>
            {terrain.dataset_identity && (
              <div className="mt-2 font-mono text-[10.5px] text-text-dim tabular-nums">
                ID: {terrain.dataset_identity.dataset_id} · Mask {terrain.dataset_identity.burnable_mask_sha256.slice(0, 10)}
              </div>
            )}
          </div>

          {/* 3. Environmental Input Provenance */}
          <div className="rounded-xl border border-border-subtle bg-card p-4 lg:col-span-2">
            <div className="mb-1.5 flex items-center gap-2 text-[11.5px] font-medium text-text-muted">
              <Layers className="h-3.5 w-3.5 text-[#94CFE9]" aria-hidden="true" />
              <span>Environmental Inputs</span>
            </div>
            <div className="text-[15px] font-semibold text-text-primary">
              {dataMode === 'MODE_B_REAL_CONTEXT'
                ? 'No Weather Simulation Attached'
                : dataMode === 'MODE_C_REAL_DEMO_SIM'
                  ? 'Estimated Fuel, Moisture & Weather'
                  : 'Synthetic Weather & Fuel Inputs'}
            </div>
            <p className="mt-1.5 text-[12px] leading-snug text-text-muted">
              {dataMode === 'MODE_B_REAL_CONTEXT'
                ? 'Real local weather (ERA5-Land) and fuel-moisture observations remain unpopulated offline.'
                : dataMode === 'MODE_C_REAL_DEMO_SIM'
                  ? 'Dry-season fuel load, 11% moisture, and constant WSW wind are estimated — not field measurements.'
                  : 'Synthetic regional weather schedule and unit fleet parameters drive this benchmark.'}
            </p>
          </div>

          {/* 4. Dataset Validation Status */}
          <div className="rounded-xl border border-border-subtle bg-card p-4 lg:col-span-3">
            <div className="mb-1.5 flex items-center gap-2 text-[11.5px] font-medium text-text-muted">
              <ShieldCheck className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
              <span>Dataset Validation Status</span>
            </div>
            <div className="flex items-baseline gap-2">
              <span
                className={`text-[18px] font-semibold ${
                  errorCount > 0
                    ? 'text-[#F2A6A2]'
                    : warningCount > 0
                      ? 'text-[#F0C46D]'
                      : 'text-[#7DD9BE]'
                }`}
              >
                {errorCount > 0
                  ? `${errorCount} Errors`
                  : warningCount > 0
                    ? 'Passed with Warnings'
                    : 'Checks Passed'}
              </span>
            </div>
            <div className="mt-2 flex flex-wrap gap-2 font-mono text-[11px] tabular-nums">
              <span className="rounded border border-border-subtle bg-surface px-2 py-0.5 text-[#F2A6A2]">
                {errorCount} err
              </span>
              <span className="rounded border border-border-subtle bg-surface px-2 py-0.5 text-[#F0C46D]">
                {warningCount} warn
              </span>
              <span className="rounded border border-border-subtle bg-surface px-2 py-0.5 text-[#94CFE9]">
                {infoCount} info
              </span>
            </div>
          </div>

          {/* 5. Coverage */}
          <div className="rounded-xl border border-border-subtle bg-card p-4 sm:col-span-2 lg:col-span-3">
            <div className="mb-1.5 flex items-center gap-2 text-[11.5px] font-medium text-text-muted">
              <CheckCircle2 className="h-3.5 w-3.5 text-[#7DD9BE]" aria-hidden="true" />
              <span>Spatial &amp; Layer Coverage</span>
            </div>
            <div className="flex items-baseline gap-2 tabular-nums">
              <span className="font-mono text-[18px] font-semibold text-text-primary">
                {avgCoverage !== null ? `${avgCoverage.toFixed(0)}%` : 'N/A'}
              </span>
              <span className="text-[12px] text-text-muted">
                mean across {coverageValues.length} reported layers
              </span>
            </div>
            <p className="mt-1.5 text-[12px] text-text-muted tabular-nums">
              {fullCoverageCount}/{coverageValues.length} layers at 100% grid coverage · 64×64 @ 100 m
            </p>
          </div>

        </section>

        {/* Canonical Interactive Central Scientific Scope & Limitations */}
        <ScientificScopeExplorer
          dataMode={dataMode}
          effectiveAssetTierEnabled={Boolean(scenario?.optimization?.effective_asset_tier_enabled)}
          missingFeaturesCount={missingFeatureEntries.length}
          nonClaimsCount={manifest.non_claims.length}
          validationFindingsCount={terrain.validation_findings.length}
          onJumpToSection={jumpToAuditSection}
        />

        {/* Compact Data-Quality Warnings Callout */}
        {topWarnings.length > 0 && (
          <section className="rounded-xl border border-[#7C5A21]/70 bg-[#1B150C] p-4">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[13px] font-semibold text-[#F0C46D]">
                <AlertTriangle className="h-4 w-4" aria-hidden="true" />
                <span>Data-Quality Warnings ({warningCount + errorCount})</span>
              </div>
              <button
                type="button"
                onClick={() => setOpenSections((p) => ({ ...p, validation: true }))}
                className="cursor-pointer text-[12px] font-medium text-accent-bright hover:underline"
              >
                Inspect all findings →
              </button>
            </div>
            <div
              className={`grid gap-2.5 ${
                topWarnings.length === 1
                  ? 'grid-cols-1'
                  : topWarnings.length === 2
                    ? 'md:grid-cols-2'
                    : 'md:grid-cols-3'
              }`}
            >
              {topWarnings.map((f, i) => (
                <div
                  key={`${f.code}-${i}`}
                  className="rounded-lg border border-border-subtle bg-surface/80 px-3.5 py-2.5 text-[12px]"
                >
                  <div className="font-mono text-[10.5px] font-semibold text-[#F0C46D]">
                    {f.code}
                  </div>
                  <p className="mt-1 line-clamp-4 leading-snug text-text-secondary">{f.message}</p>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* COLLAPSIBLE DETAILED AUDIT SECTIONS (all 6 preserved verbatim) */}
        <div className="space-y-2.5 pt-1">
          <div className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-text-dim">
            Detailed Audit &amp; Verification Records
          </div>

          {/* 1. Detailed dataset validation */}
          <AuditAccordion
            id="validation"
            title="1. Detailed dataset validation"
            subtitle={`${terrain.validation_findings.length} automated findings across geometry, masks, weather, and anomalies`}
            badge={
              <span className="rounded-md border border-[#7C5A21] bg-[#2B2111] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#F0C46D]">
                {warningCount} warn · {errorCount} err
              </span>
            }
            icon={<AlertTriangle className="h-4 w-4 text-[#E6A945]" aria-hidden="true" />}
            open={Boolean(openSections.validation)}
            onToggle={() => toggle('validation')}
          >
            <div className="space-y-2">
              {terrain.validation_findings.map((f, i) => {
                const Icon =
                  f.severity === 'ERROR'
                    ? AlertCircle
                    : f.severity === 'WARNING'
                      ? AlertTriangle
                      : Info;
                const cls =
                  f.severity === 'ERROR'
                    ? 'border-[#8A3531] bg-[#2B1514] text-[#F2A6A2]'
                    : f.severity === 'WARNING'
                      ? 'border-[#7C5A21] bg-[#241B0E] text-[#F5C975]'
                      : 'border-[#32658A] bg-[#142330] text-[#A4D2F0]';
                return (
                  <div key={`${f.code}-${i}`} className={`rounded-lg border p-3 text-[12px] ${cls}`}>
                    <div className="flex items-center gap-2 font-mono font-semibold">
                      <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>{f.code}</span>
                      <span className="ml-auto rounded bg-black/25 px-1.5 py-0.5 text-[10px] uppercase">
                        {f.severity}
                      </span>
                    </div>
                    <p className="mt-1 leading-snug text-text-secondary">{f.message}</p>
                  </div>
                );
              })}
            </div>
          </AuditAccordion>

          {/* 2. Provenance by input variable */}
          <AuditAccordion
            id="variables"
            title="2. Provenance by input variable"
            subtitle={`${terrain.layer_provenance.length} input layers, classification taxonomy, CRS contract & real imagery attribution`}
            icon={<Layers className="h-4 w-4 text-[#94CFE9]" aria-hidden="true" />}
            open={Boolean(openSections.variables)}
            onToggle={() => toggle('variables')}
          >
            <div className="space-y-4">
              {/* Layer registry table */}
              <div className="overflow-x-auto rounded-lg border border-border-subtle bg-card">
                <table className="w-full min-w-[740px] text-left text-[12px]">
                  <thead>
                    <tr className="border-b border-border-subtle bg-surface text-[11px] font-medium uppercase tracking-wider text-text-muted">
                      <th className="px-4 py-2.5">Layer / Table</th>
                      <th className="px-4 py-2.5">Origin</th>
                      <th className="px-4 py-2.5">Units</th>
                      <th className="px-4 py-2.5">Resolution</th>
                      <th className="px-4 py-2.5 text-right">Coverage</th>
                      <th className="px-4 py-2.5">Notes &amp; Limitations</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle">
                    {terrain.layer_provenance.map((row) => {
                      const rowUnavailable = isUnavailableProvenanceRow(row);
                      const badgeKind: ProvenanceKind =
                        row.provenance === 'UNAVAILABLE' ? 'UNAVAILABLE' : row.kind;
                      return (
                        <tr key={row.name} className="align-top hover:bg-elevated/40">
                          <td className="px-4 py-2.5 font-mono font-medium text-text-primary whitespace-nowrap">
                            {row.name}
                          </td>
                          <td className="px-4 py-2.5">
                            <ProvenanceBadge kind={badgeKind} compact />
                          </td>
                          <td className="px-4 py-2.5 font-mono text-text-secondary whitespace-nowrap">
                            {row.units}
                          </td>
                          <td className="px-4 py-2.5 font-mono text-text-muted whitespace-nowrap">
                            {row.native_resolution}
                          </td>
                          <td
                            className="px-4 py-2.5 text-right font-mono text-text-secondary tabular-nums whitespace-nowrap"
                            title={
                              rowUnavailable
                                ? 'Coverage unavailable offline (never coerced to 0%)'
                                : row.nodata_pct !== null && Number.isFinite(row.nodata_pct)
                                  ? `NoData: ${row.nodata_pct.toFixed(1)}%`
                                  : 'NoData: —'
                            }
                          >
                            {rowUnavailable ? (
                              <span className="text-[#B8C6D0]">UNAVAILABLE</span>
                            ) : row.coverage_pct !== null && Number.isFinite(row.coverage_pct) ? (
                              `${row.coverage_pct.toFixed(0)}%`
                            ) : (
                              '—'
                            )}
                          </td>
                          <td className="px-4 py-2.5 leading-snug text-text-secondary">
                            {row.limitations}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Provenance Classification Legend */}
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                {PROVENANCE_CLASSES.map((c) => (
                  <div
                    key={c.kind}
                    className="flex flex-col gap-1.5 rounded-lg border border-border-subtle bg-card p-2.5"
                  >
                    <div>
                      <ProvenanceBadge kind={c.kind} compact />
                    </div>
                    <p className="text-[11.5px] leading-snug text-text-muted">{c.desc}</p>
                  </div>
                ))}
              </div>

              {/* Spatial contract + real imagery attribution */}
              {evidence && (
                <div className="grid gap-3 xl:grid-cols-2">
                  <div className="rounded-lg border border-border-subtle bg-card p-3.5 text-[12px]">
                    <h4 className="mb-2 font-semibold text-text-primary">
                      Canonical Spatial &amp; Temporal Contract
                    </h4>
                    <dl className="grid grid-cols-2 gap-2 font-mono tabular-nums">
                      <div>
                        <dt className="font-sans text-[11px] text-text-dim">Grid Shape</dt>
                        <dd className="text-text-primary">
                          {evidence.canonical_grid_contract.rows} × {evidence.canonical_grid_contract.cols} (4,096)
                        </dd>
                      </div>
                      <div>
                        <dt className="font-sans text-[11px] text-text-dim">Cell Resolution</dt>
                        <dd className="text-text-primary">
                          {evidence.canonical_grid_contract.cell_size_m} m (1.0 ha)
                        </dd>
                      </div>
                      <div>
                        <dt className="font-sans text-[11px] text-text-dim">Interval &amp; Horizon</dt>
                        <dd className="text-text-primary">
                          {evidence.canonical_grid_contract.simulation_interval_minutes} min ·{' '}
                          {evidence.canonical_grid_contract.standard_horizon_steps} steps (12h)
                        </dd>
                      </div>
                      <div>
                        <dt className="font-sans text-[11px] text-text-dim">CRS / Anchor</dt>
                        <dd className="text-text-primary">
                          {evidence.canonical_grid_contract.crs} · {evidence.canonical_grid_contract.anchor_lat}°N
                        </dd>
                      </div>
                    </dl>
                    <div className="mt-2 font-mono text-[10.5px] text-text-dim break-all tabular-nums">
                      Transform: [{evidence.canonical_grid_contract.transform.map((v) => Number(v).toFixed(2)).join(', ')}]
                    </div>
                  </div>

                  <div className="rounded-lg border border-border-subtle bg-card p-3.5 text-[12px]">
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <h4 className="font-semibold text-text-primary">
                        Local Real Imagery Attribution
                      </h4>
                      <ProvenanceBadge kind="MEASURED" compact />
                    </div>
                    <p className="mb-2 rounded-lg border border-[#7C5A21] bg-[#241B0E] px-2.5 py-1.5 text-[11.5px] text-[#F5C975]">
                      {evidence.real_imagery_layer.scope_warning}
                    </p>
                    <div className="space-y-1.5 text-text-muted">
                      <div className="font-mono text-[10.5px]">
                        Acquired (UTC): {evidence.real_imagery_layer.acquired_at_utc} · DEM:{' '}
                        {evidence.real_imagery_layer.elevation_range_m[0]}–
                        {evidence.real_imagery_layer.elevation_range_m[1]} m
                      </div>
                      {evidence.real_imagery_layer.sources.map((s) => (
                        <div key={s.name} className="text-[11.5px]">
                          <strong className="text-text-primary">{s.name}</strong> ({s.native_resolution}) —{' '}
                          <span className="text-text-dim">{s.attribution}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </AuditAccordion>

          {/* 3. Mission 01 compliance matrix */}
          {evidence && (
            <AuditAccordion
              id="compliance"
              title="3. Mission 01 compliance matrix"
              subtitle={`Honest requirement-by-requirement status backed by code, data & tests (${implementedCount}/${totalMatrix} fully implemented)`}
              badge={
                <span className="rounded-md border border-border-strong bg-elevated px-1.5 py-0.5 font-mono text-[10px] text-text-secondary">
                  {totalMatrix} rows
                </span>
              }
              icon={<CheckCircle2 className="h-4 w-4 text-[#4CC0A0]" aria-hidden="true" />}
              open={Boolean(openSections.compliance)}
              onToggle={() => toggle('compliance')}
            >
              <div className="overflow-x-auto rounded-lg border border-border-subtle bg-card">
                <table className="w-full min-w-[760px] text-left text-[12px]">
                  <thead>
                    <tr className="border-b border-border-subtle bg-surface text-[11px] font-medium uppercase tracking-wider text-text-muted">
                      <th className="px-4 py-2.5">ID</th>
                      <th className="px-4 py-2.5">Requirement</th>
                      <th className="px-4 py-2.5">Status</th>
                      <th className="px-4 py-2.5">Supporting Evidence / Honest Gap</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle">
                    {evidence.mission01_compliance_matrix.map((row) => (
                      <tr key={row.id} className="align-top hover:bg-elevated/40">
                        <td className="px-4 py-3 font-mono font-semibold text-text-dim whitespace-nowrap">
                          {row.id}
                        </td>
                        <td className="px-4 py-3 font-medium text-text-primary">
                          {row.requirement}
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap">
                          <span
                            className={`inline-flex rounded-md border px-2 py-0.5 font-mono text-[10.5px] font-semibold tracking-wide ${STATUS_STYLE[row.status]}`}
                          >
                            {row.status}
                          </span>
                        </td>
                        <td className="px-4 py-3 leading-snug text-text-secondary">
                          {row.evidence}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </AuditAccordion>
          )}

          {/* 4. BLACKOUT causal and evaluation integrity contract */}
          <AuditAccordion
            id="blackout-contract"
            title="4. BLACKOUT causal and evaluation integrity contract"
            subtitle="Temporal anti-leakage gate, dataset isolation, and honest readiness gating"
            badge={<ProvenanceBadge kind="EVALUATION_ONLY" compact />}
            icon={<EyeOff className="h-4 w-4 text-[#C5BDF2]" aria-hidden="true" />}
            open={Boolean(openSections['blackout-contract'])}
            onToggle={() => toggle('blackout-contract')}
          >
            <div className="grid gap-3 md:grid-cols-3 text-[12px]">
              <div className="rounded-lg border border-border-subtle bg-card p-3.5">
                <div className="font-semibold text-text-primary">
                  Temporal Anti-Leakage Gate
                </div>
                <p className="mt-1.5 leading-snug text-text-muted">
                  Every checkpoint only consumes packets satisfying{' '}
                  <code className="rounded bg-elevated px-1 py-0.5 font-mono text-[11px] text-accent-bright">
                    available_step &lt;= checkpoint_step
                  </code>
                  . Sensor measurement <code className="font-mono">event_step</code> is always tracked
                  separately from packet arrival <code className="font-mono">available_step</code>.
                </p>
              </div>
              <div className="rounded-lg border border-border-subtle bg-card p-3.5">
                <div className="font-semibold text-text-primary">
                  Dataset Isolation (CAL01 / BLIND)
                </div>
                <p className="mt-1.5 leading-snug text-text-muted">
                  <strong className="text-[#EAB1D4]">CAL01</strong> ground truth is strictly{' '}
                  <code className="font-mono">EVALUATION_ONLY</code> and never exposed as operational
                  observations. <strong className="text-text-primary">BLIND01 / BLIND02</strong> never
                  expose hidden labels or future frames.
                </p>
              </div>
              <div className="rounded-lg border border-dashed border-border-strong bg-card/60 p-3.5">
                <div className="font-semibold text-text-primary">
                  Probabilistic Output Status
                </div>
                <p className="mt-1.5 leading-snug text-text-muted">
                  Live causal replay for <code className="font-mono">P(burning)</code>,{' '}
                  <code className="font-mono">P(affected)</code>,{' '}
                  <code className="font-mono">P(+30 min)</code>, and{' '}
                  <code className="font-mono">P(+60 min)</code> runs in the Intel view with honest{' '}
                  <strong className="text-[#F0C46D]">LOW_CONFIDENCE / PRIOR_ONLY</strong> readiness
                  and zero blind-label exposure. Future active burning at +30/+60 m remains{' '}
                  <code className="font-mono">NOT_DIRECTLY_LABELLED</code>.
                </p>
              </div>
            </div>
          </AuditAccordion>

          {/* 5. Missing predictive features */}
          <div id="audit-section-missing-features" className="scroll-mt-4">
            <AuditAccordion
              id="missing-features"
              title="5. Missing predictive features"
              subtitle={`${missingFeatureEntries.length} inputs explicitly reported unavailable rather than imputed silently`}
              icon={<Info className="h-4 w-4 text-[#64B0E0]" aria-hidden="true" />}
              open={Boolean(openSections['missing-features'])}
              onToggle={() => toggle('missing-features')}
            >
              {missingFeatureEntries.length === 0 ? (
                <div className="space-y-2">
                  <p className="text-[12.5px] text-text-secondary">
                    No additional predictive feature gaps reported beyond protected-region exposure below.
                  </p>
                  <div className="rounded-lg border border-border-subtle bg-card px-3 py-2 text-[12px]">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono font-medium text-text-primary">
                        protected_assets_catalogue / protected_region_vuln_exposure
                      </span>
                      <span className="font-mono text-[11px] text-text-muted" aria-label="Unavailable (not 0)">
                        — · Unavailable offline
                      </span>
                    </div>
                    <div className="mt-1 text-text-muted">
                      ASSET_EXPOSURE_DATA_UNAVAILABLE — see Scientific Scope &amp; Limitations above.
                    </div>
                  </div>
                </div>
              ) : (
                <div className="grid gap-2 sm:grid-cols-2">
                  {!missingFeatureEntries.some(([k]) =>
                    /protected|asset|vuln/i.test(k),
                  ) && (
                    <div className="rounded-lg border border-border-subtle bg-card px-3 py-2 text-[12px]">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono font-medium text-text-primary">
                          protected_assets_catalogue / protected_region_vuln_exposure
                        </span>
                        <span className="font-mono text-[11px] text-text-muted" aria-label="Unavailable (not 0)">
                          — · Unavailable offline
                        </span>
                      </div>
                      <div className="mt-1 text-text-muted">
                        ASSET_EXPOSURE_DATA_UNAVAILABLE — see Scientific Scope &amp; Limitations above.
                      </div>
                    </div>
                  )}
                  {missingFeatureEntries.map(([k, reason]) => (
                    <div
                      key={k}
                      className="rounded-lg border border-border-subtle bg-card px-3 py-2 text-[12px]"
                    >
                      <div className="font-mono font-medium text-text-primary">{k}</div>
                      <div className="mt-0.5 text-text-muted">{reason}</div>
                    </div>
                  ))}
                </div>
              )}
            </AuditAccordion>
          </div>

          {/* 6. Explicit non-claims and scientific limitations */}
          <div id="audit-section-non-claims" className="scroll-mt-4">
            <AuditAccordion
              id="non-claims"
              title="6. Explicit non-claims and scientific limitations"
              subtitle={`${manifest.non_claims.length} explicit scope boundaries preventing over-claiming`}
              icon={<ShieldOff className="h-4 w-4 text-[#E6A945]" aria-hidden="true" />}
              open={Boolean(openSections['non-claims'])}
              onToggle={() => toggle('non-claims')}
            >
              <ul className="space-y-2 text-[12.5px] text-text-secondary">
                {manifest.non_claims.map((item, i) => (
                  <li
                    key={i}
                    className="flex items-start gap-2.5 rounded-lg border border-border-subtle bg-card px-3.5 py-2.5"
                  >
                    <span className="font-mono font-bold text-[#E6A945]" aria-hidden="true">
                      ×
                    </span>
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </AuditAccordion>
          </div>
        </div>
      </div>
    </div>
  );
}
