import { useState } from 'react';
import { BookOpen, ChevronRight } from 'lucide-react';
import type { DataModeId } from '../../types/fireline';

export const DISCLOSURE_PHYSICS_CALIBRATION =
  'FIRELINE uses physics-informed wildfire simulation models, but the model parameters have not yet been sufficiently calibrated against real-world wildfire observations. Simulation outputs should therefore be interpreted as experimental estimates, not validated real-world predictions.';

export const DISCLOSURE_PROTECTED_REGION_VULN =
  'Protected-region vulnerability exposure is currently unavailable. FIRELINE does not yet provide a validated quantitative assessment of exposure or risk to protected regions.';

type ScopeTabId = 'all' | 'physics' | 'protected' | 'scope';

const SCOPE_TABS: Array<{ id: ScopeTabId; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'physics', label: 'Physics & Calibration' },
  { id: 'protected', label: 'Protected Regions' },
  { id: 'scope', label: 'Scope & Non-Claims' },
];

const MODE_LABEL: Record<DataModeId, string> = {
  MODE_A_SYNTHETIC: 'Synthetic Benchmark (Mode A)',
  MODE_B_REAL_CONTEXT: 'Real Terrain Context (Mode B)',
  MODE_C_REAL_DEMO_SIM: 'Real Terrain + Est. Conditions (Mode C)',
};

export function ScientificScopeExplorer({
  dataMode,
  effectiveAssetTierEnabled,
  missingFeaturesCount,
  nonClaimsCount,
  validationFindingsCount,
  onJumpToSection,
}: {
  dataMode: DataModeId;
  effectiveAssetTierEnabled: boolean;
  missingFeaturesCount: number;
  nonClaimsCount: number;
  validationFindingsCount: number;
  onJumpToSection: (sectionKey: 'missing-features' | 'non-claims') => void;
}) {
  const [activeTab, setActiveTab] = useState<ScopeTabId>('all');

  const showPhysics = activeTab === 'all' || activeTab === 'physics';
  const showProtected = activeTab === 'all' || activeTab === 'protected';
  const showScope = activeTab === 'all' || activeTab === 'scope';

  return (
    <section
      id="scientific-scope-limitations"
      tabIndex={-1}
      aria-labelledby="scope-limitations-heading"
      className="scroll-mt-4 rounded-xl border border-border-strong bg-card p-4 focus:outline-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent-bright sm:p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border-subtle pb-3.5">
        <div className="min-w-0 space-y-1">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 shrink-0 text-text-secondary" aria-hidden="true" />
            <h3
              id="scope-limitations-heading"
              className="text-[16px] font-semibold tracking-tight text-text-primary"
            >
              Scientific Scope &amp; Limitations
            </h3>
          </div>
          <p className="text-[12.5px] leading-snug text-text-muted">
            Canonical calibration boundaries, unavailable protected-region exposure semantics, and non-operational scope limits.
          </p>
        </div>

        {/* Category filter tabs */}
        <div
          role="tablist"
          aria-label="Filter scientific scope and limitations"
          className="flex flex-wrap gap-1 rounded-lg border border-border-subtle bg-surface p-1"
        >
          {SCOPE_TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveTab(tab.id)}
                className={`min-h-8 cursor-pointer rounded-md px-2.5 py-1 text-[11.5px] font-medium whitespace-nowrap transition-colors sm:min-h-7 ${
                  active
                    ? 'bg-elevated text-text-primary ring-1 ring-border-strong'
                    : 'text-text-muted hover:text-text-secondary'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Live operational scope readout strip */}
      <dl className="mt-3 grid grid-cols-2 gap-2 text-[11.5px] sm:grid-cols-4 tabular-nums">
        <div className="rounded-lg border border-border-subtle bg-surface px-3 py-2">
          <dt className="text-text-dim">Active Mode</dt>
          <dd className="mt-0.5 truncate font-medium text-text-primary" title={MODE_LABEL[dataMode]}>
            {MODE_LABEL[dataMode]}
          </dd>
        </div>
        <div className="rounded-lg border border-border-subtle bg-surface px-3 py-2">
          <dt className="text-text-dim">Model Calibration</dt>
          <dd className="mt-0.5 font-mono font-medium text-text-secondary">
            Uncalibrated
          </dd>
        </div>
        <div className="rounded-lg border border-border-subtle bg-surface px-3 py-2">
          <dt className="text-text-dim">Protected-Region Exposure</dt>
          <dd
            className="mt-0.5 font-mono font-medium text-text-secondary"
            aria-label={effectiveAssetTierEnabled ? 'Enabled' : 'Unavailable (not 0)'}
          >
            {effectiveAssetTierEnabled ? 'Enabled' : '— (Unavailable)'}
          </dd>
        </div>
        <div className="rounded-lg border border-border-subtle bg-surface px-3 py-2">
          <dt className="text-text-dim">Scope / Validation</dt>
          <dd className="mt-0.5 font-mono font-medium text-text-primary">
            {missingFeaturesCount} gaps · {nonClaimsCount} limits · {validationFindingsCount} checks
          </dd>
        </div>
      </dl>

      {/* Content cards */}
      <div className="mt-3.5 space-y-2.5">
        {showPhysics && (
          <div className="rounded-lg border border-border-subtle bg-surface p-3.5">
            <div className="mb-1 text-[12px] font-semibold text-text-primary">
              Physics Model Calibration Status
            </div>
            <p className="text-[12.5px] leading-relaxed text-text-secondary">
              {DISCLOSURE_PHYSICS_CALIBRATION}
            </p>
          </div>
        )}

        {showProtected && (
          <div className="rounded-lg border border-border-subtle bg-surface p-3.5">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[12px] font-semibold text-text-primary">
                Protected-Region Vulnerability &amp; Asset Exposure
              </span>
              <span className="font-mono text-[11px] text-text-muted">
                ASSET_EXPOSURE_DATA_UNAVAILABLE · Tier 1 disabled
              </span>
            </div>
            <p className="text-[12.5px] leading-relaxed text-text-secondary">
              {DISCLOSURE_PROTECTED_REGION_VULN}
            </p>
            <p className="mt-1.5 text-[11.5px] leading-snug text-text-muted">
              Missing exposure is represented as <code className="font-mono text-text-secondary">null</code> /{' '}
              <code className="font-mono text-text-secondary">NaN</code> and rendered as{' '}
              <code className="font-mono text-text-secondary">—</code> (never substituted with{' '}
              <code className="font-mono text-text-secondary">0</code>). Mode A S01 vulnerability is strictly a scenario-conditional environmental proxy.
            </p>
          </div>
        )}

        {showScope && (
          <div className="rounded-lg border border-border-subtle bg-surface p-3.5">
            <div className="mb-1.5 text-[12px] font-semibold text-text-primary">
              Material Scope Limits &amp; Operational Non-Certification
            </div>
            <ul className="space-y-1 text-[12px] leading-relaxed text-text-secondary">
              <li>• Not empirically calibrated to observed Ooty/Nilgiris wildfires, fuel moisture fields, or crew production rates.</li>
              <li>• Not certified for real-world operational dispatch, evacuation routing, or life-safety decisions.</li>
              <li>• Containment candidate ranking evaluates bounded first-step actions on a deterministic rollout without claiming global multi-step optimality.</li>
              <li>• Probabilistic BLACKOUT forecasts carry honest <code className="font-mono">LOW_CONFIDENCE</code> / <code className="font-mono">PRIOR_ONLY</code> readiness and non-mutating advisory boundaries.</li>
            </ul>
            <div className="mt-2.5 flex flex-wrap gap-3 border-t border-border-subtle/70 pt-2.5 text-[12px]">
              <button
                type="button"
                onClick={() => onJumpToSection('missing-features')}
                className="inline-flex cursor-pointer items-center gap-1 font-medium text-accent-bright hover:underline"
              >
                <span>Inspect {missingFeaturesCount} missing predictive features</span>
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onJumpToSection('non-claims')}
                className="inline-flex cursor-pointer items-center gap-1 font-medium text-accent-bright hover:underline"
              >
                <span>Read {nonClaimsCount} explicit non-claims</span>
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
