import { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Clock,
  Globe2,
  Mountain,
  Play,
  RotateCcw,
  Wind,
  X,
} from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import type { ManifestScenarioEntry, PolicyMode } from '../../types/fireline';
import { formatMinutes, getProvenanceSummary } from '../../utils/format';
import { PolicySwitcherBar } from '../shared/HcmapcOperationalPanels';

interface ScenarioPickerModalProps {
  open: boolean;
  onClose: () => void;
}

function getScenarioMode(s: ManifestScenarioEntry) {
  return s.dataset_id === 'real_ooty_public_v1' ? 'MODE_C_REAL_DEMO_SIM' : 'MODE_A_SYNTHETIC';
}

export function ScenarioPickerModal({ open, onClose }: ScenarioPickerModalProps) {
  const {
    manifest,
    selectedScenarioId,
    dataMode,
    policyMode,
    useSyntheticReserves,
    selectScenario,
    selectDataMode,
    setActiveView,
    scenarioLoading,
  } = useCommand();
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [draftPolicy, setDraftPolicy] = useState<PolicyMode>(policyMode);
  const [draftSynthReserves, setDraftSynthReserves] = useState<boolean>(useSyntheticReserves);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setDraftPolicy(policyMode === 'cooperative_predictive' ? 'hcmapc' : policyMode);
    setDraftSynthReserves(useSyntheticReserves);
    prevFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;

    // Move initial focus inside dialog so keyboard & screen-reader users land cleanly
    const raf = window.requestAnimationFrame(() => {
      closeBtnRef.current?.focus();
    });

    const getFocusable = () => {
      const root = dialogRef.current;
      if (!root) return [];
      return Array.from(
        root.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((el) => el.offsetParent !== null);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
        return;
      }
      if (e.key === 'Tab') {
        const items = getFocusable();
        if (items.length === 0) return;
        const first = items[0];
        const last = items[items.length - 1];
        const active = document.activeElement as HTMLElement | null;
        if (e.shiftKey) {
          if (!active || !dialogRef.current?.contains(active) || active === first) {
            e.preventDefault();
            last.focus();
          }
        } else {
          if (!active || !dialogRef.current?.contains(active) || active === last) {
            e.preventDefault();
            first.focus();
          }
        }
      }
    };

    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener('keydown', onKeyDown, true);
      prevFocusRef.current?.focus?.();
    };
  }, [open, onClose, policyMode, useSyntheticReserves]);

  if (!open || !manifest) return null;

  const stepMinutes = manifest.step_minutes ?? 10;

  const handleStart = (id: string, isRealTerrain: boolean) => {
    onClose();
    setActiveView('twin');
    void selectScenario(id, {
      policyMode: draftPolicy,
      useSyntheticReserves: isRealTerrain ? false : draftSynthReserves,
    });
  };

  const handleOpenStaticContext = () => {
    onClose();
    setActiveView('twin');
    void selectDataMode('MODE_B_REAL_CONTEXT');
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#060A0F]/80 p-3 backdrop-blur-sm sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="scenario-picker-title"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        className="flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-border-strong bg-surface shadow-2xl shadow-black/60"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-border-subtle px-5 py-3.5">
          <div>
            <h2
              id="scenario-picker-title"
              className="text-[18px] font-semibold tracking-tight text-text-primary"
            >
              Simulation Scenarios
            </h2>
            <p className="mt-0.5 text-[12.5px] text-text-muted">
              Select a curated scenario to run on the live Python simulation engine and inspect in the digital twin.
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close scenario catalogue"
            className="cursor-pointer rounded-lg p-1.5 text-text-muted transition-colors hover:bg-elevated hover:text-text-primary focus-visible:outline-2 focus-visible:outline-accent"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        {/* 4 Curated Scenario Cards */}
        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          <div className="rounded-xl border border-border-subtle bg-card p-3">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11.5px] font-semibold text-text-primary">
                Dispatch Policy &amp; Reserve Options
              </span>
              <span className="text-[11px] text-text-muted">
                Applied when starting any scenario below
              </span>
            </div>
            <PolicySwitcherBar
              policyMode={draftPolicy}
              onSelectPolicy={setDraftPolicy}
              useSyntheticReserves={draftSynthReserves}
              onToggleSyntheticReserves={setDraftSynthReserves}
              isRealTerrain={false}
              disabled={scenarioLoading}
            />
            {draftPolicy === 'hcmapc' && (
              <p className="mt-1.5 text-[11px] text-text-muted">
                Note: Synthetic Reserves are automatically marked UNAVAILABLE on Real Ooty scenarios.
              </p>
            )}
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            {manifest.scenarios.map((s) => {
              const isActive =
                dataMode !== 'MODE_B_REAL_CONTEXT' && selectedScenarioId === s.scenario_id;
              const mode = getScenarioMode(s);
              const prov = getProvenanceSummary(mode);
              const durationMin = s.max_steps * stepMinutes;
              const isExpanded = expandedId === s.scenario_id;
              const isRealTerrain = mode === 'MODE_C_REAL_DEMO_SIM';

              return (
                <article
                  key={s.scenario_id}
                  className={`flex flex-col rounded-xl border bg-card p-3.5 transition-colors ${
                    isActive
                      ? 'border-accent/70 ring-1 ring-accent/25'
                      : 'border-border-subtle hover:border-border-strong'
                  }`}
                >
                  {/* Provenance & active pill */}
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-1.5">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[10px] font-semibold tracking-[0.03em] uppercase ${prov.badgeClasses}`}
                    >
                      {prov.shortLabel}
                    </span>
                    {isActive && (
                      <span className="rounded-md bg-accent-soft px-2 py-0.5 text-[10px] font-semibold text-accent-bright">
                        Active
                      </span>
                    )}
                  </div>

                  {/* Title & Description */}
                  <h3 className="text-[14.5px] font-semibold leading-snug text-text-primary">
                    {s.display_name}
                  </h3>
                  <p className="mt-1 text-[12px] leading-relaxed text-text-secondary">
                    {s.description}
                  </p>

                  {/* Purpose */}
                  {s.demonstration_objective && (
                    <p className="mt-2 rounded-lg bg-surface/80 px-2.5 py-1.5 text-[11.5px] text-text-muted">
                      <span className="font-medium text-text-secondary">Purpose:</span>{' '}
                      {s.demonstration_objective}
                    </p>
                  )}

                  {/* Compact Specs */}
                  <dl className="mt-2.5 grid grid-cols-1 gap-1 text-[11.5px] text-text-muted sm:grid-cols-2">
                    <div className="flex items-start gap-1.5">
                      <Mountain className="mt-0.5 h-3.5 w-3.5 shrink-0 text-text-dim" aria-hidden="true" />
                      <span>{isRealTerrain ? 'Real Ooty DEM + masks' : 'Synthetic 64×64 terrain'}</span>
                    </div>
                    <div className="flex items-center gap-1.5 tabular-nums">
                      <Clock className="h-3.5 w-3.5 shrink-0 text-text-dim" aria-hidden="true" />
                      <span>
                        {formatMinutes(durationMin)} ({s.max_steps} steps)
                      </span>
                    </div>
                    <div className="flex items-start gap-1.5 sm:col-span-2">
                      <Wind className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#64B0E0]" aria-hidden="true" />
                      <span>
                        {s.wind_shift_step
                          ? `Wind shift at step ${s.wind_shift_step} (${s.wind_shift_step * stepMinutes} min)`
                          : isRealTerrain
                            ? 'Estimated constant 6.5 m/s WSW wind'
                            : 'Evolving regional weather series'}
                      </span>
                    </div>
                  </dl>

                  {/* Optional expandable technical config */}
                  <div className="mt-3">
                    <button
                      type="button"
                      onClick={() => setExpandedId(isExpanded ? null : s.scenario_id)}
                      aria-expanded={isExpanded}
                      className="inline-flex cursor-pointer items-center gap-1 text-[11px] font-medium text-text-dim transition-colors hover:text-text-secondary"
                    >
                      {isExpanded ? (
                        <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                      )}
                      <span>{isExpanded ? 'Hide configuration' : 'View configuration'}</span>
                    </button>
                    {isExpanded && (
                      <div className="mt-2 space-y-1 rounded-lg border border-border-subtle bg-surface px-3 py-2 text-[11.5px] leading-snug text-text-muted">
                        {s.environmental_config && (
                          <div>
                            <strong className="text-text-secondary">Grid &amp; env:</strong>{' '}
                            {s.environmental_config}
                          </div>
                        )}
                        {s.terrain_fuel_provenance && (
                          <div>
                            <strong className="text-text-secondary">Terrain/fuel:</strong>{' '}
                            {s.terrain_fuel_provenance}
                          </div>
                        )}
                        {s.weather_wind_config && (
                          <div>
                            <strong className="text-text-secondary">Weather:</strong>{' '}
                            {s.weather_wind_config}
                          </div>
                        )}
                        {s.resource_config && (
                          <div>
                            <strong className="text-text-secondary">Resources:</strong>{' '}
                            {s.resource_config}
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Primary Action */}
                  <div className="mt-4 pt-1">
                    <button
                      type="button"
                      disabled={scenarioLoading}
                      onClick={() => handleStart(s.scenario_id, isRealTerrain)}
                      className={`flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-[13px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-60 ${
                        isActive
                          ? 'border border-border-strong bg-elevated text-text-primary hover:border-accent/60'
                          : 'bg-accent text-[#0A0F15] hover:bg-accent-bright'
                      }`}
                    >
                      {isActive ? (
                        <>
                          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Restart Simulation</span>
                        </>
                      ) : (
                        <>
                          <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                          <span>Start Simulation</span>
                        </>
                      )}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>

          {/* Static Real Ooty Terrain Context option */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#2A6355] bg-[#10221D] px-4 py-3">
            <div className="flex items-start gap-3">
              <Globe2 className="mt-0.5 h-4 w-4 shrink-0 text-[#7DD9BE]" aria-hidden="true" />
              <div>
                <div className="text-[13px] font-semibold text-text-primary">
                  Static Terrain Context — Real Ooty (No Simulation)
                </div>
                <p className="text-[12px] text-text-muted">
                  Inspect Copernicus DEM GLO-30 elevation and ESA WorldCover 2021 masks without any synthetic fire or weather overlays.
                </p>
              </div>
            </div>
            <button
              type="button"
              disabled={scenarioLoading}
              onClick={handleOpenStaticContext}
              className="cursor-pointer rounded-lg border border-[#327A68] bg-[#16342C] px-3 py-1.5 text-[12px] font-medium text-[#92E3CC] transition-colors hover:bg-[#1D4238] disabled:opacity-60"
            >
              Inspect Real Terrain
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
