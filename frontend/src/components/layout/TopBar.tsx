import { useState } from 'react';
import { ChevronDown, Database, Flame, Info, LayoutGrid, ServerOff } from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import { getProvenanceSummary } from '../../utils/format';
import { ScenarioPickerModal } from './ScenarioPickerModal';

const VIEW_LABEL: Record<string, string> = {
  twin: 'Digital Twin',
  containment: 'Containment Plan',
  analytics: 'Analytics',
  blackout: 'BLACKOUT Intel',
  provenance: 'Data & Provenance',
};

export function TopBar() {
  const {
    manifest,
    selectedScenarioId,
    selectScenario,
    scenarioLoading,
    dataMode,
    activeView,
    openScientificScope,
    backendConnected,
    backendHealth,
    sessionId,
    engineSimulationId,
    retryBackendConnection,
  } = useCommand();
  const [pickerOpen, setPickerOpen] = useState(false);

  const prov = getProvenanceSummary(dataMode);
  const isIntelView = activeView === 'blackout';

  return (
    <>
      <header className="z-20 flex min-h-12 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border-subtle bg-surface px-3 py-1.5 md:h-14 md:flex-nowrap md:px-4 md:py-0">
        {/* Brand identity */}
        <div className="flex min-w-0 shrink-0 items-center gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#EA6A25]/35 bg-[#2A1811]">
            <Flame className="h-4 w-4 text-[#F08A42]" strokeWidth={2} aria-hidden="true" />
          </div>
          <div className="flex items-baseline gap-2 leading-none">
            <h1 className="text-[15px] font-semibold tracking-[0.08em] text-text-primary">
              FIRELINE
            </h1>
            <span className="hidden text-[12px] font-medium text-text-dim sm:inline whitespace-nowrap">
              {VIEW_LABEL[activeView] ?? 'Command'}
            </span>
          </div>
        </div>

        {/* Center: Scenario switcher & discovery (hidden on Intel to avoid confusing Twin vs BLACKOUT) */}
        <div className="order-3 flex w-full min-w-0 items-center gap-2 md:order-2 md:w-auto md:flex-1 md:justify-center">
          {isIntelView ? (
            <div className="hidden items-center gap-2 rounded-lg border border-border-subtle bg-card px-3 py-1.5 text-[12px] text-text-muted md:inline-flex">
              <span className="h-1.5 w-1.5 rounded-full bg-accent-bright" aria-hidden="true" />
              <span>Causal Sensor Replay · Independent Benchmark Datasets</span>
            </div>
          ) : (
            <>
              <button
                type="button"
                onClick={() => setPickerOpen(true)}
                disabled={!manifest || !backendConnected}
                className="inline-flex h-9 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border border-border-strong bg-elevated px-2.5 text-[12px] font-medium text-text-primary transition-colors hover:border-accent/60 hover:bg-muted disabled:cursor-not-allowed disabled:opacity-55 whitespace-nowrap"
                title="Browse all 4 curated simulation scenarios with full assumptions"
              >
                <LayoutGrid className="h-3.5 w-3.5 text-accent-bright" aria-hidden="true" />
                <span>Scenarios</span>
              </button>

              <div className="relative flex min-w-0 flex-1 items-center md:flex-initial">
                <label className="sr-only" htmlFor="scenario-select">
                  Select wildfire scenario
                </label>
                <select
                  id="scenario-select"
                  value={selectedScenarioId}
                  disabled={scenarioLoading || !manifest || !backendConnected}
                  onChange={(e) => void selectScenario(e.target.value)}
                  className="h-9 w-full min-w-0 cursor-pointer appearance-none rounded-lg border border-border-subtle bg-card pl-3 pr-8 text-[12.5px] font-medium text-text-primary transition-colors hover:border-border-strong disabled:cursor-not-allowed disabled:opacity-60 md:w-[250px] lg:w-[290px]"
                  style={{ backgroundImage: 'none' }}
                >
                  {dataMode === 'MODE_B_REAL_CONTEXT' && (
                    <option value="">Real Ooty Terrain (Context Only)</option>
                  )}
                  {manifest?.scenarios.map((s) => (
                    <option key={s.scenario_id} value={s.scenario_id}>
                      {s.display_name}
                    </option>
                  ))}
                </select>
                <ChevronDown
                  className="pointer-events-none absolute right-2.5 h-4 w-4 text-text-dim"
                  aria-hidden="true"
                />
              </div>
            </>
          )}
        </div>

        {/* Right: Connection status + human-readable provenance label */}
        <div className="order-2 flex shrink-0 items-center gap-2 md:order-3">
          {backendConnected ? (
            <span
              title={`Connected to live Python backend v${backendHealth?.fireline_version ?? '?'} | Session: ${sessionId ?? 'none'} | Engine Sim: ${engineSimulationId ?? 'none'}`}
              className="hidden items-center gap-1.5 rounded-md border border-[#24594B] bg-[#0F231E] px-2.5 py-1 text-[11.5px] font-medium text-[#7DD9BE] sm:inline-flex whitespace-nowrap"
            >
              <span className="h-2 w-2 rounded-full bg-[#4CC0A0]" aria-hidden="true" />
              <span>Live</span>
            </span>
          ) : (
            <button
              type="button"
              onClick={retryBackendConnection}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#8A3531] bg-[#2B1514] px-2.5 py-1 text-[11.5px] font-medium text-[#F2A6A2] whitespace-nowrap hover:bg-[#3A1D1B]"
            >
              <ServerOff className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Offline</span>
            </button>
          )}

          {!isIntelView && (
            <span
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11.5px] font-medium whitespace-nowrap ${prov.badgeClasses}`}
            >
              <Database className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">{prov.shortLabel}</span>
              <span className="sm:hidden">{prov.compactMobile}</span>
            </span>
          )}

          <button
            type="button"
            onClick={openScientificScope}
            title="Scientific scope and limitations"
            aria-label="Scientific scope and limitations"
            aria-current={activeView === 'provenance' ? 'page' : undefined}
            className={`inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-md transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent-bright ${
              activeView === 'provenance'
                ? 'bg-elevated/70 text-text-primary'
                : 'text-text-secondary hover:bg-elevated/60 hover:text-text-primary'
            }`}
          >
            <Info className="h-4 w-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
          </button>
        </div>
      </header>

      <ScenarioPickerModal open={pickerOpen} onClose={() => setPickerOpen(false)} />
    </>
  );
}
