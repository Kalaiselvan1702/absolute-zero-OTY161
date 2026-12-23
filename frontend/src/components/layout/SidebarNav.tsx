import { Flame, ShieldAlert, BarChart3, Database, Radar } from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import type { AppViewId } from '../../types/fireline';

const NAV_ITEMS: Array<{
  id: AppViewId;
  label: string;
  shortLabel: string;
  icon: typeof Flame;
  description: string;
}> = [
  {
    id: 'twin',
    label: 'Command Twin',
    shortLabel: 'Twin',
    icon: Flame,
    description: 'Operational wildfire digital twin, fleet positions, and playback',
  },
  {
    id: 'containment',
    label: 'Containment',
    shortLabel: 'Plan',
    icon: ShieldAlert,
    description: 'Recommended containment strategy, candidate ranking, and baseline comparison',
  },
  {
    id: 'analytics',
    label: 'Analytics',
    shortLabel: 'Charts',
    icon: BarChart3,
    description: 'Fire spread progression, resource utilisation, and environmental forcing',
  },
  {
    id: 'blackout',
    label: 'BLACKOUT Intel',
    shortLabel: 'Intel',
    icon: Radar,
    description: 'Causal sensor replay, reconstructed state beliefs, +30/+60m forecasts, and advisory',
  },
  {
    id: 'provenance',
    label: 'Data & Trust',
    shortLabel: 'Data',
    icon: Database,
    description: 'Data provenance, quality warnings, validation status, and audit records',
  },
];

export function SidebarNav() {
  const { activeView, setActiveView, terrain } = useCommand();
  const warningCount =
    terrain?.validation_findings.filter((f) => f.severity === 'WARNING' || f.severity === 'ERROR')
      .length ?? 0;

  return (
    <nav
      aria-label="Primary workspace navigation"
      className="flex shrink-0 border-t border-border-subtle bg-surface md:w-[78px] md:flex-col md:border-r md:border-t-0"
    >
      <div className="flex flex-1 items-center justify-around gap-1 px-2 py-1 md:flex-col md:justify-start md:gap-2 md:px-2 md:py-3">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveView(item.id)}
              title={item.description}
              aria-current={active ? 'page' : undefined}
              className={`group relative flex cursor-pointer flex-col items-center justify-center gap-1 rounded-lg px-3 py-2 transition-colors md:w-full md:px-1 md:py-2.5 ${
                active
                  ? 'bg-elevated text-text-primary'
                  : 'text-text-muted hover:bg-muted/70 hover:text-text-secondary'
              }`}
            >
              {active && (
                <span
                  aria-hidden="true"
                  className="absolute left-1/2 top-0 h-[3px] w-8 -translate-x-1/2 rounded-full bg-accent md:left-0 md:top-1/2 md:h-7 md:w-[3px] md:translate-x-0 md:-translate-y-1/2"
                />
              )}
              <Icon
                className={`h-[19px] w-[19px] transition-colors ${
                  active ? 'text-accent-bright' : 'text-text-muted group-hover:text-text-secondary'
                }`}
                strokeWidth={1.75}
                aria-hidden="true"
              />
              <span className="text-[12px] font-medium tracking-tight whitespace-nowrap">
                {item.shortLabel}
              </span>
              {item.id === 'provenance' && warningCount > 0 && (
                <span
                  aria-label={`${warningCount} data quality warnings`}
                  className="absolute right-1 top-1.5 flex h-4 min-w-[16px] items-center justify-center rounded-full border border-[#7C5A21] bg-[#2B2111] px-1 font-mono text-[10px] font-semibold text-[#F0C46D] md:right-1.5 md:top-1"
                >
                  {warningCount}
                </span>
              )}
            </button>
          );
        })}
      </div>

      <div className="hidden border-t border-border-subtle py-2.5 text-center md:block">
        <span
          className="font-mono text-[10px] font-medium text-text-dim tabular-nums"
          title="64×64 canonical simulation grid (100 m/cell)"
        >
          64×64
        </span>
      </div>
    </nav>
  );
}
