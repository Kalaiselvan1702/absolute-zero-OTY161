import { AlertTriangle } from 'lucide-react';
import { useCommand } from '../../state/CommandContext';
import { compassLabelFromDeg } from '../../utils/format';

/** Compact live meteorological Wind FROM -> propagation TO compass synced to current step. */
export function WindCompass() {
  const { terrain, currentStep, scenario, dataMode } = useCommand();
  if (!terrain) return null;

  if (dataMode === 'MODE_B_REAL_CONTEXT') {
    return (
      <div
        className="flex items-center gap-2 rounded-lg border border-border-subtle bg-surface px-3 py-2 font-mono text-[11px] text-text-dim"
        title="Context-only Mode B omits estimated weather forcing. ERA5-Land observed weather is not populated offline."
      >
        <svg
          width="32"
          height="32"
          viewBox="0 0 44 44"
          aria-hidden="true"
          className="shrink-0 opacity-50"
        >
          <circle cx="22" cy="22" r="19" fill="#0B1117" stroke="#374857" strokeWidth="1.2" strokeDasharray="3 3" />
          <text x="22" y="25" textAnchor="middle" fill="#7F919E" fontSize="9" fontFamily="monospace">
            N/A
          </text>
        </svg>
        <div className="leading-snug">
          <div className="font-semibold text-text-secondary">Wind: N/A</div>
          <div>No observed weather</div>
        </div>
      </div>
    );
  }

  const w = terrain.weather[Math.min(currentStep, terrain.weather.length - 1)];
  if (!w) return null;

  const isPostShift =
    scenario?.wind_shift_step !== null &&
    scenario?.wind_shift_step !== undefined &&
    currentStep >= scenario.wind_shift_step;

  const toAngle = w.wind_direction_to_deg;

  return (
    <div
      className={`flex items-center gap-2.5 rounded-lg border bg-surface px-3 py-2 ${
        isPostShift ? 'border-[#8C6423]' : 'border-border-strong'
      }`}
    >
      <svg
        width="44"
        height="44"
        viewBox="0 0 44 44"
        aria-label={`Wind propagation arrow pointing toward ${Math.round(toAngle)} degrees`}
        className="shrink-0"
      >
        <circle cx="22" cy="22" r="19" fill="#0B1117" stroke="#374857" strokeWidth="1.2" />
        <text x="22" y="9" textAnchor="middle" fill="#93A4B0" fontSize="6.5" fontFamily="monospace" fontWeight="600">
          N
        </text>
        <text x="37" y="24" textAnchor="middle" fill="#7F919E" fontSize="6" fontFamily="monospace">
          E
        </text>
        <text x="22" y="39" textAnchor="middle" fill="#7F919E" fontSize="6" fontFamily="monospace">
          S
        </text>
        <text x="7" y="24" textAnchor="middle" fill="#7F919E" fontSize="6" fontFamily="monospace">
          W
        </text>
        <g transform={`rotate(${toAngle} 22 22)`}>
          <line
            x1="22"
            y1="31"
            x2="22"
            y2="13"
            stroke={isPostShift ? '#F0B44C' : '#64B0E0'}
            strokeWidth="2.2"
            strokeLinecap="round"
          />
          <polygon points="22,9.5 17.5,16.5 26.5,16.5" fill={isPostShift ? '#F0B44C' : '#64B0E0'} />
        </g>
      </svg>

      <div className="leading-snug font-mono text-[11px] tabular-nums">
        <div className="flex items-center gap-1.5">
          <span className="text-[12px] font-semibold text-text-primary">
            {w.wind_speed_m_s.toFixed(1)} m/s
          </span>
          {dataMode === 'MODE_C_REAL_DEMO_SIM' && (
            <span className="rounded border border-[#39728C] bg-[#182E3A] px-1 py-0.5 text-[9px] font-semibold text-[#98D2EB]">
              EST
            </span>
          )}
          {isPostShift && (
            <span className="inline-flex items-center gap-0.5 rounded border border-[#8C6423] bg-[#362916] px-1 py-0.5 text-[10px] font-semibold text-[#F5C975]">
              <AlertTriangle className="h-2.5 w-2.5" aria-hidden="true" />
              SHIFT
            </span>
          )}
        </div>
        <div className="text-text-muted">
          FROM {Math.round(w.wind_direction_from_deg)}° {compassLabelFromDeg(w.wind_direction_from_deg)}
        </div>
        <div className="text-[#8AC8EE]">
          TO {Math.round(w.wind_direction_to_deg)}° {compassLabelFromDeg(w.wind_direction_to_deg)}
        </div>
      </div>
    </div>
  );
}
