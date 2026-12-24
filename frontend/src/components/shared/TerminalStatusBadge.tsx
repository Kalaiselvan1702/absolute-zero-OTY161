import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Clock,
  CloudOff,
  Flame,
  ShieldCheck,
} from 'lucide-react';
import type { IncidentTerminalStatus, VerifiedExtinctionStatus } from '../../types/fireline';

export interface TerminalStatusMeta {
  label: string;
  shortLabel: string;
  description: string;
  extinguished: boolean;
  badgeClass: string;
  panelClass: string;
  icon: typeof Activity;
}

export const TERMINAL_STATUS_META: Record<IncidentTerminalStatus, TerminalStatusMeta> = {
  EXTINGUISHED: {
    label: 'Extinguished',
    shortLabel: 'Extinguished',
    description:
      'Zero active burning cells, zero persisting fronts, and zero scheduled future ignitions.',
    extinguished: true,
    badgeClass: 'border-[#2E7563] bg-[#122923] text-[#7DD9BE]',
    panelClass: 'border-[#2E7563] bg-[#10221D] text-[#B8EDE0]',
    icon: CheckCircle2,
  },
  CONTAINED: {
    label: 'Contained (Not Extinguished)',
    shortLabel: 'Contained ≠ Ext.',
    description:
      'Zero reachable unburned fuel outside perimeter, but active interior fire or persisting fronts remain.',
    extinguished: false,
    badgeClass: 'border-[#39728C] bg-[#132631] text-[#94CFE9]',
    panelClass: 'border-[#39728C] bg-[#11202A] text-[#B9E2F5]',
    icon: ShieldCheck,
  },
  ACTIVE: {
    label: 'Active Incident',
    shortLabel: 'Active',
    description:
      'Active burning perimeter remains uncontained with viable suppression resources tracked.',
    extinguished: false,
    badgeClass: 'border-[#7C3B1C] bg-[#261710] text-[#F5B076]',
    panelClass: 'border-[#7C3B1C] bg-[#20140E] text-[#F7CCA5]',
    icon: Flame,
  },
  RESOURCE_LIMITED: {
    label: 'Resource Limited',
    shortLabel: 'Resource Ltd.',
    description:
      'Deliverable fleet capacity or refill pipeline is exhausted against active suppression demand.',
    extinguished: false,
    badgeClass: 'border-[#8C6423] bg-[#2B2111] text-[#F5C975]',
    panelClass: 'border-[#8C6423] bg-[#241B0E] text-[#F7DFB2]',
    icon: AlertTriangle,
  },
  UNREACHABLE: {
    label: 'Unreachable Fire',
    shortLabel: 'Unreachable',
    description:
      'Active fire is isolated behind permanent water or terrain barriers for all available units.',
    extinguished: false,
    badgeClass: 'border-[#8A3531] bg-[#2B1514] text-[#F2A6A2]',
    panelClass: 'border-[#8A3531] bg-[#241312] text-[#F7C7C3]',
    icon: AlertOctagon,
  },
  UNSAFE_TO_ATTACK: {
    label: 'Unsafe to Attack',
    shortLabel: 'Unsafe',
    description:
      'Required suppression tasks exceed crew safety thresholds or burnout feasibility bounds.',
    extinguished: false,
    badgeClass: 'border-[#8A3531] bg-[#2B1514] text-[#F2A6A2]',
    panelClass: 'border-[#8A3531] bg-[#241312] text-[#F7C7C3]',
    icon: AlertOctagon,
  },
  HORIZON_REACHED: {
    label: 'Horizon Reached',
    shortLabel: 'Horizon End',
    description:
      'Configured operational horizon limit reached while uncontained fire or unburned fuel remains.',
    extinguished: false,
    badgeClass: 'border-[#575091] bg-[#22203B] text-[#C5BDF2]',
    panelClass: 'border-[#575091] bg-[#1B1930] text-[#DCD7FA]',
    icon: Clock,
  },
  WEATHER_INPUT_EXHAUSTED: {
    label: 'Weather Exhausted',
    shortLabel: 'Wx Exhausted',
    description:
      'Valid observed or causal forecast weather inputs ended; simulation paused cleanly without extrapolation.',
    extinguished: false,
    badgeClass: 'border-[#8A5A1E] bg-[#33220E] text-[#F5C16C]',
    panelClass: 'border-[#8A5A1E] bg-[#261A0B] text-[#F7D79E]',
    icon: CloudOff,
  },
};

export function TerminalStatusBadge({
  status,
  detail,
  compact = false,
}: {
  status: IncidentTerminalStatus;
  detail?: string | null;
  compact?: boolean;
}) {
  const meta = TERMINAL_STATUS_META[status] ?? TERMINAL_STATUS_META.ACTIVE;
  const Icon = meta.icon;
  return (
    <span
      title={detail ? `${meta.label}: ${detail}` : `${meta.label} — ${meta.description}`}
      className={`inline-flex items-center gap-1 rounded-md border font-sans font-semibold tracking-[0.02em] whitespace-nowrap ${meta.badgeClass} ${
        compact ? 'px-1.5 py-0.5 text-[10px]' : 'px-2 py-0.5 text-[11px]'
      }`}
    >
      <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span>{compact ? meta.shortLabel : meta.label}</span>
    </span>
  );
}

export const VERIFIED_STATUS_META: Record<
  VerifiedExtinctionStatus,
  { label: string; shortLabel: string; description: string; badgeClass: string; icon: typeof Activity }
> = {
  VERIFIED_EXTINCTION: {
    label: 'Verified Extinction',
    shortLabel: 'Extinct (Verified)',
    description:
      'Zero active burning cells, zero persisting fronts, zero scheduled ignitions, and no residual mop-up demand.',
    badgeClass: 'border-[#2E7563] bg-[#122923] text-[#7DD9BE]',
    icon: CheckCircle2,
  },
  CONTAINED: {
    label: 'Contained (Not Extinguished)',
    shortLabel: 'Contained ≠ Ext.',
    description:
      'Zero reachable unburned fuel outside perimeter, while active interior burning or persisting fronts remain.',
    badgeClass: 'border-[#39728C] bg-[#132631] text-[#94CFE9]',
    icon: ShieldCheck,
  },
  MOP_UP: {
    label: 'Mop-Up Active',
    shortLabel: 'Mop-Up',
    description:
      'Perimeter contained or residual embers tracked; mop-up verification still open before verified extinction.',
    badgeClass: 'border-[#6B7036] bg-[#222412] text-[#DCE08D]',
    icon: Activity,
  },
  RESIDUAL_BURNING: {
    label: 'Residual Burning',
    shortLabel: 'Residual Fire',
    description:
      'Low-count residual burning cells remain inside containment boundary; not yet extinguished.',
    badgeClass: 'border-[#854F24] bg-[#291A10] text-[#F5B97E]',
    icon: Flame,
  },
  SUPPRESSED: {
    label: 'Suppressed Front',
    shortLabel: 'Suppressed',
    description: 'Targeted front cells suppressed; monitoring remaining perimeter and pending ignitions.',
    badgeClass: 'border-[#2E7563] bg-[#112422] text-[#7CE2D6]',
    icon: ShieldCheck,
  },
  ACTIVE: {
    label: 'Active Incident',
    shortLabel: 'Active',
    description: 'Active burning perimeter remains uncontained.',
    badgeClass: 'border-[#7C3B1C] bg-[#261710] text-[#F5B076]',
    icon: Flame,
  },
  RESOURCE_LIMITED: {
    label: 'Resource Limited',
    shortLabel: 'Resource Ltd.',
    description: 'Deliverable fleet capacity or reserve pipeline exhausted against active demand.',
    badgeClass: 'border-[#8C6423] bg-[#2B2111] text-[#F5C975]',
    icon: AlertTriangle,
  },
  UNREACHABLE: {
    label: 'Unreachable Fire',
    shortLabel: 'Unreachable',
    description: 'Active fire is isolated behind permanent water or terrain barriers.',
    badgeClass: 'border-[#8A3531] bg-[#2B1514] text-[#F2A6A2]',
    icon: AlertOctagon,
  },
  UNSAFE_TO_ATTACK: {
    label: 'Unsafe to Attack',
    shortLabel: 'Unsafe',
    description: 'Required suppression tasks exceed crew safety or burnout feasibility bounds.',
    badgeClass: 'border-[#8A3531] bg-[#2B1514] text-[#F2A6A2]',
    icon: AlertOctagon,
  },
  HORIZON_REACHED: {
    label: 'Horizon Reached',
    shortLabel: 'Horizon End',
    description: 'Configured operational horizon reached while fire or unburned fuel remains.',
    badgeClass: 'border-[#575091] bg-[#22203B] text-[#C5BDF2]',
    icon: Clock,
  },
  WEATHER_INPUT_EXHAUSTED: {
    label: 'Weather Exhausted',
    shortLabel: 'Wx Exhausted',
    description: 'Valid observed or causal forecast weather inputs ended; simulation paused cleanly.',
    badgeClass: 'border-[#8A5A1E] bg-[#33220E] text-[#F5C16C]',
    icon: CloudOff,
  },
};

export function VerifiedExtinctionBadge({
  status,
  detail,
  compact = false,
}: {
  status: VerifiedExtinctionStatus;
  detail?: string | null;
  compact?: boolean;
}) {
  const meta = VERIFIED_STATUS_META[status] ?? VERIFIED_STATUS_META.ACTIVE;
  const Icon = meta.icon;
  return (
    <span
      title={detail ? `${meta.label}: ${detail}` : `${meta.label} — ${meta.description}`}
      className={`inline-flex items-center gap-1 rounded-md border font-sans font-semibold tracking-[0.02em] whitespace-nowrap ${meta.badgeClass} ${
        compact ? 'px-1.5 py-0.5 text-[10px]' : 'px-2 py-0.5 text-[11px]'
      }`}
    >
      <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span>{compact ? meta.shortLabel : meta.label}</span>
    </span>
  );
}
