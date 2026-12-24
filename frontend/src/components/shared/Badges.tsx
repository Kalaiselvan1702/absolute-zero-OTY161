import {
  ArrowRight,
  Ban,
  CheckCircle2,
  Clock,
  Navigation,
  Shield,
} from 'lucide-react';
import type { ProvenanceKind, UnitStatus } from '../../types/fireline';
import { PROVENANCE_STYLES, UNIT_STATUS_COLORS } from '../../utils/colorScales';

export function ProvenanceBadge({
  kind,
  compact = false,
}: {
  kind: ProvenanceKind;
  compact?: boolean;
}) {
  const st = PROVENANCE_STYLES[kind] ?? PROVENANCE_STYLES.UNKNOWN;
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border font-sans font-medium tracking-[0.02em] whitespace-nowrap ${st.bg} ${st.text} ${st.border} ${
        compact ? 'px-1.5 py-0.5 text-[10px] leading-tight' : 'px-2 py-0.5 text-[11px] leading-tight'
      }`}
    >
      <span aria-hidden="true" className="text-[9px] leading-none opacity-85">
        {st.glyph}
      </span>
      <span>{st.label}</span>
    </span>
  );
}

const UNIT_STATUS_ICON: Record<UnitStatus, typeof CheckCircle2> = {
  AVAILABLE: CheckCircle2,
  DISPATCHED: Navigation,
  MOVING: ArrowRight,
  SUPPRESSING: Shield,
  COOLDOWN: Clock,
  UNAVAILABLE: Ban,
};

export function UnitStatusPill({ status }: { status: UnitStatus }) {
  const st = UNIT_STATUS_COLORS[status];
  const Icon = UNIT_STATUS_ICON[status];
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-sans text-[11px] font-medium whitespace-nowrap ${st.bg} ${st.text} ${st.border}`}
    >
      <Icon className="h-3 w-3 shrink-0" strokeWidth={2} aria-hidden="true" />
      <span>{st.label}</span>
    </span>
  );
}
