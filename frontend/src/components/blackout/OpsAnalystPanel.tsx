import { useRef, useState } from 'react';
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Loader2,
  Send,
  ShieldAlert,
  Sparkles,
  WifiOff,
} from 'lucide-react';
import { BackendUnavailableError, FirelineApiError, firelineApiClient } from '../../api/client';
import type { AnalystApiResponse } from '../../types/fireline';

const PROMPT_CHIPS: string[] = [
  'Explain current checkpoint state',
  'Why is this forecast PRIOR_ONLY?',
  'Which observations are missing or delayed?',
  "Explain this selected cell's uncertainty",
  'Explain the advisory comparison',
];

const AI_LABEL = 'AI-GENERATED EXPLANATION — NOT A DISPATCH COMMAND';

function SectionList({ title, items }: { title: string; items?: string[] }) {
  if (!items || items.length === 0) return null;
  return (
    <div>
      <div className="text-[11px] font-semibold tracking-wide text-text-secondary uppercase">
        {title}
      </div>
      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[12px] leading-snug text-text-secondary">
        {items.map((item, i) => (
          <li key={`${title}-${i}`}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

export function OpsAnalystPanel({
  scenarioId,
  checkpointStep,
  selectedCell,
}: {
  scenarioId: 'CAL01' | 'BLIND01' | 'BLIND02';
  checkpointStep: number;
  selectedCell: [number, number] | null;
}) {
  const [open, setOpen] = useState(false);
  const [question, setQuestion] = useState('');
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<AnalystApiResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<{ code: string; message: string } | null>(null);
  const inFlightRef = useRef(false);

  async function submitQuestion(textToSend?: string) {
    const q = (textToSend ?? question).trim();
    if (!q || pending || inFlightRef.current) return;
    inFlightRef.current = true;
    setPending(true);
    setErrorMsg(null);
    setResult(null);

    try {
      const data = await firelineApiClient.askOpsAnalyst({
        scenario_id: scenarioId,
        checkpoint_step: checkpointStep,
        question: q,
        selected_cell: selectedCell,
      });
      if (!data || data.status === 'ERROR' || data.status === 'UNAVAILABLE') {
        setErrorMsg({
          code: data?.error_code ?? 'UNAVAILABLE',
          message:
            data?.message ??
            'Adaption OPS Analyst service is unavailable. Core FIRELINE remains usable.',
        });
      } else {
        setResult(data);
      }
    } catch (err) {
      if (err instanceof FirelineApiError) {
        setErrorMsg({ code: err.errorCode, message: err.message });
      } else if (err instanceof BackendUnavailableError) {
        setErrorMsg({ code: 'BACKEND_UNAVAILABLE', message: err.message });
      } else {
        setErrorMsg({
          code: 'OFFLINE_OR_UNAVAILABLE',
          message:
            'Local OPS Analyst backend is unreachable. Core FIRELINE maps and replay require the live Python backend.',
        });
      }
    } finally {
      inFlightRef.current = false;
      setPending(false);
    }
  }

  return (
    <section
      aria-label="FIRELINE OPS Analyst"
      className="rounded-xl border border-border-subtle bg-surface"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full cursor-pointer items-center justify-between gap-2 px-3.5 py-2.5 text-left"
      >
        <div className="flex flex-wrap items-center gap-2">
          <Sparkles className="h-4 w-4 text-accent-bright" aria-hidden="true" />
          <span className="text-[13px] font-semibold text-text-primary">
            FIRELINE OPS ANALYST
          </span>
          <span className="rounded border border-[#856124] bg-[#342815] px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#F2C36B]">
            OPTIONAL · READ-ONLY
          </span>
        </div>
        {open ? (
          <ChevronUp className="h-4 w-4 text-text-muted" aria-hidden="true" />
        ) : (
          <ChevronDown className="h-4 w-4 text-text-muted" aria-hidden="true" />
        )}
      </button>

      {open && (
        <div className="flex flex-col gap-3 border-t border-border-subtle p-3.5">
          {/* Persistent AI Disclaimer */}
          <div className="flex items-start gap-2 rounded-lg border border-[#856124] bg-[#2B2111] px-2.5 py-2 text-[11px] text-[#F4CD84]">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <div>
              <div className="font-mono text-[10px] font-semibold">{AI_LABEL}</div>
              <div className="mt-0.5 text-[10px] text-[#DEC089]">
                No auto-calls. One request runs only when you click Ask Analyst. Zero keys stored in the browser.
              </div>
            </div>
          </div>

          {/* Prompt Chips */}
          <div className="flex flex-wrap gap-1.5">
            {PROMPT_CHIPS.map((chip) => (
              <button
                key={chip}
                type="button"
                disabled={pending}
                onClick={() => setQuestion(chip)}
                className="cursor-pointer rounded-md border border-border-subtle bg-elevated px-2 py-1 text-[10px] text-text-secondary transition-colors hover:border-accent hover:text-text-primary disabled:cursor-not-allowed disabled:opacity-50"
              >
                {chip}
              </button>
            ))}
          </div>

          {/* Question Input + Explicit Submit */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void submitQuestion();
            }}
            className="flex flex-col gap-2 sm:flex-row"
          >
            <input
              type="text"
              value={question}
              maxLength={500}
              disabled={pending}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={`Ask about ${scenarioId} T${checkpointStep}${selectedCell ? ` cell (${selectedCell[0]},${selectedCell[1]})` : ''}…`}
              aria-label="Operator question for FIRELINE OPS Analyst"
              className="min-w-0 flex-1 rounded-lg border border-border-subtle bg-elevated px-3 py-1.5 text-[12px] text-text-primary placeholder:text-text-dim focus:border-accent focus:outline-none disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={pending || question.trim().length === 0}
              className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-[12px] font-semibold text-[#0A0F15] transition-colors hover:bg-accent-bright disabled:cursor-not-allowed disabled:opacity-50"
            >
              {pending ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Analyzing…
                </>
              ) : (
                <>
                  <Send className="h-3.5 w-3.5" aria-hidden="true" />
                  Ask Analyst
                </>
              )}
            </button>
          </form>

          {/* Error / Offline / Unconfigured State */}
          {errorMsg && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg border border-[#6E3A36] bg-[#241615] p-2.5 text-[11px] text-[#F2B5AF]"
            >
              {errorMsg.code === 'OFFLINE_OR_UNAVAILABLE' || errorMsg.code === 'DISABLED' ? (
                <WifiOff className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              ) : (
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              )}
              <div>
                <div className="font-mono text-[10px] font-semibold">{errorMsg.code}</div>
                <div className="mt-0.5">{errorMsg.message}</div>
              </div>
            </div>
          )}

          {/* Completed Explanatory Response (escaped React text only, never raw HTML) */}
          {result && result.content && (
            <div className="flex flex-col gap-2.5 rounded-lg border border-border-subtle bg-elevated p-3">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border-subtle pb-2 font-mono text-[10px] text-text-muted">
                <span>
                  {result.provenance?.scenario_id ?? scenarioId} · T{result.provenance?.checkpoint_step ?? checkpointStep} · {result.model_id}
                </span>
                <span>
                  {result.status.toUpperCase()} · {result.response_format}
                  {result.cached ? ' · CACHED' : ''}
                  {typeof result.latency_ms === 'number' ? ` · ${result.latency_ms.toFixed(0)}ms` : ''}
                </span>
              </div>

              {result.response_format === 'STRUCTURED_JSON' ? (
                <div className="flex flex-col gap-2">
                  <p className="text-[12px] leading-relaxed text-text-primary">
                    {result.content.situation_summary}
                  </p>
                  <SectionList title="Verified Findings" items={result.content.verified_findings} />
                  <SectionList title="Estimates & Readiness" items={result.content.estimates_and_readiness} />
                  <SectionList title="Uncertainties" items={result.content.uncertainties} />
                  <SectionList title="Operational Implications (Non-Command)" items={result.content.operational_implications} />
                  <SectionList title="Unknowns" items={result.content.unknowns} />
                  <SectionList title="Limitations" items={result.content.limitations} />
                  {result.content.evidence_refs && result.content.evidence_refs.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-1">
                      {result.content.evidence_refs.map((ref) => (
                        <span
                          key={ref}
                          className="rounded border border-border-subtle bg-surface px-1.5 py-0.5 font-mono text-[9px] text-text-muted"
                        >
                          {ref}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <pre className="whitespace-pre-wrap break-words font-sans text-[12px] leading-relaxed text-text-secondary">
                  {result.content.raw_text}
                </pre>
              )}

              <div className="border-t border-border-subtle pt-1.5 font-mono text-[9px] text-text-dim">
                {result.ai_generated_label ?? AI_LABEL}
                {result.generated_utc ? ` · ${result.generated_utc}` : ''}
                {result.usage?.total_tokens != null ? ` · ${result.usage.total_tokens} tok` : ''}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
