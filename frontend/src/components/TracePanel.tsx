import { useState } from "react";

import { fmtMs, fmtValue, titleCase } from "../lib/format";
import { activeTurn, useStore } from "../store";
import type { Step } from "../types";
import { Badge, EmptyState, Spinner, WeightsBadge } from "./ui";

function StatusIcon({ status }: { status: Step["status"] }) {
  if (status === "running") return <Spinner label="Running" />;
  if (status === "ok") return <span aria-label="Finished" className="text-ok">●</span>;
  return <span aria-label="Failed" className="text-danger">●</span>;
}

function Metrics({ metrics }: { metrics: Record<string, unknown> }) {
  const rows = Object.entries(metrics).filter(([, v]) => v != null);
  return (
    <table className="w-full text-xs">
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k} className="border-t border-line/60 align-top">
            <th scope="row" className="py-1 pr-2 text-left font-normal text-muted">{titleCase(k)}</th>
            <td className="py-1 font-mono">
              {typeof v === "object" ? (
                <div className="space-y-0.5">
                  {Object.entries(v as Record<string, unknown>).map(([kk, vv]) => (
                    <div key={kk}><span className="text-muted">{kk}:</span> {fmtValue(vv)}</div>
                  ))}
                </div>
              ) : (
                fmtValue(v)
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function StepCard({ step, maxMs }: { step: Step; maxMs: number }) {
  const [open, setOpen] = useState(false);
  const args = Object.entries(step.args);
  return (
    <li className="rounded-md border border-line bg-raised p-2.5">
      <div className="flex items-center gap-2">
        <StatusIcon status={step.status} />
        <span className="font-mono text-[13px] font-semibold">{step.tool}</span>
        <span className="ml-auto text-xs text-muted">{step.status === "running" ? "running…" : fmtMs(step.latency_ms)}</span>
      </div>
      {args.length > 0 && (
        <div className="mt-1 break-words font-mono text-[11px] text-muted">{args.map(([k, v]) => `${k}=${JSON.stringify(v)}`).join("  ")}</div>
      )}
      {step.status !== "running" && step.latency_ms != null && maxMs > 0 && (
        <div className="mt-1.5 h-1 rounded bg-line/60" aria-hidden>
          <div className="h-1 rounded bg-accent" style={{ width: `${Math.max(4, (step.latency_ms / maxMs) * 100)}%` }} />
        </div>
      )}
      {step.model_name && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs">
          <span className="text-muted">{step.model_name}</span>
          {step.model_version && <span className="font-mono text-muted">v{step.model_version}</span>}
          <WeightsBadge finetuned={step.used_finetuned} />
        </div>
      )}
      {step.summary && <p className="mt-1.5 text-xs leading-relaxed">{step.summary}</p>}
      {step.error && <p className="mt-1.5 rounded bg-danger/10 px-2 py-1 text-xs text-danger">{step.error}</p>}
      {step.limitations && step.limitations.length > 0 && (
        <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-[11px] text-muted">
          {step.limitations.map((l) => <li key={l}>{l}</li>)}
        </ul>
      )}
      {step.metrics && Object.keys(step.metrics).length > 0 && (
        <div className="mt-2">
          <button className="text-xs font-medium text-accent hover:underline" onClick={() => setOpen(!open)} aria-expanded={open}>
            {open ? "Hide" : "Show"} raw metrics
          </button>
          {open && <div className="mt-1"><Metrics metrics={step.metrics} /></div>}
        </div>
      )}
    </li>
  );
}

export default function TracePanel() {
  const turn = useStore(activeTurn);
  if (!turn) {
    return (
      <EmptyState title="How this answer was made">
        After you ask a question, the router plan, every tool call (with model, latency and pretrained / fine-tuned badge) and its raw
        metrics appear here.
      </EmptyState>
    );
  }
  const maxMs = Math.max(0, ...turn.steps.map((s) => s.latency_ms ?? 0));
  const plan = turn.plan;
  return (
    <div className="h-full overflow-y-auto p-3">
      <h2 className="label mb-2">How this answer was made</h2>
      <p className="mb-3 line-clamp-2 text-sm font-medium" title={turn.question}>{turn.question}</p>

      <section aria-label="Router plan" className="mb-3 rounded-md border border-line bg-raised p-2.5">
        <div className="flex items-center gap-2">
          <span className="label">1 · Router plan</span>
          <span className="ml-auto text-xs text-muted">{plan ? fmtMs(plan.latency_ms) : <Spinner label="Planning" />}</span>
        </div>
        {plan && (
          <div className="mt-1.5 space-y-1.5 text-xs">
            <Badge tone={plan.router === "llm" ? "accent" : "warn"} title={plan.fallback_reason ?? undefined}>
              {plan.router === "llm" ? "local LLM (Ollama)" : "rule-based fallback"}
            </Badge>
            {plan.fallback_reason && <p className="text-muted">Why: {plan.fallback_reason}</p>}
            {plan.unanswerable ? (
              <p className="text-warn">Not answerable from imagery: {plan.unanswerable}</p>
            ) : (
              <ol className="list-decimal space-y-0.5 pl-4 font-mono">
                {plan.steps.map((s) => (
                  <li key={s.step}>{s.tool}{Object.keys(s.args).length ? ` (${Object.entries(s.args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})` : ""}</li>
                ))}
              </ol>
            )}
            {plan.issues.length > 0 && (
              <ul className="list-disc space-y-0.5 pl-4 text-muted">{plan.issues.map((i) => <li key={i}>{i}</li>)}</ul>
            )}
          </div>
        )}
      </section>

      <section aria-label="Tool calls" className="mb-3">
        <div className="label mb-1.5">2 · Tools</div>
        {turn.steps.length === 0 ? (
          <p className="text-xs text-muted">{turn.status === "running" ? "Waiting for the first tool…" : "No tools were run."}</p>
        ) : (
          <ul className="space-y-2">{turn.steps.map((s) => <StepCard key={s.step} step={s} maxMs={maxMs} />)}</ul>
        )}
      </section>

      <section aria-label="Composer" className="rounded-md border border-line bg-raised p-2.5">
        <div className="flex items-center gap-2">
          <span className="label">3 · Answer</span>
          <span className="ml-auto text-xs text-muted">{turn.status === "done" ? fmtMs(turn.composerMs) : ""}</span>
        </div>
        {turn.status === "running" && <p className="mt-1 text-xs text-muted">Writing from tool results…</p>}
        {turn.composer && (
          <div className="mt-1.5 space-y-1 text-xs">
            <Badge tone={turn.composer === "llm" ? "accent" : "warn"}>{turn.composer === "llm" ? "LLM composer" : "template composer"}</Badge>{" "}
            {turn.grounded !== undefined && (
              <Badge tone={turn.grounded ? "ok" : "danger"}>{turn.grounded ? "every number came from a tool" : "numbers not verified"}</Badge>
            )}
            {turn.composerNote && <p className="text-muted">Why template: {turn.composerNote}</p>}
            <p className="text-muted">Total time {fmtMs(turn.latencyMs)}</p>
          </div>
        )}
      </section>
    </div>
  );
}
