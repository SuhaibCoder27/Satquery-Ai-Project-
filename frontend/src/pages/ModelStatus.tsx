import { useCallback, useEffect, useState } from "react";

import { ApiError, api } from "../api";
import { Badge, ErrorBanner, PageShell, Skeleton, Spinner, WeightsBadge } from "../components/ui";
import { fmtMs } from "../lib/format";
import type { ModelStatus as Status } from "../types";

export default function ModelStatus() {
  const [st, setSt] = useState<Status | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [warming, setWarming] = useState(false);
  const [warmResult, setWarmResult] = useState<Record<string, string> | null>(null);

  const load = useCallback(() => {
    api.modelStatus().then(setSt).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);
  useEffect(load, [load]);

  const warm = async () => {
    setWarming(true);
    setWarmResult(null);
    try {
      setWarmResult(await api.warmup());
      load();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setWarming(false);
    }
  };

  return (
    <PageShell
      title="Model status"
      subtitle="Which models are loaded, where they run, and whether they use fine-tuned or public pretrained weights."
      actions={
        <button className="btn-primary" onClick={() => void warm()} disabled={warming}>
          {warming ? <Spinner label="Loading models" /> : null} Load all models now
        </button>
      }
    >
      {error && <div className="mb-3"><ErrorBanner message={error} onClose={() => setError(null)} /></div>}
      {warmResult && (
        <ul className="mb-4 space-y-1 text-xs">
          {Object.entries(warmResult).map(([k, v]) => (
            <li key={k}><span className="font-mono">{k}</span>: <span className={v === "ok" ? "text-ok" : "text-danger"}>{v === "ok" ? "loaded" : v}</span></li>
          ))}
        </ul>
      )}
      {!st && <Skeleton className="h-40" />}
      {st && (
        <div className="space-y-6">
          <section className="panel p-4" aria-label="Router and composer LLM">
            <h2 className="mb-2 text-base font-semibold">Router and composer LLM</h2>
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={st.llm.available ? "ok" : "danger"}>{st.llm.available ? "Ollama running" : "Ollama unavailable"}</Badge>
              <span className="font-mono text-sm">{st.llm.model}</span>
              <span className="text-xs text-muted">{st.llm.url}</span>
              <Badge>router {st.llm.router_enabled ? "on" : "off"}</Badge>
              <Badge>composer {st.llm.composer_enabled ? "on" : "off"}</Badge>
            </div>
            {st.llm.reason && <p className="mt-2 text-sm text-warn">{st.llm.reason}. The rule-based router and template composer are used instead.</p>}
            <p className="mt-2 text-xs text-muted">Runs on profile <b>{st.profile}</b> ({st.cuda ? "CUDA GPU detected" : "CPU only"}).</p>
          </section>

          <section aria-label="Vision models">
            <h2 className="mb-2 text-base font-semibold">Specialist models</h2>
            <div className="panel overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-line text-left text-xs text-muted">
                    <th className="px-3 py-2 font-medium">Model</th><th className="px-3 py-2 font-medium">Task</th>
                    <th className="px-3 py-2 font-medium">State</th><th className="px-3 py-2 font-medium">Device</th>
                    <th className="px-3 py-2 font-medium">Weights</th><th className="px-3 py-2 font-medium">Calls</th>
                    <th className="px-3 py-2 font-medium">Avg latency</th><th className="px-3 py-2 font-medium">Fine-tuned weights path</th>
                  </tr>
                </thead>
                <tbody>
                  {st.models.map((m) => (
                    <tr key={m.key} className="border-b border-line/60 align-top last:border-0">
                      <td className="px-3 py-2"><div className="font-medium">{m.label}</div>{m.model_name && <div className="text-xs text-muted">{m.model_name}</div>}</td>
                      <td className="px-3 py-2 text-muted">{m.task}</td>
                      <td className="px-3 py-2">
                        {m.error ? <Badge tone="danger" title={m.error}>load failed</Badge> : m.loaded ? <Badge tone="ok">loaded{m.load_ms ? ` (${fmtMs(m.load_ms)})` : ""}</Badge> : <Badge>not loaded yet</Badge>}
                      </td>
                      <td className="px-3 py-2 font-mono text-xs">{m.device}</td>
                      <td className="px-3 py-2"><WeightsBadge finetuned={m.weights === "fine-tuned"} /></td>
                      <td className="px-3 py-2">{m.calls}</td>
                      <td className="px-3 py-2">{fmtMs(m.avg_latency_ms)}</td>
                      <td className="px-3 py-2 font-mono text-xs text-muted">{m.finetuned_path}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-2 text-xs text-muted">Models load lazily on first use. “Pretrained” means public weights are used because no fine-tuned weights were found at the path shown (see docs/TRAINING.md).</p>
          </section>

          <section aria-label="Tools">
            <h2 className="mb-2 text-base font-semibold">Tool registry ({st.tools.length})</h2>
            <ul className="grid gap-2 md:grid-cols-2">
              {st.tools.map((t) => (
                <li key={t.name} className="panel p-3">
                  <div className="font-mono text-sm font-semibold">{t.name}</div>
                  <p className="mt-1 text-xs text-muted">{t.description}</p>
                </li>
              ))}
            </ul>
          </section>
        </div>
      )}
    </PageShell>
  );
}
