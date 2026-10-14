import { useEffect, useState } from "react";

import { ApiError, api } from "../api";
import { GroupedBars } from "../components/charts";
import { EmptyState, ErrorBanner, PageShell, Skeleton } from "../components/ui";
import { deriveCharts, summaryRows } from "../lib/evalCharts";
import { fmtDate, titleCase } from "../lib/format";
import type { EvalFile, EvalResults } from "../types";

function fmtFor(kind: "ratio" | "ms" | "value") {
  if (kind === "ratio") return (v: number) => `${(v * 100).toFixed(v === 1 || v === 0 ? 0 : 1)}%`;
  if (kind === "ms") return (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)}s` : `${Math.round(v)}`);
  return (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(3));
}

function ResultCard({ file }: { file: EvalFile }) {
  const charts = deriveCharts(file.data);
  const rows = summaryRows(file.data);
  return (
    <section className="panel p-4" aria-label={file.name}>
      <div className="mb-3 flex items-baseline justify-between gap-3">
        <h2 className="text-base font-semibold">{titleCase(file.name)}</h2>
        <span className="text-xs text-muted">{file.name}.json · {fmtDate(file.modified)}</span>
      </div>
      {rows.length > 0 && (
        <dl className="mb-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5 text-xs">
          {rows.map(([k, v]) => (
            <div key={k} className="contents"><dt className="text-muted">{titleCase(k)}</dt><dd className="break-all font-mono">{v}</dd></div>
          ))}
        </dl>
      )}
      <div className="grid gap-4 md:grid-cols-2">
        {charts.map((c) => (
          <GroupedBars
            key={c.title}
            title={c.title}
            categories={c.categories}
            series={c.series}
            format={fmtFor(c.kind)}
            max={c.kind === "ratio" ? 1 : undefined}
          />
        ))}
      </div>
      <details className="mt-3">
        <summary className="cursor-pointer text-xs font-medium text-accent">Raw JSON</summary>
        <pre className="mt-2 max-h-72 overflow-auto rounded bg-raised p-3 text-[11px]">{JSON.stringify(file.data, null, 2)}</pre>
      </details>
    </section>
  );
}

export default function Evaluation() {
  const [res, setRes] = useState<EvalResults | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.evaluation().then(setRes).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);

  return (
    <PageShell
      title="Evaluation dashboard"
      subtitle="Every number here is read from evaluation/results/*.json, which only the evaluation scripts write. Nothing is hard-coded."
    >
      {error && <ErrorBanner message={error} onClose={() => setError(null)} />}
      {!res && !error && <Skeleton className="h-48" />}
      {res && res.files.length === 0 && res.charts.length === 0 && (
        <div className="panel">
          <EmptyState title="No evaluation results yet">
            Run the evaluation scripts from the repository root, then reload this page:
            <pre className="mt-3 rounded bg-raised p-3 text-left font-mono text-xs">{res.how_to_run.join("\n")}</pre>
          </EmptyState>
        </div>
      )}
      <div className="space-y-5">
        {res?.files.map((f) => <ResultCard key={f.name} file={f} />)}
        {res && res.charts.length > 0 && (
          <section aria-label="Charts from the evaluation scripts">
            <h2 className="mb-2 text-base font-semibold">Chart images (for the report)</h2>
            <div className="grid gap-4 md:grid-cols-2">
              {res.charts.map((c) => (
                <figure key={c} className="panel m-0 p-2">
                  <img src={`/api/evaluation/charts/${c}`} alt={c.replace(/_/g, " ").replace(".png", "")} className="w-full rounded" />
                  <figcaption className="mt-1 text-xs text-muted">{c}</figcaption>
                </figure>
              ))}
            </div>
          </section>
        )}
      </div>
    </PageShell>
  );
}
