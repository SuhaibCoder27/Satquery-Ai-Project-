import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";

import { ApiError, api } from "../api";
import { Badge, EmptyState, ErrorBanner, PageShell, Skeleton } from "../components/ui";
import { fmtDate } from "../lib/format";
import { useStore } from "../store";
import type { SessionSummary } from "../types";

export default function History() {
  const [rows, setRows] = useState<SessionSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const loadSession = useStore((s) => s.loadSession);
  const navigate = useNavigate();

  const refresh = useCallback(() => {
    api.sessions().then(setRows).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);
  useEffect(refresh, [refresh]);

  const open = async (id: string) => {
    await loadSession(id);
    navigate("/");
  };
  const report = async (id: string) => {
    setBusy(id);
    try {
      const blob = await api.report(id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `satquery_report_${id}.pdf`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };
  const remove = async (id: string) => {
    if (!window.confirm("Delete this conversation and its results?")) return;
    try {
      await api.deleteSession(id);
      refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  return (
    <PageShell title="History" subtitle="Past conversations. Open one to see its map layers and trace again, or export a PDF report.">
      {error && <div className="mb-3"><ErrorBanner message={error} onClose={() => setError(null)} /></div>}
      {!rows && <div className="space-y-2"><Skeleton className="h-16" /><Skeleton className="h-16" /></div>}
      {rows && rows.length === 0 && (
        <div className="panel"><EmptyState title="No conversations yet">Ask a question on the Analyse page and it will be saved here.</EmptyState></div>
      )}
      <ul className="space-y-2">
        {rows?.map((s) => (
          <li key={s.id} className="panel flex items-center gap-4 px-4 py-3">
            <div className="min-w-0 flex-1">
              <div className="truncate font-medium">{s.title || "(untitled)"}</div>
              <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-muted">
                <span>{fmtDate(s.created_at)}</span>
                <span>· {s.turn_count} question{s.turn_count === 1 ? "" : "s"}</span>
                {s.image && <Badge>{s.image.filename}</Badge>}
                {s.image && <Badge tone="accent">{s.image.kind}</Badge>}
                {s.before_image && <Badge tone="warn">+ before image</Badge>}
              </div>
            </div>
            <button className="btn-primary" onClick={() => void open(s.id)}>Open</button>
            <button className="btn" onClick={() => void report(s.id)} disabled={busy === s.id || s.turn_count === 0}>
              {busy === s.id ? "Building…" : "PDF report"}
            </button>
            <button className="btn text-danger" onClick={() => void remove(s.id)} aria-label={`Delete conversation ${s.title}`}>Delete</button>
          </li>
        ))}
      </ul>
    </PageShell>
  );
}
