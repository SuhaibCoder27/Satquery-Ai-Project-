import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { ApiError, api } from "../api";
import { Badge, EmptyState, ErrorBanner, PageShell, Skeleton, Spinner } from "../components/ui";
import { fmtDate } from "../lib/format";
import { useStore } from "../store";
import type { WatchArea, WatchCheck } from "../types";

const errMsg = (e: unknown) => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : String(e));

function Alerts({ alerts, onAck }: { alerts: WatchCheck[]; onAck: (id: string) => void }) {
  const loadImage = useStore((s) => s.setImages);
  const navigate = useNavigate();
  const open = async (c: WatchCheck) => {
    if (!c.image_id) return;
    try {
      const r = await fetch(`/api/images/${c.image_id}`);
      if (r.ok) {
        loadImage(await r.json(), null);
        navigate("/");
      }
    } catch {
      /* the backend may have gone away; stay on the page */
    }
  };
  if (!alerts.length) return null;
  return (
    <section aria-label="Alerts" className="mb-6 space-y-2">
      <h2 className="font-display text-lg font-semibold">Alerts</h2>
      {alerts.map((a) => (
        <div key={a.id} role="alert" className="flex flex-wrap items-center gap-3 rounded-md border border-warn/50 bg-warn/10 px-4 py-3">
          <div className="min-w-0 flex-1">
            <div className="font-medium">{a.watch_name ?? "Watch area"}</div>
            <div className="text-sm">{a.message}</div>
          </div>
          {a.image_id && (
            <button className="btn" onClick={() => void open(a)}>
              Open image
            </button>
          )}
          <button className="btn" onClick={() => onAck(a.id)}>
            Dismiss
          </button>
        </div>
      ))}
    </section>
  );
}

function WatchCard({ w, onChange, onError }: { w: WatchArea; onChange: () => void; onError: (m: string) => void }) {
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [history, setHistory] = useState<WatchCheck[] | null>(null);

  const act = async (fn: () => Promise<void>) => {
    setBusy(true);
    setMsg(null);
    try {
      await fn();
    } catch (e) {
      onError(errMsg(e));
    } finally {
      setBusy(false);
      onChange();
    }
  };
  const checkNow = () =>
    act(async () => {
      const r = await api.checkWatch(w.id);
      setMsg(r.check ? r.check.message : r.watch.last_status);
      if (history) setHistory(await api.watchChecks(w.id));
    });
  const toggleHistory = async () => {
    if (history) return setHistory(null);
    try {
      setHistory(await api.watchChecks(w.id));
    } catch (e) {
      onError(errMsg(e));
    }
  };
  const [west, south, east, north] = w.bbox;

  return (
    <article className="panel p-4" aria-label={w.name}>
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-0 flex-1">
          <h3 className="font-semibold">{w.name}</h3>
          <p className="text-sm text-muted">{w.rule}</p>
          <p className="mt-1 text-xs text-muted">
            Box {south.toFixed(4)}, {west.toFixed(4)} to {north.toFixed(4)}, {east.toFixed(4)} · under {w.max_cloud}% cloud
          </p>
        </div>
        <Badge tone={w.last_status === "ALERT" ? "warn" : w.last_error ? "danger" : w.enabled ? "ok" : "neutral"}>
          {!w.enabled ? "paused" : w.last_status === "ALERT" ? "alert" : w.last_error ? "error" : "watching"}
        </Badge>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-sm sm:grid-cols-4">
        <div>
          <dt className="label">Baseline</dt>
          <dd>{w.baseline ? `${w.baseline.value_ha.toLocaleString(undefined, { maximumFractionDigits: 1 })} ha on ${w.baseline.date}` : "set by the next clear scene"}</dd>
        </div>
        <div>
          <dt className="label">Last scene</dt>
          <dd>{w.last_scene_date ?? "-"}</dd>
        </div>
        <div>
          <dt className="label">Last checked</dt>
          <dd>{w.last_checked_at ? fmtDate(w.last_checked_at) : "never"}</dd>
        </div>
        <div>
          <dt className="label">Status</dt>
          <dd className="break-words">{w.last_error ?? w.last_status}</dd>
        </div>
      </dl>

      {msg && <p className="mt-2 rounded-md border border-line bg-raised px-3 py-2 text-sm">{msg}</p>}

      <div className="mt-3 flex flex-wrap gap-2">
        <button className="btn-primary" disabled={busy} onClick={checkNow}>
          {busy ? <Spinner label="Checking" /> : null} Check now
        </button>
        <button className="btn" disabled={busy} onClick={() => void act(async () => void (await api.patchWatch(w.id, { enabled: !w.enabled })))}>
          {w.enabled ? "Pause" : "Resume"}
        </button>
        <button className="btn" disabled={busy} onClick={() => void act(async () => void (await api.resetBaseline(w.id)))} title="The next clear scene becomes the reference">
          Reset baseline
        </button>
        <button className="btn" onClick={() => void toggleHistory()}>
          {history ? "Hide history" : "History"}
        </button>
        <button
          className="btn ml-auto text-danger"
          disabled={busy}
          onClick={() => {
            if (window.confirm(`Delete "${w.name}" and its history?`)) void act(async () => void (await api.deleteWatch(w.id)));
          }}
        >
          Delete
        </button>
      </div>

      {history && (
        <table className="mt-3 w-full text-left text-sm">
          <thead className="text-xs text-muted">
            <tr>
              <th className="py-1 pr-2">Scene</th>
              <th className="pr-2">Area (ha)</th>
              <th className="pr-2">Change</th>
              <th>Result</th>
            </tr>
          </thead>
          <tbody>
            {history.length === 0 && (
              <tr>
                <td colSpan={4} className="py-2 text-muted">
                  No checks yet.
                </td>
              </tr>
            )}
            {history.map((c) => (
              <tr key={c.id} className="border-t border-line">
                <td className="py-1 pr-2">{c.scene_date}</td>
                <td className="pr-2">{c.value_ha?.toLocaleString(undefined, { maximumFractionDigits: 1 }) ?? "-"}</td>
                <td className="pr-2">{c.change_pct == null ? "-" : `${c.change_pct > 0 ? "+" : ""}${c.change_pct}%`}</td>
                <td>{c.triggered ? <Badge tone="warn">alert</Badge> : <Badge tone="ok">ok</Badge>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </article>
  );
}

export default function Watch() {
  const [watches, setWatches] = useState<WatchArea[] | null>(null);
  const [alerts, setAlerts] = useState<WatchCheck[]>([]);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    Promise.all([api.watches(), api.alerts()])
      .then(([w, a]) => {
        setWatches(w);
        setAlerts(a);
        window.dispatchEvent(new Event("satquery-alerts-changed"));
      })
      .catch((e) => setError(errMsg(e)));
  }, []);
  useEffect(refresh, [refresh]);

  const ack = async (id: string) => {
    try {
      await api.ackAlert(id);
    } catch (e) {
      setError(errMsg(e));
    }
    refresh();
  };

  return (
    <PageShell
      title="Watch areas"
      subtitle="Save a box and a rule. While SatQuery is running it checks once a day for a new clear Sentinel-2 scene and raises an alert when the rule is met."
      actions={
        <Link to="/live" className="btn-primary">
          New watch area
        </Link>
      }
    >
      {error && (
        <div className="mb-4">
          <ErrorBanner message={error} onClose={() => setError(null)} />
        </div>
      )}
      <Alerts alerts={alerts} onAck={(id) => void ack(id)} />
      {watches === null ? (
        <Skeleton className="h-32 w-full" />
      ) : watches.length === 0 ? (
        <div className="panel">
          <EmptyState
            title="No watch areas yet"
            action={
              <Link to="/live" className="btn-primary">
                Draw a box on Live data
              </Link>
            }
          >
            Draw a box on the Live data tab and choose &ldquo;Watch this area&rdquo;, for example: alert if water area grows by more than 20%.
          </EmptyState>
        </div>
      ) : (
        <div className="space-y-4">
          {watches.map((w) => (
            <WatchCard key={w.id} w={w} onChange={refresh} onError={setError} />
          ))}
        </div>
      )}
      <p className="mt-6 text-xs text-muted">
        Areas are computed by the spectral-index tool on the downloaded scene; the percentage change is simple arithmetic between the baseline and the new scene. Checks need internet and are skipped silently while offline.
      </p>
    </PageShell>
  );
}
