import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";

import { ApiError, api } from "../api";
import MapView from "../components/MapView";
import { Badge, EmptyState, ErrorBanner, Spinner, WeightsBadge } from "../components/ui";
import { fmtBounds, formatArea, imageLabel, parseThreshold, runBlocker, summariseChange, validIndex } from "../lib/change";
import { fmtMs, fmtValue } from "../lib/format";
import { activeTurn, useStore } from "../store";
import type { ChangeIndex, CheckLevel, CompatReport, ImageInfo } from "../types";

const errMsg = (e: unknown) => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : String(e));

const LEVEL_MARK: Record<CheckLevel, string> = { ok: "✓", warn: "!", error: "✕" };
const LEVEL_CLASS: Record<CheckLevel, string> = { ok: "text-ok", warn: "text-warn", error: "text-danger" };

function ImagePicker(props: {
  label: string;
  hint: string;
  value: string | null;
  images: ImageInfo[];
  exclude: string | null;
  disabled: boolean;
  uploading: boolean;
  onChange: (id: string | null) => void;
  onUpload: (file: File) => void;
}) {
  const { label, hint, value, images, exclude, disabled, uploading, onChange, onUpload } = props;
  const selectId = `pick-${label.toLowerCase()}`;
  const fileRef = useRef<HTMLInputElement>(null);
  const current = images.find((i) => i.id === value);
  return (
    <div>
      <label htmlFor={selectId} className="label">
        {label}
      </label>
      <p className="mb-1 text-xs text-muted">{hint}</p>
      <div className="flex gap-2">
        <select
          id={selectId}
          className="field min-w-0 flex-1"
          value={value ?? ""}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value || null)}
        >
          <option value="">Select an image…</option>
          {images
            .filter((i) => i.id !== exclude)
            .map((i) => (
              <option key={i.id} value={i.id}>
                {imageLabel(i)}
              </option>
            ))}
        </select>
        <input
          ref={fileRef}
          type="file"
          accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp"
          className="sr-only"
          aria-label={`Upload ${label.toLowerCase()} image`}
          tabIndex={-1}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUpload(f);
            e.target.value = "";
          }}
        />
        <button type="button" className="btn shrink-0" disabled={disabled || uploading} onClick={() => fileRef.current?.click()}>
          {uploading ? <Spinner label="Uploading" /> : "Upload"}
        </button>
      </div>
      {current && (
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
          <dt className="text-muted">Type</dt>
          <dd>
            {current.kind}
            {current.sensor !== "unknown" ? ` (${current.sensor})` : ""}
          </dd>
          <dt className="text-muted">Size</dt>
          <dd>
            {current.width}×{current.height} px
            {current.pixel_size_m ? `, ${fmtValue(Number(current.pixel_size_m.toFixed(2)))} m/px` : ""}
          </dd>
          <dt className="text-muted">CRS</dt>
          <dd>{current.crs ?? "not georeferenced"}</dd>
          <dt className="text-muted">Bands</dt>
          <dd className="break-words">{current.band_names.join(", ")}</dd>
          <dt className="text-muted">Date</dt>
          <dd>{current.live?.date ?? "unknown (only live-catalogue images carry a date)"}</dd>
        </dl>
      )}
    </div>
  );
}

function CompatPanel({ report, checking, error }: { report: CompatReport | null; checking: boolean; error: string | null }) {
  if (error) return <ErrorBanner message={error} />;
  if (checking)
    return (
      <p className="flex items-center gap-2 text-xs text-muted" role="status">
        <Spinner label="Checking" /> Checking compatibility…
      </p>
    );
  if (!report) return <p className="text-xs text-muted">Choose two images to check whether they can be compared.</p>;
  const tone = report.status === "compatible" ? "ok" : report.status === "incompatible" ? "danger" : "warn";
  const text = { compatible: "Compatible", compatible_with_warnings: "Compatible with warnings", incompatible: "Cannot be compared" }[report.status];
  return (
    <div aria-live="polite">
      <Badge tone={tone}>{text}</Badge>
      <ul className="mt-2 space-y-1.5 text-xs">
        {report.checks.map((c, i) => (
          <li key={`${c.id}-${i}`} className="flex gap-2">
            <span aria-hidden className={`w-3 shrink-0 text-center font-bold ${LEVEL_CLASS[c.level]}`}>
              {LEVEL_MARK[c.level]}
            </span>
            <span className="sr-only">{c.level}: </span>
            <span className="min-w-0 break-words">{c.message}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string | null }) {
  return (
    <div className="rounded-md border border-line bg-raised px-3 py-2">
      <div className="label">{label}</div>
      <div className="mt-0.5 text-lg font-semibold tabular-nums">{value}</div>
      {sub && <div className="text-xs text-muted">{sub}</div>}
    </div>
  );
}

function ResultsPanel() {
  const turn = useStore(activeTurn);
  const sessionId = useStore((s) => s.sessionId);
  const busy = useStore((s) => s.busy);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const sm = useMemo(() => summariseChange(turn), [turn]);

  const exportPdf = async () => {
    if (!sessionId) return;
    setExporting(true);
    setExportError(null);
    try {
      const blob = await api.report(sessionId);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `satquery_change_${sessionId}.pdf`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (e) {
      setExportError(errMsg(e));
    } finally {
      setExporting(false);
    }
  };

  if (!turn)
    return (
      <EmptyState title="No comparison yet">
        Choose a before and an after image, check that they are compatible, then press <strong>Run comparison</strong>. Results, area statistics and the
        evidence summary appear here. Nothing is shown until real images have been analysed.
      </EmptyState>
    );

  const failed = turn.status === "error" || turn.steps.find((s) => s.tool === "detect_change" && s.status === "error");
  const changeErr = turn.steps.find((s) => s.tool === "detect_change" && s.status === "error")?.error;
  const area = formatArea(sm?.changedHectares ?? null);
  return (
    <div className="h-full overflow-y-auto p-3" aria-live="polite">
      <div className="mb-2 flex items-center justify-between gap-2">
        <h2 className="label">Result</h2>
        {busy && turn.status === "running" && <Spinner label="Running" />}
      </div>

      {turn.status === "running" && (
        <ol className="mb-3 space-y-1 text-xs" aria-label="Progress">
          <li className="text-muted">Compatibility checked</li>
          {turn.steps.map((st) => (
            <li key={st.step} className="flex items-center gap-2">
              {st.status === "running" ? <Spinner label={st.tool} /> : <span aria-hidden>{st.status === "ok" ? "✓" : "✕"}</span>}
              <span>{st.tool === "detect_change" ? "Comparing images" : st.tool === "spectral_index" ? "Mapping the spectral index" : st.tool}</span>
              {st.latency_ms != null && <span className="text-muted">{fmtMs(st.latency_ms)}</span>}
            </li>
          ))}
          {!turn.steps.length && <li className="text-muted">Starting…</li>}
        </ol>
      )}

      {failed && (
        <div className="mb-3">
          <ErrorBanner message={changeErr ?? turn.error ?? "The comparison did not finish."} />
        </div>
      )}

      {sm && (
        <>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="Changed area" value={area.primary} sub={area.alt} />
            <Stat label="Share of valid area" value={sm.percentChanged != null ? `${fmtValue(sm.percentChanged)}%` : "-"} sub={`${fmtValue(sm.changedPixels)} pixels`} />
            <Stat
              label="Valid coverage"
              value={sm.validCoveragePercent != null ? `${fmtValue(sm.validCoveragePercent)}%` : "-"}
              sub={`${fmtValue(sm.validPixels)} of ${fmtValue(sm.totalPixels)} pixels; ${fmtValue(sm.excludedPixels)} excluded`}
            />
            <Stat label="Method" value={sm.method} sub={`${sm.index}, threshold ${fmtValue(sm.threshold)}`} />
          </div>

          {sm.targetClass && sm.beforeHectares != null && sm.afterHectares != null && (
            <p className="mt-2 text-xs">
              <span className="capitalize">{sm.targetClass}</span>: {fmtValue(sm.beforeHectares)} ha before, {fmtValue(sm.afterHectares)} ha after
              {sm.netChangeHectares != null && <> (net {fmtValue(sm.netChangeHectares)} ha)</>}.
            </p>
          )}

          <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
            <dt className="text-muted">Before</dt>
            <dd className="break-words">
              {sm.beforeImage ?? "-"} · {sm.beforeDate ?? "date unknown"}
            </dd>
            <dt className="text-muted">After</dt>
            <dd className="break-words">
              {sm.afterImage ?? "-"} · {sm.afterDate ?? "date unknown"}
            </dd>
            <dt className="text-muted">CRS</dt>
            <dd>{sm.crs ?? "not georeferenced"}</dd>
            <dt className="text-muted">Bounds</dt>
            <dd className="break-words">{fmtBounds(sm.boundsWgs84)}</dd>
            <dt className="text-muted">Pixel size</dt>
            <dd>{sm.pixelSizeM != null ? `${fmtValue(sm.pixelSizeM)} m` : "-"}</dd>
            <dt className="text-muted">Area basis</dt>
            <dd className="break-words">{sm.areaBasis ?? "-"}</dd>
            <dt className="text-muted">Model</dt>
            <dd className="flex flex-wrap items-center gap-1.5">
              {sm.modelName ?? "-"} <WeightsBadge finetuned={sm.usedFinetuned} />
            </dd>
            <dt className="text-muted">Duration</dt>
            <dd>{fmtMs(sm.latencyMs)}</dd>
          </dl>

          {sm.limitations.length > 0 && (
            <div className="mt-3 rounded-md border border-warn/40 bg-warn/10 p-2">
              <div className="label text-warn">Quality warnings</div>
              <ul className="mt-1 list-disc space-y-1 pl-4 text-xs">
                {sm.limitations.map((l, i) => (
                  <li key={i}>{l}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}

      {turn.answer && (
        <div className="mt-3">
          <div className="mb-1 flex flex-wrap items-center gap-1.5">
            <h3 className="label">Summary</h3>
            {turn.status === "done" && turn.grounded != null && (
              <Badge tone={turn.grounded ? "ok" : "warn"} title="Every number in the text was checked against the tool results">
                {turn.grounded ? "numbers grounded" : "numbers not verified"}
              </Badge>
            )}
            {turn.composer && <Badge>{turn.composer === "llm" ? "local LLM" : "template"}</Badge>}
          </div>
          <p className="whitespace-pre-wrap text-sm leading-relaxed">{turn.answer}</p>
        </div>
      )}

      {turn.status === "done" && sessionId && (
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <button className="btn" onClick={() => void exportPdf()} disabled={exporting}>
            {exporting ? "Building…" : "Download PDF report"}
          </button>
          <Link className="text-xs font-medium text-accent hover:underline" to="/history">
            Saved in History
          </Link>
        </div>
      )}
      {exportError && (
        <div className="mt-2">
          <ErrorBanner message={exportError} onClose={() => setExportError(null)} />
        </div>
      )}
    </div>
  );
}

export default function ChangeStudio() {
  const storeImage = useStore((s) => s.image);
  const storeBefore = useStore((s) => s.before);
  const busy = useStore((s) => s.busy);
  const setImages = useStore((s) => s.setImages);
  const compare = useStore((s) => s.compare);
  const cancel = useStore((s) => s.cancel);

  const [images, setList] = useState<ImageInfo[] | null>(null);
  const [beforeId, setBeforeId] = useState<string | null>(storeBefore?.id ?? null);
  const [afterId, setAfterId] = useState<string | null>(storeImage?.id ?? null);
  const [index, setIndex] = useState<ChangeIndex>("auto");
  const [thresholdText, setThresholdText] = useState("");
  const [indexOverlay, setIndexOverlay] = useState(true);
  const [compat, setCompat] = useState<CompatReport | null>(null);
  const [checking, setChecking] = useState(false);
  const [compatError, setCompatError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState<"before" | "after" | null>(null);

  const refresh = useCallback(async () => {
    try {
      setList(await api.images());
    } catch (e) {
      setError(errMsg(e));
      setList([]);
    }
  }, []);
  useEffect(() => void refresh(), [refresh]);

  const byId = useCallback((id: string | null) => images?.find((i) => i.id === id) ?? null, [images]);

  // keep the shared map in step with the pickers (the map shows the after image with the before image swiped under it)
  useEffect(() => {
    const after = byId(afterId);
    if (!after) return;
    const before = byId(beforeId);
    if (storeImage?.id === after.id && (storeBefore?.id ?? null) === (before?.id ?? null)) return;
    setImages(after, before, []);
  }, [afterId, beforeId, byId, setImages, storeImage?.id, storeBefore?.id]);

  // compatibility pre-flight whenever the pair or the requested index changes
  useEffect(() => {
    setCompat(null);
    setCompatError(null);
    if (!beforeId || !afterId || beforeId === afterId) return;
    let stale = false;
    setChecking(true);
    api
      .changeCompat(beforeId, afterId, index)
      .then((r) => !stale && setCompat(r))
      .catch((e) => !stale && setCompatError(errMsg(e)))
      .finally(() => !stale && setChecking(false));
    return () => {
      stale = true;
    };
  }, [beforeId, afterId, index]);

  // a pair that cannot compute the chosen index (for example no SWIR for NDBI) resets the choice instead of hiding it
  useEffect(() => {
    const next = validIndex(index, compat);
    if (next !== index) setIndex(next);
  }, [compat, index]);

  const upload = async (file: File, role: "before" | "after") => {
    setUploading(role);
    setError(null);
    try {
      const info = await api.uploadImage(file);
      await refresh();
      if (role === "before") setBeforeId(info.id);
      else setAfterId(info.id);
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setUploading(null);
    }
  };

  const threshold = parseThreshold(thresholdText);
  const blocker = runBlocker(beforeId, afterId, compat, checking, busy) ?? threshold.error;
  const run = () => {
    if (blocker || !beforeId || !afterId) return;
    void compare({ before_image_id: beforeId, after_image_id: afterId, index, threshold: threshold.value, include_index_overlay: indexOverlay });
  };

  const indexOptions: ChangeIndex[] = ["auto", ...((compat?.available_indices ?? []) as ChangeIndex[]), "rgb"];

  return (
    <div className="grid h-full grid-cols-1 gap-3 overflow-y-auto p-3 lg:grid-cols-[minmax(300px,26%)_minmax(0,1fr)_minmax(300px,28%)] lg:overflow-hidden">
      <aside className="panel min-h-0 overflow-y-auto p-3" aria-label="Comparison setup">
        <h1 className="font-display text-base font-semibold">Change Intelligence Studio</h1>
        <p className="mb-3 mt-1 text-xs text-muted">
          Compare two images of the same place. Results are observed spectral changes between the images, not confirmed events.
        </p>
        {error && (
          <div className="mb-3">
            <ErrorBanner message={error} onClose={() => setError(null)} />
          </div>
        )}
        {images === null ? (
          <p className="flex items-center gap-2 text-xs text-muted" role="status">
            <Spinner label="Loading images" /> Loading images…
          </p>
        ) : images.length < 2 && !beforeId && !afterId ? (
          <div className="mb-3 rounded-md border border-line bg-raised p-3 text-xs">
            <p className="font-medium">You need two images of the same area.</p>
            <p className="mt-1 text-muted">
              Upload a before and an after image below (GeoTIFFs with coordinates compare most reliably; Sentinel-2 files with a near-infrared band allow
              NDVI, NDWI and NDBI). Or fetch two dates from the <Link className="text-accent hover:underline" to="/live">Live data</Link> page.
            </p>
          </div>
        ) : null}

        <div className="space-y-4">
          <ImagePicker
            label="Before"
            hint="The earlier image."
            value={beforeId}
            images={images ?? []}
            exclude={afterId}
            disabled={busy}
            uploading={uploading === "before"}
            onChange={setBeforeId}
            onUpload={(f) => void upload(f, "before")}
          />
          <ImagePicker
            label="After"
            hint="The later image. Results are drawn on this image's grid."
            value={afterId}
            images={images ?? []}
            exclude={beforeId}
            disabled={busy}
            uploading={uploading === "after"}
            onChange={setAfterId}
            onUpload={(f) => void upload(f, "after")}
          />

          <section aria-label="Compatibility">
            <h2 className="label mb-1">Compatibility</h2>
            <CompatPanel report={compat} checking={checking} error={compatError} />
          </section>

          <section aria-label="Settings" className="space-y-2">
            <h2 className="label">Settings</h2>
            <div>
              <label htmlFor="chg-index" className="block text-xs">
                Change measure
              </label>
              <select id="chg-index" className="field mt-0.5" value={index} disabled={busy} onChange={(e) => setIndex(e.target.value as ChangeIndex)}>
                {indexOptions.map((o) => (
                  <option key={o} value={o}>
                    {o === "auto" ? "Automatic (recommended)" : o === "rgb" ? "RGB colour difference" : o.toUpperCase()}
                  </option>
                ))}
              </select>
              {compat?.recommended_index && index === "auto" && (
                <p className="mt-0.5 text-xs text-muted">Automatic will use {compat.recommended_index === "rgb" ? "RGB colour difference" : compat.recommended_index.toUpperCase()}.</p>
              )}
            </div>
            <div>
              <label htmlFor="chg-thr" className="block text-xs">
                Threshold (optional)
              </label>
              <input
                id="chg-thr"
                className="field mt-0.5"
                inputMode="decimal"
                placeholder="automatic"
                value={thresholdText}
                disabled={busy}
                aria-invalid={threshold.error != null}
                aria-describedby="chg-thr-help"
                onChange={(e) => setThresholdText(e.target.value)}
              />
              <p id="chg-thr-help" className={`mt-0.5 text-xs ${threshold.error ? "text-danger" : "text-muted"}`}>
                {threshold.error ?? "Smallest index difference counted as change. Low values pick up noise."}
              </p>
            </div>
            <label className="flex items-center gap-2 text-xs">
              <input type="checkbox" checked={indexOverlay} disabled={busy} onChange={(e) => setIndexOverlay(e.target.checked)} />
              Also draw the spectral index of the after image
            </label>
          </section>

          <div className="flex gap-2">
            <button className="btn-primary flex-1" onClick={run} disabled={blocker != null} aria-describedby="chg-run-help">
              {busy ? "Running…" : "Run comparison"}
            </button>
            {busy && (
              <button className="btn" onClick={cancel}>
                Cancel
              </button>
            )}
          </div>
          <p id="chg-run-help" className="text-xs text-muted">
            {blocker ?? "Ready. Large images can take a while on CPU; you can cancel."}
          </p>
        </div>
      </aside>

      <main className="panel min-h-[55vh] overflow-hidden p-1.5 lg:min-h-0" aria-label="Map">
        {storeImage && afterId ? (
          <MapView />
        ) : (
          <EmptyState title="Map">
            Select an after image to see it here. When a before image is also selected, a swipe control lets you compare the two, and the change and index
            layers appear after a comparison has run.
          </EmptyState>
        )}
      </main>

      <aside className="panel min-h-[40vh] overflow-hidden lg:min-h-0" aria-label="Results">
        <ResultsPanel />
      </aside>
    </div>
  );
}
