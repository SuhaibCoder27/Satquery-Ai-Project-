import L from "leaflet";
import { useEffect, useRef, useState } from "react";
import { MapContainer, TileLayer, useMap, useMapEvents } from "react-leaflet";
import { useNavigate } from "react-router-dom";

import { ApiError, api } from "../api";
import { Badge, ErrorBanner, Spinner } from "../components/ui";
import { bboxAreaKm2, bboxBounds, fmtArea, isoDaysAgo } from "../lib/live";
import { useStore } from "../store";
import type { BBox, ImageInfo, LiveCompare, LiveFetch, LiveScene, LiveSource, LiveStatus, OverlayInfo } from "../types";

const errMsg = (e: unknown) => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : String(e));

/** Click-drag on the map to draw the analysis box (the map does not pan while drawing). */
function BoxDrawer({ drawing, onBox }: { drawing: boolean; onBox: (b: BBox) => void }) {
  const map = useMap();
  const start = useRef<L.LatLng | null>(null);
  const rect = useRef<L.Rectangle | null>(null);

  useEffect(() => {
    if (drawing) {
      map.dragging.disable();
      map.getContainer().style.cursor = "crosshair";
    } else {
      map.dragging.enable();
      map.getContainer().style.cursor = "";
    }
    return () => {
      map.dragging.enable();
      map.getContainer().style.cursor = "";
    };
  }, [drawing, map]);

  useMapEvents({
    mousedown(e) {
      if (!drawing) return;
      start.current = e.latlng;
      rect.current?.remove();
      rect.current = L.rectangle(L.latLngBounds(e.latlng, e.latlng), { color: "#e8a33d", weight: 2, dashArray: "4 3" }).addTo(map);
    },
    mousemove(e) {
      if (start.current && rect.current) rect.current.setBounds(L.latLngBounds(start.current, e.latlng));
    },
    mouseup(e) {
      if (!start.current) return;
      const b = L.latLngBounds(start.current, e.latlng);
      start.current = null;
      rect.current?.remove();
      rect.current = null;
      if (b.getEast() - b.getWest() < 1e-4 || b.getNorth() - b.getSouth() < 1e-4) return; // a click, not a drag
      onBox({ west: b.getWest(), south: b.getSouth(), east: b.getEast(), north: b.getNorth() });
    },
  });
  return null;
}

function BoxLayer({ bbox, tooBig }: { bbox: BBox | null; tooBig: boolean }) {
  const map = useMap();
  useEffect(() => {
    if (!bbox) return;
    const r = L.rectangle(bboxBounds(bbox), { color: tooBig ? "#e5484d" : "#e8a33d", weight: 2, fillOpacity: 0.08 }).addTo(map);
    return () => {
      r.remove();
    };
  }, [map, bbox, tooBig]);
  return null;
}

/** Fetched image (and change-map overlays) shown on top of the base map. */
function ResultLayers({ image, overlays, fit }: { image: ImageInfo | null; overlays: OverlayInfo[]; fit: number }) {
  const map = useMap();
  useEffect(() => {
    if (!image) return;
    const bounds = image.map.bounds as L.LatLngBoundsExpression;
    const layers = [L.imageOverlay(image.preview_url, bounds, { opacity: 0.95, alt: "Fetched satellite image" })];
    for (const o of overlays.filter((x) => x.kind === "png")) layers.push(L.imageOverlay(o.url, bounds, { opacity: o.opacity, alt: o.label }));
    layers.forEach((l) => l.addTo(map));
    map.fitBounds(bounds, { padding: [30, 30] });
    return () => layers.forEach((l) => l.remove());
  }, [map, image, overlays, fit]);
  return null;
}

function SceneCard({ s, busy, onUse }: { s: LiveScene; busy: boolean; onUse: () => void }) {
  const [thumbOk, setThumbOk] = useState(true);
  return (
    <li className="flex gap-2 rounded-md border border-line bg-raised p-2">
      {s.thumbnail_url && thumbOk ? (
        <img src={s.thumbnail_url} alt={`Thumbnail of scene from ${s.date}`} loading="lazy" onError={() => setThumbOk(false)} className="h-14 w-14 shrink-0 rounded object-cover" />
      ) : (
        <div className="grid h-14 w-14 shrink-0 place-items-center rounded bg-line/60 text-[10px] text-muted">no preview</div>
      )}
      <div className="min-w-0 flex-1">
        <div className="font-medium">{s.date}</div>
        <div className="flex flex-wrap items-center gap-1 text-xs text-muted">
          {s.cloud_cover != null ? (
            <Badge tone={s.cloud_cover > 30 ? "warn" : "ok"} title="Cloud cover of the whole scene; the exact figure for your box is measured on download">
              {s.cloud_cover}% cloud (scene)
            </Badge>
          ) : (
            <Badge title="Radar sees through cloud">{s.orbit_state ?? "radar"}</Badge>
          )}
          <span className="truncate">{s.platform}</span>
        </div>
      </div>
      <button className="btn self-center" disabled={busy} onClick={onUse} title="Download this scene for your box and open it">
        Use
      </button>
    </li>
  );
}

function WatchForm({ bbox, maxCloud, onDone }: { bbox: BBox; maxCloud: number; onDone: () => void }) {
  const [name, setName] = useState("My watch area");
  const [index, setIndex] = useState("ndwi");
  const [direction, setDirection] = useState("increase");
  const [pct, setPct] = useState(20);
  const [err, setErr] = useState<string | null>(null);
  const navigate = useNavigate();
  const save = async () => {
    setErr(null);
    try {
      await api.createWatch({ name, bbox, index, direction, threshold_pct: pct, max_cloud: maxCloud });
      onDone();
      navigate("/watch");
    } catch (e) {
      setErr(errMsg(e));
    }
  };
  return (
    <div className="mt-2 space-y-2 rounded-md border border-line bg-raised p-2">
      <label className="block">
        <span className="label">Name</span>
        <input className="field" value={name} onChange={(e) => setName(e.target.value)} maxLength={80} />
      </label>
      <div className="grid grid-cols-2 gap-2">
        <label>
          <span className="label">Measure</span>
          <select className="field" value={index} onChange={(e) => setIndex(e.target.value)}>
            <option value="ndwi">Water area (NDWI)</option>
            <option value="ndvi">Vegetation area (NDVI)</option>
            <option value="ndbi">Built-up area (NDBI)</option>
          </select>
        </label>
        <label>
          <span className="label">Alert if it</span>
          <select className="field" value={direction} onChange={(e) => setDirection(e.target.value)}>
            <option value="increase">grows</option>
            <option value="decrease">shrinks</option>
            <option value="either">changes</option>
          </select>
        </label>
      </div>
      <label className="block">
        <span className="label">by more than (%)</span>
        <input className="field" type="number" min={1} max={1000} value={pct} onChange={(e) => setPct(Number(e.target.value))} />
      </label>
      <p className="text-xs text-muted">Checked once a day while the app is running, on each new scene with under {maxCloud}% cloud inside the box.</p>
      {err && <ErrorBanner message={err} onClose={() => setErr(null)} />}
      <button className="btn-primary w-full" onClick={save} disabled={pct <= 0}>
        Save watch area
      </button>
    </div>
  );
}

export default function Live() {
  const navigate = useNavigate();
  const setImages = useStore((s) => s.setImages);
  const loadSession = useStore((s) => s.loadSession);

  const [status, setStatus] = useState<LiveStatus | null>(null);
  const [source, setSource] = useState<LiveSource>("sentinel-2");
  const [bbox, setBbox] = useState<BBox | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [end, setEnd] = useState(isoDaysAgo(0));
  const [start, setStart] = useState(isoDaysAgo(60));
  const [maxCloud, setMaxCloud] = useState(30);
  const [beforeDate, setBeforeDate] = useState(isoDaysAgo(90));
  const [index, setIndex] = useState("auto");
  const [scenes, setScenes] = useState<LiveScene[] | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [fetched, setFetched] = useState<LiveFetch | null>(null);
  const [compared, setCompared] = useState<LiveCompare | null>(null);
  const [watchOpen, setWatchOpen] = useState(false);
  const [fit, setFit] = useState(0);

  useEffect(() => {
    api.liveStatus().then(setStatus).catch((e) => setError(errMsg(e)));
  }, []);

  const area = bbox ? bboxAreaKm2(bbox) : 0;
  const maxArea = status?.max_area_km2 ?? 400;
  const tooBig = area > maxArea;
  const ready = !!bbox && !tooBig && !busy;
  const isS2 = source === "sentinel-2";

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(null);
    }
  };

  const onBox = (b: BBox) => {
    setBbox(b);
    setDrawing(false);
    setScenes(null);
    setFetched(null);
    setCompared(null);
    setWatchOpen(false);
  };

  const search = () =>
    run("search", async () => {
      const r = await api.liveSearch({ source, bbox: bbox!, start, end, max_cloud: maxCloud });
      setScenes(r.scenes);
    });

  const showFetched = (r: LiveFetch) => {
    setFetched(r);
    setCompared(null);
    setFit((n) => n + 1);
    const bits = [`Downloaded ${r.image.width}×${r.image.height} px for ${r.scene.date}`];
    if (r.cloud_pct_bbox != null) bits.push(`${r.cloud_pct_bbox}% cloud inside your box`);
    if (r.from_cache) bits.push("served from the local cache");
    if (r.skipped.length) bits.push(`skipped ${r.skipped.length} newer scene(s): ${r.skipped.map((s) => `${s.date} (${s.reason})`).join("; ")}`);
    setNotice(bits.join(" · "));
  };

  const latest = () =>
    run("latest", async () => showFetched(await api.liveFetch({ source, bbox: bbox!, max_cloud: maxCloud })));

  const pickScene = (s: LiveScene) =>
    run(`scene:${s.id}`, async () => showFetched(await api.liveFetch({ source, bbox: bbox!, scene_id: s.id, max_cloud: 100 })));

  const compare = () =>
    run("compare", async () => {
      const r = await api.liveCompare({ source, bbox: bbox!, before_date: beforeDate, max_cloud: maxCloud, index: isS2 ? index : undefined });
      setCompared(r);
      setFetched(null);
      setFit((n) => n + 1);
    });

  const analyse = (img: ImageInfo) => {
    setImages(img, null);
    navigate("/");
  };
  const openCompare = async () => {
    if (!compared) return;
    await loadSession(compared.session_id);
    navigate("/");
  };

  const mapImage = compared?.after ?? fetched?.image ?? null;
  const mapOverlays = compared?.overlays ?? [];

  if (status && !status.enabled)
    return (
      <div className="grid h-full place-items-center p-8 text-center text-muted">
        Live data is switched off on this installation (SATQUERY_LIVE_ENABLED=false). The rest of SatQuery works as usual.
      </div>
    );

  return (
    <div className="grid h-full grid-cols-[minmax(340px,28%)_minmax(0,1fr)] gap-3 p-3">
      <aside className="panel min-h-0 space-y-4 overflow-y-auto p-4" aria-label="Live data controls">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">Live satellite data</h1>
          <p className="mt-1 text-xs text-muted">
            Optional online mode. Needs internet; only your box is downloaded (10 m pixels), never the whole scene. Everything else in SatQuery works offline.
          </p>
        </div>

        {error && <ErrorBanner message={error} onClose={() => setError(null)} />}

        <section aria-label="Satellite">
          <div className="label mb-1">Satellite</div>
          <div className="grid grid-cols-2 gap-1" role="radiogroup" aria-label="Satellite">
            {(["sentinel-2", "sentinel-1"] as const).map((s) => (
              <button
                key={s}
                role="radio"
                aria-checked={source === s}
                className={source === s ? "btn-primary" : "btn"}
                onClick={() => {
                  setSource(s);
                  setScenes(null);
                }}
              >
                {s === "sentinel-2" ? "Sentinel-2 optical" : "Sentinel-1 radar"}
              </button>
            ))}
          </div>
          <p className="mt-1 text-xs text-muted">{isS2 ? "Colour + NIR + SWIR: vegetation, water, built-up indices. Blocked by clouds." : "Radar backscatter VV/VH: sees through clouds; use for floods."}</p>
        </section>

        <section aria-label="Area">
          <div className="label mb-1">Area</div>
          <button className={drawing ? "btn-primary w-full" : "btn w-full"} onClick={() => setDrawing((d) => !d)}>
            {drawing ? "Drag on the map to draw… (click to cancel)" : bbox ? "Redraw box" : "Draw box on map"}
          </button>
          {bbox && (
            <div className="mt-1 text-xs">
              <span className={tooBig ? "text-danger" : "text-muted"}>
                {fmtArea(area)}
                {tooBig ? ` is over the ${maxArea} km² limit. Draw a smaller box.` : ` of ${maxArea} km² allowed`}
              </span>
            </div>
          )}
        </section>

        <section aria-label="Dates and cloud" className="space-y-2">
          <div className="grid grid-cols-2 gap-2">
            <label>
              <span className="label">From</span>
              <input className="field" type="date" value={start} max={end} onChange={(e) => setStart(e.target.value)} />
            </label>
            <label>
              <span className="label">To</span>
              <input className="field" type="date" value={end} min={start} onChange={(e) => setEnd(e.target.value)} />
            </label>
          </div>
          {isS2 && (
            <label className="block">
              <span className="label">Max cloud in box: {maxCloud}%</span>
              <input className="w-full accent-[rgb(var(--accent))]" type="range" min={0} max={100} step={5} value={maxCloud} onChange={(e) => setMaxCloud(Number(e.target.value))} />
            </label>
          )}
        </section>

        <section className="space-y-2" aria-label="Actions">
          <button className="btn-primary w-full" disabled={!ready} onClick={latest}>
            {busy === "latest" ? <Spinner label="Fetching" /> : null} Latest image
          </button>
          <button className="btn w-full" disabled={!ready} onClick={search}>
            {busy === "search" ? <Spinner label="Searching" /> : null} List scenes in date range
          </button>
          <div className="rounded-md border border-line p-2">
            <div className="label mb-1">Compare with a past date</div>
            <div className="flex gap-2">
              <input className="field" type="date" aria-label="Past date" value={beforeDate} max={end} onChange={(e) => setBeforeDate(e.target.value)} />
              {isS2 && (
                <select className="field" aria-label="What to compare" value={index} onChange={(e) => setIndex(e.target.value)}>
                  <option value="auto">auto</option>
                  <option value="ndwi">water</option>
                  <option value="ndvi">vegetation</option>
                  <option value="ndbi">built-up</option>
                  <option value="rgb">colour</option>
                </select>
              )}
            </div>
            <button className="btn mt-2 w-full" disabled={!ready} onClick={compare}>
              {busy === "compare" ? <Spinner label="Comparing" /> : null} Compare latest with this date
            </button>
          </div>
          {isS2 && (
            <div>
              <button className="btn w-full" disabled={!bbox || tooBig} onClick={() => setWatchOpen((o) => !o)} aria-expanded={watchOpen}>
                Watch this area…
              </button>
              {watchOpen && bbox && <WatchForm bbox={bbox} maxCloud={Math.min(maxCloud, 30)} onDone={() => setWatchOpen(false)} />}
            </div>
          )}
        </section>

        {busy && (
          <p role="status" className="text-xs text-muted">
            Reading your box from the cloud archive. This takes about 10 to 60 seconds the first time and is instant afterwards.
          </p>
        )}
        {notice && <p className="rounded-md border border-ok/40 bg-ok/10 px-3 py-2 text-xs text-ok">{notice}</p>}

        {fetched && (
          <section className="rounded-md border border-line p-3" aria-label="Fetched image">
            <div className="font-medium">{fetched.image.live?.source === "sentinel-1" ? "Sentinel-1" : "Sentinel-2"} · {fetched.scene.date}</div>
            <div className="mt-1 flex flex-wrap gap-1">
              <Badge>{fetched.image.band_names.join(" ")}</Badge>
              {fetched.cloud_pct_bbox != null && <Badge tone={fetched.cloud_pct_bbox > 20 ? "warn" : "ok"}>{fetched.cloud_pct_bbox}% cloud in box</Badge>}
              <Badge>{fetched.valid_pct_bbox}% covered</Badge>
            </div>
            <button className="btn-primary mt-2 w-full" onClick={() => analyse(fetched.image)}>
              Analyse this image
            </button>
          </section>
        )}

        {compared && (
          <section className="rounded-md border border-line p-3" aria-label="Comparison result">
            <div className="font-medium">
              {compared.before_scene.date} → {compared.after_scene.date}
            </div>
            <p className="mt-1 text-sm">{compared.summary}</p>
            <div className="mt-1 flex flex-wrap gap-1">
              <Badge>{compared.tool}</Badge>
              <Badge tone={compared.used_finetuned ? "ok" : "warn"}>{compared.used_finetuned ? "fine-tuned" : "pretrained / baseline"}</Badge>
            </div>
            {compared.limitations.map((l) => (
              <p key={l} className="mt-1 text-xs text-muted">
                {l}
              </p>
            ))}
            {compared.skipped.length > 0 && (
              <p className="mt-1 text-xs text-muted">Skipped: {compared.skipped.map((s) => `${s.date} (${s.reason})`).join("; ")}</p>
            )}
            <button className="btn-primary mt-2 w-full" onClick={openCompare}>
              Open in Analyse (ask follow-ups)
            </button>
          </section>
        )}

        {scenes && (
          <section aria-label="Scenes">
            <div className="label mb-1">{scenes.length} scene{scenes.length === 1 ? "" : "s"}, newest first</div>
            <ul className="space-y-2">
              {scenes.map((s) => (
                <SceneCard key={s.id} s={s} busy={!!busy} onUse={() => void pickScene(s)} />
              ))}
            </ul>
          </section>
        )}
      </aside>

      <main className="panel min-h-0 overflow-hidden p-1.5" aria-label="Map">
        <MapContainer center={[20.5, 78.9]} zoom={5} className="h-full w-full rounded-md" maxZoom={18} worldCopyJump>
          <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" />
          <BoxDrawer drawing={drawing} onBox={onBox} />
          <BoxLayer bbox={bbox} tooBig={tooBig} />
          <ResultLayers image={mapImage} overlays={mapOverlays} fit={fit} />
        </MapContainer>
      </main>
    </div>
  );
}
