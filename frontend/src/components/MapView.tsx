import type { FeatureCollection } from "geojson";
import L from "leaflet";
import { useEffect, useMemo, useRef, useState } from "react";
import { MapContainer, useMap, useMapEvents } from "react-leaflet";

import { api } from "../api";
import { fmtValue, titleCase } from "../lib/format";
import { activeTurn, useStore } from "../store";
import type { ImageInfo, OverlayInfo } from "../types";
import { Badge, EmptyState } from "./ui";

type Bounds = L.LatLngBoundsExpression;

function boundsOf(img: ImageInfo): Bounds {
  return img.map.bounds;
}

/** Base image(s): the "after" image on top, optionally clipped to reveal "before" underneath. */
function ImageLayers({ image, before }: { image: ImageInfo; before: ImageInfo | null }) {
  const map = useMap();
  const swipe = useStore((s) => s.swipe);
  const afterRef = useRef<L.ImageOverlay | null>(null);
  const clipRef = useRef(swipe);
  clipRef.current = swipe;

  useEffect(() => {
    const apply = () => {
      const el = afterRef.current?.getElement();
      if (!el) return;
      const { enabled, pos } = clipRef.current;
      el.style.clipPath = before && enabled ? `inset(0 0 0 ${pos}%)` : "";
    };
    const layers: L.Layer[] = [];
    if (before) {
      const b = L.imageOverlay(before.preview_url, boundsOf(before.map.mode === image.map.mode ? before : image), { pane: "basePane", alt: "Before image" });
      b.addTo(map);
      layers.push(b);
    }
    const a = L.imageOverlay(image.preview_url, boundsOf(image), { pane: "basePane", alt: "Satellite image", zIndex: 2 });
    a.on("load", apply);
    a.addTo(map);
    afterRef.current = a;
    layers.push(a);
    apply();
    return () => {
      layers.forEach((l) => map.removeLayer(l));
      afterRef.current = null;
    };
  }, [map, image, before]);

  useEffect(() => {
    const el = afterRef.current?.getElement();
    if (el) el.style.clipPath = before && swipe.enabled ? `inset(0 0 0 ${swipe.pos}%)` : "";
  }, [swipe, before]);
  return null;
}

function popupHtml(p: Record<string, unknown>): string {
  const rows = Object.entries(p)
    .filter(([k, v]) => k !== "color" && v != null)
    .map(([k, v]) => {
      const val = k === "confidence" && typeof v === "number" ? `${(v * 100).toFixed(1)}%` : fmtValue(v);
      const safe = String(val).replace(/[<>&]/g, "");
      return `<tr><td style="color:rgb(var(--muted));padding-right:10px">${titleCase(k)}</td><td><b>${safe}</b></td></tr>`;
    })
    .join("");
  return `<table style="font-size:12px">${rows}</table>`;
}

function OverlayLayers({ overlays }: { overlays: OverlayInfo[] }) {
  const map = useMap();
  const image = useStore((s) => s.image)!;
  const layerState = useStore((s) => s.layers);
  const setSelected = useStore((s) => s.setSelectedFeature);
  const created = useRef(new Map<string, L.Layer>());
  const cache = useRef(new Map<string, FeatureCollection>());
  const [tick, setTick] = useState(0);

  // create / remove layers when the overlay set changes
  useEffect(() => {
    const live = new Set(overlays.map((o) => o.id));
    created.current.forEach((layer, id) => {
      if (!live.has(id)) {
        map.removeLayer(layer);
        created.current.delete(id);
      }
    });
    let cancelled = false;
    overlays.forEach((ov, i) => {
      if (created.current.has(ov.id)) return;
      if (ov.kind === "png") {
        const layer = L.imageOverlay(ov.url, boundsOf(image), { pane: "rasterPane", opacity: 0, zIndex: 10 + i });
        created.current.set(ov.id, layer);
        setTick((t) => t + 1);
      } else {
        const load = cache.current.has(ov.url) ? Promise.resolve(cache.current.get(ov.url)!) : api.geojson(ov.url);
        load
          .then((fc) => {
            if (cancelled) return;
            cache.current.set(ov.url, fc);
            const layer = L.geoJSON(fc, {
              pane: "vectorPane",
              style: (f) => ({ color: String(f?.properties?.color ?? "#e5484d"), weight: 2, fillOpacity: 0.12, opacity: 0 }),
              onEachFeature: (f, l) => {
                l.bindPopup(popupHtml(f.properties ?? {}));
                l.on("click", () => setSelected(f.properties ?? {}));
              },
            });
            created.current.set(ov.id, layer);
            setTick((t) => t + 1);
          })
          .catch(() => undefined);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [overlays, map, image, setSelected]);

  // apply visibility / opacity
  useEffect(() => {
    overlays.forEach((ov) => {
      const layer = created.current.get(ov.id);
      const st = layerState[ov.id];
      if (!layer || !st) return;
      if (st.visible) {
        if (!map.hasLayer(layer)) layer.addTo(map);
        if (layer instanceof L.ImageOverlay) layer.setOpacity(st.opacity);
        else (layer as L.GeoJSON).setStyle({ opacity: st.opacity, fillOpacity: st.opacity * 0.14 });
      } else if (map.hasLayer(layer)) {
        map.removeLayer(layer);
      }
    });
  }, [layerState, overlays, map, tick]);

  useEffect(
    () => () => {
      created.current.forEach((l) => map.removeLayer(l));
      created.current.clear();
    },
    [map],
  );
  return null;
}

function Readout({ image }: { image: ImageInfo }) {
  const [txt, setTxt] = useState("");
  useMapEvents({
    mousemove(e) {
      if (image.map.mode === "geo") setTxt(`${e.latlng.lat.toFixed(5)}°, ${e.latlng.lng.toFixed(5)}°`);
      else setTxt(`x ${Math.round(e.latlng.lng)}, y ${Math.round(image.height - e.latlng.lat)} px`);
    },
    mouseout() {
      setTxt("");
    },
  });
  return (
    <div className="pointer-events-none absolute bottom-2 left-2 z-[1000] rounded bg-panel/90 px-2 py-1 font-mono text-[11px] text-muted shadow" aria-hidden>
      {txt || (image.map.mode === "geo" ? "WGS84" : "image pixels")}
    </div>
  );
}

function SwipeLine({ image }: { image: ImageInfo }) {
  const map = useMap();
  const swipe = useStore((s) => s.swipe);
  const setSwipe = useStore((s) => s.setSwipe);
  const [x, setX] = useState<{ left: number; right: number; top: number; bottom: number } | null>(null);
  const update = () => {
    const [[s, w], [n, e]] = image.map.bounds;
    const a = map.latLngToContainerPoint([n, w]);
    const b = map.latLngToContainerPoint([s, e]);
    setX({ left: a.x, right: b.x, top: a.y, bottom: b.y });
  };
  useMapEvents({ move: update, zoom: update, resize: update });
  useEffect(update, []); // eslint-disable-line react-hooks/exhaustive-deps
  if (!x || !swipe.enabled) return null;
  const px = x.left + ((x.right - x.left) * swipe.pos) / 100;
  return (
    <div className="pointer-events-none absolute inset-0 z-[900]">
      <div className="absolute w-0.5 bg-amber shadow" style={{ left: px, top: x.top, height: x.bottom - x.top }} />
      <div className="absolute -translate-x-1/2 rounded bg-amber px-1.5 py-0.5 text-[10px] font-semibold text-black" style={{ left: px, top: Math.max(x.top, 4) + 4 }}>
        before ◂ ▸ after
      </div>
      <input
        type="range"
        min={0}
        max={100}
        step={0.5}
        value={swipe.pos}
        onChange={(e) => setSwipe({ pos: Number(e.target.value) })}
        aria-label="Before and after swipe position"
        className="pointer-events-auto absolute h-6 cursor-ew-resize opacity-0"
        style={{ left: x.left, width: x.right - x.left, top: Math.max(x.top, 0), height: Math.max(x.bottom - x.top, 24) }}
      />
    </div>
  );
}

function Panes() {
  const map = useMap();
  useEffect(() => {
    const mk = (name: string, z: number) => {
      const p = map.getPane(name) ?? map.createPane(name);
      p.style.zIndex = String(z);
    };
    mk("basePane", 200);
    mk("rasterPane", 300);
    mk("vectorPane", 450);
  }, [map]);
  return null;
}

function FitControl({ image }: { image: ImageInfo }) {
  const map = useMap();
  useEffect(() => {
    map.invalidateSize();
    map.fitBounds(boundsOf(image), { animate: false });
  }, [map, image]);
  return null;
}

function LayerPanel() {
  const state = useStore();
  const turn = activeTurn(state);
  const overlays = turn?.overlays ?? [];
  const { layers, setLayer, before, swipe, setSwipe, selectedFeature } = state;
  const [open, setOpen] = useState(true);
  if (!overlays.length && !before) return null;
  return (
    <section
      aria-label="Map layers"
      className="absolute right-3 top-3 z-[1000] w-64 rounded-panel border border-line bg-panel/95 text-xs shadow-lg backdrop-blur"
    >
      <button
        className="flex w-full items-center justify-between px-3 py-2 text-left font-semibold"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
      >
        <span className="label">Layers</span>
        <span aria-hidden>{open ? "–" : "+"}</span>
      </button>
      {open && (
        <div className="max-h-[60vh] space-y-3 overflow-y-auto border-t border-line px-3 py-2">
          {before && (
            <div className="space-y-1">
              <label className="flex items-center gap-2 font-medium">
                <input type="checkbox" checked={swipe.enabled} onChange={(e) => setSwipe({ enabled: e.target.checked })} />
                Before / after swipe
              </label>
              <p className="text-muted">Drag across the map or use the arrow keys on the slider.</p>
            </div>
          )}
          {overlays.map((ov) => {
            const st = layers[ov.id] ?? { visible: true, opacity: ov.opacity };
            return (
              <div key={ov.id} className="space-y-1">
                <label className="flex items-center gap-2 font-medium">
                  <input type="checkbox" checked={st.visible} onChange={(e) => setLayer(ov.id, { visible: e.target.checked })} />
                  <span className="truncate" title={ov.label}>{ov.label}</span>
                </label>
                <div className="flex items-center gap-2">
                  <span className="text-muted">Opacity</span>
                  <input
                    type="range" min={0.1} max={1} step={0.05} value={st.opacity}
                    onChange={(e) => setLayer(ov.id, { opacity: Number(e.target.value) })}
                    aria-label={`${ov.label} opacity`} className="h-1 flex-1 accent-[rgb(var(--accent))]"
                  />
                </div>
                {ov.legend.length > 0 && (
                  <ul className="flex flex-wrap gap-x-3 gap-y-1">
                    {ov.legend.map((l) => (
                      <li key={l.label + l.color} className="flex items-center gap-1">
                        <span className="inline-block h-2.5 w-2.5 rounded-sm border border-black/20" style={{ background: l.color }} />
                        {l.label}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            );
          })}
          {selectedFeature && (
            <div className="rounded border border-line bg-raised p-2">
              <div className="label mb-1">Selected object</div>
              <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5">
                {Object.entries(selectedFeature)
                  .filter(([k]) => k !== "color")
                  .map(([k, v]) => (
                    <div key={k} className="contents">
                      <dt className="text-muted">{titleCase(k)}</dt>
                      <dd className="font-medium">{k === "confidence" && typeof v === "number" ? `${(v * 100).toFixed(1)}%` : fmtValue(v)}</dd>
                    </div>
                  ))}
              </dl>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

export default function MapView() {
  const image = useStore((s) => s.image);
  const before = useStore((s) => s.before);
  const turn = useStore(activeTurn);
  const overlays = useMemo(() => turn?.overlays ?? [], [turn?.overlays]);

  if (!image) {
    return (
      <EmptyState title="No image loaded">
        Upload a PNG, JPG or GeoTIFF, or open a sample scene from the left panel. The image appears here with the analysis layers on top.
      </EmptyState>
    );
  }
  const geo = image.map.mode === "geo";
  return (
    <div className="relative h-full w-full overflow-hidden rounded-panel" role="region" aria-label="Interactive map">
      <MapContainer
        key={image.id}
        className="satquery-map h-full w-full"
        crs={geo ? L.CRS.EPSG3857 : L.CRS.Simple}
        bounds={boundsOf(image)}
        minZoom={geo ? 1 : -8}
        maxZoom={geo ? 22 : 6}
        zoomSnap={0.25}
        zoomDelta={0.5}
        attributionControl={false}
        keyboard
      >
        <Panes />
        <FitControl image={image} />
        <ImageLayers image={image} before={before} />
        <OverlayLayers overlays={overlays} />
        <Readout image={image} />
        {before && <SwipeLine image={image} />}
      </MapContainer>
      <div className="pointer-events-none absolute left-14 top-3 z-[1000] flex gap-2">
        <Badge tone="accent">{image.filename}</Badge>
        {before && <Badge tone="warn">before image loaded</Badge>}
      </div>
      <LayerPanel />
    </div>
  );
}
