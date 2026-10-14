import { useEffect, useRef, useState } from "react";

import { ApiError, api } from "../api";
import { fmtMs } from "../lib/format";
import { useStore } from "../store";
import type { ImageInfo, SampleSlot, TurnState } from "../types";
import { Badge, ErrorBanner, Skeleton, Spinner } from "./ui";

function ImageCard({ image, label }: { image: ImageInfo; label: string }) {
  return (
    <div className="rounded-md border border-line bg-raised p-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="label">{label}</span>
        <Badge tone={image.kind === "sar" ? "warn" : image.kind === "multispectral" ? "accent" : "neutral"}>{image.kind}</Badge>
      </div>
      <div className="mt-1 truncate font-medium" title={image.filename}>{image.filename}</div>
      <div className="mt-0.5 text-xs text-muted">
        {image.width} × {image.height} px · {image.band_count} band{image.band_count > 1 ? "s" : ""}
        {image.pixel_size_m ? ` · ${image.pixel_size_m.toFixed(2)} m/px` : ""}
        {image.georeferenced ? " · georeferenced" : " · no coordinates"}
      </div>
      {image.kind !== "rgb" && <div className="mt-0.5 truncate font-mono text-[11px] text-muted" title={image.band_names.join(", ")}>{image.band_names.join(" ")}</div>}
    </div>
  );
}

function UploadBox() {
  const { upload, uploading, image, before } = useStore();
  const [over, setOver] = useState(false);
  const mainRef = useRef<HTMLInputElement>(null);
  const beforeRef = useRef<HTMLInputElement>(null);
  const pick = (role: "image" | "before") => (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f) void upload(f, role);
    e.target.value = "";
  };
  return (
    <div className="space-y-2">
      <div
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void upload(f, "image");
        }}
        className={`flex items-center gap-2 rounded-md border border-dashed px-3 py-2.5 ${over ? "border-accent bg-accent/10" : "border-line"}`}
      >
        <button className="btn-primary" onClick={() => mainRef.current?.click()} disabled={uploading}>
          {uploading ? <Spinner label="Uploading" /> : null} Upload image
        </button>
        <span className="text-xs text-muted">PNG, JPG or GeoTIFF — or drop it here</span>
        <input ref={mainRef} type="file" accept=".png,.jpg,.jpeg,.tif,.tiff" className="sr-only" onChange={pick("image")} aria-label="Choose image file" />
      </div>
      {image && (
        <div className="flex items-center gap-2">
          <button className="btn text-xs" onClick={() => beforeRef.current?.click()} disabled={uploading}>
            {before ? "Replace" : "Add"} before image
          </button>
          <span className="text-xs text-muted">for change detection / flood comparison</span>
          <input ref={beforeRef} type="file" accept=".png,.jpg,.jpeg,.tif,.tiff" className="sr-only" onChange={pick("before")} aria-label="Choose before image file" />
        </div>
      )}
    </div>
  );
}

function SampleGallery() {
  const setImages = useStore((s) => s.setImages);
  const [samples, setSamples] = useState<SampleSlot[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [opening, setOpening] = useState<string | null>(null);
  useEffect(() => {
    api.samples().then(setSamples).catch((e) => setErr(e instanceof ApiError ? e.message : String(e)));
  }, []);
  const open = async (s: SampleSlot) => {
    setOpening(s.id);
    try {
      const r = await api.openSample(s.id);
      setImages(r.image, r.before_image, r.suggested_questions);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally {
      setOpening(null);
    }
  };
  if (err) return <ErrorBanner message={err} onClose={() => setErr(null)} />;
  if (!samples) return <Skeleton className="h-16" />;
  return (
    <div>
      <div className="label mb-1.5">Sample scenes</div>
      <ul className="grid grid-cols-2 gap-1.5">
        {samples.map((s) => (
          <li key={s.id}>
            <button
              className="btn w-full justify-start text-left text-xs"
              disabled={!s.available || opening !== null}
              onClick={() => void open(s)}
              title={s.available ? s.description : `${s.description}\nMissing: ${s.missing.join(", ")}\n${s.hint ?? ""}`}
            >
              {opening === s.id ? <Spinner label="Opening" /> : <span aria-hidden className={`h-2 w-2 rounded-full ${s.available ? "bg-ok" : "bg-line"}`} />}
              <span className="truncate">{s.title}</span>
            </button>
          </li>
        ))}
      </ul>
      {samples.every((s) => !s.available) && (
        <p className="mt-1.5 text-xs text-muted">No sample files found. Run <code className="font-mono">scripts\prepare_demo.ps1</code> or see docs/USER_GUIDE.md.</p>
      )}
    </div>
  );
}

function TurnView({ turn, active, onSelect }: { turn: TurnState; active: boolean; onSelect: () => void }) {
  return (
    <div className="space-y-1.5">
      <div className="ml-auto max-w-[92%] rounded-lg rounded-br-sm bg-accent px-3 py-1.5 text-accent-ink">{turn.question}</div>
      <button
        onClick={onSelect}
        aria-pressed={active}
        className={`block w-full rounded-lg rounded-bl-sm border px-3 py-2 text-left transition-colors ${active ? "border-accent bg-raised" : "border-line bg-raised hover:border-accent/60"}`}
      >
        {turn.status === "running" && !turn.answer && (
          <span className="flex items-center gap-2 text-muted">
            <Spinner label="Working" /> {turn.steps.length ? `Running ${turn.steps[turn.steps.length - 1].tool}…` : turn.plan ? "Planning done, starting tools…" : "Planning…"}
          </span>
        )}
        {turn.answer && (
          <div aria-live="polite" className="whitespace-pre-wrap leading-relaxed">
            {turn.answer}
            {turn.status === "running" && <span className="ml-0.5 inline-block h-3.5 w-1.5 animate-pulse bg-accent align-middle" />}
          </div>
        )}
        {turn.status === "error" && <div className="mt-1 text-danger">{turn.error ?? "Something went wrong."}</div>}
        {turn.status === "done" && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px] text-muted">
            <span>{fmtMs(turn.latencyMs)}</span>
            <span>·</span>
            <span>{turn.plan?.router === "llm" ? "LLM router" : "rule router"}</span>
            <span>·</span>
            <span>{turn.composer === "llm" ? "LLM answer" : "template answer"}</span>
            {turn.grounded === false && <Badge tone="danger">numbers not verified</Badge>}
          </div>
        )}
      </button>
    </div>
  );
}

export default function ChatPanel() {
  const { image, before, turns, activeTurnId, busy, ask, cancel, suggestions, error, clearError, setActiveTurn, newSession } = useStore();
  const [text, setText] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [turns]);
  const submit = () => {
    const q = text.trim();
    if (!q || busy || !image) return;
    setText("");
    void ask(q);
  };
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="space-y-3 border-b border-line p-3">
        <UploadBox />
        {image && <ImageCard image={image} label="Image" />}
        {before && <ImageCard image={before} label="Before image" />}
        {!image && <SampleGallery />}
        {image && (
          <details className="group">
            <summary className="label cursor-pointer select-none">Sample scenes</summary>
            <div className="mt-2"><SampleGallery /></div>
          </details>
        )}
      </div>

      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-3" role="log" aria-label="Conversation">
        {error && <ErrorBanner message={error} onClose={clearError} />}
        {!turns.length && (
          <div className="text-muted">
            {image ? "Ask a question about this image, or try a suggestion below." : "Open an image or a sample scene to begin."}
          </div>
        )}
        {turns.map((t) => (
          <TurnView key={t.id} turn={t} active={t.id === activeTurnId} onSelect={() => setActiveTurn(t.id)} />
        ))}
        <div ref={endRef} />
      </div>

      <div className="space-y-2 border-t border-line p-3">
        {image && !busy && suggestions.length > 0 && (
          <div className="flex flex-wrap gap-1.5" aria-label="Suggested questions">
            {suggestions.slice(0, 5).map((q) => (
              <button key={q} className="chip hover:border-accent hover:text-ink" onClick={() => void ask(q)}>
                {q}
              </button>
            ))}
          </div>
        )}
        <form
          onSubmit={(e) => { e.preventDefault(); submit(); }}
          className="flex items-end gap-2"
        >
          <label className="sr-only" htmlFor="question">Question</label>
          <textarea
            id="question"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
            }}
            rows={2}
            maxLength={1000}
            placeholder={image ? "Ask about this image…" : "Open an image first"}
            disabled={!image}
            className="min-h-[44px] flex-1 resize-none rounded-md border border-line bg-raised px-3 py-2 placeholder:text-muted focus:border-accent disabled:opacity-50"
          />
          {busy ? (
            <button type="button" className="btn" onClick={cancel}>Stop</button>
          ) : (
            <button type="submit" className="btn-primary" disabled={!image || !text.trim()}>Ask</button>
          )}
        </form>
        {turns.length > 0 && (
          <button className="text-xs text-muted underline-offset-2 hover:underline" onClick={newSession} disabled={busy}>
            Start a new conversation (keep image)
          </button>
        )}
      </div>
    </div>
  );
}
