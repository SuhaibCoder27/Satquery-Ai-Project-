import type { FeatureCollection } from "geojson";

import { SseBuffer } from "./lib/sse";
import type {
  BBox,
  ChangeIndex,
  CompareBody,
  CompatReport,
  EvalResults,
  ImageInfo,
  LiveCompare,
  LiveFetch,
  LiveScene,
  LiveSource,
  LiveStatus,
  ModelStatus,
  SampleOpen,
  SampleSlot,
  SessionDetail,
  SessionSummary,
  SseEvent,
  WatchArea,
  WatchCheck,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code?: string,
  ) {
    super(message);
  }
}

async function parseError(r: Response): Promise<ApiError> {
  try {
    const body = await r.json();
    return new ApiError(body?.error?.message ?? r.statusText, r.status, body?.error?.code);
  } catch {
    return new ApiError(r.statusText || "Request failed", r.status);
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(url, init);
  } catch {
    throw new ApiError("Cannot reach the SatQuery backend. Is it running on port 8000?", 0, "network");
  }
  if (!r.ok) throw await parseError(r);
  if (r.status === 204) return undefined as T;
  return (await r.json()) as T;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  uploadImage(file: File): Promise<ImageInfo> {
    const fd = new FormData();
    fd.append("file", file);
    return request<ImageInfo>("/api/images", { method: "POST", body: fd });
  },
  images: () => request<ImageInfo[]>("/api/images"),
  changeCompat: (before: string, after: string, index: ChangeIndex = "auto") =>
    request<CompatReport>(
      `/api/change/compatibility?${new URLSearchParams({ before_image_id: before, after_image_id: after, index })}`,
    ),
  samples: () => request<SampleSlot[]>("/api/samples"),
  openSample: (id: string) => request<SampleOpen>(`/api/samples/${id}/open`, { method: "POST" }),
  sessions: () => request<SessionSummary[]>("/api/sessions"),
  session: (id: string) => request<SessionDetail>(`/api/sessions/${id}`),
  deleteSession: (id: string) => request<void>(`/api/sessions/${id}`, { method: "DELETE" }),
  modelStatus: () => request<ModelStatus>("/api/models/status"),
  warmup: () =>
    request<Record<string, string>>("/api/models/warmup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  evaluation: () => request<EvalResults>("/api/evaluation/results"),
  liveStatus: () => request<LiveStatus>("/api/live/status"),
  liveSearch: (b: { source: LiveSource; bbox: BBox; start: string; end: string; max_cloud: number }) =>
    request<{ scenes: LiveScene[]; count: number; area_km2: number }>("/api/live/search", json("POST", b)),
  liveFetch: (b: { source: LiveSource; bbox: BBox; scene_id?: string; end?: string; max_cloud: number }) =>
    request<LiveFetch>("/api/live/fetch", json("POST", b)),
  liveCompare: (b: { source: LiveSource; bbox: BBox; before_date: string; max_cloud: number; index?: string; before_scene_id?: string }) =>
    request<LiveCompare>("/api/live/compare", json("POST", b)),
  watches: () => request<WatchArea[]>("/api/live/watch"),
  createWatch: (b: { name: string; bbox: BBox; index: string; direction: string; threshold_pct: number; max_cloud: number }) =>
    request<WatchArea>("/api/live/watch", json("POST", b)),
  patchWatch: (id: string, b: Partial<Pick<WatchArea, "name" | "direction" | "threshold_pct" | "max_cloud" | "enabled">>) =>
    request<WatchArea>(`/api/live/watch/${id}`, json("PATCH", b)),
  deleteWatch: (id: string) => request<void>(`/api/live/watch/${id}`, { method: "DELETE" }),
  checkWatch: (id: string) =>
    request<{ watch: WatchArea; check: WatchCheck | null }>(`/api/live/watch/${id}/check`, { method: "POST" }),
  resetBaseline: (id: string) => request<WatchArea>(`/api/live/watch/${id}/reset-baseline`, { method: "POST" }),
  watchChecks: (id: string) => request<WatchCheck[]>(`/api/live/watch/${id}/checks`),
  alerts: () => request<WatchCheck[]>("/api/live/alerts"),
  ackAlert: (id: string) => request<void>(`/api/live/alerts/${id}/ack`, { method: "POST" }),
  geojson: (url: string) => request<FeatureCollection>(url),
  async report(sessionId: string): Promise<Blob> {
    const r = await fetch(`/api/reports/${sessionId}`, { method: "POST" });
    if (!r.ok) throw await parseError(r);
    return r.blob();
  },
};

export interface ChatBody {
  question: string;
  session_id?: string;
  image_id?: string;
  before_image_id?: string;
}

/** POST ``body`` to an SSE endpoint and call ``onEvent`` for every event. Resolves when the stream ends. */
async function streamSse(url: string, body: unknown, onEvent: (e: SseEvent) => void, signal?: AbortSignal): Promise<void> {
  let r: Response;
  try {
    r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") return;
    throw new ApiError("Cannot reach the SatQuery backend. Is it running on port 8000?", 0, "network");
  }
  if (!r.ok || !r.body) throw await parseError(r);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  const buf = new SseBuffer();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const ev of buf.push(dec.decode(value, { stream: true }))) onEvent(ev);
    }
  } catch (e) {
    if ((e as Error).name !== "AbortError") throw e;
  }
}

/** POST /api/chat (one question). */
export const streamChat = (body: ChatBody, onEvent: (e: SseEvent) => void, signal?: AbortSignal): Promise<void> =>
  streamSse("/api/chat", body, onEvent, signal);

/** POST /api/change/compare (two images, fixed plan, same events as chat). */
export const streamCompare = (body: CompareBody, onEvent: (e: SseEvent) => void, signal?: AbortSignal): Promise<void> =>
  streamSse("/api/change/compare", body, onEvent, signal);
