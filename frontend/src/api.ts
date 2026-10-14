import type { FeatureCollection } from "geojson";

import { SseBuffer } from "./lib/sse";
import type {
  EvalResults,
  ImageInfo,
  ModelStatus,
  SampleOpen,
  SampleSlot,
  SessionDetail,
  SessionSummary,
  SseEvent,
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

export const api = {
  uploadImage(file: File): Promise<ImageInfo> {
    const fd = new FormData();
    fd.append("file", file);
    return request<ImageInfo>("/api/images", { method: "POST", body: fd });
  },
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

/** POST /api/chat and call ``onEvent`` for every server-sent event. Resolves when the stream ends. */
export async function streamChat(body: ChatBody, onEvent: (e: SseEvent) => void, signal?: AbortSignal): Promise<void> {
  let r: Response;
  try {
    r = await fetch("/api/chat", {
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
