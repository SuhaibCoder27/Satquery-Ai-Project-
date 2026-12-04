import { create } from "zustand";

import { ApiError, api, streamChat, streamCompare } from "./api";
import type {
  CompareBody,
  ImageInfo,
  OverlayInfo,
  PlanInfo,
  SessionDetail,
  SseEvent,
  Step,
  TurnState,
} from "./types";

export interface LayerState {
  visible: boolean;
  opacity: number;
}

/** Pure reducer: apply one server event to the in-flight turn. */
export function applyEvent(turn: TurnState, ev: SseEvent): TurnState {
  const d = ev.data as Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  switch (ev.event) {
    case "plan_created":
      return { ...turn, plan: d as unknown as PlanInfo };
    case "tool_started": {
      const step: Step = { step: d.step, tool: d.tool, args: d.args ?? {}, status: "running" };
      return { ...turn, steps: [...turn.steps.filter((s) => s.step !== step.step), step] };
    }
    case "tool_finished": {
      const step: Step = {
        step: d.step,
        tool: d.tool,
        args: d.args ?? {},
        status: d.status,
        summary: d.summary,
        metrics: d.metrics,
        model_name: d.model_name,
        model_version: d.model_version,
        used_finetuned: d.used_finetuned,
        limitations: d.limitations,
        latency_ms: d.latency_ms,
        error: d.error,
      };
      const overlays = [...turn.overlays, ...((d.overlays ?? []) as OverlayInfo[])];
      return { ...turn, steps: [...turn.steps.filter((s) => s.step !== step.step), step].sort((a, b) => a.step - b.step), overlays };
    }
    case "answer_token":
      return { ...turn, answer: turn.answer + String(d.text ?? "") };
    case "answer_replace":
      return { ...turn, answer: String(d.text ?? "") };
    case "answer_done":
      return {
        ...turn,
        status: "done",
        answer: String(d.answer ?? turn.answer),
        composer: d.composer,
        composerNote: d.composer_note,
        grounded: d.numbers_grounded,
        latencyMs: d.latency_ms,
        composerMs: d.composer_ms,
      };
    case "error":
      return { ...turn, status: "error", error: String(d.message ?? "Unknown error") };
    default:
      return turn;
  }
}

/**
 * Default visibility: everything is shown except threshold masks that accompany a heatmap, and heatmaps that would
 * cover a change map (the change map is the evidence; the index heatmap is context the user can switch on).
 */
export function defaultLayers(turn: TurnState): Record<string, LayerState> {
  const hasHeatmap = turn.overlays.some((o) => o.layer_type === "heatmap");
  const hasChange = turn.overlays.some((o) => o.layer_type === "change");
  const out: Record<string, LayerState> = {};
  for (const ov of turn.overlays) {
    const hidden = (hasHeatmap && ov.layer_type === "mask") || (hasChange && ov.layer_type === "heatmap");
    out[ov.id] = { visible: !hidden, opacity: ov.opacity };
  }
  return out;
}

/** A saved turn is only "running" while the server says so; cancelled and interrupted turns are shown as errors. */
export function turnStatus(status: string): TurnState["status"] {
  return status === "done" ? "done" : status === "running" ? "running" : "error";
}

function turnFromDetail(t: SessionDetail["turns"][number]): TurnState {
  return {
    id: t.id,
    question: t.question,
    answer: t.answer,
    status: turnStatus(t.status),
    plan: {
      router: (t.plan.source as "llm" | "fallback") ?? "fallback",
      fallback_reason: t.plan.fallback_reason ?? null,
      issues: t.plan.issues ?? [],
      unanswerable: t.plan.unanswerable ?? null,
      latency_ms: t.router_ms,
      steps: (t.plan.steps ?? []).map((s, i) => ({ step: i + 1, tool: s.tool, args: s.args })),
    },
    steps: t.tool_runs.map((r) => ({
      step: r.step,
      tool: r.tool,
      args: r.args,
      status: r.status === "ok" ? "ok" : r.status === "running" ? "running" : "error",
      summary: r.result.summary,
      metrics: r.result.metrics,
      model_name: r.result.model_name,
      model_version: r.result.model_version,
      used_finetuned: r.result.used_finetuned,
      limitations: r.result.limitations,
      latency_ms: r.latency_ms,
      error: r.error ?? undefined,
    })),
    overlays: t.overlays,
    composer: t.composer_used as "llm" | "template",
    latencyMs: t.latency_ms,
    composerMs: t.composer_ms,
    error: t.error ?? undefined,
  };
}

type Theme = "light" | "dark";

/** Starts one server-sent-event stream; the store feeds every event into the in-flight turn. */
type StreamOpener = (onEvent: (e: SseEvent) => void, signal: AbortSignal) => Promise<void>;

interface State {
  image: ImageInfo | null;
  before: ImageInfo | null;
  sessionId: string | null;
  turns: TurnState[];
  activeTurnId: string | null;
  layers: Record<string, LayerState>;
  suggestions: string[];
  busy: boolean;
  uploading: boolean;
  error: string | null;
  swipe: { enabled: boolean; pos: number };
  theme: Theme;
  selectedFeature: Record<string, unknown> | null;
  abort: AbortController | null;

  setImages: (image: ImageInfo, before?: ImageInfo | null, suggestions?: string[]) => void;
  upload: (file: File, role: "image" | "before") => Promise<void>;
  ask: (question: string) => Promise<void>;
  compare: (body: CompareBody) => Promise<void>;
  runStream: (label: string, open: StreamOpener) => Promise<void>;
  cancel: () => void;
  loadSession: (id: string) => Promise<void>;
  newSession: () => void;
  setActiveTurn: (id: string | null) => void;
  setLayer: (id: string, patch: Partial<LayerState>) => void;
  setSwipe: (patch: Partial<State["swipe"]>) => void;
  toggleTheme: () => void;
  clearError: () => void;
  setSelectedFeature: (f: Record<string, unknown> | null) => void;
}

const initialTheme = (): Theme => {
  try {
    const t = localStorage.getItem("satquery-theme");
    if (t === "dark" || t === "light") return t;
  } catch {
    /* storage unavailable */
  }
  return typeof matchMedia !== "undefined" && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
};

const msg = (e: unknown) => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : String(e));

export const useStore = create<State>((set, get) => ({
  image: null,
  before: null,
  sessionId: null,
  turns: [],
  activeTurnId: null,
  layers: {},
  suggestions: [],
  busy: false,
  uploading: false,
  error: null,
  swipe: { enabled: true, pos: 50 },
  theme: initialTheme(),
  selectedFeature: null,
  abort: null,

  setImages: (image, before = null, suggestions) =>
    set({
      image,
      before,
      sessionId: null,
      turns: [],
      activeTurnId: null,
      layers: {},
      error: null,
      suggestions: suggestions ?? image.suggested_questions,
      selectedFeature: null,
    }),

  upload: async (file, role) => {
    set({ uploading: true, error: null });
    try {
      const info = await api.uploadImage(file);
      if (role === "image") get().setImages(info, get().before);
      else set({ before: info, sessionId: null, suggestions: get().image?.suggested_questions ?? [] });
    } catch (e) {
      set({ error: msg(e) });
    } finally {
      set({ uploading: false });
    }
  },

  ask: async (question) => {
    const { image, before, sessionId } = get();
    if (!image) return;
    await get().runStream(question, (onEvent, signal) =>
      streamChat({ question, session_id: sessionId ?? undefined, image_id: image.id, before_image_id: before?.id }, onEvent, signal),
    );
  },

  compare: async (body) => {
    get().newSession(); // every comparison is its own saved session
    await get().runStream("Compare before and after", (onEvent, signal) => streamCompare(body, onEvent, signal));
  },

  runStream: async (question, open) => {
    if (get().busy || !question.trim()) return;
    const ctl = new AbortController();
    const placeholder: TurnState = { id: `pending-${Date.now()}`, question, answer: "", status: "running", steps: [], overlays: [] };
    set((s) => ({ busy: true, error: null, abort: ctl, turns: [...s.turns, placeholder], activeTurnId: placeholder.id, selectedFeature: null }));
    const patchLast = (fn: (t: TurnState) => TurnState) =>
      set((s) => {
        const turns = s.turns.slice();
        const i = turns.length - 1;
        const next = fn(turns[i]);
        turns[i] = next;
        return { turns, activeTurnId: next.id };
      });
    try {
      await open(
        (ev) => {
          if (ev.event === "turn_started") {
            const d = ev.data as { turn_id: string; session_id: string };
            set({ sessionId: d.session_id });
            patchLast((t) => ({ ...t, id: d.turn_id }));
            return;
          }
          patchLast((t) => applyEvent(t, ev));
          if (ev.event === "tool_finished") {
            const last = get().turns[get().turns.length - 1];
            set((s) => ({ layers: { ...s.layers, ...defaultLayers(last), ...pickExisting(s.layers, last) } }));
          }
        },
        ctl.signal,
      );
      patchLast((t) => (t.status === "running" ? { ...t, status: ctl.signal.aborted ? "error" : "done", error: ctl.signal.aborted ? "Cancelled" : t.error } : t));
    } catch (e) {
      patchLast((t) => ({ ...t, status: "error", error: msg(e) }));
      set({ error: msg(e) });
    } finally {
      set({ busy: false, abort: null });
    }
  },

  cancel: () => get().abort?.abort(),

  loadSession: async (id) => {
    set({ error: null });
    try {
      const d = await api.session(id);
      if (!d.image) throw new Error("The image of this session is no longer available.");
      const turns = d.turns.map(turnFromDetail);
      const last = turns[turns.length - 1];
      set({
        image: d.image,
        before: d.before_image,
        sessionId: d.id,
        turns,
        activeTurnId: last?.id ?? null,
        layers: last ? defaultLayers(last) : {},
        suggestions: d.image.suggested_questions,
        selectedFeature: null,
      });
    } catch (e) {
      set({ error: msg(e) });
    }
  },

  newSession: () => set({ sessionId: null, turns: [], activeTurnId: null, layers: {}, error: null, selectedFeature: null }),

  setActiveTurn: (id) => {
    const t = get().turns.find((x) => x.id === id);
    set((s) => ({ activeTurnId: id, layers: t ? { ...defaultLayers(t), ...pickExisting(s.layers, t) } : s.layers, selectedFeature: null }));
  },
  setLayer: (id, patch) => set((s) => ({ layers: { ...s.layers, [id]: { ...s.layers[id], ...patch } } })),
  setSwipe: (patch) => set((s) => ({ swipe: { ...s.swipe, ...patch } })),
  toggleTheme: () => {
    const next: Theme = get().theme === "dark" ? "light" : "dark";
    document.documentElement.classList.toggle("dark", next === "dark");
    try {
      localStorage.setItem("satquery-theme", next);
    } catch {
      /* storage unavailable */
    }
    set({ theme: next });
  },
  clearError: () => set({ error: null }),
  setSelectedFeature: (f) => set({ selectedFeature: f }),
}));

function pickExisting(layers: Record<string, LayerState>, turn: TurnState): Record<string, LayerState> {
  const out: Record<string, LayerState> = {};
  for (const ov of turn.overlays) if (layers[ov.id]) out[ov.id] = layers[ov.id];
  return out;
}

export function activeTurn(s: Pick<State, "turns" | "activeTurnId">): TurnState | undefined {
  return s.turns.find((t) => t.id === s.activeTurnId) ?? s.turns[s.turns.length - 1];
}
