export interface MapInfo {
  mode: "geo" | "pixel";
  bounds: [[number, number], [number, number]]; // [[south, west], [north, east]]
}

export interface ImageInfo {
  id: string;
  filename: string;
  kind: "rgb" | "multispectral" | "sar" | "grayscale";
  sensor: string;
  width: number;
  height: number;
  band_count: number;
  band_names: string[];
  dtype: string;
  crs: string | null;
  georeferenced: boolean;
  pixel_size_m: number | null;
  bounds_wgs84: number[] | null;
  is_sample: boolean;
  preview_url: string;
  map: MapInfo;
  suggested_questions: string[];
}

export interface LegendItem {
  label: string;
  color: string;
}

export interface OverlayInfo {
  id: string;
  kind: "geojson" | "png";
  layer_type: "boxes" | "mask" | "heatmap" | "change";
  label: string;
  legend: LegendItem[];
  opacity: number;
  url: string;
}

export type StepStatus = "running" | "ok" | "error";

export interface Step {
  step: number;
  tool: string;
  args: Record<string, unknown>;
  status: StepStatus;
  summary?: string;
  metrics?: Record<string, unknown>;
  model_name?: string;
  model_version?: string;
  used_finetuned?: boolean;
  limitations?: string[];
  latency_ms?: number;
  error?: string;
}

export interface PlanInfo {
  router: "llm" | "fallback";
  fallback_reason: string | null;
  issues: string[];
  unanswerable: string | null;
  latency_ms: number;
  steps: { step: number; tool: string; args: Record<string, unknown> }[];
}

export interface TurnState {
  id: string;
  question: string;
  answer: string;
  status: "running" | "done" | "error";
  plan?: PlanInfo;
  steps: Step[];
  overlays: OverlayInfo[];
  composer?: "llm" | "template";
  composerNote?: string | null;
  grounded?: boolean;
  latencyMs?: number;
  composerMs?: number;
  error?: string;
}

export interface SampleSlot {
  id: string;
  title: string;
  kind: string;
  description: string;
  questions: string[];
  available: boolean;
  has_before: boolean;
  missing: string[];
  hint: string | null;
}

export interface SampleOpen {
  sample: SampleSlot;
  image: ImageInfo;
  before_image: ImageInfo | null;
  suggested_questions: string[];
}

export interface SessionSummary {
  id: string;
  title: string;
  created_at: string;
  turn_count: number;
  image: ImageInfo | null;
  before_image: ImageInfo | null;
}

export interface SessionDetail extends SessionSummary {
  turns: {
    id: string;
    question: string;
    answer: string;
    status: string;
    error: string | null;
    plan: { steps?: { tool: string; args: Record<string, unknown> }[]; source?: string; fallback_reason?: string | null; issues?: string[]; unanswerable?: string | null; latency_ms?: number };
    router_used: string;
    composer_used: string;
    latency_ms: number;
    router_ms: number;
    composer_ms: number;
    created_at: string;
    tool_runs: {
      step: number;
      tool: string;
      args: Record<string, unknown>;
      status: string;
      error: string | null;
      latency_ms: number;
      result: {
        summary?: string;
        metrics?: Record<string, unknown>;
        model_name?: string;
        model_version?: string;
        used_finetuned?: boolean;
        limitations?: string[];
      };
    }[];
    overlays: OverlayInfo[];
  }[];
}

export interface ModelRow {
  key: string;
  label: string;
  task: string;
  loaded: boolean;
  device: string;
  weights: "fine-tuned" | "pretrained";
  finetuned_path: string;
  model_name: string | null;
  model_version: string | null;
  load_ms: number | null;
  calls: number;
  avg_latency_ms: number | null;
  error: string | null;
}

export interface ModelStatus {
  profile: string;
  cuda: boolean;
  models: ModelRow[];
  llm: {
    provider: string;
    model: string;
    url: string;
    available: boolean;
    reason: string | null;
    router_enabled: boolean;
    composer_enabled: boolean;
  };
  tools: { name: string; description: string; input_schema: unknown }[];
}

export interface EvalFile {
  name: string;
  modified: string;
  data: Record<string, unknown>;
}

export interface EvalResults {
  files: EvalFile[];
  charts: string[];
  how_to_run: string[];
}

export type SseEvent = { event: string; data: Record<string, unknown> };
