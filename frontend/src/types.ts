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
  live?: LiveProvenance | null;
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

export type CheckLevel = "ok" | "warn" | "error";

export interface CompatCheck {
  id: string;
  level: CheckLevel;
  message: string;
}

export interface CompatImage {
  id: string;
  filename: string;
  kind: string;
  sensor: string;
  width: number;
  height: number;
  crs: string | null;
  georeferenced: boolean;
  pixel_size_m: number | null;
  bounds_wgs84: number[] | null;
  band_names: string[];
  date: string | null;
}

export interface CompatReport {
  can_run: boolean;
  status: "compatible" | "compatible_with_warnings" | "incompatible";
  checks: CompatCheck[];
  available_indices: string[];
  recommended_index: string | null;
  before: CompatImage;
  after: CompatImage;
}

export type ChangeIndex = "auto" | "ndvi" | "ndwi" | "ndbi" | "rgb";

export interface CompareBody {
  before_image_id: string;
  after_image_id: string;
  index: ChangeIndex;
  threshold?: number;
  include_index_overlay?: boolean;
}

export type SseEvent = { event: string; data: Record<string, unknown> };

// ---- live satellite data (optional online mode) ----------------------------------------

export type LiveSource = "sentinel-2" | "sentinel-1";
export type BBox = { west: number; south: number; east: number; north: number };

export interface LiveProvenance {
  source: LiveSource;
  scene_id: string;
  date: string;
  datetime: string;
  platform: string | null;
  orbit_state: string | null;
  cloud_cover_scene: number | null;
  cloud_pct_bbox: number | null;
  valid_pct_bbox: number;
  catalogue: string;
  bbox: number[];
}

export interface LiveStatus {
  enabled: boolean;
  max_area_km2: number;
  catalogues: Record<string, string>;
  scheduler: boolean;
  check_interval_h: number;
  pixel_size_m: number;
}

export interface LiveScene {
  id: string;
  source: LiveSource;
  datetime: string;
  date: string;
  cloud_cover: number | null;
  thumbnail_url: string | null;
  platform: string | null;
  orbit_state: string | null;
}

export interface LiveFetch {
  image: ImageInfo;
  scene: LiveScene;
  cloud_pct_bbox: number | null;
  valid_pct_bbox: number;
  from_cache: boolean;
  skipped: { scene_id: string; date: string; reason: string }[];
}

export interface LiveCompare {
  session_id: string;
  after: ImageInfo;
  before: ImageInfo;
  after_scene: LiveScene;
  before_scene: LiveScene;
  tool: string;
  summary: string;
  metrics: Record<string, unknown>;
  overlays: OverlayInfo[];
  limitations: string[];
  model_name: string;
  model_version: string;
  used_finetuned: boolean;
  latency_ms: number;
  skipped: { scene_id: string; date: string; reason: string }[];
}

export interface WatchArea {
  id: string;
  name: string;
  bbox: number[];
  index: "ndvi" | "ndwi" | "ndbi";
  direction: "increase" | "decrease" | "either";
  threshold_pct: number;
  max_cloud: number;
  enabled: boolean;
  rule: string;
  created_at: string;
  last_checked_at: string | null;
  last_scene_date: string | null;
  last_status: string;
  last_error: string | null;
  baseline: { value_ha: number; scene_id: string; date: string; image_id: string } | null;
}

export interface WatchCheck {
  id: string;
  watch_id: string;
  watch_name: string | null;
  scene_id: string;
  scene_date: string;
  value_ha: number | null;
  baseline_ha: number | null;
  change_pct: number | null;
  triggered: boolean;
  acknowledged: boolean;
  message: string;
  image_id: string | null;
  created_at: string;
  overlays: OverlayInfo[];
}
