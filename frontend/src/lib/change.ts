import type { ChangeIndex, CompatReport, ImageInfo, Step, TurnState } from "../types";
import { fmtValue } from "./format";

/** Everything the Change Studio shows about a finished comparison. Every field is copied from the tool's metrics. */
export interface ChangeSummary {
  index: string;
  method: string;
  threshold: number | null;
  changedHectares: number | null;
  changedPixels: number | null;
  percentChanged: number | null;
  validPixels: number | null;
  totalPixels: number | null;
  excludedPixels: number | null;
  validCoveragePercent: number | null;
  increaseHectares: number | null;
  decreaseHectares: number | null;
  targetClass: string | null;
  beforeHectares: number | null;
  afterHectares: number | null;
  netChangeHectares: number | null;
  crs: string | null;
  pixelSizeM: number | null;
  boundsWgs84: number[] | null;
  areaBasis: string | null;
  beforeImage: string | null;
  afterImage: string | null;
  beforeDate: string | null;
  afterDate: string | null;
  usedFinetuned: boolean;
  modelName: string | null;
  latencyMs: number | null;
  limitations: string[];
}

const n = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const s = (v: unknown): string | null => (typeof v === "string" && v ? v : null);

/** The detect_change result of a turn, or null while it has not produced one. */
export function changeStep(turn: TurnState | undefined): Step | null {
  return turn?.steps.find((st) => st.tool === "detect_change" && st.status === "ok" && st.metrics) ?? null;
}

export function summariseChange(turn: TurnState | undefined): ChangeSummary | null {
  const step = changeStep(turn);
  if (!step?.metrics) return null;
  const m = step.metrics;
  return {
    index: s(m.index) ?? "-",
    method: s(m.method) ?? "-",
    threshold: n(m.threshold),
    changedHectares: n(m.changed_hectares),
    changedPixels: n(m.changed_pixels),
    percentChanged: n(m.percent_changed),
    validPixels: n(m.valid_pixels),
    totalPixels: n(m.total_pixels),
    excludedPixels: n(m.excluded_pixels),
    validCoveragePercent: n(m.valid_coverage_percent),
    increaseHectares: n(m.increase_hectares),
    decreaseHectares: n(m.decrease_hectares),
    targetClass: s(m.target_class),
    beforeHectares: n(m.before_hectares),
    afterHectares: n(m.after_hectares),
    netChangeHectares: n(m.net_change_hectares),
    crs: s(m.crs),
    pixelSizeM: n(m.pixel_size_m),
    boundsWgs84: Array.isArray(m.bounds_wgs84) ? (m.bounds_wgs84 as number[]) : null,
    areaBasis: s(m.area_basis),
    beforeImage: s(m.before_image),
    afterImage: s(m.after_image),
    beforeDate: s(m.before_date),
    afterDate: s(m.after_date),
    usedFinetuned: step.used_finetuned ?? false,
    modelName: step.model_name ?? null,
    latencyMs: step.latency_ms ?? null,
    limitations: step.limitations ?? [],
  };
}

/**
 * An area for display. The tool's hectare value is shown unchanged; for very small or very large areas the same
 * quantity is also given in square metres or square kilometres (plain unit conversion, nothing new is measured).
 */
export function formatArea(hectares: number | null): { primary: string; alt: string | null } {
  if (hectares == null) return { primary: "not available", alt: null };
  const primary = `${fmtValue(hectares)} ha`;
  if (hectares > 0 && hectares < 1) return { primary, alt: `${fmtValue(Math.round(hectares * 10_000))} m²` };
  if (hectares >= 100) return { primary, alt: `${fmtValue(Number((hectares / 100).toFixed(2)))} km²` };
  return { primary, alt: null };
}

export function fmtBounds(b: number[] | null): string {
  if (!b || b.length !== 4) return "-";
  const [w, so, e, no] = b;
  return `W ${w.toFixed(4)}, S ${so.toFixed(4)}, E ${e.toFixed(4)}, N ${no.toFixed(4)}`;
}

/** Short one-line description of an image for a picker option. */
export function imageLabel(im: ImageInfo): string {
  const date = im.live?.date ? ` · ${im.live.date}` : "";
  return `${im.filename} · ${im.kind} · ${im.width}×${im.height}${date}`;
}

/** Whether Run Comparison may be pressed, and why not. */
export function runBlocker(
  before: string | null,
  after: string | null,
  compat: CompatReport | null,
  checking: boolean,
  busy: boolean,
): string | null {
  if (!before || !after) return "Choose a before image and an after image.";
  if (before === after) return "The before and after images must be different.";
  if (checking) return "Checking whether the images can be compared…";
  if (!compat) return "The compatibility check has not finished.";
  if (!compat.can_run) return "These images cannot be compared; see the compatibility panel.";
  if (busy) return "A comparison is already running.";
  return null;
}

/** The index to keep selected once a pair has been checked: the choice if the pair supports it, else automatic. */
export function validIndex(index: ChangeIndex, compat: CompatReport | null): ChangeIndex {
  if (!compat || index === "auto" || index === "rgb") return index;
  return compat.available_indices.includes(index) ? index : "auto";
}

export function parseThreshold(text: string): { value: number | undefined; error: string | null } {
  const t = text.trim();
  if (!t) return { value: undefined, error: null };
  const v = Number(t);
  if (!Number.isFinite(v) || v <= 0 || v > 2) return { value: undefined, error: "Threshold must be a number above 0 and at most 2." };
  return { value: v, error: null };
}
