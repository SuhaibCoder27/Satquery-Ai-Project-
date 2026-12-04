import { describe, expect, it } from "vitest";

import type { CompatReport, TurnState } from "../types";
import { formatArea, parseThreshold, runBlocker, summariseChange, validIndex } from "./change";

const turn = (over: Partial<TurnState> = {}): TurnState => ({
  id: "t",
  question: "q",
  answer: "",
  status: "done",
  steps: [
    {
      step: 1,
      tool: "detect_change",
      args: {},
      status: "ok",
      used_finetuned: false,
      model_name: "Index differencing baseline",
      limitations: ["observed change, not a confirmed event"],
      metrics: {
        index: "NDVI",
        method: "index differencing",
        threshold: 0.2,
        changed_hectares: 9,
        changed_pixels: 900,
        percent_changed: 16.67,
        valid_pixels: 5400,
        total_pixels: 5400,
        excluded_pixels: 0,
        valid_coverage_percent: 100,
        crs: "EPSG:32644",
        bounds_wgs84: [81.1, 22.6, 81.2, 22.7],
        before_date: null,
        after_date: "2025-03-05",
        increase_hectares: 0,
        decrease_hectares: 9,
      },
    },
  ],
  overlays: [],
  ...over,
});

const compat = (can_run: boolean): CompatReport => ({
  can_run,
  status: can_run ? "compatible" : "incompatible",
  checks: [],
  available_indices: [],
  recommended_index: null,
  before: {} as CompatReport["before"],
  after: {} as CompatReport["after"],
});

describe("summariseChange", () => {
  it("copies tool metrics and keeps unknown values null instead of inventing them", () => {
    const sm = summariseChange(turn())!;
    expect(sm.changedHectares).toBe(9);
    expect(sm.validCoveragePercent).toBe(100);
    expect(sm.beforeDate).toBeNull();
    expect(sm.afterDate).toBe("2025-03-05");
    expect(sm.netChangeHectares).toBeNull(); // not reported by the tool -> not shown
    expect(sm.limitations).toHaveLength(1);
  });
  it("returns null until a successful detect_change step exists", () => {
    expect(summariseChange(undefined)).toBeNull();
    expect(summariseChange(turn({ steps: [] }))).toBeNull();
    const running = turn();
    running.steps[0].status = "running";
    expect(summariseChange(running)).toBeNull();
  });
  it("ignores non-numeric values", () => {
    const t = turn();
    t.steps[0].metrics = { changed_hectares: "9", percent_changed: NaN };
    const sm = summariseChange(t)!;
    expect(sm.changedHectares).toBeNull();
    expect(sm.percentChanged).toBeNull();
  });
});

describe("formatArea", () => {
  it("shows the tool value unchanged and adds a second unit only for small or large areas", () => {
    expect(formatArea(9)).toEqual({ primary: "9 ha", alt: null });
    expect(formatArea(0.5)).toEqual({ primary: "0.5 ha", alt: `${(5000).toLocaleString()} m²` });
    expect(formatArea(250)).toEqual({ primary: "250 ha", alt: "2.5 km²" });
    expect(formatArea(0)).toEqual({ primary: "0 ha", alt: null });
  });
  it("says so when the image has no georeferencing", () => {
    expect(formatArea(null).primary).toBe("not available");
  });
});

describe("runBlocker", () => {
  it("explains why a comparison cannot start", () => {
    expect(runBlocker(null, "a", null, false, false)).toMatch(/Choose/);
    expect(runBlocker("a", "a", null, false, false)).toMatch(/different/);
    expect(runBlocker("a", "b", null, true, false)).toMatch(/Checking/);
    expect(runBlocker("a", "b", compat(false), false, false)).toMatch(/cannot be compared/);
    expect(runBlocker("a", "b", compat(true), false, true)).toMatch(/already running/);
    expect(runBlocker("a", "b", compat(true), false, false)).toBeNull();
  });
});

describe("validIndex", () => {
  it("falls back to automatic when the new pair cannot compute the chosen index", () => {
    const withIdx = { ...compat(true), available_indices: ["ndvi", "ndwi"] };
    expect(validIndex("ndvi", withIdx)).toBe("ndvi");
    expect(validIndex("ndbi", withIdx)).toBe("auto");
    expect(validIndex("rgb", withIdx)).toBe("rgb");
    expect(validIndex("auto", withIdx)).toBe("auto");
    expect(validIndex("ndbi", null)).toBe("ndbi"); // nothing known yet: keep the choice
    expect(validIndex("ndvi", compat(false))).toBe("auto"); // an incompatible pair offers no index
  });
});

describe("parseThreshold", () => {
  it("accepts empty (use the default) and valid numbers, rejects the rest", () => {
    expect(parseThreshold("")).toEqual({ value: undefined, error: null });
    expect(parseThreshold(" 0.25 ")).toEqual({ value: 0.25, error: null });
    for (const bad of ["abc", "0", "-1", "2.5"]) expect(parseThreshold(bad).error).not.toBeNull();
  });
});
