import { describe, expect, it } from "vitest";

import { deriveCharts, summaryRows } from "./evalCharts";

describe("deriveCharts", () => {
  it("builds ratio and latency charts from groups of objects", () => {
    const data = {
      n_queries: 10,
      model: "x",
      systems: {
        llm: { tool_set_accuracy: 0.9, mean_latency_ms: 1200, n: 10 },
        rules: { tool_set_accuracy: 0.7, mean_latency_ms: 3, n: 10 },
      },
    };
    const specs = deriveCharts(data);
    expect(specs.map((s) => s.kind)).toEqual(["ratio", "ms"]);
    expect(specs[0].categories).toEqual(["llm", "rules"]);
    expect(specs[0].series[0].values).toEqual([0.9, 0.7]);
    expect(specs[1].series[0].name).toBe("mean latency ms");
    expect(summaryRows(data)).toEqual([["n_queries", "10"], ["model", "x"]]);
  });

  it("returns nothing for flat data", () => {
    expect(deriveCharts({ a: 1, b: "x" })).toEqual([]);
  });

  it("handles missing metrics with nulls", () => {
    const specs = deriveCharts({ by_type: { a: { acc: 0.5 }, b: { acc: 0.25, other: 0.1 } } });
    expect(specs[0].series.find((s) => s.name === "other")?.values).toEqual([null, 0.1]);
  });
});

describe("pipeline_reliability.json shape", () => {
  const data = {
    generated_at: "2026-10-22T07:28:39+00:00",
    router: "rule_fallback",
    inputs: { optical_image: "data/samples/harbour.jpg" },
    tool_execution: {
      cases: 10,
      execution_success_rate: 1.0,
      per_tool: { detect_objects: { cases: 1, ok: 1 } },
      rows: [{ tool: "detect_objects", status: "ok" }],
    },
    timeout_handling: { checks: 3, passed: 3, rows: [{ check: "x", pass: true }] },
    end_to_end: null,
  };

  it("does not throw and only shows numbers present in the file", () => {
    const specs = deriveCharts(data);
    const shown = specs.flatMap((s) => s.series.flatMap((x) => x.values)).filter((v) => v !== null);
    for (const v of shown) expect([1, 3, 10]).toContain(v);
  });

  it("summarises top-level scalars", () => {
    const rows = summaryRows(data);
    expect(rows).toContainEqual(["router", "rule_fallback"]);
    expect(rows.find(([k]) => k === "end_to_end")).toBeDefined();
  });
});
