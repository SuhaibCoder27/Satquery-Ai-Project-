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
