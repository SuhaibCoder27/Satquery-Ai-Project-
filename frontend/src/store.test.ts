import { describe, expect, it } from "vitest";

import { applyEvent, defaultLayers, turnStatus } from "./store";
import type { TurnState } from "./types";

const blank: TurnState = { id: "t", question: "q", answer: "", status: "running", steps: [], overlays: [] };

describe("turnStatus", () => {
  it("never shows a cancelled or interrupted saved turn as still running", () => {
    expect(turnStatus("done")).toBe("done");
    expect(turnStatus("running")).toBe("running");
    for (const s of ["cancelled", "error", "something-new"]) expect(turnStatus(s)).toBe("error");
  });
});

describe("applyEvent", () => {
  it("accumulates a full turn", () => {
    let t = blank;
    t = applyEvent(t, { event: "plan_created", data: { router: "fallback", steps: [{ step: 1, tool: "spectral_index", args: {} }] } });
    t = applyEvent(t, { event: "tool_started", data: { step: 1, tool: "spectral_index", args: {} } });
    expect(t.steps[0].status).toBe("running");
    t = applyEvent(t, {
      event: "tool_finished",
      data: {
        step: 1, tool: "spectral_index", status: "ok", summary: "s", metrics: { a: 1 }, latency_ms: 12, used_finetuned: false,
        overlays: [
          { id: "h", kind: "png", layer_type: "heatmap", label: "H", legend: [], opacity: 0.7, url: "/u" },
          { id: "m", kind: "png", layer_type: "mask", label: "M", legend: [], opacity: 0.6, url: "/v" },
        ],
      },
    });
    expect(t.steps).toHaveLength(1);
    expect(t.steps[0].status).toBe("ok");
    expect(t.overlays).toHaveLength(2);
    t = applyEvent(t, { event: "answer_token", data: { text: "Hello " } });
    t = applyEvent(t, { event: "answer_token", data: { text: "world" } });
    expect(t.answer).toBe("Hello world");
    t = applyEvent(t, { event: "answer_replace", data: { text: "Replaced" } });
    expect(t.answer).toBe("Replaced");
    t = applyEvent(t, { event: "answer_done", data: { answer: "Final", composer: "template", numbers_grounded: true, latency_ms: 5 } });
    expect(t).toMatchObject({ status: "done", answer: "Final", composer: "template", grounded: true });
  });

  it("keeps masks hidden when a heatmap exists", () => {
    const t = applyEvent(blank, {
      event: "tool_finished",
      data: { step: 1, tool: "x", status: "ok", overlays: [
        { id: "h", kind: "png", layer_type: "heatmap", label: "H", legend: [], opacity: 0.7, url: "" },
        { id: "m", kind: "png", layer_type: "mask", label: "M", legend: [], opacity: 0.6, url: "" },
      ] },
    });
    const l = defaultLayers(t);
    expect(l.h.visible).toBe(true);
    expect(l.m.visible).toBe(false);
  });

  it("records errors", () => {
    expect(applyEvent(blank, { event: "error", data: { message: "boom" } })).toMatchObject({ status: "error", error: "boom" });
  });

  it("hides an index heatmap that would cover a change map (it can still be switched on)", () => {
    const ov = (id: string, layer_type: string) => ({ id, layer_type, kind: "png", label: id, url: "", legend: [], opacity: 0.8 });
    const t = { ...blank, overlays: [ov("c", "change"), ov("h", "heatmap"), ov("m", "mask")] } as unknown as TurnState;
    const l = defaultLayers(t);
    expect(l.c.visible).toBe(true);
    expect(l.h.visible).toBe(false);
    expect(l.m.visible).toBe(false);
  });
});
