import { describe, expect, it } from "vitest";

import { bboxAreaKm2, bboxBounds, bboxFromList, fmtArea, isoDaysAgo } from "./live";

describe("live helpers", () => {
  it("computes a plausible box area", () => {
    // 0.02 deg x 0.02 deg at 13 N is about 2.2 km x 2.2 km
    const a = bboxAreaKm2({ west: 77.5, south: 13, east: 77.52, north: 13.02 });
    expect(a).toBeGreaterThan(4.5);
    expect(a).toBeLessThan(5.2);
  });

  it("is order independent and shrinks with latitude", () => {
    const eq = bboxAreaKm2({ west: 0, south: 0, east: 1, north: 1 });
    const hi = bboxAreaKm2({ west: 0, south: 60, east: 1, north: 61 });
    expect(hi).toBeLessThan(eq * 0.55);
    expect(bboxAreaKm2({ west: 1, south: 1, east: 0, north: 0 })).toBeCloseTo(eq, 0);
  });

  it("formats dates and areas", () => {
    expect(isoDaysAgo(10, new Date("2026-10-15T12:00:00Z"))).toBe("2026-10-05");
    expect(fmtArea(4.84)).toBe("4.8 km²");
    expect(fmtArea(399.6)).toBe("400 km²");
  });

  it("converts bbox forms", () => {
    const b = bboxFromList([1, 2, 3, 4]);
    expect(b).toEqual({ west: 1, south: 2, east: 3, north: 4 });
    expect(bboxBounds(b)).toEqual([
      [2, 1],
      [4, 3],
    ]);
  });
});
