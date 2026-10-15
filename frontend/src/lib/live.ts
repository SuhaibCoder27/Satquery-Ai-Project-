import type { BBox } from "../types";

/** Approximate box area in km2 (same formula as the backend, used to warn before a request is sent). */
export function bboxAreaKm2(b: BBox): number {
  const lat = (((b.south + b.north) / 2) * Math.PI) / 180;
  return Math.abs(b.east - b.west) * 111.32 * Math.cos(lat) * Math.abs(b.north - b.south) * 110.57;
}

export function isoDaysAgo(days: number, from = new Date()): string {
  const d = new Date(from.getTime() - days * 86_400_000);
  return d.toISOString().slice(0, 10);
}

export function fmtArea(km2: number): string {
  return km2 >= 100 ? `${Math.round(km2)} km²` : `${km2.toFixed(1)} km²`;
}

export function bboxFromList(l: number[]): BBox {
  return { west: l[0], south: l[1], east: l[2], north: l[3] };
}

export function bboxBounds(b: BBox): [[number, number], [number, number]] {
  return [
    [b.south, b.west],
    [b.north, b.east],
  ];
}
