/** Turn an evaluation result JSON into chart specs. Nothing is invented: only numbers present in the file are shown. */
export interface ChartSpec {
  title: string;
  kind: "ratio" | "ms" | "value";
  categories: string[];
  series: { name: string; values: (number | null)[] }[];
}

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const SKIP = new Set(["n", "count", "n_questions", "n_queries", "samples", "runs"]);

export function deriveCharts(data: Obj): ChartSpec[] {
  const specs: ChartSpec[] = [];
  for (const [groupName, group] of Object.entries(data)) {
    if (!isObj(group)) continue;
    const cats = Object.entries(group).filter(([, v]) => isObj(v));
    if (cats.length === 0) continue;
    const metricNames = new Set<string>();
    for (const [, v] of cats) for (const [k, x] of Object.entries(v as Obj)) if (isNum(x) && !SKIP.has(k)) metricNames.add(k);
    const ratio: string[] = [];
    const ms: string[] = [];
    const other: string[] = [];
    for (const m of metricNames) {
      const vals = cats.map(([, v]) => (v as Obj)[m]).filter(isNum);
      if (/(^|_)(ms|latency)|_ms$/i.test(m)) ms.push(m);
      else if (vals.length && vals.every((x) => x >= 0 && x <= 1)) ratio.push(m);
      else other.push(m);
    }
    const build = (names: string[], kind: ChartSpec["kind"], suffix: string) => {
      if (!names.length) return;
      specs.push({
        title: `${groupName.replace(/_/g, " ")} - ${suffix}`,
        kind,
        categories: cats.map(([k]) => k),
        series: names.map((m) => ({ name: m.replace(/_/g, " "), values: cats.map(([, v]) => (isNum((v as Obj)[m]) ? ((v as Obj)[m] as number) : null)) })),
      });
    };
    build(ratio, "ratio", "scores (0-100%)");
    build(ms, "ms", "latency (ms)");
    build(other, "value", "values");
  }
  return specs;
}

/** Top-level scalar fields shown as a summary table. */
export function summaryRows(data: Obj): [string, string][] {
  return Object.entries(data)
    .filter(([, v]) => v === null || ["string", "number", "boolean"].includes(typeof v))
    .map(([k, v]) => [k, String(v)]);
}
