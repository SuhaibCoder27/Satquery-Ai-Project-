/** Dependency-free SVG grouped bar chart. */
const COLORS = ["rgb(var(--accent))", "rgb(var(--amber))", "#7c8fa6", "#8a6fb3", "#5c9e6a"];

export interface Series {
  name: string;
  values: (number | null)[];
}

export function GroupedBars({
  categories,
  series,
  format = (v: number) => String(v),
  max,
  title,
}: {
  categories: string[];
  series: Series[];
  format?: (v: number) => string;
  max?: number;
  title: string;
}) {
  const W = 560;
  const H = 220;
  const pad = { l: 44, r: 8, t: 10, b: 46 };
  const vals = series.flatMap((s) => s.values).filter((v): v is number => v != null);
  const top = max ?? Math.max(1e-9, ...vals) * 1.1;
  const groupW = (W - pad.l - pad.r) / Math.max(categories.length, 1);
  const barW = Math.min(36, (groupW * 0.8) / Math.max(series.length, 1));
  const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - v / top);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * top);
  return (
    <figure className="m-0">
      <figcaption className="label mb-1">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={title}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke="rgb(var(--line))" strokeWidth="1" />
            <text x={pad.l - 6} y={y(t) + 3} textAnchor="end" fontSize="10" fill="rgb(var(--muted))">{format(t)}</text>
          </g>
        ))}
        {categories.map((c, ci) => {
          const gx = pad.l + ci * groupW + (groupW - barW * series.length) / 2;
          return (
            <g key={c}>
              {series.map((s, si) => {
                const v = s.values[ci];
                if (v == null) return null;
                const h = Math.max(1, H - pad.b - y(v));
                return (
                  <g key={s.name}>
                    <rect x={gx + si * barW} y={H - pad.b - h} width={barW - 2} height={h} rx="2" fill={COLORS[si % COLORS.length]}>
                      <title>{`${c} · ${s.name}: ${format(v)}`}</title>
                    </rect>
                    <text x={gx + si * barW + (barW - 2) / 2} y={H - pad.b - h - 3} textAnchor="middle" fontSize="9" fill="rgb(var(--ink))">
                      {format(v)}
                    </text>
                  </g>
                );
              })}
              <text x={pad.l + ci * groupW + groupW / 2} y={H - pad.b + 14} textAnchor="middle" fontSize="10" fill="rgb(var(--muted))">
                {c.length > 14 ? c.slice(0, 13) + "…" : c}
              </text>
            </g>
          );
        })}
      </svg>
      {series.length > 1 && (
        <div className="mt-1 flex flex-wrap gap-3 text-xs text-muted">
          {series.map((s, i) => (
            <span key={s.name} className="flex items-center gap-1">
              <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: COLORS[i % COLORS.length] }} />
              {s.name}
            </span>
          ))}
        </div>
      )}
    </figure>
  );
}
