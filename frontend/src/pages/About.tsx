import { PageShell } from "../components/ui";

function Box({ x, y, w = 150, h = 54, title, sub, tone = "panel" }: { x: number; y: number; w?: number; h?: number; title: string; sub?: string; tone?: "panel" | "accent" | "amber" }) {
  const fill = tone === "accent" ? "rgb(var(--accent) / 0.14)" : tone === "amber" ? "rgb(var(--amber) / 0.16)" : "rgb(var(--raised))";
  const stroke = tone === "accent" ? "rgb(var(--accent))" : tone === "amber" ? "rgb(var(--amber))" : "rgb(var(--line))";
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx="8" fill={fill} stroke={stroke} strokeWidth="1.5" />
      <text x={x + w / 2} y={y + (sub ? 22 : 32)} textAnchor="middle" fontSize="12" fontWeight="600" fill="rgb(var(--ink))">{title}</text>
      {sub && <text x={x + w / 2} y={y + 39} textAnchor="middle" fontSize="10" fill="rgb(var(--muted))">{sub}</text>}
    </g>
  );
}

function Arrow({ x1, y1, x2, y2 }: { x1: number; y1: number; x2: number; y2: number }) {
  return <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="rgb(var(--muted))" strokeWidth="1.5" markerEnd="url(#arrow)" />;
}

function ArchitectureDiagram() {
  return (
    <svg viewBox="0 0 860 330" className="w-full" role="img" aria-label="SatQuery AI architecture: question and image go to the LLM router, which plans tool calls; the executor runs specialist tools; the composer writes a grounded answer shown with map layers and a trace.">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill="rgb(var(--muted))" />
        </marker>
      </defs>
      <Box x={10} y={20} title="Satellite image" sub="PNG / JPG / GeoTIFF" />
      <Box x={10} y={110} title="Text question" sub="plain English" />
      <Box x={200} y={65} w={160} title="LLM router" sub="Ollama qwen2.5 → JSON plan" tone="accent" />
      <Box x={200} y={160} w={160} h={44} title="Rule-based fallback" sub="keywords + regex" />
      <Box x={410} y={65} w={130} title="Executor" sub="runs the plan" />
      <Box x={600} y={10} w={250} h={290} title="" />
      <text x={725} y={30} textAnchor="middle" fontSize="11" fontWeight="600" fill="rgb(var(--accent))">Specialist tools (registry)</text>
      {["describe_scene · answer_visual_question", "detect_objects  (YOLO11-OBB)", "segment_land_cover  (SegFormer)", "spectral_index  (NDVI/NDWI/NDBI)", "detect_change  (index diff / Siamese U-Net)", "map_flood_sar  (Lee + Otsu / U-Net)"].map((t, i) => (
        <g key={t}>
          <rect x={615} y={42 + i * 41} width={220} height={32} rx="6" fill="rgb(var(--raised))" stroke="rgb(var(--line))" />
          <text x={725} y={62 + i * 41} textAnchor="middle" fontSize="10.5" fill="rgb(var(--ink))">{t}</text>
        </g>
      ))}
      <Box x={410} y={190} w={130} title="Composer" sub="answer from tool results" tone="accent" />
      <Box x={410} y={270} w={130} h={46} title="Number guard" sub="every number from a tool" tone="amber" />
      <Box x={200} y={250} w={160} title="Web UI" sub="map · layers · trace" />
      <Box x={10} y={250} w={150} title="SQLite + files" sub="sessions · overlays" />
      <Arrow x1={160} y1={47} x2={200} y2={85} />
      <Arrow x1={160} y1={137} x2={200} y2={105} />
      <Arrow x1={280} y1={160} x2={280} y2={119} />
      <Arrow x1={360} y1={92} x2={410} y2={92} />
      <Arrow x1={540} y1={92} x2={600} y2={92} />
      <Arrow x1={600} y1={230} x2={540} y2={220} />
      <Arrow x1={475} y1={270} x2={475} y2={244} />
      <Arrow x1={410} y1={217} x2={360} y2={265} />
      <Arrow x1={200} y1={277} x2={160} y2={277} />
    </svg>
  );
}

const IMPROVEMENTS = [
  "Open-source local router (Ollama) instead of paid ChatGPT: free, private, fully offline after setup.",
  "Specialist models for precise counting and measurement (oriented-box detection, segmentation, hectares from the geotransform).",
  "Multispectral Sentinel-2 (NDVI / NDWI / NDBI) and SAR Sentinel-1 flood mapping, not only RGB photos.",
  "Grounded answers: every number in an answer is copied from a tool output and verified by a guard.",
  "Evaluation on a custom Indian test set, reported from scripts rather than hand-written.",
];

export default function About() {
  return (
    <PageShell title="About SatQuery AI" subtitle="An interactive vision-language assistant for multimodal remote sensing image analysis through text queries.">
      <div className="space-y-6">
        <section className="panel p-4" aria-label="Architecture">
          <h2 className="mb-2 text-base font-semibold">Architecture</h2>
          <ArchitectureDiagram />
          <p className="mt-2 text-xs text-muted">
            The router never answers by itself: it only plans which tools to call. Tools measure; the composer only rephrases what the tools returned.
          </p>
        </section>

        <section className="panel p-4" aria-label="Base paper">
          <h2 className="mb-2 text-base font-semibold">Base paper</h2>
          <p>
            <i>Remote Sensing ChatGPT: Solving Remote Sensing Tasks with ChatGPT and Visual Models</i>, Haonan Guo, Xin Su, Chen Wu, Bo Du, Liangpei Zhang. IGARSS 2024.
          </p>
          <h3 className="mb-1 mt-3 text-sm font-semibold">What we changed</h3>
          <ul className="list-disc space-y-1 pl-5">{IMPROVEMENTS.map((i) => <li key={i}>{i}</li>)}</ul>
        </section>

        <section className="panel p-4" aria-label="Technology">
          <h2 className="mb-2 text-base font-semibold">Technology</h2>
          <p className="text-muted">
            FastAPI · SQLModel/SQLite · Server-Sent Events · Ollama (qwen2.5) · Florence-2 · YOLO11-OBB · SegFormer · rasterio · React · Leaflet · Tailwind · ReportLab.
          </p>
        </section>

        <section className="panel p-4" aria-label="Team">
          <h2 className="mb-2 text-base font-semibold">Team</h2>
          <p className="mb-2 text-xs text-muted">Placeholders: replace these before submission (edit frontend/src/pages/About.tsx).</p>
          <ul className="grid gap-2 md:grid-cols-2">
            {["Team member 1", "Team member 2", "Team member 3", "Team member 4"].map((m) => (
              <li key={m} className="rounded-md border border-dashed border-line px-3 py-2 text-muted">{m} — Name · Roll number · Role</li>
            ))}
          </ul>
          <p className="mt-3 text-muted">Project guide: <span className="italic">[Guide name, designation]</span> · Institution: <span className="italic">[College / Department / Year]</span></p>
        </section>
      </div>
    </PageShell>
  );
}
