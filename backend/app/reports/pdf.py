"""PDF report (ReportLab): question, answer, evidence images, tool table, timings, model versions."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlmodel import col, select

from app.config import get_settings
from app.db.models import ChatSession, OverlayRecord, ToolRun, Turn
from app.db.session import session_scope
from app.geo.loader import ImageInfo
from app.geo.store import get_image_store
from app.geo.transform import map_coords_to_pixels

ACCENT = colors.HexColor("#0f6b6e")
MAX_EVIDENCE_PX = 1100


def _hex_rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


# Draw order of evidence layers, bottom to top. Overlays are saved in tool order, so without this a heatmap added by a
# later tool would cover the change map (or detection masks) that the answer is actually about.
_DRAW_ORDER = {"heatmap": 0, "mask": 1, "change": 2, "boxes": 3}


def render_evidence(info: ImageInfo, overlays: list[OverlayRecord]) -> bytes:
    """Preview of the image with the turn's overlays drawn on top (PNG bytes)."""
    overlays = sorted(
        overlays, key=lambda o: _DRAW_ORDER.get(o.layer_type, 1)
    )  # stable: ties keep tool order
    store = get_image_store()
    base = Image.open(io.BytesIO(store.preview_png(info, MAX_EVIDENCE_PX))).convert("RGBA")
    w, h = base.size
    sx, sy = w / info.width, h / info.height
    for ov in overlays:
        path = Path(ov.path)
        if not path.exists():
            continue
        opacity = float(ov.meta.get("opacity", 0.7))
        if ov.kind == "png":
            layer = Image.open(path).convert("RGBA").resize((w, h), Image.Resampling.NEAREST)
            a = np.asarray(layer).copy()
            a[..., 3] = (a[..., 3] * opacity).astype(np.uint8)
            base = Image.alpha_composite(base, Image.fromarray(a))
        else:
            draw = ImageDraw.Draw(base)
            fc = json.loads(path.read_text(encoding="utf-8"))
            for feat in fc.get("features", []):
                ring = feat["geometry"]["coordinates"][0]
                pts = map_coords_to_pixels(info, ring)
                col = _hex_rgb(feat.get("properties", {}).get("color", "#e5484d"))
                draw.line([(float(x * sx), float(y * sy)) for x, y in pts], fill=(*col, 255), width=2)
    out = io.BytesIO()
    base.convert("RGB").save(out, format="PNG")
    return out.getvalue()


def _fit_image(png: bytes, max_w_cm: float = 16.0, max_h_cm: float = 10.5) -> RLImage:
    im = Image.open(io.BytesIO(png))
    ratio = min(max_w_cm / (im.width / 72 * 2.54), max_h_cm / (im.height / 72 * 2.54))
    w_pt, h_pt = im.width * ratio, im.height * ratio
    return RLImage(io.BytesIO(png), width=w_pt, height=h_pt)


def build_report(session_id: str, turn_id: str | None = None) -> Path | None:
    """Create the PDF for a session (or a single turn). Returns None if the session does not exist."""
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], textColor=ACCENT, fontSize=20, alignment=0)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=ACCENT, spaceBefore=10)
    body = ParagraphStyle("body", parent=styles["BodyText"], leading=14)
    small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=8, textColor=colors.grey)
    cell = ParagraphStyle("cell", parent=styles["BodyText"], fontSize=8, leading=10)

    with session_scope() as db:
        sess = db.get(ChatSession, session_id)
        if sess is None:
            return None
        q = select(Turn).where(Turn.session_id == session_id).order_by(col(Turn.created_at))
        if turn_id:
            q = q.where(Turn.id == turn_id)
        turns = list(db.exec(q).all())
        runs = {
            t.id: list(
                db.exec(select(ToolRun).where(ToolRun.turn_id == t.id).order_by(col(ToolRun.step))).all()
            )
            for t in turns
        }
        ovs = {
            t.id: list(db.exec(select(OverlayRecord).where(OverlayRecord.turn_id == t.id)).all())
            for t in turns
        }
    info = get_image_store().get(sess.image_id)
    before = get_image_store().get(sess.other_image_id) if sess.other_image_id else None

    out_path = get_settings().reports_dir / f"report_{session_id}{'_' + turn_id if turn_id else ''}.pdf"

    def footer(canvas, doc) -> None:  # type: ignore[no-untyped-def]
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.2 * cm, "SatQuery AI - generated locally; numbers come from tool outputs")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="SatQuery AI report",
    )
    flow: list = [Paragraph("SatQuery AI - analysis report", h1)]
    flow.append(Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M} | Session {escape(session_id)}", small))
    flow.append(Spacer(1, 8))
    if info:
        rows = [
            ["Image", info.filename],
            ["Type", f"{info.kind} ({info.sensor}), bands: {', '.join(info.band_names)}"],
            ["Size", f"{info.width} x {info.height} px"],
            [
                "Georeferenced",
                f"yes, {info.crs}, {info.pixel_size_m:.2f} m/px"
                if info.georeferenced and info.pixel_size_m
                else "no",
            ],
        ]
        if before:
            rows.append(["Before image", before.filename])
        t = Table(
            [[Paragraph(escape(a), cell), Paragraph(escape(b), cell)] for a, b in rows],
            colWidths=[3.2 * cm, 13.8 * cm],
        )
        t.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                ]
            )
        )
        flow += [t, Spacer(1, 6)]

    if not turns:
        flow.append(Paragraph("No questions have been asked in this session yet.", body))
    for i, turn in enumerate(turns, 1):
        block: list = [Paragraph(f"{i}. {escape(turn.question)}", h2)]
        block.append(Paragraph(escape(turn.answer or "(no answer)").replace("\n", "<br/>"), body))
        flow.append(KeepTogether(block))
        if info and ovs[turn.id]:
            try:
                flow += [Spacer(1, 6), _fit_image(render_evidence(info, ovs[turn.id]))]
                legend = []
                for o in ovs[turn.id]:
                    for item in o.meta.get("legend", []):
                        legend.append(f"{item['label']}")
                if legend:
                    flow.append(Paragraph("Legend: " + escape(", ".join(dict.fromkeys(legend))), small))
            except Exception:  # an unreadable overlay must not break the report
                flow.append(Paragraph("(evidence image could not be rendered)", small))
        data = [["#", "Tool", "Status", "Time (ms)", "Model", "Version", "Weights"]]
        for r in runs[turn.id]:
            res = r.result or {}
            data.append(
                [
                    str(r.step),
                    r.tool_name,
                    r.status,
                    f"{r.latency_ms:.0f}",
                    res.get("model_name", "-"),
                    res.get("model_version", "-"),
                    "fine-tuned" if res.get("used_finetuned") else ("pretrained" if res else "-"),
                ]
            )
        tbl = Table(
            [[Paragraph(escape(str(c)), cell) for c in row] for row in data],
            colWidths=[0.7 * cm, 3.1 * cm, 1.5 * cm, 1.8 * cm, 4.9 * cm, 2.0 * cm, 3.0 * cm],
            repeatRows=1,
        )
        tbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ]
            )
        )
        flow += [Spacer(1, 6), tbl]
        for r in runs[turn.id]:
            metrics = (r.result or {}).get("metrics")
            if metrics:
                flat = "; ".join(
                    f"{k}: {json.dumps(v) if isinstance(v, dict | list) else v}"
                    for k, v in metrics.items()
                    if v is not None
                )
                flow.append(Paragraph(f"<b>{escape(r.tool_name)}</b> metrics: {escape(flat)[:900]}", small))
            if r.error:
                flow.append(Paragraph(f"<b>{escape(r.tool_name)}</b> error: {escape(r.error)}", small))
        flow.append(
            Paragraph(
                f"Router: {escape(turn.router_used or '-')} ({turn.router_ms:.0f} ms); composer: {escape(turn.composer_used or '-')} "
                f"({turn.composer_ms:.0f} ms); total {turn.latency_ms:.0f} ms.",
                small,
            )
        )
        flow.append(Spacer(1, 10))
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    return out_path
