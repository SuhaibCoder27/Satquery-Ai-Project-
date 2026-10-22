"""Pipeline reliability: tool success, schema validity, invalid-input handling, plan repair, timeouts, end to end.

Usage:  python evaluation/scripts/eval_pipeline.py [--per-group 4] [--llm] [--tools-only] [--out-name NAME]

Everything runs the real code (real tools, real models, real orchestrator). Nothing is mocked and nothing is
hardcoded as a result. A case that fails for ANY reason (missing model weights, a bug, a timeout) is counted as a
failure and listed with its error class; nothing is silently dropped. Writes evaluation/results/pipeline_reliability.json.

Inputs and their provenance (recorded in the output):
  * optical image   : data/samples/harbour.* if present, otherwise a generated noise image
  * Sentinel-2 / -1 : GENERATED synthetic rasters (no real scenes are bundled). Success here shows the code path
                      runs, NOT that the answer is scientifically right.
  * end-to-end questions: evaluation/router_queries.jsonl (authored by the project team), answerable ones only,
                      the first --per-group per (image_kind, has_second_image) group, in file order.
Default routing is the deterministic rule router with the template composer, so the run needs no Ollama; --llm uses the
configured Ollama router/composer instead (slow on CPU).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

_TMP = Path(tempfile.mkdtemp(prefix="satquery_evalpipe_"))


def configure_environment(llm: bool) -> None:
    """Isolated app state (so the evaluation never touches the user's database or uploads). Call before importing app."""
    os.environ["SATQUERY_DATA_DIR"] = str(_TMP / "data")
    os.environ["SATQUERY_USE_LLM_ROUTER"] = "true" if llm else "false"
    os.environ["SATQUERY_USE_LLM_COMPOSER"] = "true" if llm else "false"
    os.environ["SATQUERY_LIVE_SCHEDULER_ENABLED"] = "false"


import numpy as np  # noqa: E402
from common import REPO, load_jsonl, now_iso, write_result  # noqa: E402

TOOLS = [
    "describe_scene",
    "answer_visual_question",
    "detect_objects",
    "segment_land_cover",
    "spectral_index",
    "detect_change",
    "map_flood_sar",
]


# --------------------------------------------------------------------------------------------- fixtures
def make_rasters(tmp: Path, size: int = 512) -> dict[str, Path]:
    import rasterio
    from rasterio.transform import from_origin

    rng = np.random.default_rng(0)
    out: dict[str, Path] = {}
    names = ["B02", "B03", "B04", "B08", "B11"]
    for key, origin in (
        ("s2_after", (500000, 2500000)),
        ("s2_before", (500000, 2500000)),
        ("s2_far", (900000, 2900000)),
    ):
        p = tmp / f"{key}.tif"
        data = (rng.random((5, size, size)) * 3000 + 200).astype("uint16")
        with rasterio.open(
            p, "w", driver="GTiff", height=size, width=size, count=5, dtype="uint16",
            crs="EPSG:32644", transform=from_origin(*origin, 10, 10),
        ) as d:  # fmt: skip
            d.write(data)
            for i, n in enumerate(names, 1):
                d.set_band_description(i, n)
        out[key] = p
    for key in ("s1", "s1_before"):
        p = tmp / f"{key}.tif"
        with rasterio.open(
            p, "w", driver="GTiff", height=size, width=size, count=2, dtype="float32",
            crs="EPSG:4326", transform=from_origin(78, 17, 0.0001, 0.0001),
        ) as d:  # fmt: skip
            d.write(rng.gamma(20, 0.2 / 20, (2, size, size)).astype("float32"))
            d.set_band_description(1, "VV")
            d.set_band_description(2, "VH")
        out[key] = p
    return out


def optical_image(tmp: Path) -> tuple[Path, str]:
    cand = sorted((REPO / "data" / "samples").glob("harbour.*"))
    if cand:
        return cand[0], f"data/samples/{cand[0].name}"
    from PIL import Image

    p = tmp / "noise.png"
    Image.fromarray((np.random.default_rng(1).random((512, 512, 3)) * 255).astype("uint8")).save(p)
    return p, "generated noise image 512x512"


def optical_before(tmp: Path, src: Path) -> Path:
    """A distinct 'earlier' optical image of the same size (darkened copy), so change detection gets two different files.
    Its content is NOT a real earlier acquisition; it only exercises the two-image code path."""
    from PIL import Image

    with Image.open(src) as im:
        arr = np.asarray(im.convert("RGB")).astype("float32") * 0.85
    p = tmp / "optical_before.png"
    Image.fromarray(arr.clip(0, 255).astype("uint8")).save(p)
    return p


# --------------------------------------------------------------------------------------------- schema checks
def check_result_schema(res: Any) -> list[str]:
    """Return a list of schema problems (empty = valid)."""
    from app.geo.overlays import get_overlay
    from app.tools.base import ToolResult
    from PIL import Image

    problems: list[str] = []
    try:
        ToolResult.model_validate(res.model_dump())
        json.dumps(res.model_dump(), allow_nan=False)
    except Exception as exc:
        return [f"ToolResult not valid / not JSON-serialisable: {type(exc).__name__}"]
    if not res.summary.strip():
        problems.append("empty summary")
    if not res.model_name or not res.model_version:
        problems.append("missing model name/version")
    if res.latency_ms <= 0:
        problems.append("latency not measured")
    for ov in res.overlays:
        rec = get_overlay(ov.id)
        if rec is None or not Path(rec.path).exists():
            problems.append(f"overlay {ov.id} missing")
            continue
        if rec.kind == "geojson":
            gj = json.loads(Path(rec.path).read_text(encoding="utf-8"))
            if gj.get("type") != "FeatureCollection":
                problems.append("geojson is not a FeatureCollection")
            for f in gj.get("features", []):
                ring = f["geometry"]["coordinates"][0]
                if not all(math.isfinite(c) for pt in ring for c in pt):
                    problems.append("non-finite coordinate")
                    break
        else:
            with Image.open(rec.path) as im:
                if im.mode != "RGBA":
                    problems.append(f"png overlay mode {im.mode}, expected RGBA")
    return problems


# --------------------------------------------------------------------------------------------- sections
def tool_execution(ids: dict[str, str]) -> dict[str, Any]:
    from app.tools.base import get_registry

    reg = get_registry()
    cases: list[tuple[str, str, dict[str, Any]]] = [
        ("describe_scene", "optical", {}),
        ("answer_visual_question", "optical", {"question": "Is there a harbour?"}),
        ("detect_objects", "optical", {}),
        ("segment_land_cover", "optical", {}),
        ("spectral_index", "s2_after", {"index": "ndvi"}),
        ("spectral_index", "s2_after", {"index": "ndwi"}),
        ("spectral_index", "s2_after", {"index": "ndbi"}),
        ("detect_change", "s2_after", {"before_image_id": ids["s2_before"], "index": "ndvi"}),
        ("map_flood_sar", "s1", {}),
        ("map_flood_sar", "s1", {"before_image_id": ids["s1_before"]}),
    ]
    rows = []
    for tool, img, args in cases:
        row: dict[str, Any] = {"tool": tool, "image": img, "args": sorted(args)}
        t0 = time.perf_counter()
        try:
            res = reg.get(tool).run(ids[img], **args)
            row.update(status="ok", schema_problems=check_result_schema(res), latency_ms=round(res.latency_ms, 1),
                       used_finetuned=res.used_finetuned, model=res.model_name)  # fmt: skip
        except Exception as exc:
            row.update(status="error", error_class=type(exc).__name__, error=str(exc)[:200],
                       latency_ms=round((time.perf_counter() - t0) * 1000, 1))  # fmt: skip
        rows.append(row)
        print(f"  {tool:24s} {row['status']}")
    ok = [r for r in rows if r["status"] == "ok"]
    per_tool = {
        t: {
            "cases": sum(r["tool"] == t for r in rows),
            "ok": sum(r["tool"] == t and r["status"] == "ok" for r in rows),
        }
        for t in TOOLS
    }
    return {
        "cases": len(rows),
        "executed_ok": len(ok),
        "execution_success_rate": round(len(ok) / len(rows), 4),
        "schema_valid": sum(1 for r in ok if not r["schema_problems"]),
        "schema_validity_rate_of_executed": round(sum(1 for r in ok if not r["schema_problems"]) / len(ok), 4) if ok else None,
        "per_tool": per_tool,
        "rows": rows,
    }  # fmt: skip


def invalid_inputs(ids: dict[str, str]) -> dict[str, Any]:
    """Each case must raise ToolError with a helpful message. Success or another exception type is a failure."""
    from app.tools.base import ToolError, get_registry

    reg = get_registry()
    cases: list[tuple[str, str, str, dict[str, Any]]] = [
        ("NDVI on an RGB image", "spectral_index", "optical", {"index": "ndvi"}),
        ("unknown spectral index", "spectral_index", "s2_after", {"index": "evi"}),
        ("flood mapping on an RGB image", "map_flood_sar", "optical", {}),
        ("flood mapping on Sentinel-2", "map_flood_sar", "s2_after", {}),
        ("land cover on SAR", "segment_land_cover", "s1", {}),
        ("change detection without a second image", "detect_change", "s2_after", {"index": "ndvi"}),
        ("change detection on non-overlapping areas", "detect_change", "s2_after", {"before_image_id": ids["s2_far"], "index": "ndvi"}),
        ("empty visual question", "answer_visual_question", "optical", {"question": ""}),
        ("unknown image id", "spectral_index", "__missing__", {"index": "ndvi"}),
    ]  # fmt: skip
    rows = []
    for label, tool, img, args in cases:
        ref = ids.get(img, "does-not-exist")
        row: dict[str, Any] = {"case": label, "tool": tool}
        try:
            reg.get(tool).run(ref, **args)
            row.update(outcome="fail", detail="tool succeeded on invalid input")
        except ToolError as exc:
            good = len(str(exc)) >= 15
            row.update(outcome="pass" if good else "fail", detail=str(exc)[:160])
        except Exception as exc:
            row.update(outcome="fail", detail=f"{type(exc).__name__} instead of ToolError")
        rows.append(row)
    n_pass = sum(r["outcome"] == "pass" for r in rows)
    return {
        "cases": len(rows),
        "handled_with_clear_error": n_pass,
        "rate": round(n_pass / len(rows), 4),
        "rows": rows,
    }


def invalid_plans() -> dict[str, Any]:
    from app.router.plan import RouteContext
    from app.router.validate import PlanRejected, validate_plan
    from app.tools.base import get_registry
    from common import synthetic_info

    reg = get_registry()
    ctx = RouteContext(image=synthetic_info("rgb"))
    q = "How many ships are there?"
    cases: list[tuple[str, Any, str]] = [
        ("not a JSON object", "garbage", "rejected"),
        ("plan is not a list", {"plan": "x"}, "rejected"),
        ("empty plan", {"plan": []}, "rejected"),
        ("only unknown tools", {"plan": [{"tool": "launch_missiles"}]}, "rejected"),
        ("typo in a tool name is repaired", {"plan": [{"tool": "detect_object", "args": {"classes": ["ship"]}}]}, "steps=1"),
        ("unknown argument removed", {"plan": [{"tool": "detect_objects", "args": {"classes": ["ship"], "bogus": 1}}]}, "args=classes"),
        ("invented threshold removed", {"plan": [{"tool": "detect_objects", "args": {"classes": ["ship"], "confidence": 0.77}}]}, "args=classes"),
        ("duplicate step dropped", {"plan": [{"tool": "detect_objects", "args": {"classes": ["ship"]}}] * 2}, "steps=1"),
        ("more than 4 steps truncated", {"plan": [{"tool": "describe_scene"}, {"tool": "detect_objects"}, {"tool": "segment_land_cover"}, {"tool": "answer_visual_question", "args": {"question": q}}, {"tool": "detect_objects", "args": {"classes": ["ship"]}}]}, "steps=4"),
        ("explicit unanswerable accepted", {"plan": [], "unanswerable": "needs outside data"}, "unanswerable"),
    ]  # fmt: skip
    rows = []
    for label, raw, expect in cases:
        try:
            plan = validate_plan(raw, reg, ctx, q)
            if plan.unanswerable:
                got = "unanswerable"
            else:
                got = f"steps={len(plan.steps)}"
                if expect.startswith("args=") and plan.steps:
                    got = "args=" + ",".join(sorted(plan.steps[0].args))
        except PlanRejected:
            got = "rejected"
        except Exception as exc:
            got = f"crash:{type(exc).__name__}"
        rows.append(
            {"case": label, "expected": expect, "got": got, "outcome": "pass" if got == expect else "fail"}
        )
    n_pass = sum(r["outcome"] == "pass" for r in rows)
    return {
        "cases": len(rows),
        "handled_as_expected": n_pass,
        "rate": round(n_pass / len(rows), 4),
        "rows": rows,
    }


def timeouts(ids: dict[str, str]) -> dict[str, Any]:
    """A real tool run with an unreachably small timeout must report a timeout, free its slot, and not block the next request."""
    from app.config import get_settings
    from app.router import executor
    from app.router.plan import Plan, ToolCall
    from app.tools.base import get_registry

    reg, s = get_registry(), get_settings()
    original = s.tool_timeout_s
    executor.reset_runner()
    rows = []
    try:
        s.tool_timeout_s = 0.001
        out = list(
            executor.execute_plan(
                Plan(steps=[ToolCall(tool="spectral_index", args={"index": "ndvi"})]),
                ids["s2_after"],
                None,
                reg,
            )
        )
        final = out[-1]
        timed_out = final.status == "error" and "timed out" in (final.error or "")
        idle = executor.get_runner().wait_idle(30.0)
        s.tool_timeout_s = 120.0
        again = list(
            executor.execute_plan(
                Plan(steps=[ToolCall(tool="spectral_index", args={"index": "ndvi"})]),
                ids["s2_after"],
                None,
                reg,
            )
        )
        recovered = again[-1].status == "ok"
        rows = [
            {"check": "timeout reported as a clear error", "pass": timed_out},
            {"check": "timed-out job released its slot", "pass": idle},
            {"check": "next request succeeded", "pass": recovered},
        ]  # fmt: skip
    finally:
        s.tool_timeout_s = original
        executor.reset_runner()
    return {"checks": len(rows), "passed": sum(r["pass"] for r in rows), "rows": rows}


def end_to_end(ids: dict[str, str], per_group: int) -> dict[str, Any]:
    from app.core.orchestrator import create_session, run_turn

    qs = [q for q in load_jsonl(REPO / "evaluation" / "router_queries.jsonl") if not q["unanswerable"]]
    groups: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for q in qs:
        groups.setdefault((q["image_kind"], q["has_second_image"]), []).append(q)
    img_for = {"rgb": "optical", "multispectral": "s2_after", "sar": "s1"}
    before_for = {"rgb": "optical_before", "multispectral": "s2_before", "sar": "s1_before"}
    rows = []
    for (kind, has2), items in sorted(groups.items()):
        for q in items[:per_group]:
            sess = create_session(ids[img_for[kind]], ids[before_for[kind]] if has2 else None)
            ev_names: list[str] = []
            done: dict[str, Any] = {}
            err: dict[str, Any] = {}
            tools_ok = tools_err = 0
            tool_errors: list[str] = []
            t0 = time.perf_counter()
            for ev in run_turn(sess.id, q["question"]):
                ev_names.append(ev["event"])
                if ev["event"] == "answer_done":
                    done = ev["data"]
                elif ev["event"] == "error":
                    err = ev["data"]
                elif ev["event"] == "tool_finished":
                    tools_ok += ev["data"]["status"] == "ok"
                    tools_err += ev["data"]["status"] != "ok"
                    if ev["data"]["status"] != "ok":
                        tool_errors.append(f"{ev['data']['tool']}: {str(ev['data'].get('error'))[:160]}")
            row = {
                "id": q["id"], "image_kind": kind, "has_second_image": has2, "tools_ok": tools_ok,
                "tools_failed": tools_err, "tool_errors": tool_errors, "stream_completed": bool(done), "stream_error": bool(err),
                "numbers_grounded": done.get("numbers_grounded"), "composer": done.get("composer"),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }  # fmt: skip
            # query success = the stream finished, no stream error, and every planned tool ran
            row["success"] = bool(done) and not err and tools_err == 0
            rows.append(row)
            print(f"  {q['id']} {kind:13s} {'ok' if row['success'] else 'FAIL'}")
    n = len(rows)
    return {
        "queries": n,
        "stream_completed": sum(r["stream_completed"] for r in rows),
        "end_to_end_success": sum(r["success"] for r in rows),
        "end_to_end_success_rate": round(sum(r["success"] for r in rows) / n, 4) if n else None,
        "numbers_grounded": sum(1 for r in rows if r["numbers_grounded"]),
        "tool_steps_ok": sum(r["tools_ok"] for r in rows),
        "tool_steps_failed": sum(r["tools_failed"] for r in rows),
        "rows": rows,
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=4)
    ap.add_argument("--llm", action="store_true", help="use the Ollama router and composer")
    ap.add_argument("--tools-only", action="store_true", help="skip the end-to-end section")
    ap.add_argument("--out-name", default="pipeline_reliability")
    a = ap.parse_args()
    configure_environment(a.llm)

    from app.core.device import resolved_profile
    from app.db.session import init_db
    from app.geo.store import get_image_store

    init_db()
    store = get_image_store()
    rasters = make_rasters(_TMP)
    opt, opt_note = optical_image(_TMP)
    files = {**rasters, "optical": opt, "optical_before": optical_before(_TMP, opt)}
    ids = {k: store.add_file(p, copy=False).id for k, p in files.items()}

    print("tool execution + schema validity")
    te = tool_execution(ids)
    print("invalid inputs")
    ii = invalid_inputs(ids)
    print("invalid plans")
    ip = invalid_plans()
    print("timeouts")
    to = timeouts(ids)
    e2e = None
    if not a.tools_only:
        print("end to end")
        e2e = end_to_end(ids, a.per_group)

    write_result(
        a.out_name,
        {
            "generated_at": now_iso(),
            "profile": resolved_profile(),
            "platform": platform.platform(),
            "router": "llm" if a.llm else "rule_fallback",
            "composer": "llm" if a.llm else "template",
            "inputs": {
                "optical_image": opt_note,
                "sentinel2_and_sentinel1": "generated synthetic rasters (512x512); not real scenes",
                "optical_before": "darkened copy of the optical image (not a real earlier acquisition)",
                "questions": "evaluation/router_queries.jsonl, team-authored, answerable only",
            },
            "note": (
                "Success rates show that the code paths run and return well-formed output. They are not accuracy "
                "measurements. Failures (including missing model weights) are counted, never excluded."
            ),
            "tool_execution": te,
            "invalid_input_handling": ii,
            "invalid_plan_handling": ip,
            "timeout_handling": to,
            "end_to_end": e2e,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
