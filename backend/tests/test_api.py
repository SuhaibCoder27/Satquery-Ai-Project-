"""API integration tests via the FastAPI test client (SSE chat, sessions, overlays, models, samples, reports)."""

from __future__ import annotations

import json
import shutil

import pytest

from app.config import get_settings

from .helpers import make_png, make_s2_tif, make_sar_tif
from .test_tools_models import FakeYolo


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        events.append((name, data))
    return events


def upload(client, path) -> dict:
    with open(path, "rb") as f:
        r = client.post("/api/images", files={"file": (path.name, f)})
    assert r.status_code == 201, r.text
    return r.json()


def ask(client, **body):
    r = client.post("/api/chat", json=body)
    return r


@pytest.fixture(scope="module")
def s2(client, tmp_path_factory):
    return upload(client, make_s2_tif(tmp_path_factory.mktemp("api") / "scene.tif"))


def test_chat_streams_events_in_order(client, s2):
    r = ask(client, question="Compute NDVI for this scene", image_id=s2["id"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [n for n, _ in events]
    assert names[:2] == ["turn_started", "plan_created"] and names[-1] == "answer_done"
    assert names.index("tool_started") < names.index("tool_finished") < names.index("answer_token")
    fin = dict(events)["tool_finished"]
    assert fin["status"] == "ok" and fin["used_finetuned"] is False and fin["model_name"]
    assert {o["layer_type"] for o in fin["overlays"]} == {"heatmap", "mask"}
    done = dict(events)["answer_done"]
    assert done["numbers_grounded"] is True and "NDVI" in done["answer"]
    assert "".join(d["text"] for n, d in events if n == "answer_token") == done["answer"]


def test_chat_continues_session_and_history(client, s2):
    first = parse_sse(ask(client, question="Compute NDWI", image_id=s2["id"]).text)
    sid = dict(first)["turn_started"]["session_id"]
    second = parse_sse(ask(client, question="Now NDBI", session_id=sid).text)
    assert dict(second)["turn_started"]["session_id"] == sid
    detail = client.get(f"/api/sessions/{sid}").json()
    assert [t["question"] for t in detail["turns"]] == ["Compute NDWI", "Now NDBI"]
    t0 = detail["turns"][0]
    assert (
        t0["status"] == "done"
        and t0["router_used"] == "fallback"
        and t0["tool_runs"][0]["tool"] == "spectral_index"
    )
    assert t0["tool_runs"][0]["result"]["metrics"]["index"] == "NDWI" and len(t0["overlays"]) == 2
    assert detail["image"]["id"] == s2["id"] and detail["title"] == "Compute NDWI"
    listing = client.get("/api/sessions").json()
    assert any(s["id"] == sid and s["turn_count"] == 2 for s in listing)


def test_overlay_endpoint_serves_png_and_geojson(client, s2, tmp_path):
    ev = dict(parse_sse(ask(client, question="Compute NDVI", image_id=s2["id"]).text))
    url = ev["tool_finished"]["overlays"][0]["url"]
    r = client.get(url)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert client.get("/api/overlays/doesnotexist").status_code == 404


def test_chat_validation_errors(client, s2):
    assert ask(client, question="", image_id=s2["id"]).status_code == 422
    r = ask(client, question="hello")
    assert r.status_code == 400 and r.json()["error"]["code"] == "image_required"
    r = ask(client, question="hello", session_id="missing")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert ask(client, question="hello", image_id="missing").status_code == 404
    assert ask(client, question="x" * 1001, image_id=s2["id"]).status_code == 422


def test_unanswerable_and_tool_error_still_complete(client, s2, tmp_path):
    ev = parse_sse(ask(client, question="What will the weather be tomorrow?", image_id=s2["id"]).text)
    d = dict(ev)
    assert d["plan_created"]["unanswerable"] and d["plan_created"]["steps"] == []
    assert "tool_started" not in dict(ev) and "cannot answer" in d["answer_done"]["answer"]
    png = upload(client, make_png(tmp_path / "plain.png"))
    ev = dict(parse_sse(ask(client, question="Compute NDVI", image_id=png["id"]).text))
    assert ev["tool_finished"]["status"] == "error" and "NIR" in ev["tool_finished"]["error"]
    assert "could not run" in ev["answer_done"]["answer"]


def test_before_image_flows_into_change_tool(client, tmp_path):
    a = upload(client, make_s2_tif(tmp_path / "a.tif"))
    b = upload(client, make_s2_tif(tmp_path / "b.tif", seed=9))
    ev = dict(
        parse_sse(
            ask(client, question="What changed since 2020?", image_id=a["id"], before_image_id=b["id"]).text
        )
    )
    assert ev["plan_created"]["steps"][0]["tool"] == "detect_change" and ev["tool_finished"]["status"] == "ok"


def test_sar_flood_via_api(client, tmp_path):
    sar = upload(client, make_sar_tif(tmp_path / "s1.tif"))
    assert "Which areas are flooded?" in sar["suggested_questions"]
    ev = dict(parse_sse(ask(client, question="Which areas are flooded?", image_id=sar["id"]).text))
    assert ev["tool_finished"]["metrics"]["percent_water"] > 20


def test_models_status(client, monkeypatch):
    from app.api import models_api

    monkeypatch.setattr(models_api, "check_available", lambda force=False: (False, "Ollama not reachable"))
    body = client.get("/api/models/status").json()
    assert body["profile"] == "lite" and body["llm"]["available"] is False and body["llm"]["reason"]
    keys = {m["key"]: m for m in body["models"]}
    assert {"yolo_obb", "florence2", "segformer", "change_net", "flood_net"} <= set(keys)
    assert all(m["weights"] == "pretrained" and "finetuned_path" in m for m in keys.values())
    assert len(body["tools"]) == 7
    assert client.post("/api/models/warmup", json={"keys": ["nope"]}).status_code == 404


def test_samples_list_and_open(client, tmp_path):
    slots = {s["id"]: s for s in client.get("/api/samples").json()}
    assert {"harbour", "airport", "farmland", "flood_area", "city_growth", "sar_flood"} <= set(slots)
    assert not slots["harbour"]["available"] and slots["harbour"]["missing"]
    r = client.post("/api/samples/harbour/open")
    assert r.status_code == 404 and r.json()["error"]["code"] == "sample_files_missing"
    assert client.post("/api/samples/nope/open").status_code == 404
    d = get_settings().samples_dir
    make_png(d / "harbour.png")
    try:
        opened = client.post("/api/samples/harbour/open").json()
        again = client.post("/api/samples/harbour/open").json()
        assert opened["image"]["is_sample"] and opened["image"]["id"] == again["image"]["id"]
        assert opened["before_image"] is None and opened["suggested_questions"]
    finally:
        (d / "harbour.png").unlink()
    make_sar_tif(d / "sar_flood.tif")
    make_sar_tif(d / "sar_preflood.tif", seed=8)
    try:
        sar = client.post("/api/samples/sar_flood/open").json()
        assert sar["before_image"] is not None and sar["image"]["kind"] == "sar"
    finally:
        (d / "sar_flood.tif").unlink()
        (d / "sar_preflood.tif").unlink()
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)


def test_report_pdf_with_detection_evidence(client, tmp_path):
    from app.core.model_manager import ModelSpec, get_model_manager
    from app.tools import detect

    mm = get_model_manager()
    from app.core.model_manager import LoadedModel

    mm.register(
        ModelSpec(
            detect.MODEL_KEY,
            "yolo",
            "det",
            lambda: LoadedModel(FakeYolo(), "fake-yolo", "0", False, "cpu", {"names": FakeYolo.names}),
            lambda: (False, ""),
        )
    )
    mm.unload(detect.MODEL_KEY)
    try:
        img = upload(client, make_png(tmp_path / "harbour.png", 300, 400))
        ev = parse_sse(ask(client, question="How many ships are there?", image_id=img["id"]).text)
        sid = dict(ev)["turn_started"]["session_id"]
        assert dict(ev)["tool_finished"]["overlays"][0]["kind"] == "geojson"
        r = client.post(f"/api/reports/{sid}")
        assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
        assert r.content[:5] == b"%PDF-" and len(r.content) > 3000
        assert client.post("/api/reports/missing").status_code == 404
        first_turn = client.get(f"/api/sessions/{sid}").json()["turns"][0]["id"]
        assert client.post(f"/api/reports/{sid}?turn_id={first_turn}").status_code == 200
    finally:
        from app.core.model_manager import reset_model_manager
        from app.tools.base import reset_registry

        reset_model_manager()
        reset_registry()


def test_openapi_documents_endpoints(client):
    spec = client.get("/openapi.json").json()
    for path in ("/api/chat", "/api/images", "/api/sessions", "/api/sessions/{session_id}", "/api/overlays/{overlay_id}",
                 "/api/models/status", "/api/samples", "/api/reports/{session_id}"):  # fmt: skip
        assert path in spec["paths"], path
    assert spec["info"]["title"] == "SatQuery AI"


def test_delete_session(client, s2):
    sid = dict(parse_sse(ask(client, question="Compute NDVI", image_id=s2["id"]).text))["turn_started"][
        "session_id"
    ]
    assert client.delete(f"/api/sessions/{sid}").status_code == 204
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_evaluation_results_endpoint(client):
    d = get_settings().results_dir
    (d / "demo_result.json").write_text(json.dumps({"systems": {"a": {"accuracy": 0.5}}}), encoding="utf-8")
    (d / "bad.json").write_text("{not json", encoding="utf-8")
    (d / "chart_demo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    try:
        body = client.get("/api/evaluation/results").json()
        names = {f["name"]: f for f in body["files"]}
        assert names["demo_result"]["data"]["systems"]["a"]["accuracy"] == 0.5
        assert "error" in names["bad"]["data"] and "chart_demo.png" in body["charts"] and body["how_to_run"]
        assert client.get("/api/evaluation/charts/chart_demo.png").status_code == 200
        assert client.get("/api/evaluation/charts/..%2Fsecret.png").status_code == 404
        assert client.get("/api/evaluation/charts/nothing.png").status_code == 404
    finally:
        for n in ("demo_result.json", "bad.json", "chart_demo.png"):
            (d / n).unlink(missing_ok=True)
