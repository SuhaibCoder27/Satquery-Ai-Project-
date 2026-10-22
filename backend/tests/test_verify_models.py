"""Model manifest (trust on first use): detects changed, missing and new weight files."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import get_settings
from app.scripts import verify_models as vm


def snap(models: Path, revs: dict[str, list[str]] | None = None, pinned: dict | None = None) -> dict:
    return {
        "files": vm.local_files(models),
        "huggingface_revisions": revs if revs is not None else {},
        "pinned": pinned or {"florence": None, "segformer": None},
    }


def test_sha256_and_file_listing_only_includes_weight_files(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"abc")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "m.safetensors").write_bytes(b"xyz")
    (tmp_path / "notes.txt").write_text("ignore me")
    files = vm.local_files(tmp_path)
    assert set(files) == {"a.pt", "sub/m.safetensors"}
    assert (
        files["a.pt"]["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )  # sha256("abc")


def test_unchanged_files_match(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"abc")
    old = snap(tmp_path)
    assert vm.compare(old, snap(tmp_path)) == []


def test_changed_missing_and_new_files_are_reported(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"abc")
    (tmp_path / "b.pt").write_bytes(b"bbb")
    old = snap(tmp_path)
    (tmp_path / "a.pt").write_bytes(b"tampered")
    (tmp_path / "b.pt").unlink()
    (tmp_path / "c.pt").write_bytes(b"new")
    problems = vm.compare(old, snap(tmp_path))
    assert any("CHANGED: a.pt" in p for p in problems)
    assert any("missing: b.pt" in p for p in problems)
    assert any("new file" in p and "c.pt" in p for p in problems)


def test_hf_revision_drift_and_unavailable_pin_are_reported(tmp_path, monkeypatch):
    repo = get_settings().florence_model
    old = snap(tmp_path, {repo: ["aaa"]})
    assert vm.compare(old, snap(tmp_path, {repo: ["aaa"]})) == []
    assert any("new revision" in p for p in vm.compare(old, snap(tmp_path, {repo: ["aaa", "bbb"]})))
    assert any("no longer" in p for p in vm.compare(old, snap(tmp_path, {repo: ["bbb"]})))
    pinned = snap(tmp_path, {repo: ["aaa"]}, {"florence": "zzz", "segformer": None})
    assert any("pinned revision zzz" in p for p in vm.compare(snap(tmp_path, {repo: ["aaa"]}), pinned))


def test_main_write_then_verify_roundtrip(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(get_settings(), "models_dir", tmp_path)
    monkeypatch.setattr(vm, "hf_revisions", lambda repos: {r: [] for r in repos})
    (tmp_path / "w.pt").write_bytes(b"weights")
    monkeypatch.setattr("sys.argv", ["verify_models", "--write"])
    assert vm.main() == 0
    manifest = json.loads((tmp_path / "model_manifest.json").read_text())
    assert "w.pt" in manifest["files"]
    monkeypatch.setattr("sys.argv", ["verify_models"])
    assert vm.main() == 0
    (tmp_path / "w.pt").write_bytes(b"swapped")
    assert vm.main() == 1
    assert "CHANGED" in capsys.readouterr().err
