"""Record and verify what model files are on this machine (trust on first use).

Usage:
    python -m app.scripts.verify_models            # compare the current files with models/model_manifest.json
    python -m app.scripts.verify_models --write    # (re)write the manifest from what is on disk now

The manifest lists, for every ``*.pt`` / fine-tuned weight file under ``models/``, its size and SHA-256, and for each
Hugging Face model the app uses, the commit hash (revision) found in the local cache. The values are *observed*, not
published checksums: the first run proves nothing about whether the files are the ones the authors released, but a later
run detects any change (corruption, replacement, silent update). To pin a Hugging Face model, copy its revision into
``SATQUERY_FLORENCE_REVISION`` / ``SATQUERY_SEGFORMER_REVISION``; the app and ``download_models`` then use exactly it.
Exit code 0 = everything matches (or nothing to compare), 1 = a difference or a missing file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from app.config import get_settings

WEIGHT_SUFFIXES = {".pt", ".pth", ".safetensors", ".bin", ".onnx"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def local_files(models_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not models_dir.exists():
        return out
    for p in sorted(models_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES:
            out[p.relative_to(models_dir).as_posix()] = {"bytes": p.stat().st_size, "sha256": sha256_of(p)}
    return out


def hf_revisions(repo_ids: list[str]) -> dict[str, list[str]]:
    """Commit hashes present in the local Hugging Face cache for each repo (empty if not cached / no hub package)."""
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir()
    except Exception:
        return {r: [] for r in repo_ids}
    found: dict[str, list[str]] = {r: [] for r in repo_ids}
    for repo in info.repos:
        if repo.repo_id in found and repo.repo_type == "model":
            found[repo.repo_id] = sorted(rev.commit_hash for rev in repo.revisions)
    return found


def snapshot() -> dict[str, Any]:
    s = get_settings()
    return {
        "note": "Observed on this machine (trust on first use); these are not published checksums.",
        "files": local_files(s.models_dir),
        "huggingface_revisions": hf_revisions([s.florence_model, s.segformer_pretrained]),
        "pinned": {"florence": s.florence_revision, "segformer": s.segformer_revision},
    }


def compare(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for name, meta in old.get("files", {}).items():
        cur = new["files"].get(name)
        if cur is None:
            problems.append(f"missing: {name}")
        elif cur["sha256"] != meta["sha256"]:
            problems.append(f"CHANGED: {name} (sha256 differs from the recorded one)")
    for name in new["files"]:
        if name not in old.get("files", {}):
            problems.append(f"new file not in the manifest: {name}")
    for repo, revs in old.get("huggingface_revisions", {}).items():
        cur = new["huggingface_revisions"].get(repo, [])
        if revs and set(revs) - set(cur):
            problems.append(
                f"{repo}: recorded revision(s) {sorted(set(revs) - set(cur))} no longer in the cache"
            )
        if revs and set(cur) - set(revs):
            problems.append(f"{repo}: new revision(s) in the cache {sorted(set(cur) - set(revs))}")
    pins = new["pinned"]
    for repo, key in (
        (get_settings().florence_model, "florence"),
        (get_settings().segformer_pretrained, "segformer"),
    ):
        if pins[key] and pins[key] not in new["huggingface_revisions"].get(repo, []):
            problems.append(
                f"{repo}: pinned revision {pins[key]} is not in the local cache (run download_models)"
            )
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="record the current state as the manifest")
    a = ap.parse_args()
    manifest = get_settings().models_dir / "model_manifest.json"
    now = snapshot()
    if a.write:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(now, indent=2), encoding="utf-8")
        print(f"wrote {manifest} ({len(now['files'])} weight file(s))")
        return 0
    if not manifest.exists():
        print("No manifest yet. Files found:")
        for k, v in now["files"].items():
            print(f"  {k}  {v['bytes']} bytes  sha256 {v['sha256'][:16]}...")
        print("Run with --write to record them.")
        return 0
    problems = compare(json.loads(manifest.read_text(encoding="utf-8")), now)
    for p in problems:
        print(p, file=sys.stderr)
    print("All recorded model files match." if not problems else f"{len(problems)} difference(s) found.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
