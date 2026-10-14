"""Demo sample slots (harbour, airport, farmland, flood area, city growth pair, SAR flood, Sentinel-2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.images import ImageOut, to_out
from app.config import get_settings
from app.core.errors import APIError, NotFound
from app.core.suggestions import suggested_questions
from app.geo.loader import SUPPORTED_EXTS, ImageError, ImageInfo
from app.geo.store import get_image_store

router = APIRouter(prefix="/samples", tags=["samples"])

# slot id -> definition. ``files`` are file *stems* looked up in data/samples with any supported extension.
SLOTS: list[dict[str, Any]] = [
    {
        "id": "harbour",
        "title": "Harbour",
        "kind": "rgb",
        "description": "High-resolution aerial view of a harbour with many vessels.",
        "files": {"image": "harbour"},
        "questions": [
            "How many ships are in the harbour?",
            "Describe this scene.",
            "Where are the harbor structures?",
        ],
    },
    {
        "id": "airport",
        "title": "Airport",
        "kind": "rgb",
        "description": "Airport apron with parked aircraft.",
        "files": {"image": "airport"},
        "questions": [
            "How many planes can you see?",
            "Describe this scene.",
            "How many vehicles are visible?",
        ],
    },
    {
        "id": "farmland",
        "title": "Farmland",
        "kind": "rgb",
        "description": "Agricultural land with fields and roads.",
        "files": {"image": "farmland"},
        "questions": [
            "What percentage of the image is farmland?",
            "Show the land cover breakdown.",
            "Describe this scene.",
        ],
    },
    {
        "id": "flood_area",
        "title": "Flood area (aerial)",
        "kind": "rgb",
        "description": "Aerial photo of an inundated area.",
        "files": {"image": "flood_area"},
        "questions": [
            "How much of the area is covered by water?",
            "What percentage of the image is water?",
            "Describe this scene.",
        ],
    },
    {
        "id": "city_growth",
        "title": "City growth (before / after)",
        "kind": "rgb",
        "description": "The same area on two dates: earlier image (before) and later image (after).",
        "files": {"image": "city_after", "before": "city_before"},
        "questions": [
            "What changed between the two dates?",
            "How much new built-up area appeared?",
            "Describe this scene.",
        ],
    },
    {
        "id": "sar_flood",
        "title": "SAR flood (Sentinel-1)",
        "kind": "sar",
        "description": "Sentinel-1 VV/VH scene over a flooded region; an optional pre-flood scene separates new flooding.",
        "files": {"image": "sar_flood", "before": "sar_preflood"},
        "optional": ["before"],
        "questions": [
            "Which areas are flooded?",
            "How many hectares are flooded?",
            "What percentage of the scene is open water?",
        ],
    },
    {
        "id": "sentinel2_scene",
        "title": "Sentinel-2 scene",
        "kind": "multispectral",
        "description": "Multispectral Sentinel-2 GeoTIFF (B02, B03, B04, B08, B11 or the 12-band stack).",
        "files": {"image": "sentinel2_scene"},
        "questions": [
            "How healthy is the vegetation?",
            "How much water area is there?",
            "How much built-up area is there?",
        ],
    },
]


def _find(stem: str) -> Path | None:
    d = get_settings().samples_dir
    for ext in sorted(SUPPORTED_EXTS):
        p = d / f"{stem}{ext}"
        if p.exists():
            return p
    return None


class SampleOut(BaseModel):
    id: str
    title: str
    kind: str
    description: str
    questions: list[str]
    available: bool
    has_before: bool
    missing: list[str]
    hint: str | None


class SampleOpen(BaseModel):
    sample: SampleOut
    image: ImageOut
    before_image: ImageOut | None
    suggested_questions: list[str]


def _slot_out(slot: dict[str, Any]) -> SampleOut:
    optional = set(slot.get("optional", []))
    missing = [stem for role, stem in slot["files"].items() if role not in optional and _find(stem) is None]
    available = not missing
    return SampleOut(
        id=slot["id"], title=slot["title"], kind=slot["kind"], description=slot["description"],
        questions=slot["questions"], available=available,
        has_before="before" in slot["files"] and (_find(slot["files"]["before"]) is not None),
        missing=[f"data/samples/{m}.(png|jpg|tif)" for m in missing],
        hint=None if available else "Run  scripts\\prepare_demo.ps1  (or place the file(s) listed under 'missing' in data/samples/). See docs/USER_GUIDE.md.",
    )  # fmt: skip


def _register(stem: str) -> ImageInfo:
    store = get_image_store()
    path = _find(stem)
    assert path is not None
    existing = store.find_sample(path.name)
    if existing and Path(existing.path) == path:
        return existing
    return store.add_file(path, path.name, is_sample=True, copy=False)


@router.get(
    "", response_model=list[SampleOut], summary="Sample scene slots and whether their files are present"
)
def list_samples() -> list[SampleOut]:
    return [_slot_out(s) for s in SLOTS]


@router.post(
    "/{sample_id}/open", response_model=SampleOpen, summary="Register a sample's image(s) and return them"
)
def open_sample(sample_id: str) -> SampleOpen:
    slot = next((s for s in SLOTS if s["id"] == sample_id), None)
    if slot is None:
        raise NotFound("Sample", sample_id)
    out = _slot_out(slot)
    if not out.available:
        raise APIError(
            404,
            "sample_files_missing",
            f"Sample '{sample_id}' is missing files: {', '.join(out.missing)}. {out.hint}",
            out.model_dump(),
        )
    try:
        image = _register(slot["files"]["image"])
        before = _register(slot["files"]["before"]) if out.has_before else None
    except ImageError as exc:
        raise APIError(422, "unsupported_image", str(exc)) from exc
    qs = list(dict.fromkeys(slot["questions"] + suggested_questions(image, before is not None)))[:6]
    return SampleOpen(
        sample=out,
        image=to_out(image),
        before_image=to_out(before) if before else None,
        suggested_questions=qs,
    )
