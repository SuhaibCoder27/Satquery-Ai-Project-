"""Suggested questions by image type (RGB / multispectral / SAR)."""

from __future__ import annotations

from app.geo.loader import ImageInfo


def suggested_questions(info: ImageInfo, has_second_image: bool = False) -> list[str]:
    if info.kind == "sar":
        qs = [
            "Which areas are flooded?",
            "How many hectares of water or flooding are there?",
            "What percentage of the scene is open water?",
        ]
        if has_second_image:
            qs.insert(0, "How much new flooding appeared compared with the before image?")
        return qs
    if info.kind == "multispectral":
        qs = [
            "How healthy is the vegetation? (NDVI)",
            "How much water area is there?",
            "How much built-up area is there?",
            "Describe this scene.",
        ]
        if has_second_image:
            qs = [
                "What changed between the two dates?",
                "How much vegetation was lost since the earlier image?",
                "How much new built-up area appeared?",
                *qs[:2],
            ]
        return qs
    qs = [
        "Describe this scene.",
        "How many ships are there?",
        "How many planes can you see?",
        "What percentage of the image is water, forest and farmland?",
        "How many vehicles are visible?",
    ]
    if has_second_image:
        qs.insert(0, "What changed between the two images?")
    return qs
