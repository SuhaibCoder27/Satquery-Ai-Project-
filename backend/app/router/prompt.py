"""Router prompt: tool descriptions from the registry + rules + few-shot examples + image metadata."""

from __future__ import annotations

import json

from app.router.plan import RouteContext
from app.tools.base import ToolRegistry

RULES = """You are the planner of a remote-sensing assistant. Given the user's question and the image metadata,
choose which tools to run, in order. Respond with ONLY a JSON object:
{"plan": [{"tool": "<tool name>", "args": {...}}, ...], "unanswerable": null}

Rules:
- Use ONLY the tools listed below and ONLY the arguments in their signatures.
- Use several tools when the question has several parts (at most 4). Do not add tools the question does not need.
- Counting objects (ships, planes, vehicles...) -> detect_objects. Area / percentage of a land-cover class on an RGB image -> segment_land_cover.
- On a multispectral image (has nir) vegetation / water / built-up amounts -> spectral_index (ndvi / ndwi / ndbi).
- Two images, "what changed", growth, loss, gain, "since <date>" -> detect_change (needs second_image_available=true; still plan it if false, the tool will explain).
- Flooding or water on a SAR image -> map_flood_sar.
- "Describe the image" -> describe_scene. Use answer_visual_question only when no specialist tool fits.
- If the question cannot be answered from an image (forecasts, ownership, population, prices, opinions) return an empty plan and set "unanswerable" to a short reason.
- Set optional arguments (threshold, confidence, classes, detail) ONLY when the user asked for them; otherwise leave args empty. For "classes" use only objects named in the question.
- Never invent numbers. Never answer the question yourself."""

EXAMPLES: list[tuple[str, dict, dict]] = [
    (
        "How many ships are in the harbour?",
        {"kind": "rgb", "bands": ["R", "G", "B"], "second_image_available": False},
        {"plan": [{"tool": "detect_objects", "args": {"classes": ["ship"]}}], "unanswerable": None},
    ),
    (
        "What percentage of the area is farmland and how much is water?",
        {"kind": "rgb", "bands": ["R", "G", "B"], "second_image_available": False},
        {
            "plan": [{"tool": "segment_land_cover", "args": {"classes": ["agriculture", "water"]}}],
            "unanswerable": None,
        },
    ),
    (
        "How healthy is the vegetation here?",
        {
            "kind": "multispectral",
            "bands": ["B02", "B03", "B04", "B08", "B11"],
            "second_image_available": False,
        },
        {"plan": [{"tool": "spectral_index", "args": {"index": "ndvi"}}], "unanswerable": None},
    ),
    (
        "Count the ships and check if the water area changed since 2022",
        {
            "kind": "multispectral",
            "bands": ["B02", "B03", "B04", "B08", "B11"],
            "second_image_available": True,
        },
        {
            "plan": [
                {"tool": "detect_objects", "args": {"classes": ["ship"]}},
                {"tool": "detect_change", "args": {"index": "ndwi"}},
            ],
            "unanswerable": None,
        },
    ),
    (
        "Which parts of this region are flooded?",
        {"kind": "sar", "bands": ["VV", "VH"], "second_image_available": False},
        {"plan": [{"tool": "map_flood_sar", "args": {}}], "unanswerable": None},
    ),
    (
        "How much new construction appeared compared with the earlier image?",
        {
            "kind": "multispectral",
            "bands": ["B02", "B03", "B04", "B08", "B11"],
            "second_image_available": True,
        },
        {"plan": [{"tool": "detect_change", "args": {"index": "ndbi"}}], "unanswerable": None},
    ),
    (
        "Describe this scene.",
        {"kind": "rgb", "bands": ["R", "G", "B"], "second_image_available": False},
        {"plan": [{"tool": "describe_scene", "args": {}}], "unanswerable": None},
    ),
    (
        "What will the weather be like here tomorrow?",
        {"kind": "rgb", "bands": ["R", "G", "B"], "second_image_available": False},
        {"plan": [], "unanswerable": "Weather forecasts cannot be derived from a satellite image."},
    ),
]


def build_messages(question: str, ctx: RouteContext, registry: ToolRegistry) -> list[dict[str, str]]:
    system = f"{RULES}\n\nTOOLS:\n{registry.prompt_block()}"
    msgs: list[dict[str, str]] = [{"role": "system", "content": system}]
    for q, meta, out in EXAMPLES:
        msgs.append({"role": "user", "content": json.dumps({"question": q, "image": meta})})
        msgs.append({"role": "assistant", "content": json.dumps(out)})
    msgs.append({"role": "user", "content": json.dumps({"question": question, "image": ctx.image_summary()})})
    return msgs
