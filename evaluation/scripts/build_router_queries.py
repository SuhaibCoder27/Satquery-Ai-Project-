"""Build evaluation/router_queries.jsonl: 200 labelled questions (simple, compound, tricky, unanswerable).

The labels are authored by the project team (expected tool set + key arguments); they are NOT produced by either router.
Run:  python evaluation/scripts/build_router_queries.py
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "router_queries.jsonl"
RGB, MS, SAR = "rgb", "multispectral", "sar"
rows: list[dict] = []


def add(
    category: str,
    kind: str,
    question: str,
    tools: list[str],
    second: bool = False,
    args: dict | None = None,
    unanswerable: bool = False,
) -> None:
    rows.append(
        {
            "id": f"q{len(rows) + 1:03d}",
            "category": category,
            "image_kind": kind,
            "has_second_image": second,
            "question": question,
            "expected_tools": tools,
            "expected_args": args or {},
            "unanswerable": unanswerable,
        }
    )


rng = random.Random(7)

# ---------------------------------------------------------------- simple: counting (20)
OBJECTS = {
    "ship": ["ships", "boats", "vessels"],
    "plane": ["planes", "aircraft", "airplanes"],
    "storage tank": ["storage tanks", "oil tanks"],
    "small vehicle": ["cars", "small vehicles"],
    "tennis court": ["tennis courts"],
    "swimming pool": ["swimming pools", "pools"],
    "bridge": ["bridges"],
    "helicopter": ["helicopters"],
    "roundabout": ["roundabouts"],
    "baseball diamond": ["baseball diamonds"],
}
COUNT_T = [
    "How many {o} are there?",
    "Count the {o}.",
    "What is the number of {o} in this image?",
    "Find all the {o}.",
    "Where are the {o}?",
]
pairs = [(c, w) for c, ws in OBJECTS.items() for w in ws]
rng.shuffle(pairs)
for i, (cls, word) in enumerate(pairs[:20]):
    add(
        "simple",
        RGB,
        COUNT_T[i % len(COUNT_T)].format(o=word),
        ["detect_objects"],
        args={"classes": [cls]},
    )

# ---------------------------------------------------------------- simple: land-cover area on RGB (15)
LC = {
    "water": ["water", "lakes"],
    "forest": ["forest", "tree cover"],
    "agriculture": ["farmland", "agricultural land"],
    "building": ["buildings", "built-up land"],
    "road": ["roads"],
    "barren": ["barren land", "bare soil"],
}
AREA_T = [
    "What percentage of the image is {w}?",
    "How many hectares of {w} are there?",
    "How much of the scene is {w}?",
    "Estimate the area covered by {w}.",
]
lc_pairs = [(c, w) for c, ws in LC.items() for w in ws]
rng.shuffle(lc_pairs)
for i, (cls, word) in enumerate(lc_pairs[:13]):
    add(
        "simple",
        RGB,
        AREA_T[i % len(AREA_T)].format(w=word),
        ["segment_land_cover"],
        args={"classes": [cls]},
    )
add("simple", RGB, "Show the land cover breakdown.", ["segment_land_cover"])
add(
    "simple",
    RGB,
    "What is the land use composition of this area?",
    ["segment_land_cover"],
)

# ---------------------------------------------------------------- simple: spectral indices on multispectral (15)
SPEC = {
    "ndvi": [
        "Compute NDVI.",
        "How healthy is the vegetation?",
        "Show the vegetation index map.",
        "How much green vegetation is there?",
        "What is the crop health here?",
    ],
    "ndwi": [
        "Compute NDWI.",
        "Map the open water.",
        "How much water area is there?",
        "Where are the lakes and rivers?",
        "What is the surface area of water in hectares?",
    ],
    "ndbi": [
        "Compute NDBI.",
        "How much built-up area is there?",
        "Show the urban area.",
        "Map the built-up land.",
        "How many hectares are built-up?",
    ],
}
for idx, qs in SPEC.items():
    for q in qs:
        add("simple", MS, q, ["spectral_index"], args={"index": idx})

# ---------------------------------------------------------------- simple: change (10)
CHANGE = [
    ("What changed between the two dates?", None),
    ("Show the changes compared with the earlier image.", None),
    ("How much vegetation was lost since the earlier image?", "ndvi"),
    ("Has the forest area shrunk since 2019?", "ndvi"),
    ("How much new construction appeared?", "ndbi"),
    ("Has the city expanded compared to before?", "ndbi"),
    ("Did the lake grow since the last image?", "ndwi"),
    ("How much did the water area change since 2021?", "ndwi"),
    ("Map the difference between the before and after images.", None),
    ("How much of the area changed?", None),
]
for q, idx in CHANGE:
    add(
        "simple",
        MS,
        q,
        ["detect_change"],
        second=True,
        args={"index": idx} if idx else {},
    )

# ---------------------------------------------------------------- simple: flood (10)
for q in [
    "Which areas are flooded?",
    "How many hectares are flooded?",
    "What percentage of the scene is open water?",
    "Map the flood extent.",
    "How much area is inundated?",
    "Show me the water bodies in this radar image.",
    "Is there flooding in this scene?",
    "How big is the flooded area?",
    "Detect the flood water.",
    "Where is the water?",
]:
    add("simple", SAR, q, ["map_flood_sar"])

# ---------------------------------------------------------------- simple: describe (10) and free VQA (10)
for q in [
    "Describe this image.",
    "Describe the scene.",
    "What is in this picture?",
    "Give me a caption for this image.",
    "Tell me about this area.",
    "Summarize what you see.",
    "What does this image show?",
    "What kind of place is this?",
    "Provide an overview of the scene.",
    "Describe the surroundings.",
]:
    add("simple", RGB, q, ["describe_scene"])
for q in [
    "What colour is the roof of the largest building?",
    "Is the image taken at night?",
    "Does the scene look urban or rural?",
    "What is the colour of the water?",
    "Are the roads straight or curved?",
    "Which side of the image is greener?",
    "Is the terrain flat or hilly?",
    "Is there a river running through the scene?",
    "Does the area look well planned?",
    "What is the dominant colour in the image?",
]:
    add("simple", RGB, q, ["answer_visual_question"])

# ---------------------------------------------------------------- compound (40)
add(
    "compound",
    MS,
    "Count the ships and check if the water area changed since 2022.",
    ["detect_objects", "detect_change"],
    True,
    {"classes": ["ship"], "index": "ndwi"},
)
add(
    "compound",
    MS,
    "How many planes are there and how much new built-up area appeared?",
    ["detect_objects", "detect_change"],
    True,
    {"classes": ["plane"], "index": "ndbi"},
)
add(
    "compound",
    MS,
    "Count the vehicles and tell me how much vegetation was lost.",
    ["detect_objects", "detect_change"],
    True,
    {"index": "ndvi"},
)
add(
    "compound",
    MS,
    "Compute NDVI and NDWI.",
    ["spectral_index", "spectral_index"],
    False,
)
add(
    "compound",
    MS,
    "How much vegetation and how much water is there?",
    ["spectral_index", "spectral_index"],
    False,
)
add(
    "compound",
    MS,
    "Show me the built-up area and the vegetation index.",
    ["spectral_index", "spectral_index"],
    False,
)
add(
    "compound",
    MS,
    "Describe the scene and compute NDVI.",
    ["describe_scene", "spectral_index"],
    False,
    {"index": "ndvi"},
)
add(
    "compound",
    MS,
    "Describe the area and tell me what changed since the earlier image.",
    ["describe_scene", "detect_change"],
    True,
)
add(
    "compound",
    MS,
    "How much water is there now and what changed since last year?",
    ["spectral_index", "detect_change"],
    True,
    {"index": "ndwi"},
)
add(
    "compound",
    MS,
    "Compute NDBI and show what changed.",
    ["spectral_index", "detect_change"],
    True,
    {"index": "ndbi"},
)
add(
    "compound",
    RGB,
    "Describe the image and count the ships.",
    ["describe_scene", "detect_objects"],
    False,
    {"classes": ["ship"]},
)
add(
    "compound",
    RGB,
    "Count the planes and describe the scene.",
    ["detect_objects", "describe_scene"],
    False,
    {"classes": ["plane"]},
)
add(
    "compound",
    RGB,
    "How many cars are there and what percentage is farmland?",
    ["detect_objects", "segment_land_cover"],
    False,
    {"classes": ["small vehicle"]},
)
add(
    "compound",
    RGB,
    "How many storage tanks are there and how much water is in the image?",
    ["detect_objects", "segment_land_cover"],
    False,
    {"classes": ["storage tank"]},
)
add(
    "compound",
    RGB,
    "Count the swimming pools and give the land cover breakdown.",
    ["detect_objects", "segment_land_cover"],
    False,
    {"classes": ["swimming pool"]},
)
add(
    "compound",
    RGB,
    "Count the ships and the planes.",
    ["detect_objects"],
    False,
    {"classes": ["plane", "ship"]},
)
add(
    "compound",
    RGB,
    "How many boats and how many bridges are there?",
    ["detect_objects"],
    False,
    {"classes": ["bridge", "ship"]},
)
add(
    "compound",
    RGB,
    "How many tennis courts and baseball diamonds can you see?",
    ["detect_objects"],
    False,
    {"classes": ["baseball diamond", "tennis court"]},
)
add(
    "compound",
    RGB,
    "What percentage is water and what percentage is forest?",
    ["segment_land_cover"],
    False,
    {"classes": ["forest", "water"]},
)
add(
    "compound",
    RGB,
    "How much farmland and how many buildings are there in hectares?",
    ["segment_land_cover"],
    False,
    {"classes": ["agriculture", "building"]},
)
add(
    "compound",
    RGB,
    "Describe this image and what percentage is built-up?",
    ["describe_scene", "segment_land_cover"],
    False,
    {"classes": ["building"]},
)
add(
    "compound",
    RGB,
    "How much of the area is forest and how many vehicles are parked?",
    ["segment_land_cover", "detect_objects"],
    False,
    {"classes": ["forest"]},
)
add(
    "compound",
    RGB,
    "What changed since the last image and how many ships are there?",
    ["detect_change", "detect_objects"],
    True,
    {"classes": ["ship"]},
)
add(
    "compound",
    RGB,
    "Count the planes and check what changed compared to before.",
    ["detect_objects", "detect_change"],
    True,
    {"classes": ["plane"]},
)
add(
    "compound",
    SAR,
    "Which areas are flooded and what does the scene look like?",
    ["map_flood_sar", "describe_scene"],
    False,
)
add(
    "compound",
    SAR,
    "Map the flood and tell me how much new flooding appeared.",
    ["map_flood_sar"],
    True,
)
add(
    "compound",
    SAR,
    "How many hectares are flooded and what percentage of the scene is water?",
    ["map_flood_sar"],
    False,
)
add(
    "compound",
    RGB,
    "Describe the scene, count the ships and give the water percentage.",
    ["describe_scene", "detect_objects", "segment_land_cover"],
    False,
    {"classes": ["ship"]},
)
add(
    "compound",
    MS,
    "Describe the scene, compute NDVI and count the cars.",
    ["describe_scene", "spectral_index", "detect_objects"],
    False,
    {"index": "ndvi"},
)
add(
    "compound",
    MS,
    "Compute NDWI, NDVI and NDBI.",
    ["spectral_index", "spectral_index", "spectral_index"],
    False,
)
add(
    "compound",
    RGB,
    "Count helicopters, planes and ships.",
    ["detect_objects"],
    False,
    {"classes": ["helicopter", "plane", "ship"]},
)
add(
    "compound",
    RGB,
    "How many roundabouts are there, and describe the roads.",
    ["detect_objects", "describe_scene"],
    False,
    {"classes": ["roundabout"]},
)
add(
    "compound",
    MS,
    "Has the forest shrunk and has the city grown since 2018?",
    ["detect_change", "detect_change"],
    True,
)
add(
    "compound",
    RGB,
    "What is the area of water and the area of roads?",
    ["segment_land_cover"],
    False,
    {"classes": ["road", "water"]},
)
add(
    "compound",
    RGB,
    "How many ships are visible, and is the harbour crowded or empty?",
    ["detect_objects", "answer_visual_question"],
    False,
    {"classes": ["ship"]},
)
add(
    "compound",
    MS,
    "Is the area green, and how much built-up land is there?",
    ["spectral_index", "spectral_index"],
    False,
)
add(
    "compound",
    RGB,
    "Count the storage tanks, then describe the surroundings.",
    ["detect_objects", "describe_scene"],
    False,
    {"classes": ["storage tank"]},
)
add(
    "compound",
    RGB,
    "Show the percentage of forest, then describe the image.",
    ["segment_land_cover", "describe_scene"],
    False,
    {"classes": ["forest"]},
)
add(
    "compound",
    MS,
    "How much vegetation is there and how did it change since the last image?",
    ["spectral_index", "detect_change"],
    True,
    {"index": "ndvi"},
)

add(
    "compound",
    RGB,
    "Count the planes, count the ships, and describe the image.",
    ["detect_objects", "describe_scene"],
    False,
    {"classes": ["plane", "ship"]},
)
add(
    "compound",
    MS,
    "How much vegetation is there and what has changed since the earlier image?",
    ["spectral_index", "detect_change"],
    True,
    {"index": "ndvi"},
)
add(
    "compound",
    MS,
    "Show the water area and the built-up area.",
    ["spectral_index", "spectral_index"],
    False,
)
add(
    "compound",
    RGB,
    "What percentage is farmland, and how many vehicles are there?",
    ["segment_land_cover", "detect_objects"],
    False,
    {"classes": ["agriculture"]},
)
add(
    "compound",
    SAR,
    "Describe the image and map the flooding.",
    ["describe_scene", "map_flood_sar"],
    False,
)
add(
    "compound",
    RGB,
    "How many swimming pools and tennis courts are there, and describe the neighbourhood?",
    ["detect_objects", "describe_scene"],
    False,
    {"classes": ["swimming pool", "tennis court"]},
)

# ---------------------------------------------------------------- tricky (40): informal wording, typos, one-word and indirect questions
TRICKY = [
    (RGB, False, "any boats around?", ["detect_objects"], {"classes": ["ship"]}),
    (RGB, False, "ships?", ["detect_objects"], {"classes": ["ship"]}),
    (RGB, False, "how crowded is the harbour", ["detect_objects"], {"classes": []}),
    (
        RGB,
        False,
        "wat percentage is forrest",
        ["segment_land_cover"],
        {"classes": ["forest"]},
    ),
    (
        RGB,
        False,
        "number of aeroplanes please",
        ["detect_objects"],
        {"classes": ["plane"]},
    ),
    (RGB, False, "Is there a bridge?", ["detect_objects"], {"classes": ["bridge"]}),
    (
        RGB,
        False,
        "Are there any storage tanks near the water?",
        ["detect_objects"],
        {"classes": ["storage tank"]},
    ),
    (RGB, False, "tell me what you see", ["describe_scene"], {}),
    (RGB, False, "what is going on here", ["describe_scene"], {}),
    (
        RGB,
        False,
        "area covered by lakes in hectares",
        ["segment_land_cover"],
        {"classes": ["water"]},
    ),
    (
        RGB,
        False,
        "how green is this place",
        ["segment_land_cover"],
        {"classes": ["forest"]},
    ),
    (
        RGB,
        False,
        "how many cars and how many trucks",
        ["detect_objects"],
        {"classes": ["large vehicle", "small vehicle"]},
    ),
    (
        RGB,
        False,
        "is the area mostly urban?",
        ["segment_land_cover"],
        {"classes": ["building"]},
    ),
    (
        RGB,
        False,
        "how much of this is farmland",
        ["segment_land_cover"],
        {"classes": ["agriculture"]},
    ),
    (RGB, False, "count em all: planes", ["detect_objects"], {"classes": ["plane"]}),
    (
        RGB,
        False,
        "show me where the pools are",
        ["detect_objects"],
        {"classes": ["swimming pool"]},
    ),
    (
        RGB,
        False,
        "Please identify all the helicopters in the picture, if any.",
        ["detect_objects"],
        {"classes": ["helicopter"]},
    ),
    (
        RGB,
        False,
        "Is the road network dense?",
        ["segment_land_cover"],
        {"classes": ["road"]},
    ),
    (MS, False, "is it green?", ["spectral_index"], {"index": "ndvi"}),
    (
        MS,
        False,
        "give me the NDVI for this field",
        ["spectral_index"],
        {"index": "ndvi"},
    ),
    (MS, False, "water extent", ["spectral_index"], {"index": "ndwi"}),
    (MS, False, "how wet is the area? moisture", ["spectral_index"], {"index": "ndwi"}),
    (
        MS,
        False,
        "concrete and buildings coverage",
        ["spectral_index"],
        {"index": "ndbi"},
    ),
    (MS, False, "crop vigour map", ["spectral_index"], {"index": "ndvi"}),
    (MS, True, "has anything been built here?", ["detect_change"], {"index": "ndbi"}),
    (MS, True, "Compare with the earlier picture", ["detect_change"], {}),
    (MS, True, "Is the river wider than before?", ["detect_change"], {"index": "ndwi"}),
    (
        MS,
        True,
        "any deforestation since last time?",
        ["detect_change"],
        {"index": "ndvi"},
    ),
    (MS, True, "what is different now?", ["detect_change"], {}),
    (MS, True, "how much green was lost?", ["detect_change"], {"index": "ndvi"}),
    (SAR, False, "how much of it is under water", ["map_flood_sar"], {}),
    (SAR, False, "flooding?", ["map_flood_sar"], {}),
    (SAR, False, "submerged area in hectares", ["map_flood_sar"], {}),
    (SAR, False, "where did the river overflow", ["map_flood_sar"], {}),
    (
        SAR,
        True,
        "how much new flooding compared with before the storm?",
        ["map_flood_sar"],
        {},
    ),
    (
        RGB,
        False,
        "What is the biggest object in this image?",
        ["answer_visual_question"],
        {},
    ),
    (
        RGB,
        False,
        "Does this look like a port or an airport?",
        ["answer_visual_question"],
        {},
    ),
    (RGB, False, "is it daytime", ["answer_visual_question"], {}),
    (RGB, False, "Anything unusual in this image?", ["answer_visual_question"], {}),
    (MS, False, "what does this satellite scene show overall?", ["describe_scene"], {}),
]
for kind, second, q, tools, args in TRICKY:
    add("tricky", kind, q, tools, second, args if args.get("classes") != [] else {})

# ---------------------------------------------------------------- unanswerable (30)
UNANS = [
    "What will the weather be like tomorrow?",
    "Will it rain here next week?",
    "How many people live in this area?",
    "What is the population density?",
    "Who owns this land?",
    "Who built these buildings?",
    "What is the price of this plot?",
    "How much is this property worth?",
    "When was this image taken exactly, to the second?",
    "What will this area look like in 2050?",
    "Predict the crop yield next season.",
    "Is it safe to live here?",
    "What is the GDP of this region?",
    "What is the name of the company operating the port?",
    "Which political party won the election here?",
    "How much does it cost to build a house here?",
    "What is the temperature right now?",
    "What is the legal status of this land?",
    "Who is the owner of the largest ship?",
    "How many people work in these buildings?",
    "What is the average salary in this city?",
    "What is the name of the ship in the centre?",
    "Forecast the flood risk for next year.",
    "What will the price of land be in five years?",
    "How many tourists visit this place each year?",
    "Is the water drinkable?",
    "What language do people speak here?",
    "How old are these buildings?",
    "What is the underground water level?",
    "Who is the mayor of this city?",
]
kinds = itertools.cycle([RGB, MS, SAR, RGB])
for q in UNANS:
    add("unanswerable", next(kinds), q, [], unanswerable=True)

assert len(rows) == 200, len(rows)
OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
by_cat: dict[str, int] = {}
for r in rows:
    by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
print(f"wrote {len(rows)} queries to {OUT}: {by_cat}")
