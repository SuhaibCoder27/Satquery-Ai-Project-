"""Shared vocabulary: object-class synonyms, land-cover classes and palettes."""

from __future__ import annotations

# DOTA v1.0 classes as used by the Ultralytics YOLO11-OBB checkpoints
DOTA_CLASSES = [
    "plane", "ship", "storage tank", "baseball diamond", "tennis court", "basketball court",
    "ground track field", "harbor", "bridge", "large vehicle", "small vehicle", "helicopter",
    "roundabout", "soccer ball field", "swimming pool",
]  # fmt: skip

# user word -> DOTA class
OBJECT_SYNONYMS: dict[str, str] = {
    "plane": "plane", "planes": "plane", "airplane": "plane", "airplanes": "plane", "aeroplane": "plane",
    "aircraft": "plane", "jet": "plane", "jets": "plane",
    "ship": "ship", "ships": "ship", "boat": "ship", "boats": "ship", "vessel": "ship", "vessels": "ship",
    "tank": "storage tank", "tanks": "storage tank", "storage tank": "storage tank",
    "storage tanks": "storage tank", "oil tank": "storage tank", "oil tanks": "storage tank",
    "baseball": "baseball diamond", "baseball diamond": "baseball diamond", "baseball field": "baseball diamond",
    "tennis court": "tennis court", "tennis courts": "tennis court",
    "basketball court": "basketball court", "basketball courts": "basketball court",
    "track": "ground track field", "athletics track": "ground track field", "running track": "ground track field",
    "ground track field": "ground track field",
    "harbor": "harbor", "harbour": "harbor", "harbors": "harbor", "harbours": "harbor", "port": "harbor",
    "bridge": "bridge", "bridges": "bridge",
    "truck": "large vehicle", "trucks": "large vehicle", "bus": "large vehicle", "buses": "large vehicle",
    "large vehicle": "large vehicle", "large vehicles": "large vehicle",
    "car": "small vehicle", "cars": "small vehicle", "small vehicle": "small vehicle",
    "small vehicles": "small vehicle", "vehicle": "small vehicle", "vehicles": "small vehicle",
    "helicopter": "helicopter", "helicopters": "helicopter",
    "roundabout": "roundabout", "roundabouts": "roundabout", "traffic circle": "roundabout",
    "soccer field": "soccer ball field", "football field": "soccer ball field", "football ground": "soccer ball field",
    "soccer ball field": "soccer ball field", "stadium": "soccer ball field",
    "swimming pool": "swimming pool", "swimming pools": "swimming pool", "pool": "swimming pool", "pools": "swimming pool",
}  # fmt: skip


def normalize_object_class(word: str) -> str | None:
    """Map a user-supplied object word to a DOTA class name (None if unknown)."""
    w = word.strip().lower()
    if w in DOTA_CLASSES:
        return w
    return OBJECT_SYNONYMS.get(w) or OBJECT_SYNONYMS.get(w.rstrip("s"))


# LoveDA land-cover classes (ids 0..6 after remapping, matching the training notebook)
LOVEDA_CLASSES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
LOVEDA_PALETTE = {
    1: "#e5484d",  # building
    2: "#e8c547",  # road
    3: "#3b82f6",  # water
    4: "#b08968",  # barren
    5: "#1f7a4d",  # forest
    6: "#9ccc65",  # agriculture
}

LANDCOVER_SYNONYMS: dict[str, str] = {
    "building": "building", "buildings": "building", "built-up": "building", "built up": "building",
    "urban": "building", "houses": "building", "settlement": "building",
    "road": "road", "roads": "road", "street": "road", "streets": "road",
    "water": "water", "lake": "water", "river": "water", "pond": "water", "sea": "water",
    "barren": "barren", "bare": "barren", "bare land": "barren", "bare soil": "barren", "soil": "barren",
    "forest": "forest", "trees": "forest", "woodland": "forest", "vegetation": "forest", "green": "forest",
    "agriculture": "agriculture", "farmland": "agriculture", "farm": "agriculture", "cropland": "agriculture",
    "crops": "agriculture", "field": "agriculture", "fields": "agriculture",
}  # fmt: skip

# Pretrained fallback: map ADE20K label names (keywords) to LoveDA ids
ADE_KEYWORD_TO_LOVEDA: list[tuple[tuple[str, ...], int]] = [
    (("building", "house", "skyscraper", "hovel", "tower", "bridge", "wall", "roof"), 1),
    (("road", "route", "sidewalk", "pavement", "path", "runway", "street", "crosswalk"), 2),
    (("water", "sea", "river", "lake", "pool", "waterfall", "fountain", "swimming"), 3),
    (("earth", "ground", "sand", "rock", "mountain", "hill", "dirt", "land", "soil", "stone"), 4),
    (("tree", "palm", "plant", "bush"), 5),
    (("grass", "field", "flower", "crop", "farm"), 6),
]


_CLASS_COLORS = [
    "#e5484d", "#3b82f6", "#e8a33d", "#2f9e6b", "#a855f7", "#06b6d4", "#f97316", "#84cc16",
    "#ec4899", "#14b8a6", "#eab308", "#6366f1", "#ef4444", "#22c55e", "#0ea5e9",
]  # fmt: skip


def class_color(name: str) -> str:
    """Stable colour per object class (DOTA classes get fixed colours)."""
    if name in DOTA_CLASSES:
        return _CLASS_COLORS[DOTA_CLASSES.index(name) % len(_CLASS_COLORS)]
    return _CLASS_COLORS[sum(map(ord, name)) % len(_CLASS_COLORS)]


def classes_mentioned(question: str, classes: list[str]) -> list[str]:
    """Keep only object classes that the question actually mentions (by name or synonym)."""
    import re

    q = question.lower()
    keep: list[str] = []
    for raw in classes:
        cls = normalize_object_class(str(raw).replace("_", " "))
        if not cls or cls in keep:
            continue
        words = [w for w, c in OBJECT_SYNONYMS.items() if c == cls] + [cls]
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words):
            keep.append(cls)
    return keep


def landcover_mentioned(question: str, classes: list[str]) -> list[str]:
    import re

    q = question.lower()
    keep: list[str] = []
    for raw in classes:
        key = str(raw).strip().lower()
        cls = key if key in LOVEDA_CLASSES else LANDCOVER_SYNONYMS.get(key)
        if not cls or cls in keep:
            continue
        words = [w for w, c in LANDCOVER_SYNONYMS.items() if c == cls] + [cls]
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words):
            keep.append(cls)
    return keep
