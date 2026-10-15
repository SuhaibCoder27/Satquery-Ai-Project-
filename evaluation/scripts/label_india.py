"""Create question-answer pairs for the India test set (images in data/india_samples/).

Interactive:   python evaluation/scripts/label_india.py
One-shot:      python evaluation/scripts/label_india.py --add farm_03.jpg area water 8.5
               python evaluation/scripts/label_india.py --add port_01.jpg count ship 12
               python evaluation/scripts/label_india.py --add port_01.jpg presence bridge no
The labels are written to data/india_samples/qa.jsonl (see qa_eval.py for the format). Label what you SEE,
not what a model says: estimate area percentages by eye or from a mask you drew yourself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import REPO

DEFAULT_DIR = REPO / "data" / "india_samples"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
PLURALS = {"ship": "ships", "plane": "planes", "storage tank": "storage tanks", "small vehicle": "vehicles", "large vehicle": "trucks",
           "tennis court": "tennis courts", "swimming pool": "swimming pools", "bridge": "bridges", "harbor": "harbours",
           "helicopter": "helicopters", "roundabout": "roundabouts", "baseball diamond": "baseball diamonds"}  # fmt: skip
LANDCOVER = ("water", "forest", "agriculture", "building", "road", "barren")


def build_entry(
    image: str,
    qtype: str,
    subject: str,
    answer: str | float,
    question: str | None = None,
) -> dict:
    """Make a QA record with the standard question wording for the type."""
    if qtype == "count":
        q = question or f"How many {PLURALS.get(subject, subject + 's')} are there?"
        return {
            "image": image,
            "question": q,
            "type": "count",
            "class": subject,
            "answer": int(float(answer)),
        }
    if qtype == "presence":
        q = question or f"Is there a {subject}?"
        ans = "yes" if str(answer).strip().lower() in ("y", "yes", "true", "1") else "no"
        return {
            "image": image,
            "question": q,
            "type": "presence",
            "class": subject,
            "answer": ans,
        }
    if qtype == "area":
        if subject not in LANDCOVER:
            raise ValueError(f"area target must be one of {LANDCOVER}")
        pct = float(answer)
        if not 0 <= pct <= 100:
            raise ValueError("area answer is a percentage between 0 and 100")
        q = question or f"What percentage of the image is {subject}?"
        return {
            "image": image,
            "question": q,
            "type": "area",
            "target": subject,
            "answer": pct,
        }
    raise ValueError("type must be count, presence or area")


def append(out: Path, entry: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def show(path: Path) -> None:
    try:
        from PIL import Image

        Image.open(path).show()
    except Exception:
        print("(could not open an image viewer; open the file yourself)")


def interactive(img_dir: Path, out: Path) -> None:
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images in {img_dir}. Add some first.")
        return
    done = {json.loads(line)["image"] for line in out.read_text().splitlines()} if out.exists() else set()
    for p in images:
        print(f"\n=== {p.name} {'(already has labels)' if p.name in done else ''}")
        if input("Open and label this image? [Y/n/q] ").strip().lower() in ("n",):
            continue
        show(p)
        while True:
            t = input("type: [c]ount, [p]resence, [a]rea, [d]one, [q]uit > ").strip().lower()[:1]
            if t == "q":
                return
            if t in ("d", ""):
                break
            qtype = {"c": "count", "p": "presence", "a": "area"}.get(t)
            if not qtype:
                continue
            hint = {
                "count": "object class (e.g. ship, plane, storage tank)",
                "presence": "object class",
                "area": f"one of {LANDCOVER}",
            }[qtype]
            subject = input(f"  {hint}: ").strip().lower()
            answer = input(
                {
                    "count": "  true count: ",
                    "presence": "  present? (yes/no): ",
                    "area": "  percent of image (0-100): ",
                }[qtype]
            ).strip()
            try:
                entry = build_entry(p.name, qtype, subject, answer)
            except ValueError as e:
                print("  !", e)
                continue
            append(out, entry)
            print("  saved:", entry["question"], "->", entry["answer"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--add", nargs=4, metavar=("IMAGE", "TYPE", "SUBJECT", "ANSWER"))
    a = ap.parse_args()
    out = a.out or a.dir / "qa.jsonl"
    if a.add:
        image, qtype, subject, answer = a.add
        if not (a.dir / image).exists():
            print(f"warning: {a.dir / image} does not exist yet", file=sys.stderr)
        entry = build_entry(image, qtype, subject, answer)
        append(out, entry)
        print("saved:", entry)
        return 0
    interactive(a.dir, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
