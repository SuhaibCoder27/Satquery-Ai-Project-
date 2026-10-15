"""Generate the five Kaggle/Colab training notebooks into ./notebooks.

Run:  python scripts/make_notebooks.py

The U-Net definitions (04, 05) and the Otsu / Lee code (05) are read from backend/app so the notebooks
train exactly the architecture the app loads. Training is NOT run locally.
"""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
NETS_SRC = (ROOT / "backend/app/tools/nets.py").read_text(encoding="utf-8")
ANALYSIS_SRC = (ROOT / "backend/app/geo/analysis.py").read_text(encoding="utf-8")


NETS_CELL = (
    "# --- architecture: identical to backend/app/tools/nets.py ---\n"
    + NETS_SRC.split('"""', 2)[2].replace("from __future__ import annotations\n", "").strip()
)
OTSU_HEAD = (
    "# --- baseline code identical to backend/app/geo/analysis.py ---\n"
    "import numpy as np\nfrom scipy import ndimage\n\n\n"
)


def func_source(src: str, *names: str) -> str:
    tree = ast.parse(src)
    lines = src.splitlines()
    parts = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            parts.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    return "\n\n\n".join(parts)


def cell(kind: str, src: str) -> dict:
    src = textwrap.dedent(src).strip("\n")
    base = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def md(src: str) -> dict:
    return cell("markdown", src)


def code(src: str) -> dict:
    return cell("code", src)


def write_nb(name: str, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(nb, indent=1), encoding="utf-8")


def preamble(name: str, extra_md: str = "") -> list[dict]:
    return [
        code(f'''
            # --- common setup: works on Kaggle and Colab ---
            import json, os, shutil, sys, time, zipfile
            from pathlib import Path

            NAME = "{name}"
            ON_KAGGLE = Path("/kaggle/working").exists()
            WORK = Path("/kaggle/working") if ON_KAGGLE else Path("/content")
            # Checkpoints live here. On Colab, mount Drive and point CKPT_ROOT into it so they survive a disconnect:
            #   from google.colab import drive; drive.mount("/content/drive"); CKPT_ROOT = Path("/content/drive/MyDrive/satquery_ckpt")
            CKPT_ROOT = WORK / "checkpoints"
            CKPT = CKPT_ROOT / NAME
            CKPT.mkdir(parents=True, exist_ok=True)
            EXPORT = WORK / "export"          # mirrors the repository layout: models/... and evaluation/results/...
            print("work dir:", WORK, "| checkpoints:", CKPT)
            import torch
            DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
            print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "(enable a GPU in the notebook settings!)")
            '''),
    ]


def export_cell(model_rel: str, metrics_name: str, zip_name: str, note: str) -> dict:
    return code(f'''
        # --- export: zip trained weights + metrics, laid out like the repository ---
        zip_path = WORK / "{zip_name}"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in (EXPORT / "{model_rel}").rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(EXPORT))
            m = EXPORT / "evaluation" / "results" / "{metrics_name}"
            z.write(m, m.relative_to(EXPORT))
        print("Created", zip_path, round(zip_path.stat().st_size / 1e6, 1), "MB")
        print("{note}")
        ''')


# ----------------------------------------------------------------------------------------------
# 01 YOLO11-OBB on DOTAv1
# ----------------------------------------------------------------------------------------------
def nb01() -> None:
    cells = [
        md("""
            # 01 - YOLO11-OBB on DOTAv1 (SatQuery AI)
            Fine-tunes Ultralytics **YOLO11-OBB** on **DOTAv1** (oriented boxes: planes, ships, storage tanks, vehicles, ...).
            Checkpoints are written **every epoch**; if the session stops, run all cells again and training **resumes**.

            *Runtime:* a GPU is required (Kaggle T4 / Colab T4). Set `EPOCHS` to what fits your quota. DOTAv1 is large (~2 GB download).
            Output: `yolo11_obb_dota.zip` -> unzip at the repository root (creates `models/yolo11_obb_dota/best.pt`).
            """),
        *preamble("yolo11_obb_dota"),
        code("!pip -q install -U ultralytics"),
        code("""
            # --- configuration ---
            BASE_WEIGHTS = "yolo11n-obb.pt"   # use yolo11s-obb.pt for the gpu profile of the app
            EPOCHS = 30
            BATCH = 8
            IMGSZ = 1024
            """),
        code("""
            # --- dataset: Ultralytics downloads DOTAv1 automatically (DOTAv1.yaml) on first use ---
            from ultralytics.utils import SETTINGS
            SETTINGS.update(datasets_dir=str(WORK / "datasets"))
            print(SETTINGS["datasets_dir"])
            """),
        code("""
            # --- train (resumes automatically from the last epoch checkpoint) ---
            from ultralytics import YOLO

            RUN = CKPT / "dota"
            last = RUN / "weights" / "last.pt"
            if last.exists():
                print("Resuming from", last)
                model = YOLO(str(last))
                model.train(resume=True)
            else:
                model = YOLO(BASE_WEIGHTS)
                model.train(
                    data="DOTAv1.yaml", epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
                    project=str(CKPT), name="dota", exist_ok=True, save_period=1, workers=2, patience=EPOCHS,
                )
            """),
        code("""
            # --- evaluate best.pt on the validation split and write the metrics JSON ---
            best_path = RUN / "weights" / "best.pt"
            best = YOLO(str(best_path))
            m = best.val(data="DOTAv1.yaml", imgsz=IMGSZ, split="val")
            box = getattr(m, "box", m)
            names = best.names
            ap50 = getattr(box, "ap50", [])
            metrics = {
                "model": BASE_WEIGHTS,
                "dataset": "DOTAv1 (val split)",
                "epochs_requested": EPOCHS,
                "imgsz": IMGSZ,
                "map50": float(box.map50),
                "map50_95": float(box.map),
                "per_class_ap50": {names[int(i)]: float(v) for i, v in zip(getattr(box, "ap_class_index", range(len(ap50))), ap50)},
            }
            out_dir = EXPORT / "evaluation" / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "training_yolo11_obb_dota.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps(metrics, indent=2))
            """),
        code("""
            # --- copy weights into the export folder ---
            dest = EXPORT / "models" / "yolo11_obb_dota"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(best_path, dest / "best.pt")
            """),
        export_cell(
            "models/yolo11_obb_dota",
            "training_yolo11_obb_dota.json",
            "yolo11_obb_dota.zip",
            "Download the zip from the Output panel (Kaggle) or Files panel (Colab) and unzip it at the repo root.",
        ),
    ]
    write_nb("01_yolo11_obb_dota.ipynb", cells)


# ----------------------------------------------------------------------------------------------
# 02 Florence-2 LoRA on RSICD + RSVQA-LR
# ----------------------------------------------------------------------------------------------
def nb02() -> None:
    cells = [
        md("""
            # 02 - Florence-2 LoRA on RSICD captions + RSVQA-LR (SatQuery AI)
            LoRA fine-tune of **Florence-2-base** for (a) remote-sensing captions (RSICD) and (b) visual question answering (RSVQA-LR).

            Prompt formats (must match the app, `backend/app/tools/florence.py`):
            * captions: `<CAPTION>`, `<DETAILED_CAPTION>` or `<MORE_DETAILED_CAPTION>` -> the RSICD caption
            * VQA: the **plain question text** -> the answer

            Metrics: **BLEU-4** and **CIDEr** on RSICD test, **VQA accuracy per question type** on RSVQA-LR test.
            Checkpoints (LoRA adapter + optimizer) are saved every epoch and training resumes automatically.

            **Datasets**
            * RSICD: official repo <https://github.com/201528014227051/RSICD_optimal> (images + `dataset_rsicd.json` on Google Drive; open the README and copy the Drive link into `RSICD_GDRIVE_URL`).
            * RSVQA-LR: Zenodo record **6344334**, downloaded with `zenodo_get`.
            """),
        *preamble("florence2_lora"),
        code("!pip -q install -U transformers peft accelerate einops timm gdown zenodo_get pycocoevalcap"),
        code("""
            import transformers
            print("transformers", transformers.__version__)
            # The app loads the NATIVE transformers Florence-2 port; train with the same architecture so the adapter matches.
            from transformers import AutoProcessor, Florence2ForConditionalGeneration
            """),
        code("""
            # --- configuration ---
            MODEL_ID = "florence-community/Florence-2-base"   # same as the app's default (SATQUERY_FLORENCE_MODEL)
            EPOCHS = 3
            BATCH = 4
            LR = 5e-5
            MAX_TRAIN_CAPTION = 6000      # subsample to fit the free GPU quota; set None to use everything
            MAX_TRAIN_VQA = 12000
            RSICD_GDRIVE_URL = ""         # <-- paste the Google Drive link from the RSICD_optimal README
            LORA_R, LORA_ALPHA = 16, 32
            DATA = WORK / "data"
            DATA.mkdir(exist_ok=True)
            """),
        code("""
            # --- download RSICD (official repo / Google Drive) ---
            import subprocess
            RSICD_DIR = DATA / "rsicd"
            if not RSICD_DIR.exists():
                assert RSICD_GDRIVE_URL, "Paste the RSICD Google Drive link (from the official repo README) into RSICD_GDRIVE_URL"
                RSICD_DIR.mkdir()
                subprocess.run(["gdown", "--fuzzy", RSICD_GDRIVE_URL, "-O", str(RSICD_DIR / "rsicd_download")], check=True)
            print(list(RSICD_DIR.iterdir())[:10])
            """),
        code("""
            # --- unpack RSICD if it came as an archive, then locate the caption json and image folder ---
            import tarfile
            dl = RSICD_DIR / "rsicd_download"
            if dl.exists():
                if zipfile.is_zipfile(dl):
                    zipfile.ZipFile(dl).extractall(RSICD_DIR)
                elif tarfile.is_tarfile(dl):
                    tarfile.open(dl).extractall(RSICD_DIR)
                dl.unlink()
            cap_json = next(RSICD_DIR.rglob("dataset_rsicd.json"))
            img_dir = next(p for p in RSICD_DIR.rglob("*") if p.is_dir() and any(p.glob("*.jpg")))
            print(cap_json, img_dir)
            """),
        code("""
            # --- RSVQA-LR from Zenodo record 6344334 ---
            RSVQA_DIR = DATA / "rsvqa_lr"
            if not RSVQA_DIR.exists():
                RSVQA_DIR.mkdir()
                subprocess.run(["zenodo_get", "6344334"], cwd=RSVQA_DIR, check=True)
                for z in RSVQA_DIR.glob("*.zip"):
                    zipfile.ZipFile(z).extractall(RSVQA_DIR)
            print(sorted(p.name for p in RSVQA_DIR.rglob("*.json")))
            """),
        code("""
            # --- build sample lists ---
            import random
            from PIL import Image
            random.seed(0)

            # RSICD: Karpathy-style json {"images": [{"filename", "split", "sentences": [{"raw"}]}]}
            rsicd = json.load(open(cap_json))["images"]
            CAP_PROMPTS = ["<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"]
            def caption_samples(split):
                out = []
                for im in rsicd:
                    if im["split"] != split:
                        continue
                    for s in im["sentences"]:
                        out.append({"image": str(img_dir / im["filename"]), "prompt": random.choice(CAP_PROMPTS), "target": s["raw"].strip()})
                return out
            cap_train, cap_test = caption_samples("train"), caption_samples("test")

            # RSVQA-LR: questions / answers / images json per split; image id -> Images_LR/<id>.tif
            def find(name):
                return next(RSVQA_DIR.rglob(name))
            def vqa_samples(split):
                qs = json.load(open(find(f"LR_split_{split}_questions.json")))["questions"]
                ans = {a["id"]: a["answer"] for a in json.load(open(find(f"LR_split_{split}_answers.json")))["answers"]}
                img_root = next(p for p in RSVQA_DIR.rglob("Images_LR") if p.is_dir())
                out = []
                for q in qs:
                    if not q.get("active", True) or not q["answers_ids"]:
                        continue
                    out.append({"image": str(img_root / f"{q['img_id']}.tif"), "prompt": q["question"], "target": str(ans[q["answers_ids"][0]]),
                                "qtype": q["type"]})
                return out
            vqa_train, vqa_test = vqa_samples("train"), vqa_samples("test")
            if MAX_TRAIN_CAPTION: cap_train = random.sample(cap_train, min(MAX_TRAIN_CAPTION, len(cap_train)))
            if MAX_TRAIN_VQA: vqa_train = random.sample(vqa_train, min(MAX_TRAIN_VQA, len(vqa_train)))
            train = cap_train + vqa_train
            random.shuffle(train)
            print(len(cap_train), len(vqa_train), len(cap_test), len(vqa_test))
            """),
        code("""
            # --- model + LoRA ---
            from peft import LoraConfig, PeftModel, get_peft_model
            processor = AutoProcessor.from_pretrained(MODEL_ID)
            model = Florence2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float32 if DEVICE == "cpu" else torch.bfloat16)
            # find the language-model projection names (adjust the regex below if this prints nothing useful)
            print(sorted({n.split(".")[-1] for n, _ in model.named_modules() if "proj" in n or n.endswith(("fc1", "fc2"))})[:30])
            lcfg = LoraConfig(
                r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
                target_modules=r".*language_model.*\\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)",
            )
            model = get_peft_model(model, lcfg).to(DEVICE)
            model.print_trainable_parameters()
            """),
        code("""
            # --- data loader ---
            from torch.utils.data import DataLoader, Dataset

            def load_rgb(path):
                im = Image.open(path)
                if im.mode != "RGB":
                    im = im.convert("RGB")
                return im

            class DS(Dataset):
                def __init__(self, items): self.items = items
                def __len__(self): return len(self.items)
                def __getitem__(self, i): return self.items[i]

            def collate(batch):
                imgs = [load_rgb(b["image"]) for b in batch]
                enc = processor(text=[b["prompt"] for b in batch], images=imgs, return_tensors="pt", padding=True)
                lab = processor.tokenizer([b["target"] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=64).input_ids
                lab[lab == processor.tokenizer.pad_token_id] = -100
                enc["labels"] = lab
                return enc

            loader = DataLoader(DS(train), batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=2)
            """),
        code("""
            # --- train with a checkpoint every epoch (adapter + optimizer + epoch) ---
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
            state_f = CKPT / "state.pt"
            start_epoch = 0
            if state_f.exists():
                st = torch.load(state_f, map_location="cpu")
                from peft import set_peft_model_state_dict
                from safetensors.torch import load_file
                set_peft_model_state_dict(model, load_file(str(CKPT / "adapter" / "adapter_model.safetensors")))
                opt.load_state_dict(st["opt"])
                start_epoch = st["epoch"] + 1
                print("Resuming at epoch", start_epoch)

            model.train()
            for epoch in range(start_epoch, EPOCHS):
                t0, total = time.time(), 0.0
                for step, batch in enumerate(loader):
                    batch = {k: v.to(DEVICE) for k, v in batch.items()}
                    if "pixel_values" in batch and DEVICE == "cuda":
                        batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
                    loss = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); opt.zero_grad()
                    total += loss.item()
                    if step % 100 == 0:
                        print(f"epoch {epoch} step {step}/{len(loader)} loss {loss.item():.4f}")
                model.save_pretrained(CKPT / "adapter")
                torch.save({"opt": opt.state_dict(), "epoch": epoch}, state_f)
                print(f"epoch {epoch} mean loss {total / len(loader):.4f} ({time.time() - t0:.0f}s) - checkpoint saved")
            """),
        code("""
            # --- evaluation: BLEU-4 / CIDEr on RSICD test, VQA accuracy per question type on RSVQA-LR test ---
            from collections import defaultdict
            from pycocoevalcap.bleu.bleu import Bleu
            from pycocoevalcap.cider.cider import Cider
            model.eval()

            @torch.no_grad()
            def generate(prompts, paths, max_new_tokens):
                imgs = [load_rgb(p) for p in paths]
                enc = processor(text=prompts, images=imgs, return_tensors="pt", padding=True).to(DEVICE)
                if DEVICE == "cuda":
                    enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
                ids = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=3, do_sample=False)
                outs = processor.batch_decode(ids, skip_special_tokens=True)
                return [o.strip() for o in outs]

            tok = lambda s: " ".join(s.lower().replace(",", " ").replace(".", " ").split())
            # group references per image
            refs, hyps = defaultdict(list), {}
            for it in cap_test:
                refs[it["image"]].append(tok(it["target"]))
            test_imgs = list(refs)[:500]
            for i in range(0, len(test_imgs), 8):
                chunk = test_imgs[i:i + 8]
                for p, h in zip(chunk, generate(["<CAPTION>"] * len(chunk), chunk, 40)):
                    hyps[p] = [tok(h)]
            gts = {p: refs[p] for p in test_imgs}
            bleu, _ = Bleu(4).compute_score(gts, hyps, verbose=0)
            cider, _ = Cider().compute_score(gts, hyps)

            by_type = defaultdict(lambda: [0, 0])
            for i in range(0, min(len(vqa_test), 2000), 8):
                chunk = vqa_test[i:i + 8]
                preds = generate([c["prompt"] for c in chunk], [c["image"] for c in chunk], 10)
                for c, p in zip(chunk, preds):
                    by_type[c["qtype"]][1] += 1
                    by_type[c["qtype"]][0] += int(p.strip().lower() == c["target"].strip().lower())
            metrics = {
                "model": MODEL_ID + " + LoRA",
                "captioning_dataset": "RSICD (test, first 500 images)",
                "bleu4": float(bleu[3]),
                "cider": float(cider),
                "vqa_dataset": "RSVQA-LR (test, first 2000 questions)",
                "vqa_accuracy_by_type": {t: {"accuracy": c / max(n, 1), "n": n} for t, (c, n) in by_type.items()},
                "vqa_accuracy_overall": sum(c for c, _ in by_type.values()) / max(sum(n for _, n in by_type.values()), 1),
            }
            out_dir = EXPORT / "evaluation" / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "training_florence2_lora.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps(metrics, indent=2))
            """),
        code("""
            # --- export the LoRA adapter (adapter_config.json + adapter_model.safetensors) ---
            dest = EXPORT / "models" / "florence2_lora"
            dest.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(dest)
            print(sorted(p.name for p in dest.iterdir()))
            """),
        export_cell(
            "models/florence2_lora",
            "training_florence2_lora.json",
            "florence2_lora.zip",
            "Unzip at the repo root: the app detects models/florence2_lora/adapter_config.json automatically.",
        ),
    ]
    write_nb("02_florence2_lora_rsvqa_rsicd.ipynb", cells)


# ----------------------------------------------------------------------------------------------
# 03 SegFormer on LoveDA
# ----------------------------------------------------------------------------------------------
def nb03() -> None:
    cells = [
        md("""
            # 03 - SegFormer on LoveDA (SatQuery AI)
            Fine-tunes **SegFormer-B0 or B2** (MiT encoder from `nvidia/mit-b0` / `nvidia/mit-b2`) on **LoveDA** via TorchGeo
            (`LoveDA(download=True)`). Classes (ids 0-6): background, building, road, water, barren, forest, agriculture - the same order as the app
            (`backend/app/tools/vocab.py`). Metric: **mIoU** on the validation split. Checkpoints every epoch, automatic resume.
            Output: `segformer_loveda.zip` -> unzip at the repo root (creates `models/segformer_loveda/`).
            """),
        *preamble("segformer_loveda"),
        code("!pip -q install -U torchgeo transformers accelerate"),
        code("""
            # --- configuration ---
            ENCODER = "nvidia/mit-b0"          # or "nvidia/mit-b2" (better, slower). The app runs both.
            EPOCHS = 12
            BATCH = 8
            LR = 6e-5
            CROP = 512                          # matches the 512-px tiles the app feeds the model
            CLASSES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
            DATA = WORK / "data" / "loveda"
            """),
        code("""
            # --- dataset (TorchGeo downloads LoveDA) ---
            from torchgeo.datasets import LoveDA
            train_ds = LoveDA(root=str(DATA), split="train", scene=["urban", "rural"], download=True)
            val_ds = LoveDA(root=str(DATA), split="val", scene=["urban", "rural"], download=True)
            s = train_ds[0]
            print({k: (v.shape, v.dtype) for k, v in s.items() if hasattr(v, "shape")}, "mask values:", s["mask"].unique().tolist())
            """),
        code("""
            # --- wrap: random crops, ImageNet normalisation, mask remap (LoveDA raw 0 = no-data, 1..7 -> class ids 0..6) ---
            import numpy as np, random
            from torch.utils.data import DataLoader, Dataset
            MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

            class Wrap(Dataset):
                def __init__(self, ds, train): self.ds, self.train = ds, train
                def __len__(self): return len(self.ds)
                def __getitem__(self, i):
                    s = self.ds[i]
                    img = s["image"].float()
                    if img.max() > 1.5: img = img / 255.0
                    mask = s["mask"].long().squeeze()
                    mask = mask - 1                    # 1..7 -> 0..6, no-data 0 -> -1
                    mask[mask < 0] = 255               # ignore index
                    _, H, W = img.shape
                    if self.train:
                        y, x = random.randint(0, H - CROP), random.randint(0, W - CROP)
                        img, mask = img[:, y:y + CROP, x:x + CROP], mask[y:y + CROP, x:x + CROP]
                        if random.random() < 0.5: img, mask = img.flip(-1), mask.flip(-1)
                        if random.random() < 0.5: img, mask = img.flip(-2), mask.flip(-2)
                    return (img - MEAN) / STD, mask

            tl = DataLoader(Wrap(train_ds, True), batch_size=BATCH, shuffle=True, num_workers=2, drop_last=True)
            vl = DataLoader(Wrap(val_ds, False), batch_size=2, num_workers=2)
            """),
        code("""
            # --- model ---
            from transformers import SegformerForSemanticSegmentation
            model = SegformerForSemanticSegmentation.from_pretrained(
                ENCODER, num_labels=len(CLASSES), id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)},
            ).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            state_f = CKPT / "state.pt"
            start = 0
            if state_f.exists():
                st = torch.load(state_f, map_location="cpu")
                model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
                start = st["epoch"] + 1
                print("Resuming at epoch", start)
            """),
        code("""
            # --- evaluation helper: mIoU from a confusion matrix ---
            @torch.no_grad()
            def evaluate():
                model.eval()
                conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
                for x, y in vl:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    logits = model(pixel_values=x).logits
                    logits = torch.nn.functional.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                    p = logits.argmax(1)
                    ok = y != 255
                    idx = y[ok] * len(CLASSES) + p[ok]
                    conf += torch.bincount(idx, minlength=len(CLASSES) ** 2).view(len(CLASSES), len(CLASSES)).cpu()
                tp = conf.diag().float()
                iou = tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)
                return iou, float(iou.mean())
            """),
        code("""
            # --- train; checkpoint every epoch ---
            for epoch in range(start, EPOCHS):
                model.train(); t0, tot = time.time(), 0.0
                for step, (x, y) in enumerate(tl):
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    logits = model(pixel_values=x).logits
                    logits = torch.nn.functional.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                    loss = torch.nn.functional.cross_entropy(logits, y, ignore_index=255)
                    loss.backward(); opt.step(); opt.zero_grad()
                    tot += loss.item()
                    if step % 50 == 0: print(f"epoch {epoch} step {step}/{len(tl)} loss {loss.item():.4f}")
                sched.step()
                iou, miou = evaluate()
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch}, state_f)
                print(f"epoch {epoch} loss {tot / len(tl):.4f} val mIoU {miou:.4f} ({time.time() - t0:.0f}s) - checkpoint saved")
            """),
        code("""
            # --- final evaluation + metrics JSON ---
            iou, miou = evaluate()
            metrics = {
                "model": ENCODER + " (SegFormer)",
                "dataset": "LoveDA (val, urban+rural)",
                "epochs": EPOCHS,
                "miou": miou,
                "iou_by_class": {c: float(v) for c, v in zip(CLASSES, iou)},
            }
            out_dir = EXPORT / "evaluation" / "results"; out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "training_segformer_loveda.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps(metrics, indent=2))
            """),
        code("""
            # --- export in Hugging Face format (config.json with id2label + weights) ---
            from transformers import SegformerImageProcessor
            dest = EXPORT / "models" / "segformer_loveda"; dest.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(dest)
            SegformerImageProcessor(do_reduce_labels=False).save_pretrained(dest)
            print(sorted(p.name for p in dest.iterdir()))
            """),
        export_cell(
            "models/segformer_loveda",
            "training_segformer_loveda.json",
            "segformer_loveda.zip",
            "Unzip at the repo root: the app detects models/segformer_loveda/config.json automatically.",
        ),
    ]
    write_nb("03_segformer_loveda.ipynb", cells)


# ----------------------------------------------------------------------------------------------
# 04 Change detection on LEVIR-CD
# ----------------------------------------------------------------------------------------------
def nb04() -> None:
    cells = [
        md("""
            # 04 - Siamese U-Net change detection on LEVIR-CD (SatQuery AI)
            Trains the small **Siamese U-Net** defined in `backend/app/tools/nets.py` (the exact source is embedded below, so the exported
            `model.pt` loads in the app unchanged) on **LEVIR-CD** via TorchGeo (`LEVIRCD(download=True)`).
            Metrics: **F1** and **IoU** of the change class on the test split. Checkpoint every epoch, automatic resume.
            Output: `change_levircd.zip` -> unzip at the repo root (creates `models/change_levircd/model.pt`).
            """),
        *preamble("change_levircd"),
        code("!pip -q install -U torchgeo"),
        code(NETS_CELL),
        code("""
            # --- configuration ---
            EPOCHS = 30
            BATCH = 16
            LR = 1e-3
            CROP = 256
            BASE = 16
            DATA = WORK / "data" / "levircd"
            """),
        code("""
            # --- dataset ---
            from torchgeo.datasets import LEVIRCD
            train_ds = LEVIRCD(root=str(DATA), split="train", download=True)
            val_ds = LEVIRCD(root=str(DATA), split="val", download=True)
            test_ds = LEVIRCD(root=str(DATA), split="test", download=True)
            s = train_ds[0]
            print({k: (tuple(v.shape), v.dtype) for k, v in s.items() if hasattr(v, "shape")})
            """),
        code("""
            # --- wrap: returns (before, after) as 0..255 floats and a binary change mask ---
            import random
            from torch.utils.data import DataLoader, Dataset

            def split_pair(img):
                # TorchGeo stacks the two dates: (2, 3, H, W) or (6, H, W)
                if img.ndim == 4: return img[0], img[1]
                return img[:3], img[3:]

            class Wrap(Dataset):
                def __init__(self, ds, train): self.ds, self.train = ds, train
                def __len__(self): return len(self.ds)
                def __getitem__(self, i):
                    s = self.ds[i]
                    a, b = split_pair(s["image"].float())
                    if a.max() <= 1.5: a, b = a * 255, b * 255
                    m = s["mask"].float().squeeze()
                    m = (m > 0).float()
                    _, H, W = a.shape
                    if self.train:
                        y, x = random.randint(0, H - CROP), random.randint(0, W - CROP)
                        a, b, m = a[:, y:y + CROP, x:x + CROP], b[:, y:y + CROP, x:x + CROP], m[y:y + CROP, x:x + CROP]
                        if random.random() < 0.5: a, b, m = a.flip(-1), b.flip(-1), m.flip(-1)
                        if random.random() < 0.5: a, b, m = a.flip(-2), b.flip(-2), m.flip(-2)
                        if random.random() < 0.5: a, b = b, a      # change is symmetric for this task
                    return a, b, m

            tl = DataLoader(Wrap(train_ds, True), batch_size=BATCH, shuffle=True, num_workers=2, drop_last=True)
            vl = DataLoader(Wrap(val_ds, False), batch_size=2, num_workers=2)
            tel = DataLoader(Wrap(test_ds, False), batch_size=2, num_workers=2)
            """),
        code("""
            # --- model, loss (BCE + Dice), resume ---
            model = SiameseUNet(3, 1, BASE).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
            state_f = CKPT / "state.pt"; start = 0
            if state_f.exists():
                st = torch.load(state_f, map_location="cpu")
                model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
                start = st["epoch"] + 1; print("Resuming at epoch", start)

            def loss_fn(logit, y):
                bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
                p = torch.sigmoid(logit)
                dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
                return bce + dice

            def pad8(x):
                h, w = x.shape[-2:]
                return torch.nn.functional.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode="reflect"), h, w

            @torch.no_grad()
            def evaluate(loader):
                model.eval(); tp = fp = fn = 0
                for a, b, m in loader:
                    a, b, m = a.to(DEVICE), b.to(DEVICE), m.to(DEVICE)
                    (a8, h, w), (b8, _, _) = pad8(a), pad8(b)
                    p = torch.sigmoid(model(normalize_rgb(a8), normalize_rgb(b8)))[:, 0, :h, :w] > 0.5
                    t = m > 0.5
                    tp += int((p & t).sum()); fp += int((p & ~t).sum()); fn += int((~p & t).sum())
                f1 = 2 * tp / max(2 * tp + fp + fn, 1); iou = tp / max(tp + fp + fn, 1)
                return f1, iou
            """),
        code("""
            # --- train; checkpoint every epoch ---
            for epoch in range(start, EPOCHS):
                model.train(); t0, tot = time.time(), 0.0
                for step, (a, b, m) in enumerate(tl):
                    a, b, m = a.to(DEVICE), b.to(DEVICE), m.to(DEVICE)
                    with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
                        logit = model(normalize_rgb(a), normalize_rgb(b))[:, 0]
                    loss = loss_fn(logit.float(), m)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad()
                    tot += loss.item()
                    if step % 50 == 0: print(f"epoch {epoch} step {step}/{len(tl)} loss {loss.item():.4f}")
                sched.step()
                f1, iou = evaluate(vl)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch}, state_f)
                print(f"epoch {epoch} loss {tot / len(tl):.4f} val F1 {f1:.4f} IoU {iou:.4f} ({time.time() - t0:.0f}s) - checkpoint saved")
            """),
        code("""
            # --- test metrics + export ---
            f1, iou = evaluate(tel)
            metrics = {"model": "Siamese U-Net (base=%d)" % BASE, "dataset": "LEVIR-CD (test)", "epochs": EPOCHS, "f1": f1, "iou": iou}
            out_dir = EXPORT / "evaluation" / "results"; out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "training_change_levircd.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps(metrics, indent=2))
            dest = EXPORT / "models" / "change_levircd"; dest.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "in_ch": 3, "base": BASE, "version": "levircd-" + time.strftime("%Y%m%d")}, dest / "model.pt")
            """),
        export_cell(
            "models/change_levircd",
            "training_change_levircd.json",
            "change_levircd.zip",
            "Unzip at the repo root: the app detects models/change_levircd/model.pt automatically.",
        ),
    ]
    write_nb("04_change_levircd.ipynb", cells)


# ----------------------------------------------------------------------------------------------
# 05 SAR flood on Sen1Floods11
# ----------------------------------------------------------------------------------------------
def nb05() -> None:
    otsu_src = func_source(ANALYSIS_SRC, "otsu_from_hist", "otsu", "lee_filter")
    cells = [
        md("""
            # 05 - SAR flood mapping on Sen1Floods11 (SatQuery AI)
            Trains a small **U-Net** (source embedded from `backend/app/tools/nets.py`) on the **hand-labelled Sentinel-1 chips** of
            **Sen1Floods11** (`gs://sen1floods11`), input = VV + VH in dB, output = water. Compares IoU against the app's
            **Lee filter + Otsu baseline** (same code embedded from `backend/app/geo/analysis.py`).
            Labels: -1 = no data (ignored), 0 = dry, 1 = water. Checkpoint every epoch, automatic resume.
            Output: `sar_flood_sen1floods11.zip` -> unzip at the repo root (creates `models/sar_flood_sen1floods11/model.pt`).
            """),
        *preamble("sar_flood_sen1floods11"),
        code("!pip -q install -U rasterio scipy"),
        code(NETS_CELL),
        code(OTSU_HEAD + otsu_src),
        code("""
            # --- configuration ---
            EPOCHS = 40
            BATCH = 8
            LR = 1e-3
            BASE = 16
            DATA = WORK / "data" / "sen1floods11"
            DATA.mkdir(parents=True, exist_ok=True)
            BUCKET = "gs://sen1floods11/v1.1"
            """),
        code("""
            # --- download the hand-labelled S1 chips, labels and split lists (public bucket) ---
            !pip -q install gsutil
            for sub in ["data/flood_events/HandLabeled/S1Hand", "data/flood_events/HandLabeled/LabelHand", "splits/flood_handlabeled"]:
                (DATA / sub).mkdir(parents=True, exist_ok=True)
                !gsutil -m -q rsync -r {BUCKET}/{sub} {DATA}/{sub}
            print(sorted(p.name for p in (DATA / "splits/flood_handlabeled").iterdir()))
            """),
        code("""
            # --- split csvs list "<S1 file>,<label file>" per line ---
            import csv, random
            import rasterio
            from torch.utils.data import DataLoader, Dataset
            S1 = DATA / "data/flood_events/HandLabeled/S1Hand"
            LB = DATA / "data/flood_events/HandLabeled/LabelHand"

            def read_split(name):
                rows = list(csv.reader(open(DATA / "splits/flood_handlabeled" / f"flood_{name}_data.csv")))
                return [(S1 / r[0], LB / r[1]) for r in rows if r]
            splits = {n: read_split(n) for n in ("train", "valid", "test")}
            print({k: len(v) for k, v in splits.items()})

            class Chips(Dataset):
                def __init__(self, items, train): self.items, self.train = items, train
                def __len__(self): return len(self.items)
                def __getitem__(self, i):
                    s1, lb = self.items[i]
                    with rasterio.open(s1) as f: x = f.read().astype("float32")        # (2, 512, 512) dB, VV then VH
                    with rasterio.open(lb) as f: y = f.read(1).astype("float32")       # -1 / 0 / 1
                    x = np.nan_to_num(x, nan=-30.0)
                    if self.train:
                        if random.random() < 0.5: x, y = x[:, :, ::-1], y[:, ::-1]
                        if random.random() < 0.5: x, y = x[:, ::-1, :], y[::-1, :]
                    return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())

            tl = DataLoader(Chips(splits["train"], True), batch_size=BATCH, shuffle=True, num_workers=2, drop_last=True)
            vl = DataLoader(Chips(splits["valid"], False), batch_size=4, num_workers=2)
            tel = DataLoader(Chips(splits["test"], False), batch_size=4, num_workers=2)
            """),
        code("""
            # --- model, masked loss, resume ---
            model = UNet(2, 1, BASE).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            state_f = CKPT / "state.pt"; start = 0
            if state_f.exists():
                st = torch.load(state_f, map_location="cpu")
                model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
                start = st["epoch"] + 1; print("Resuming at epoch", start)

            def masked_loss(logit, y):
                valid = y >= 0
                t = (y > 0).float()
                bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, t, reduction="none")[valid].mean()
                p = torch.sigmoid(logit)[valid]; tt = t[valid]
                dice = 1 - (2 * (p * tt).sum() + 1) / (p.sum() + tt.sum() + 1)
                return bce + dice

            @torch.no_grad()
            def evaluate(loader):
                model.eval(); tp = fp = fn = 0
                for x, y in loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    p = torch.sigmoid(model(normalize_sar(x)))[:, 0] > 0.5
                    v, t = y >= 0, y > 0
                    tp += int((p & t & v).sum()); fp += int((p & ~t & v).sum()); fn += int((~p & t & v).sum())
                return tp / max(tp + fp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)   # IoU, F1
            """),
        code("""
            # --- train; checkpoint every epoch ---
            for epoch in range(start, EPOCHS):
                model.train(); t0, tot = time.time(), 0.0
                for step, (x, y) in enumerate(tl):
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    loss = masked_loss(model(normalize_sar(x))[:, 0], y)
                    loss.backward(); opt.step(); opt.zero_grad(); tot += loss.item()
                sched.step()
                iou, f1 = evaluate(vl)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch}, state_f)
                print(f"epoch {epoch} loss {tot / len(tl):.4f} val IoU {iou:.4f} F1 {f1:.4f} ({time.time() - t0:.0f}s) - checkpoint saved")
            """),
        code("""
            # --- baseline on the same test chips: Lee filter + Otsu on VV (what the app does without the model) ---
            def baseline_scores(items):
                tp = fp = fn = 0
                for s1, lb in items:
                    with rasterio.open(s1) as f: vv = np.nan_to_num(f.read(1).astype("float32"), nan=-30.0)
                    with rasterio.open(lb) as f: y = f.read(1)
                    lin = np.power(10.0, vv / 10.0)
                    db = 10 * np.log10(np.maximum(lee_filter(lin), 1e-8))
                    edges = np.arange(-40.0, 10.25, 0.25)
                    hist = np.histogram(db[db > -40], bins=edges)[0]
                    thr = float(np.clip(otsu_from_hist(hist, edges), -26.0, -10.0))
                    p = ndimage.binary_opening(db < thr, structure=np.ones((3, 3), dtype=bool))
                    v, t = y >= 0, y > 0
                    tp += int((p & t & v).sum()); fp += int((p & ~t & v).sum()); fn += int((~p & t & v).sum())
                return tp / max(tp + fp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)

            u_iou, u_f1 = evaluate(tel)
            b_iou, b_f1 = baseline_scores(splits["test"])
            metrics = {
                "dataset": "Sen1Floods11 hand-labelled (test split)",
                "epochs": EPOCHS,
                "systems": {
                    "unet": {"iou": u_iou, "f1": u_f1},
                    "lee_otsu_baseline": {"iou": b_iou, "f1": b_f1},
                },
            }
            out_dir = EXPORT / "evaluation" / "results"; out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "training_sar_flood_sen1floods11.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps(metrics, indent=2))
            dest = EXPORT / "models" / "sar_flood_sen1floods11"; dest.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "in_ch": 2, "base": BASE, "version": "sen1floods11-" + time.strftime("%Y%m%d")}, dest / "model.pt")
            """),
        export_cell(
            "models/sar_flood_sen1floods11",
            "training_sar_flood_sen1floods11.json",
            "sar_flood_sen1floods11.zip",
            "Unzip at the repo root: the app detects models/sar_flood_sen1floods11/model.pt automatically.",
        ),
    ]
    write_nb("05_sar_flood_sen1floods11.ipynb", cells)


if __name__ == "__main__":
    for fn in (nb01, nb02, nb03, nb04, nb05):
        fn()
    print("notebooks written to", OUT)
