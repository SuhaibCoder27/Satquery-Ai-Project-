"""describe_scene and answer_visual_question, both on Florence-2 (optionally with LoRA from notebook 02).

Prompt formats (kept identical in the training notebook):
  caption   : "<MORE_DETAILED_CAPTION>" | "<DETAILED_CAPTION>" | "<CAPTION>"
  grounding : "<CAPTION_TO_PHRASE_GROUNDING>" + phrase
  VQA       : the plain question text (Florence-2-base has no VQA task token)
"""

from __future__ import annotations

import re
import threading
from typing import Any

import numpy as np

from app.config import get_settings
from app.core.device import resolved_profile, torch_device
from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager
from app.geo import overlays
from app.geo.loader import ImageInfo, read_rgb
from app.geo.tiling import Detection
from app.geo.transform import detections_to_geojson
from app.tools._common import load_info, models_path, use_offline_hub_if_cached
from app.tools.base import LegendItem, Tool, ToolError, ToolResult

MODEL_KEY = "florence2"
MAX_INPUT_PX = 1024
_CAPTION_TASKS = {
    "brief": "<CAPTION>",
    "detailed": "<DETAILED_CAPTION>",
    "very_detailed": "<MORE_DETAILED_CAPTION>",
}


def _probe() -> tuple[bool, str]:
    return (models_path("florence2_lora") / "adapter_config.json").exists(), "models/florence2_lora/"


class FlorenceRunner:
    """Thin wrapper around a Florence-2 model + processor; serialises generation calls."""

    def __init__(self, model: Any, processor: Any, device: str, beams: int) -> None:
        self.model, self.processor, self.device, self.beams = model, processor, device, beams
        self._lock = threading.Lock()

    def generate(self, prompt: str, rgb: np.ndarray, max_new_tokens: int = 128) -> str:
        import torch
        from PIL import Image

        img = Image.fromarray(rgb)
        inputs = self.processor(text=prompt, images=img, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with self._lock, torch.inference_mode():
            ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, num_beams=self.beams, do_sample=False
            )  # fmt: skip
        return str(self.processor.batch_decode(ids, skip_special_tokens=False)[0])

    def parse(self, raw: str, task: str, size: tuple[int, int]) -> Any:
        return self.processor.post_process_generation(raw, task=task, image_size=size)[task]

    def text(self, raw: str) -> str:
        for tok in ("</s>", "<s>", "<pad>"):
            raw = raw.replace(tok, "")
        return re.sub(r"<loc_\d+>", "", raw).strip()


def _load() -> LoadedModel:
    import torch
    import transformers

    s = get_settings()
    dev = torch_device()
    dtype = torch.float16 if dev == "cuda" else torch.float32  # fp16 on CPU is extremely slow
    use_offline_hub_if_cached(s.florence_model)
    model: Any
    try:
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        pin: dict[str, Any] = (
            {"revision": s.florence_revision} if s.florence_revision else {}
        )  # optional, see verify_models
        proc = AutoProcessor.from_pretrained(s.florence_model, **pin)
        model = Florence2ForConditionalGeneration.from_pretrained(s.florence_model, dtype=dtype, **pin)
    except Exception:  # older transformers: original remote-code checkpoint
        from transformers import AutoModelForCausalLM, AutoProcessor

        mid = "microsoft/Florence-2-base"
        proc = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=dtype)
    finetuned = False
    lora = models_path("florence2_lora")
    if (lora / "adapter_config.json").exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora)).merge_and_unload()
        finetuned = True
    model.to(dev).eval()  # type: ignore[arg-type]
    runner = FlorenceRunner(model, proc, dev, beams=3 if resolved_profile() == "gpu" else 1)
    name = "Florence-2-base + LoRA (RSICD/RSVQA)" if finetuned else "Florence-2-base"
    return LoadedModel(runner, name, transformers.__version__, finetuned, dev)


def register_model() -> None:
    get_model_manager().register(ModelSpec(MODEL_KEY, "Vision-language (Florence-2)", "vlm", _load, _probe))


def _scene_rgb(info: ImageInfo) -> tuple[np.ndarray, float]:
    """Display RGB no larger than MAX_INPUT_PX and the scale factor (input px per source px)."""
    s = min(1.0, MAX_INPUT_PX / max(info.width, info.height))
    shape = (max(1, round(info.height * s)), max(1, round(info.width * s)))
    return read_rgb(info, out_shape=shape if s < 1 else None), s


class DescribeSceneTool(Tool):
    name = "describe_scene"
    description = (
        "Write a natural-language description (caption) of the whole scene: what the image shows, land use, "
        "surroundings. Use for 'describe / what is in this image / what kind of area is this'. "
        "Gives no counts or areas."
    )
    input_schema = {
        "type": "object",
        "properties": {"detail": {"type": "string", "enum": ["brief", "detailed", "very_detailed"]}},
    }
    model_key = MODEL_KEY

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        info = load_info(image_ref)
        detail = str(args.get("detail") or "very_detailed")
        task = _CAPTION_TASKS.get(detail)
        if task is None:
            raise ToolError(f"Unknown detail level '{detail}'. Use brief, detailed or very_detailed.")
        lm = get_model_manager().get(MODEL_KEY)
        rgb, _ = _scene_rgb(info)
        raw = lm.obj.generate(task, rgb, 160)
        caption = lm.obj.text(raw)
        limits = []
        if not lm.finetuned:
            limits.append(
                "Pretrained Florence-2 captions are generic and may use non-remote-sensing wording."
            )
        if info.kind != "rgb":
            limits.append(f"Caption is based on a contrast-stretched RGB rendering of a {info.kind} image.")
        return ToolResult(
            summary=caption, metrics={"caption": caption, "detail": detail, "input_size_px": list(rgb.shape[1::-1])},
            model_name=lm.name, model_version=lm.version, used_finetuned=lm.finetuned, limitations=limits,
        )  # fmt: skip


class VQATool(Tool):
    name = "answer_visual_question"
    description = (
        "Answer a free-form question about what is visible in the image (presence, colour, type, relations) with a "
        "vision-language model, optionally locating a phrase with a box (ground_phrase). Use ONLY when no specialist "
        "tool fits, never for exact counts or areas."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "the user's question"},
            "ground_phrase": {"type": "string", "description": "optional object phrase to locate with boxes"},
        },
        "required": ["question"],
    }
    model_key = MODEL_KEY

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        question = str(args.get("question", "")).strip()
        if not question:
            raise ToolError("A question is required.")
        info = load_info(image_ref)
        lm = get_model_manager().get(MODEL_KEY)
        runner: FlorenceRunner = lm.obj
        rgb, scale = _scene_rgb(info)
        answer = runner.text(runner.generate(question, rgb, 48))
        metrics: dict[str, Any] = {"question": question, "answer": answer}
        limits: list[str] = []
        summary = f"Vision-language model answer: {answer}"
        if not lm.finetuned:
            ctx = runner.text(runner.generate(_CAPTION_TASKS["detailed"], rgb, 120))
            metrics["scene_caption"] = ctx
            summary = f"Scene description (the model cannot answer questions reliably): {ctx}"
            limits.append(
                "Pretrained Florence-2 was not trained for question answering; treat the answer as unreliable "
                "(fine-tune with notebook 02 on RSVQA-LR)."
            )
        ovs = []
        phrase = str(args.get("ground_phrase") or "").strip()
        if phrase:
            task = "<CAPTION_TO_PHRASE_GROUNDING>"
            raw = runner.generate(task + phrase, rgb, 96)
            res = runner.parse(raw, task, (rgb.shape[1], rgb.shape[0]))
            dets = []
            for (x0, y0, x1, y1), lab in zip(res.get("bboxes", []), res.get("labels", []), strict=False):
                dets.append(
                    Detection(
                        (x0 + x1) / 2 / scale, (y0 + y1) / 2 / scale, (x1 - x0) / scale, (y1 - y0) / scale, 0.0, 1.0,
                        lab or phrase,
                    )
                )  # fmt: skip
            metrics["grounded_boxes"] = len(dets)
            if dets:
                fc = detections_to_geojson(info, dets)
                for f in fc["features"]:
                    f["properties"]["color"] = "#a855f7"
                    f["properties"].pop("confidence", None)
                ovs.append(
                    overlays.save_geojson(
                        fc, "boxes", f"Located: {phrase}", [LegendItem(label=phrase, color="#a855f7")]
                    )
                )
                summary += f" Located {len(dets)} region(s) for '{phrase}'."
            limits.append(
                "Phrase grounding boxes come from a general vision-language model and are approximate."
            )
        return ToolResult(
            summary=summary, metrics=metrics, overlays=ovs, model_name=lm.name, model_version=lm.version,
            used_finetuned=lm.finetuned, limitations=limits,
        )  # fmt: skip
