"""Application settings (.env driven) with ``lite`` and ``gpu`` hardware profiles."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), ".env"),
        env_prefix="SATQUERY_",
        extra="ignore",
    )

    # --- general -----------------------------------------------------------
    profile: Literal["lite", "gpu", "auto"] = "auto"
    demo_mode: bool = False
    log_level: str = "INFO"
    log_json: bool = False
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # --- paths -------------------------------------------------------------
    data_dir: Path = REPO_ROOT / "data"
    models_dir: Path = REPO_ROOT / "models"
    evaluation_dir: Path = REPO_ROOT / "evaluation"
    database_url: str | None = None

    # --- limits ------------------------------------------------------------
    max_upload_mb: int = 200
    max_image_pixels: int = 250_000_000  # decoded size cap (a full Sentinel-2 tile is ~120 M px)
    max_preview_px: int = 2048
    tool_timeout_s: float = 300.0
    tool_slots: int = 2  # tool jobs running at once; timed-out jobs keep their slot until they really stop
    tool_queue_wait_s: float = 30.0  # how long a new job waits for a free slot before "server busy"
    chat_timeout_s: float = 600.0

    # --- router LLM (Ollama) -----------------------------------------------
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_s: float = 120.0
    use_llm_router: bool = True
    use_llm_composer: bool = True

    # --- live satellite data (optional online mode) ----------------------------
    live_enabled: bool = True
    live_s2_stac_url: str = "https://earth-search.aws.element84.com/v1"
    live_s1_stac_url: str = "https://planetarycomputer.microsoft.com/api/stac/v1"
    live_timeout_s: float = 25.0
    live_max_area_km2: float = 400.0  # largest bounding box that may be fetched (10 m pixels)
    live_min_valid_pct: float = 60.0  # reject scenes covering less of the box than this
    live_scheduler_enabled: bool = True
    live_check_interval_h: float = 24.0

    # --- models ------------------------------------------------------------
    florence_model: str = "florence-community/Florence-2-base"
    yolo_lite_weights: str = "yolo11n-obb.pt"
    yolo_gpu_weights: str = "yolo11s-obb.pt"
    segformer_pretrained: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    # Optional pins (a Hugging Face commit hash). None = whatever the local cache / hub resolves, as before.
    # Fill these from `python -m app.scripts.verify_models` output once you have a revision you trust.
    florence_revision: str | None = None
    segformer_revision: str | None = None
    detect_conf: float = 0.25
    detect_slice: int = 1024
    detect_overlap: float = 0.2

    @property
    def db_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'satquery.db').as_posix()}"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def overlays_dir(self) -> Path:
        return self.data_dir / "overlays"

    @property
    def live_cache_dir(self) -> Path:
        return self.data_dir / "cache" / "live"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def india_dir(self) -> Path:
        return self.data_dir / "india_samples"

    @property
    def results_dir(self) -> Path:
        return self.evaluation_dir / "results"

    def ensure_dirs(self) -> None:
        for p in (
            self.data_dir,
            self.models_dir,
            self.uploads_dir,
            self.overlays_dir,
            self.reports_dir,
            self.samples_dir,
            self.india_dir,
            self.results_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


def reset_settings_cache() -> None:
    get_settings.cache_clear()
