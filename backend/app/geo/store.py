"""Image store: files in data/uploads, metadata in SQLite, previews cached on disk."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from app.config import get_settings
from app.db.models import ImageRecord
from app.db.session import session_scope
from app.geo.loader import SUPPORTED_EXTS, ImageError, ImageInfo, inspect_image, read_rgb
from app.geo.render import png_bytes, resize_for_display


def _to_record(info: ImageInfo) -> ImageRecord:
    return ImageRecord(
        id=info.id, filename=info.filename, path=info.path, kind=info.kind, sensor=info.sensor,
        width=info.width, height=info.height, band_count=info.band_count, band_names=info.band_names,
        crs=info.crs, georeferenced=info.georeferenced, pixel_size_m=info.pixel_size_m,
        bounds_wgs84=info.bounds_wgs84, is_sample=info.is_sample,
        meta={"dtype": info.dtype, "transform": info.transform, "pixel_area_m2": info.pixel_area_m2, **info.extra},
    )  # fmt: skip


def _from_record(r: ImageRecord) -> ImageInfo:
    m = dict(r.meta or {})
    return ImageInfo(
        id=r.id, filename=r.filename, path=r.path, kind=r.kind, sensor=r.sensor or "unknown",
        width=r.width, height=r.height, band_count=r.band_count, band_names=list(r.band_names),
        dtype=m.pop("dtype", "uint8"), crs=r.crs, georeferenced=r.georeferenced,
        transform=m.pop("transform", None), pixel_size_m=r.pixel_size_m,
        pixel_area_m2=m.pop("pixel_area_m2", None), bounds_wgs84=r.bounds_wgs84,
        is_sample=r.is_sample, extra=m,
    )  # fmt: skip


class ImageStore:
    def add_file(
        self, src: Path, filename: str | None = None, is_sample: bool = False, copy: bool = True
    ) -> ImageInfo:
        """Register an image from disk (copied into data/uploads unless ``copy=False``)."""
        name = Path(filename or src.name).name
        iid = uuid.uuid4().hex[:12]
        if copy:
            dest_dir = get_settings().uploads_dir / iid
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / name
            shutil.copyfile(src, dest)
        else:
            dest = src
        try:
            info = inspect_image(dest, name)
        except ImageError:
            if copy:
                shutil.rmtree(dest.parent, ignore_errors=True)
            raise
        info.id, info.is_sample = iid, is_sample
        with session_scope() as s:
            s.add(_to_record(info))
            s.commit()
        return info

    def add_bytes(self, data: bytes, filename: str) -> ImageInfo:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTS:
            raise ImageError(f"Unsupported file type '{ext}'. Use PNG, JPG or GeoTIFF (.tif/.tiff).")
        tmp_dir = get_settings().uploads_dir / f"_tmp_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / Path(filename).name
        try:
            tmp.write_bytes(data)
            return self.add_file(tmp, filename)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def get(self, image_id: str) -> ImageInfo | None:
        with session_scope() as s:
            r = s.get(ImageRecord, image_id)
            return _from_record(r) if r else None

    def require(self, image_id: str) -> ImageInfo:
        info = self.get(image_id)
        if info is None:
            raise ImageError(f"Image '{image_id}' was not found. Upload it again or pick a sample.")
        return info

    def list(self, limit: int = 100) -> list[ImageInfo]:
        from sqlmodel import select

        with session_scope() as s:
            rows = s.exec(select(ImageRecord).order_by(ImageRecord.created_at.desc()).limit(limit)).all()  # type: ignore[attr-defined]
            return [_from_record(r) for r in rows]

    def update_meta(self, image_id: str, **fields: object) -> None:
        """Merge extra fields (e.g. ``live`` scene provenance) into the stored metadata."""
        with session_scope() as s:
            r = s.get(ImageRecord, image_id)
            if r is None:
                return
            r.meta = {**(r.meta or {}), **fields}
            s.add(r)
            s.commit()

    def find_sample(self, filename: str) -> ImageInfo | None:
        from sqlmodel import select

        with session_scope() as s:
            r = s.exec(
                select(ImageRecord).where(ImageRecord.filename == filename, ImageRecord.is_sample == True)  # noqa: E712
            ).first()
            return _from_record(r) if r else None

    def delete(self, image_id: str) -> bool:
        with session_scope() as s:
            r = s.get(ImageRecord, image_id)
            if not r:
                return False
            s.delete(r)
            s.commit()
        shutil.rmtree(get_settings().uploads_dir / image_id, ignore_errors=True)
        return True

    def preview_png(self, info: ImageInfo, max_px: int | None = None) -> bytes:
        """Display-ready PNG (percentile-stretched for multispectral and SAR), cached on disk."""
        max_px = max_px or get_settings().max_preview_px
        cache = get_settings().data_dir / "cache"
        cache.mkdir(exist_ok=True)
        f = cache / f"preview_{info.id}_{max_px}.png"
        if f.exists():
            return f.read_bytes()
        scale = min(1.0, max_px / max(info.width, info.height))
        shape = (max(1, round(info.height * scale)), max(1, round(info.width * scale)))
        rgb = read_rgb(info, out_shape=shape if scale < 1 else None)
        data = png_bytes(resize_for_display(rgb, max_px))
        f.write_bytes(data)
        return data


_store: ImageStore | None = None


def get_image_store() -> ImageStore:
    global _store
    if _store is None:
        _store = ImageStore()
    return _store
