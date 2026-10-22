"""Watch areas: a saved box + rule, checked daily against the newest clear Sentinel-2 scene."""

from __future__ import annotations

import asyncio
import threading
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlmodel import select

from app.config import get_settings
from app.core.logging import get_logger
from app.db.models import WatchArea, WatchCheck, utcnow
from app.db.session import session_scope
from app.live import stac
from app.live.errors import InvalidRequest, LiveError, NoCloudFree, NoScenes
from app.live.models import BBox
from app.live.service import first_usable, make_grid
from app.tools.base import ToolError, get_registry

log = get_logger("live.watch")

INDICES = ("ndvi", "ndwi", "ndbi")
DIRECTIONS = ("increase", "decrease", "either")
LOOKBACK_DAYS = 45
POLL_SECONDS = 1800
_RUN_LOCK = threading.Lock()  # one scene download / analysis at a time (laptop-friendly)

TARGET = {"ndvi": "vegetation", "ndwi": "water", "ndbi": "built-up area"}


def describe_rule(index: str, direction: str, pct: float) -> str:
    verb = {"increase": "grows", "decrease": "shrinks", "either": "changes"}[direction]
    return f"Alert if {TARGET[index]} area ({index.upper()}) {verb} by more than {pct:g}% from the baseline scene"


def validate_rule(index: str, direction: str, threshold_pct: float) -> None:
    if index not in INDICES:
        raise InvalidRequest(f"Rule index must be one of {', '.join(INDICES)}.")
    if direction not in DIRECTIONS:
        raise InvalidRequest(f"Rule direction must be one of {', '.join(DIRECTIONS)}.")
    if not 0 < threshold_pct <= 1000:
        raise InvalidRequest("The change threshold must be a percentage between 0 and 1000.")


def create_watch(
    name: str, bbox: BBox, index: str, direction: str, threshold_pct: float, max_cloud: float
) -> WatchArea:
    validate_rule(index, direction, threshold_pct)
    make_grid(bbox)  # size / validity check
    w = WatchArea(
        id=uuid.uuid4().hex[:12], name=name.strip() or "Watch area", bbox=bbox.as_list(), index=index,
        direction=direction, threshold_pct=threshold_pct, max_cloud=max_cloud,
    )  # fmt: skip
    with session_scope() as s:
        s.add(w)
        s.commit()
    return w


def list_watches() -> list[WatchArea]:
    with session_scope() as s:
        return list(s.exec(select(WatchArea).order_by(WatchArea.created_at.desc())).all())  # type: ignore[attr-defined]


def get_watch(watch_id: str) -> WatchArea | None:
    with session_scope() as s:
        return s.get(WatchArea, watch_id)


def delete_watch(watch_id: str) -> bool:
    with session_scope() as s:
        w = s.get(WatchArea, watch_id)
        if w is None:
            return False
        for c in s.exec(select(WatchCheck).where(WatchCheck.watch_id == watch_id)).all():
            s.delete(c)
        s.flush()  # children first, or SQLite's foreign key refuses the parent delete
        s.delete(w)
        s.commit()
    return True


def update_watch(watch_id: str, **fields: Any) -> WatchArea | None:
    with session_scope() as s:
        w = s.get(WatchArea, watch_id)
        if w is None:
            return None
        for k, v in fields.items():
            if v is not None:
                setattr(w, k, v)
        validate_rule(w.index, w.direction, w.threshold_pct)
        s.add(w)
        s.commit()
        return w


def reset_baseline(watch_id: str) -> WatchArea | None:
    with session_scope() as s:
        w = s.get(WatchArea, watch_id)
        if w is None:
            return None
        w.baseline = None
        w.last_status = "baseline cleared; the next clear scene becomes the new baseline"
        s.add(w)
        s.commit()
        return w


def list_checks(watch_id: str | None = None, only_alerts: bool = False, limit: int = 100) -> list[WatchCheck]:
    with session_scope() as s:
        q = select(WatchCheck)
        if watch_id:
            q = q.where(WatchCheck.watch_id == watch_id)
        if only_alerts:
            q = q.where(WatchCheck.triggered == True, WatchCheck.acknowledged == False)  # noqa: E712
        return list(s.exec(q.order_by(WatchCheck.created_at.desc()).limit(limit)).all())  # type: ignore[attr-defined]


def acknowledge(check_id: str) -> bool:
    with session_scope() as s:
        c = s.get(WatchCheck, check_id)
        if c is None:
            return False
        c.acknowledged = True
        s.add(c)
        s.commit()
    return True


def evaluate(
    index: str, direction: str, threshold_pct: float, value: float, baseline: float
) -> tuple[bool, float | None, str]:
    """Apply the rule. Returns (triggered, change_pct, message). Pure function: numbers in, numbers out."""
    if baseline <= 0:
        pct = None
        grew = value > 0
        trig = grew and direction in ("increase", "either")
        msg = f"{TARGET[index].capitalize()} area went from 0 ha to {value:.1f} ha."
        return trig, pct, msg
    pct = 100.0 * (value - baseline) / baseline
    if direction == "increase":
        trig = pct > threshold_pct
    elif direction == "decrease":
        trig = -pct > threshold_pct
    else:
        trig = abs(pct) > threshold_pct
    msg = (
        f"{TARGET[index].capitalize()} area is {value:.1f} ha vs {baseline:.1f} ha at baseline ({pct:+.1f}%)."
    )
    return trig, round(pct, 1), msg


def _save_status(watch_id: str, **fields: Any) -> None:
    with session_scope() as s:
        w = s.get(WatchArea, watch_id)
        if w is None:
            return
        for k, v in fields.items():
            setattr(w, k, v)
        s.add(w)
        s.commit()


def check_watch(watch_id: str) -> WatchCheck | None:
    """Run one check now. Returns the new ``WatchCheck`` or None when there was nothing new / usable."""
    w = get_watch(watch_id)
    if w is None:
        raise InvalidRequest("Watch area not found.")
    bbox = BBox(west=w.bbox[0], south=w.bbox[1], east=w.bbox[2], north=w.bbox[3])
    with _RUN_LOCK:
        try:
            grid = make_grid(bbox)
            today = datetime.now(UTC).date()
            scenes = stac.search_scenes(
                "sentinel-2",
                bbox,
                (today - timedelta(days=LOOKBACK_DAYS)).isoformat(),
                today.isoformat(),
                100.0,
                20,
            )
            fresh = [s for s in scenes if not w.last_scene_date or s.date > w.last_scene_date]
            if not fresh:
                _save_status(
                    w.id,
                    last_checked_at=utcnow(),
                    last_error=None,
                    last_status="no new scene since the last check",
                )
                return None
            try:
                res = first_usable(fresh, bbox, grid, w.max_cloud)
            except (NoCloudFree, NoScenes) as exc:
                _save_status(
                    w.id,
                    last_checked_at=utcnow(),
                    last_error=None,
                    last_status=f"new scene(s) too cloudy: {exc.message}",
                )
                return None
            live = res.live
            tool_res = get_registry().get("spectral_index").run(live.image.id, index=w.index)
            value = tool_res.metrics.get("hectares_above_threshold")
            if value is None:
                raise ToolError("The spectral tool returned no area.")
            value = float(value)
        except (LiveError, ToolError) as exc:
            msg = exc.message if isinstance(exc, LiveError) else str(exc)
            _save_status(w.id, last_error=msg, last_status="check failed")
            log.warning("watch check failed", extra={"watch": w.id, "error": msg})
            raise

        base = w.baseline
        if base is None:
            baseline = {
                "value_ha": value,
                "scene_id": live.scene.id,
                "date": live.scene.date,
                "image_id": live.image.id,
            }
            trig, pct, msg = (
                False,
                None,
                f"Baseline set: {TARGET[w.index]} area {value:.1f} ha on {live.scene.date}.",
            )
            base_ha: float | None = None
        else:
            baseline = base
            base_ha = float(base["value_ha"])
            trig, pct, msg = evaluate(w.index, w.direction, w.threshold_pct, value, base_ha)
            msg = f"{live.scene.date}: {msg}" + (" ALERT: rule triggered." if trig else " Within the limit.")
        check = WatchCheck(
            id=uuid.uuid4().hex[:12], watch_id=w.id, scene_id=live.scene.id, scene_date=live.scene.date,
            value_ha=value, baseline_ha=base_ha, change_pct=pct, triggered=trig, message=msg, image_id=live.image.id,
            overlays=[o.model_dump() for o in tool_res.overlays], metrics=tool_res.metrics,
        )  # fmt: skip
        with session_scope() as s:
            s.add(check)
            s.commit()
        _save_status(
            w.id, last_checked_at=utcnow(), last_error=None, baseline=baseline, last_scene_id=live.scene.id,
            last_scene_date=live.scene.date, last_status="ALERT" if trig else "ok",
        )  # fmt: skip
        return check


def due_watches(now: datetime | None = None) -> list[WatchArea]:
    now = now or datetime.now(UTC)
    gap = timedelta(hours=get_settings().live_check_interval_h)
    out = []
    for w in list_watches():
        if not w.enabled:
            continue
        last = w.last_checked_at
        if last is not None and last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        if last is None or now - last >= gap:
            out.append(w)
    return out


def run_due_checks() -> int:
    """Check every watch that is due. Failures (offline, API errors) are logged, never raised."""
    n = 0
    for w in due_watches():
        try:
            check_watch(w.id)
            n += 1
        except LiveError as exc:
            log.info("watch skipped", extra={"watch": w.id, "code": exc.code})
        except Exception:
            log.exception("watch check crashed", extra={"watch": w.id})
    return n


async def scheduler_loop() -> None:
    """Background task started by the app lifespan: poll for due watches, never die."""
    log.info("watch scheduler started", extra={"interval_h": get_settings().live_check_interval_h})
    await asyncio.sleep(30)  # let the app finish starting first
    while True:
        try:
            await asyncio.to_thread(run_due_checks)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("scheduler iteration failed")
        await asyncio.sleep(POLL_SECONDS)
