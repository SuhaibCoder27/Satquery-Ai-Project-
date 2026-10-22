"""Errors of the live-data module. Each carries an HTTP status, a stable code and a helpful message."""

from __future__ import annotations

from app.core.errors import APIError


class LiveError(APIError):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(status, code, message)


class OfflineError(LiveError):
    def __init__(self, detail: str = "") -> None:
        msg = (
            "Live data needs an internet connection and the satellite catalogue could not be reached. "
            "You are probably offline. Everything else in SatQuery works without internet; "
            "upload an image or open a sample instead."
        )
        super().__init__(503, "offline", msg + (f" ({detail})" if detail else ""))


class AreaTooLarge(LiveError):
    def __init__(self, area_km2: float, limit_km2: float) -> None:
        super().__init__(
            422,
            "area_too_large",
            f"The selected box covers about {area_km2:,.0f} km2, more than the {limit_km2:,.0f} km2 limit "
            "(only the box is downloaded, but 10 m pixels add up quickly). Draw a smaller box.",
        )


class NoScenes(LiveError):
    def __init__(self, message: str) -> None:
        super().__init__(404, "no_scenes", message)


class NoCloudFree(LiveError):
    def __init__(self, max_cloud: float, best: float | None) -> None:
        best_txt = (
            f" The clearest scene found still had {best:.0f}% cloud inside the box."
            if best is not None
            else ""
        )
        super().__init__(
            404,
            "no_cloud_free_scene",
            f"No scene in this date range has less than {max_cloud:.0f}% cloud inside your box.{best_txt} "
            "Raise the cloud limit, widen the date range, or switch to Sentinel-1 radar, which sees through clouds.",
        )


class InvalidRequest(LiveError):
    def __init__(self, message: str) -> None:
        super().__init__(422, "invalid_live_request", message)
