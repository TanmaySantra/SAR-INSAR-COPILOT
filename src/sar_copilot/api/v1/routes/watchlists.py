"""API routes for recurring AOI monitoring watchlists and alert notifications."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field

from sar_copilot.api.deps import get_app_settings, require_api_key
from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ResourceNotFoundError
from sar_copilot.core.security import AuthPrincipal
from sar_copilot.schemas.common import BBox
from sar_copilot.workers.notifications import NotificationChannel
from sar_copilot.workers.watchlists import (
    WatchlistItem,
    WatchlistStore,
    create_watchlist_record,
    run_watchlist_once,
)

router = APIRouter(prefix="/watchlists", tags=["watchlists"])


class WatchlistCreateRequest(BaseModel):
    """Input payload to register a recurring AOI monitoring watchlist."""

    aoi_name: str = Field(..., min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")
    bbox: BBox
    revisit_days: int = Field(default=6, ge=1, le=60)
    alert_velocity_mm_yr: float = -10.0
    orbit_direction: Literal["ASCENDING", "DESCENDING"] = "DESCENDING"
    notify_channels: list[NotificationChannel] = Field(default_factory=lambda: ["webhook"])
    webhook_url: str = ""
    email_to: str = ""
    dry_run_notifications: bool = True


def _get_store(settings: Settings) -> WatchlistStore:
    return WatchlistStore(settings.data_dir / "watchlists.json", db_dsn=settings.postgres_dsn)


@router.post("", response_model=WatchlistItem, status_code=status.HTTP_201_CREATED)
def create_watchlist(
    payload: WatchlistCreateRequest,
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> WatchlistItem:
    """Register an AOI for automated revisit monitoring and early-warning notifications."""
    store = _get_store(settings)
    item = create_watchlist_record(
        aoi_name=payload.aoi_name,
        bbox=list(payload.bbox.as_tuple()),
        tenant_id=principal.tenant_id,
        revisit_days=payload.revisit_days,
        alert_velocity_mm_yr=payload.alert_velocity_mm_yr,
        orbit_direction=payload.orbit_direction,
        notify_channels=payload.notify_channels,
        webhook_url=payload.webhook_url,
        email_to=payload.email_to,
        dry_run_notifications=payload.dry_run_notifications,
    )
    return store.create(item)


@router.get("", response_model=list[WatchlistItem])
def list_watchlists(
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> list[WatchlistItem]:
    """List watchlists belonging to the authenticated tenant (or all in open dev)."""
    store = _get_store(settings)
    is_open_admin = principal.role == "admin" and principal.auth_mode == "open"
    tenant = None if is_open_admin else principal.tenant_id
    return store.list_items(tenant_id=tenant)


@router.post("/{watchlist_id}/run")
def trigger_watchlist(
    watchlist_id: str,
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> dict[str, Any]:
    """Immediately execute one watchlist cycle and dispatch threshold notifications."""
    store = _get_store(settings)
    item = store.get(watchlist_id)
    if item is None:
        raise ResourceNotFoundError(f"Watchlist not found: {watchlist_id}")
    _ = principal
    return run_watchlist_once(item, settings, store=store)


@router.delete("/{watchlist_id}")
def delete_watchlist(
    watchlist_id: str,
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> dict[str, Any]:
    """Delete a registered AOI watchlist."""
    _ = principal
    deleted = _get_store(settings).delete(watchlist_id)
    if not deleted:
        raise ResourceNotFoundError(f"Watchlist not found: {watchlist_id}")
    return {"deleted": True, "watchlist_id": watchlist_id}
