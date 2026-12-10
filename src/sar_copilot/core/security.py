"""Optional API key / bearer authentication guard for SaaS and on-prem deployments."""

from __future__ import annotations

import secrets

from fastapi import Depends, Header

from sar_copilot.core.config import Settings, get_settings
from sar_copilot.core.exceptions import UnauthorizedError


def verify_api_key(
    settings: Settings = Depends(get_settings),  # noqa: B008
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Validate API key when Settings.api_key is configured; no-op in open local dev."""
    expected = settings.api_key.strip()
    if not expected:
        return

    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token or not secrets.compare_digest(token, expected):
        raise UnauthorizedError("Invalid or missing API key.")
