"""Admin routes for JWT token issuance, RBAC verification, usage metering, and audit logs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from sar_copilot.api.deps import get_app_settings, get_usage_logger, require_api_key
from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import UnauthorizedError
from sar_copilot.core.metering import UsageAuditLogger
from sar_copilot.core.security import (
    AuthPrincipal,
    RoleName,
    create_access_token,
    require_role,
)

router = APIRouter(prefix="/admin", tags=["admin"])


class TokenIssueRequest(BaseModel):
    """Request to mint a tenant-scoped JWT bearer token."""

    user_id: str = Field(..., min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    role: RoleName = "analyst"
    expires_minutes: int = Field(default=120, ge=5, le=1440)


@router.post("/token")
def issue_jwt_token(
    payload: TokenIssueRequest,
    principal: AuthPrincipal = Depends(require_role("admin")),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> dict[str, str]:
    """Issue a signed JWT carrying tenant_id and RBAC role claims."""
    _ = principal
    secret = settings.jwt_secret.strip()
    if not secret:
        raise UnauthorizedError("JWT_SECRET is not configured on this server.")
    token = create_access_token(
        user_id=payload.user_id,
        tenant_id=payload.tenant_id,
        role=payload.role,
        secret=secret,
        algorithm=settings.jwt_algorithm,
        expires_minutes=payload.expires_minutes,
    )
    return {"access_token": token, "token_type": "bearer"}


@router.get("/whoami")
def whoami(principal: AuthPrincipal = Depends(require_api_key)) -> dict[str, str]:  # noqa: B008
    """Inspect active caller identity, tenant scope, and RBAC role."""
    return {
        "user_id": principal.user_id,
        "tenant_id": principal.tenant_id,
        "role": principal.role,
        "auth_mode": principal.auth_mode,
    }


@router.get("/usage")
def get_tenant_usage(
    tenant_id: str | None = Query(default=None),
    principal: AuthPrincipal = Depends(require_role("analyst")),  # noqa: B008
    meter: UsageAuditLogger = Depends(get_usage_logger),  # noqa: B008
) -> dict[str, Any]:
    """Return usage metering counters (requests, km2 processed, jobs, GeoAI chips)."""
    target_tenant = tenant_id if principal.role == "admin" else principal.tenant_id
    return meter.get_usage(tenant_id=target_tenant)


@router.get("/audit-logs")
def get_audit_logs(
    limit: int = Query(default=50, ge=1, le=500),
    principal: AuthPrincipal = Depends(require_role("admin")),  # noqa: B008
    meter: UsageAuditLogger = Depends(get_usage_logger),  # noqa: B008
) -> list[dict[str, Any]]:
    """Retrieve compliance audit log entries."""
    _ = principal
    return meter.list_audit_logs(limit=limit)
