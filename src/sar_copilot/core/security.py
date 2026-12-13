"""Optional API key and multi-tenant JWT/RBAC authentication dependencies."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from fastapi import Depends, Header

from sar_copilot.core.config import Settings, get_settings
from sar_copilot.core.exceptions import UnauthorizedError

RoleName = Literal["viewer", "analyst", "admin"]
ROLE_LEVEL: dict[RoleName, int] = {"viewer": 1, "analyst": 2, "admin": 3}


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated caller identity with tenant isolation and RBAC role."""

    user_id: str
    tenant_id: str
    role: RoleName
    auth_mode: str


def create_access_token(
    *,
    user_id: str,
    tenant_id: str,
    role: RoleName = "analyst",
    secret: str,
    algorithm: str = "HS256",
    expires_minutes: int = 120,
) -> str:
    """Issue a signed JWT carrying tenant_id and RBAC role claims."""
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": user_id,
        "tenant_id": tenant_id,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return str(jwt.encode(payload, secret, algorithm=algorithm))


def decode_access_token(
    token: str,
    *,
    secret: str,
    algorithm: str = "HS256",
) -> AuthPrincipal:
    """Decode and validate a JWT bearer token."""
    try:
        claims = jwt.decode(token, secret, algorithms=[algorithm])
    except jwt.PyJWTError as exc:
        raise UnauthorizedError(f"Invalid bearer token: {exc}") from exc

    role = claims.get("role", "viewer")
    if role not in ROLE_LEVEL:
        role = "viewer"
    return AuthPrincipal(
        user_id=str(claims.get("sub", "unknown")),
        tenant_id=str(claims.get("tenant_id", "default")),
        role=role,
        auth_mode="jwt",
    )


def verify_api_key(
    settings: Settings = Depends(get_settings),  # noqa: B008
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
) -> AuthPrincipal:
    """Validate API key or JWT bearer token; returns AuthPrincipal in open or guarded mode."""
    expected_key = settings.api_key.strip()
    jwt_secret = settings.jwt_secret.strip()

    bearer: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip()

    if bearer and jwt_secret:
        return decode_access_token(bearer, secret=jwt_secret, algorithm=settings.jwt_algorithm)

    if not expected_key and not settings.enforce_rbac:
        return AuthPrincipal(
            user_id="local_dev",
            tenant_id=(x_tenant_id or "default").strip() or "default",
            role="admin",
            auth_mode="open",
        )

    token = x_api_key or bearer
    if expected_key and token and secrets.compare_digest(token, expected_key):
        return AuthPrincipal(
            user_id="api_key_user",
            tenant_id=(x_tenant_id or "default").strip() or "default",
            role="admin",
            auth_mode="api_key",
        )

    raise UnauthorizedError("Invalid or missing API key / bearer token.")


def require_role(min_role: RoleName) -> Any:
    """FastAPI dependency enforcing minimum RBAC role when enforce_rbac=True."""

    def _guard(
        principal: AuthPrincipal = Depends(verify_api_key),  # noqa: B008
        settings: Settings = Depends(get_settings),  # noqa: B008
    ) -> AuthPrincipal:
        if settings.enforce_rbac and ROLE_LEVEL[principal.role] < ROLE_LEVEL[min_role]:
            raise UnauthorizedError(
                f"Role '{principal.role}' lacks required permission '{min_role}'."
            )
        return principal

    return _guard
