"""Shared-key access control. Each role has one key, sent as a bearer token."""
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings, get_settings
from app.models import Role

# Public by design, so they only work in demo mode.
DEMO_KEYS = {"demo-employee": Role.EMPLOYEE, "demo-hr": Role.HR}
# Values people copy from examples and forget to change.
PLACEHOLDERS = {"change-me-in-production", "change-me", "changeme", *DEMO_KEYS}

bearer = HTTPBearer(auto_error=False)


def _usable(key: str) -> bool:
    return bool(key.strip()) and key.strip().lower() not in PLACEHOLDERS


def check_keys(settings: Settings) -> None:
    """Stop startup rather than run with a missing, public or shared key."""
    employee, hr = settings.employee_access_key, settings.hr_access_key
    if _usable(employee) and employee == hr:
        raise RuntimeError("EMPLOYEE_ACCESS_KEY and HR_ACCESS_KEY must be different.")
    if settings.demo_mode:
        return
    if not (_usable(employee) and _usable(hr)):
        raise RuntimeError(
            "Set EMPLOYEE_ACCESS_KEY and HR_ACCESS_KEY to your own secret values, "
            "or set DEMO_MODE=true to try the app without keys."
        )


def role_for(key: str) -> Role | None:
    settings = get_settings()
    configured = {settings.hr_access_key: Role.HR, settings.employee_access_key: Role.EMPLOYEE}
    accepted = {known: role for known, role in configured.items() if _usable(known)}
    if settings.demo_mode:
        accepted |= DEMO_KEYS
    for known, role in accepted.items():
        # compare_digest takes the same time however much of the key matches.
        if secrets.compare_digest(known.encode(), key.encode()):
            return role
    return None


def signed_in_role(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Role:
    role = role_for(credentials.credentials) if credentials else None
    if role is None:
        raise HTTPException(
            401,
            "That access key was not accepted. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return role


def hr_only(role: Annotated[Role, Depends(signed_in_role)]) -> Role:
    if role is not Role.HR:
        raise HTTPException(403, "Only HR staff can manage policies.")
    return role
