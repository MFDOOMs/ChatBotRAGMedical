"""FR-01 / FR-02: who is calling and with which role. Accounts belong to the clinic app's account module (K-08):
this service only verifies its JWT. DEV_LOGIN=true additionally accepts the X-Dev-User header for local work."""
from dataclasses import dataclass
from functools import lru_cache

import jwt
from fastapi import Depends, Header, HTTPException

from app.config import settings


@dataclass(frozen=True)
class User:
    id: str
    name: str
    role: str  # pengguna | admin


DEV_USERS = {
    "user-1": User("user-1", "Pengguna Demo", "pengguna"),
    # Two admins so "approved by a different admin" (FR-30) can be exercised.
    "admin-1": User("admin-1", "Admin Satu", "admin"),
    "admin-2": User("admin-2", "Admin Dua", "admin"),
}


@lru_cache
def _jwks() -> jwt.PyJWKClient:
    return jwt.PyJWKClient(settings.jwt_jwks_url)  # caches the fetched keys itself


def _signing_key(token: str):
    return _jwks().get_signing_key_from_jwt(token).key


def _from_token(token: str) -> User:
    claims = jwt.decode(
        token, _signing_key(token), algorithms=settings.jwt_algorithms.split(","),
        issuer=settings.jwt_issuer or None, audience=settings.jwt_audience or None,
        options={"require": ["exp", settings.jwt_user_claim], "verify_aud": bool(settings.jwt_audience)},
    )
    role = "admin" if claims.get(settings.jwt_role_claim) == settings.jwt_admin_role else "pengguna"
    return User(str(claims[settings.jwt_user_claim]), "", role)  # the name is never needed here (NFR-04)


def current_user(authorization: str | None = Header(default=None),
                 x_dev_user: str | None = Header(default=None)) -> User:
    if settings.dev_login and x_dev_user in DEV_USERS:
        return DEV_USERS[x_dev_user]
    if authorization and authorization.lower().startswith("bearer ") and settings.jwt_jwks_url:
        try:
            return _from_token(authorization[7:])
        except Exception:  # bad signature, expired, wrong issuer, JWKS unreachable: all mean "not logged in"
            pass
    raise HTTPException(401, "Belum login")


def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "Hanya untuk Admin Chatbot")
    return user
