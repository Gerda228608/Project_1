import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


ALGORITHM = "HS256"
ISSUER = "geowatch"
TOKEN_LIFETIME = timedelta(minutes=30)
bearer_scheme = HTTPBearer(bearerFormat="JWT", auto_error=False)


@dataclass(frozen=True)
class AuthSettings:
    username: str
    password: str = field(repr=False)
    secret: str = field(repr=False)


def load_auth_settings() -> AuthSettings:
    username = os.getenv("AUTH_USERNAME", "")
    password = os.getenv("AUTH_PASSWORD", "")
    secret = os.getenv("JWT_SECRET", "")
    if not username or not password:
        raise RuntimeError("Set AUTH_USERNAME and AUTH_PASSWORD in the environment or .env")
    if len(secret.encode()) < 32:
        raise RuntimeError("Set JWT_SECRET to a random secret of at least 32 bytes")
    return AuthSettings(username, password, secret)


def unauthorized(detail: str = "Missing or invalid bearer token") -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def issue_token(settings: AuthSettings, username: str, password: str) -> str:
    username_matches = compare_digest(settings.username.encode(), username.encode())
    password_matches = compare_digest(settings.password.encode(), password.encode())
    if not (username_matches and password_matches):
        raise unauthorized("Invalid username or password")

    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": settings.username, "iss": ISSUER, "iat": now, "exp": now + TOKEN_LIFETIME},
        settings.secret,
        algorithm=ALGORITHM,
    )


def require_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> str:
    if credentials is None:
        raise unauthorized()

    settings: AuthSettings = request.app.state.auth
    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.secret,
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            options={"require": ["sub", "iss", "iat", "exp"]},
        )
    except (jwt.InvalidTokenError, TypeError, OverflowError):
        raise unauthorized() from None

    if claims["sub"] != settings.username:
        raise unauthorized()
    return settings.username


AuthenticatedUser = Annotated[str, Depends(require_user)]
