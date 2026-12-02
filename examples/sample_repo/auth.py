"""Authentication and JWT session verification helpers."""

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass


@dataclass
class AuthSession:
    """Represents an authenticated user session."""

    user_id: str
    role: str
    expires_at: float

    def is_expired(self, now: float | None = None) -> bool:
        """Check whether the session token has passed its expiration timestamp."""
        current = now if now is not None else time.time()
        return current >= self.expires_at


class TokenManager:
    """Issues and validates HMAC-signed bearer tokens."""

    def __init__(self, secret_key: str, ttl_seconds: int = 3600) -> None:
        self._secret = secret_key.encode("utf-8")
        self.ttl_seconds = ttl_seconds

    def issue_token(self, user_id: str, role: str = "member") -> str:
        """Create a signed token containing user identity, role, and expiry."""
        expires = int(time.time()) + self.ttl_seconds
        payload = f"{user_id}:{role}:{expires}"
        sig = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}:{sig}"

    def verify_bearer_token(self, token: str) -> AuthSession | None:
        """Validate token signature and expiration, returning an AuthSession or None."""
        parts = token.split(":")
        if len(parts) != 4:
            return None
        user_id, role, exp_raw, signature = parts
        payload = f"{user_id}:{role}:{exp_raw}"
        expected = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        try:
            expires_at = float(exp_raw)
        except ValueError:
            return None
        session = AuthSession(user_id=user_id, role=role, expires_at=expires_at)
        if session.is_expired():
            return None
        return session
