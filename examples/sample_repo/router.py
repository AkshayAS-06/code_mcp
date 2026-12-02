"""HTTP request router tying together authentication, rate limiting, and user storage."""

from __future__ import annotations

from typing import Any

from auth import TokenManager
from database import UserStore
from rate_limiter import SlidingWindowLimiter


class ApiGateway:
    """Routes authenticated API calls to backend stores."""

    def __init__(
        self,
        tokens: TokenManager,
        users: UserStore,
        limiter: SlidingWindowLimiter,
    ) -> None:
        self.tokens = tokens
        self.users = users
        self.limiter = limiter

    def handle_get_profile(self, bearer_token: str, client_ip: str) -> dict[str, Any]:
        """Authorize request, enforce quota, and load the caller's profile."""
        if not self.limiter.allow_request(client_ip):
            return {"status": 429, "error": "Rate limit exceeded"}
        session = self.tokens.verify_bearer_token(bearer_token)
        if session is None:
            return {"status": 401, "error": "Invalid or expired bearer token"}
        profile = self.users.fetch_user_profile(session.user_id)
        if profile is None:
            return {"status": 404, "error": "User not found"}
        return {"status": 200, "profile": profile, "role": session.role}
