# Sample Service Repository

A lightweight multi-language service used to demonstrate the Code Context MCP Server:
- `auth.py`: HMAC token issuance and session validation (`TokenManager`, `AuthSession`)
- `database.py`: SQLite user profile persistence (`UserStore`)
- `rate_limiter.py`: Sliding-window request throttling (`SlidingWindowLimiter`)
- `router.py`: Request gateway orchestrating auth, rate limiting, and user lookup (`ApiGateway`)
- `client.ts`: TypeScript frontend SDK helper (`fetchProfileClient`)
