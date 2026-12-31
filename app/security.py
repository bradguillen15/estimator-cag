"""Service-token guard: the AI service accepts only callers that present the shared ``X-Service-Token``.

Pure ASGI middleware (no ``BaseHTTPMiddleware``) so streaming (SSE) responses are never buffered or wrapped.
The token is read from settings by the composition root and never logged.
"""

import hmac

from starlette.types import ASGIApp, Receive, Scope, Send

SERVICE_TOKEN_HEADER = b"x-service-token"
_OPEN_PATHS = {"/health", "/health/ready"}  # probes cannot carry a secret
_OPEN_METHODS = {"GET", "HEAD"}
_BODY = b'{"detail":"Invalid service token"}'


class ServiceTokenMiddleware:
    """Reject with 401 every HTTP request lacking the configured token, except ``GET``/``HEAD`` on the two health probes."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._token = token.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._is_open(scope) or self._has_valid_token(scope):
            await self.app(scope, receive, send)
            return
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(_BODY)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": _BODY})

    @staticmethod
    def _is_open(scope: Scope) -> bool:
        return scope["path"] in _OPEN_PATHS and scope["method"] in _OPEN_METHODS

    def _has_valid_token(self, scope: Scope) -> bool:
        for name, value in scope["headers"]:
            if name == SERVICE_TOKEN_HEADER and hmac.compare_digest(value, self._token):
                return True
        return False
