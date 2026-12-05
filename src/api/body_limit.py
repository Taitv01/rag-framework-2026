"""Bound actual ASGI request bytes, including chunked uploads.

The authenticated API consumes a finite JSON/multipart request, not a live
upload stream. Spooling keeps memory bounded and rejects oversized requests
before any endpoint side effects. Single-process disk quota still matters.
"""
from tempfile import SpooledTemporaryFile

from starlette.responses import JSONResponse


class BodyLimitMiddleware:
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
            await self.app(scope, receive, send)
            return

        with SpooledTemporaryFile(max_size=1024 * 1024) as body:
            total = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if message["type"] != "http.request":
                    continue
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > self.max_bytes:
                    response = JSONResponse({"detail": "Request body exceeds limit"}, status_code=413)
                    await response(scope, receive, send)
                    return
                body.write(chunk)
                if not message.get("more_body", False):
                    break
            body.seek(0)
            finished = False

            async def replay():
                nonlocal finished
                if finished:
                    return await receive()
                chunk = body.read(64 * 1024)
                finished = body.tell() >= total
                return {"type": "http.request", "body": chunk, "more_body": not finished}

            await self.app(scope, replay, send)
