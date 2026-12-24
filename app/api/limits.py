"""Cap on request size, applied while the body is still arriving."""
from fastapi import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import get_settings

MEGABYTE = 1024 * 1024
# Room for the multipart boundaries and form fields that travel with a file.
FORM_OVERHEAD = 64 * 1024


def too_large() -> HTTPException:
    limit = get_settings().max_upload_mb
    return HTTPException(413, f"That is too large. The limit for a file is {limit} MB.")


class LimitBody:
    """The framework reads a whole upload before checking who sent it, so cap it here."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = get_settings().max_upload_mb * MEGABYTE + FORM_OVERHEAD
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise too_large()
            return message

        await self.app(scope, limited_receive, send)
