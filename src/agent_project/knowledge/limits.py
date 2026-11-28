from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse


class UploadLimit:
    """Bound multipart request bodies before Starlette spools uploaded files."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        limit = 6 * 1024 * 1024 if scope["path"].startswith("/documents") else 256 * 1024
        size = 0
        exceeded = False
        error_sent = False

        async def bounded_send(message):
            nonlocal error_sent
            if exceeded:
                if not error_sent:
                    error_sent = True
                    response = JSONResponse(status_code=413, content={
                        "code": "file_too_large" if limit > 256 * 1024 else "request_too_large",
                        "detail": "请求超过大小限制。",
                    })
                    await response(scope, receive, send)
                return
            await send(message)

        async def bounded_receive():
            nonlocal size, exceeded
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                exceeded = True
                raise HTTPException(status_code=413, detail="上传请求超过大小限制。")
            return message

        await self.app(scope, bounded_receive, bounded_send)
