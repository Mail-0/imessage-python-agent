import asyncio
from dataclasses import dataclass

import httpx


class KeikiError(Exception):
    def __init__(self, action: str, status: int | None = None, *, transient: bool = False) -> None:
        self.status = status
        self.transient = transient or (status is not None and 500 <= status < 600)
        super().__init__(f"Keiki {action} failed" + (f" (HTTP {status})" if status else ""))


@dataclass(frozen=True)
class TurnClient:
    http: httpx.AsyncClient
    url: str
    token: str

    async def _post(self, action: str, body: dict[str, object]) -> None:
        try:
            response = await self.http.post(
                f"{self.url}/{action}",
                headers={"Authorization": f"Bearer {self.token}"},
                json=body,
            )
        except httpx.RequestError as exc:
            transient = isinstance(
                exc, httpx.TimeoutException | httpx.NetworkError | httpx.RemoteProtocolError
            )
            raise KeikiError(action, transient=transient) from None
        if not response.is_success:
            raise KeikiError(action, response.status_code)
        try:
            result: object = response.json()
        except ValueError:
            raise KeikiError(action) from None
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise KeikiError(action)

    async def reply(self, text: str) -> None:
        await self._post("messages", {"text": text, "idempotencyKey": "reply"})

    async def tapback(self, message_id: str, emoji: str) -> None:
        await self._post(
            "actions",
            {
                "action": "react",
                "messageId": message_id,
                "emoji": emoji,
                "idempotencyKey": "tapback",
            },
        )

    async def complete(self, *, error: str | None = None, model: str | None = None) -> None:
        body: dict[str, object] = {"status": "failed" if error else "completed"}
        if error:
            body["error"] = error
        if model:
            body["usage"] = {"model": model}
        try:
            await self._post("complete", body)
        except KeikiError as exc:
            if not exc.transient:
                raise
            await asyncio.sleep(0.2)
            await self._post("complete", body)
