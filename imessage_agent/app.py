import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from openai import AsyncOpenAI, OpenAIError
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .agent import AgentError, run_agent
from .config import Settings
from .keiki import KeikiError, TurnClient
from .protocol import (
    DISPATCH,
    SIGNATURE_TOLERANCE,
    Arrival,
    Cancellation,
    Turn,
    WebhookTest,
    valid_signature,
)

log = logging.getLogger(__name__)
MAX_BODY = 2 * 1024 * 1024


@dataclass
class ActiveTurn:
    task: asyncio.Task[None]
    agent_id: str
    conversation_id: str
    expires: float


async def process_turn(model: AsyncOpenAI, name: str, turn: Turn, client: TurnClient) -> None:
    error = None
    try:
        async with asyncio.timeout(max(0, turn.deadline.timestamp() - time.time())):
            if not turn.silent and (turn.messages or turn.history or turn.quiet_loop):
                reply = await run_agent(model, name, turn, client)
                try:
                    await client.reply(reply)
                except KeikiError as exc:
                    error = f"message_delivery_failed: {exc}"
    except TimeoutError:
        error = "Turn deadline exceeded"
    except (OpenAIError, AgentError):
        error = "Model did not produce a reply"
    except Exception as exc:
        log.warning("Unexpected turn error: %s", type(exc).__name__)
        error = "Unexpected agent error"

    if error:
        log.warning("Turn %s: %s", turn.turn_id, error)
    try:
        await client.complete(error=error, model=name)
    except KeikiError as exc:
        log.warning("Could not complete turn %s: %s", turn.turn_id, exc)


def create_app(settings: Settings | None = None) -> Starlette:
    config = settings if settings is not None else Settings.from_env()
    turns: dict[str, ActiveTurn] = {}

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with (
            httpx.AsyncClient(timeout=10.0) as keiki,
            AsyncOpenAI(
                api_key=config.openai_api_key,
                base_url=config.openai_base_url or "https://api.openai.com/v1",
                timeout=30.0,
                max_retries=0,
            ) as model,
        ):
            app.state.keiki = keiki
            app.state.model = model
            try:
                yield
            finally:
                for record in turns.values():
                    record.task.cancel()
                await asyncio.gather(
                    *(record.task for record in turns.values()), return_exceptions=True
                )
                turns.clear()

    async def health(_request: Request) -> Response:
        return JSONResponse({"ok": True})

    async def dispatch(request: Request) -> Response:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_BODY:
                return JSONResponse({"error": "body_too_large"}, status_code=413)
            raw.extend(chunk)
        body = bytes(raw)
        header = request.headers.get("Keiki-Signature", "")
        if not valid_signature(body, header, config.signing_secret):
            return JSONResponse({"error": "invalid_signature"}, status_code=401)

        try:
            event = DISPATCH.validate_json(body, strict=True)
        except ValidationError:
            return JSONResponse({"error": "malformed_payload"}, status_code=400)
        if isinstance(event, WebhookTest):
            return Response(status_code=204)
        if config.agent_id and event.agent_id != config.agent_id:
            return JSONResponse({"error": "unknown_agent"}, status_code=403)

        if isinstance(event, Turn | Arrival | Cancellation):
            header_turn_id = request.headers.get("Keiki-Turn-Id")
            if header_turn_id != event.turn_id and (
                header_turn_id is not None or not isinstance(event, Cancellation)
            ):
                return JSONResponse({"error": "turn_mismatch"}, status_code=400)
        if isinstance(event, Cancellation):
            active = turns.get(event.turn_id)
            if active and (active.agent_id, active.conversation_id) == (
                event.agent_id,
                event.conversation_id,
            ):
                active.task.cancel()
            return Response(status_code=204)
        if not isinstance(event, Turn):
            return Response(status_code=204)

        token = request.headers.get("Keiki-Turn-Token", "")
        if not re.fullmatch(r"ht_[A-Za-z0-9_-]+", token):
            return JSONResponse({"error": "missing_or_invalid_token"}, status_code=401)
        turn_url = f"{config.keiki_api_base}/turns/{event.turn_id}"
        if event.keiki.turn_url != turn_url or event.keiki.api_base != config.keiki_api_base:
            return JSONResponse({"error": "unexpected_keiki_url"}, status_code=400)

        now = time.time()
        for turn_id, record in list(turns.items()):
            if record.expires < now and record.task.done():
                del turns[turn_id]
        if event.turn_id in turns:
            return Response(status_code=202)
        deadline = event.deadline.timestamp()
        if deadline <= now or deadline > now + 15 * 60:
            return JSONResponse({"error": "invalid_deadline"}, status_code=400)
        client = TurnClient(request.app.state.keiki, turn_url, token)
        task = asyncio.create_task(
            process_turn(request.app.state.model, config.model, event, client)
        )
        turns[event.turn_id] = ActiveTurn(
            task,
            event.agent_id,
            event.conversation_id,
            max(deadline, now + 2 * SIGNATURE_TOLERANCE),
        )
        return Response(status_code=202)

    return Starlette(
        routes=[Route("/", health), Route("/keiki/turn", dispatch, methods=["POST"])],
        lifespan=lifespan,
    )
