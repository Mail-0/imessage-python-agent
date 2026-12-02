import asyncio
import hmac
import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import respx

from imessage_agent.app import create_app
from imessage_agent.config import Settings
from imessage_agent.keiki import KeikiError, TurnClient
from imessage_agent.protocol import DISPATCH, Arrival, Cancellation, Reaction, Turn, valid_signature

SECRET = "whsec_test"
TOKEN = "ht_test"
BASE = "https://keiki.test/api/v1"
TURN = f"{BASE}/turns/trace-123"
MODEL = "https://model.test/v1/chat/completions"
MODEL_NAME = "test-model"


def turn() -> dict[str, Any]:
    return {
        "type": "keiki.turn",
        "version": 1,
        "turnId": "trace-123",
        "agentId": "agent-456",
        "conversationId": "+12025550101",
        "heldBack": False,
        "silent": False,
        "quietLoop": False,
        "channel": {
            "channel": "sms",
            "provider": "photon",
            "inboundText": "How about Saturday? 👍",
            "messageId": "msg-789",
            "isDirect": True,
        },
        "messages": [
            {
                "text": "How about Saturday? 👍",
                "content": "[Message; message_id=msg-789]\nHow about Saturday? 👍",
                "messageId": "msg-789",
                "sentAt": "2026-12-02T15:01:00.000Z",
                "screening": {"flagged": True},
                "replyTo": {"messageId": "msg-older", "text": "Any other day?"},
                "attachments": [
                    {"id": "att_abcdefgh", "filename": "a.png", "mimeType": "image/png", "size": 12}
                ],
            }
        ],
        "history": [
            {"role": "user", "content": "Are you open this week?"},
            {"role": "assistant", "content": "Which day?", "cursor": "1"},
        ],
        "context": {"sample": True},
        "instructions": "Follow this conversation's delivery rules.",
        "keiki": {"apiBase": BASE, "turnUrl": TURN, "mcpUrl": f"{BASE}/harness/mcp"},
        "deadline": (datetime.now(UTC) + timedelta(minutes=2)).isoformat(),
    }


def sign(raw: bytes, timestamp: int) -> str:
    prefix = str(timestamp).encode() + b"."
    signature = hmac.new(SECRET.encode(), prefix + raw, "sha256").hexdigest()
    return f"t={timestamp},v1={signature}"


def signed(payload: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
    data = json.dumps(payload, ensure_ascii=False).encode()
    headers = {"content-type": "application/json", "Keiki-Signature": sign(data, int(time.time()))}
    if "turnId" in payload:
        headers["Keiki-Turn-Id"] = payload["turnId"]
    if payload["type"] in {"keiki.turn", "keiki.turn.arrival"}:
        headers["Keiki-Turn-Token"] = TOKEN
    return data, headers


async def send(client: httpx.AsyncClient, payload: dict[str, Any]) -> httpx.Response:
    raw, headers = signed(payload)
    return await client.post("/keiki/turn", content=raw, headers=headers)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        Settings(SECRET, "test-key", MODEL_NAME, "https://model.test/v1", BASE, "agent-456")
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as http,
    ):
        yield http


@pytest.fixture
def routes(respx_mock: respx.MockRouter) -> respx.MockRouter:
    return respx_mock


async def test_blank_model_base_url_uses_openai_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    routes: respx.MockRouter,
) -> None:
    monkeypatch.setenv("KEIKI_SIGNING_SECRET", SECRET)
    monkeypatch.setenv("KEIKI_API_BASE", BASE)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    model = routes.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=model_response("Hello!")
    )
    routes.post(f"{TURN}/messages").respond(200, json={"ok": True})
    _, finished = record_complete(routes)
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as http,
    ):
        assert (await send(http, turn())).status_code == 202
        await asyncio.wait_for(finished.wait(), 1)
    assert model.call_count == 1


def model_response(content: str | None, *tools: dict[str, object]) -> httpx.Response:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if tools:
        message["tool_calls"] = list(tools)
    return httpx.Response(
        200,
        json={
            "id": "chat-test",
            "object": "chat.completion",
            "model": MODEL_NAME,
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tools else "stop",
                }
            ],
        },
    )


def tool(name: str, args: dict[str, object], identifier: str = "call_1") -> dict[str, object]:
    return {
        "type": "function",
        "id": identifier,
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def record_complete(routes: respx.MockRouter) -> tuple[respx.Route, asyncio.Event]:
    received = asyncio.Event()

    def complete(_request: httpx.Request) -> httpx.Response:
        received.set()
        return httpx.Response(200, json={"ok": True})

    return routes.post(f"{TURN}/complete").mock(side_effect=complete), received


def assert_turn_call(route: respx.Route, payload: dict[str, object]) -> None:
    assert route.call_count == 1
    assert route.calls.last.request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert json.loads(route.calls.last.request.content) == payload


def test_signature_checks_exact_bytes_timestamp_and_secret() -> None:
    raw = b'{"text":"caf\xc3\xa9"}'
    header = sign(raw, 1000)
    assert valid_signature(raw, header, SECRET, now=1000)
    assert valid_signature(raw, f"{header},v1={'0' * 64}", SECRET, now=1300)
    assert not valid_signature(raw, header, "wrong", now=1000)
    assert not valid_signature(raw + b" ", header, SECRET, now=1000)
    assert not valid_signature(raw, header, SECRET, now=1301)
    assert not valid_signature(raw, header, SECRET, now=699)
    assert not valid_signature(raw, f"{header},t=1000", SECRET, now=1000)
    assert not valid_signature(raw, "t=1000,v1=bad", SECRET, now=1000)


def test_real_payload_variants() -> None:
    payload = turn()
    parsed = DISPATCH.validate_python(payload, strict=False)
    assert isinstance(parsed, Turn)
    assert parsed.channel.channel == "sms"
    assert parsed.messages[0].message_id == "msg-789"
    assert parsed.history[1].role == "assistant"
    cancellation, arrival, reaction = events()
    assert isinstance(DISPATCH.validate_python(cancellation), Cancellation)
    assert isinstance(DISPATCH.validate_python(arrival), Arrival)
    assert isinstance(DISPATCH.validate_python(reaction), Reaction)


def events() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    payload = turn()
    identity = {key: payload[key] for key in ("turnId", "agentId", "conversationId")}
    return (
        {"type": "keiki.turn.cancelled", **identity},
        {
            "type": "keiki.turn.arrival",
            "version": 1,
            **identity,
            "channel": "sms",
            "heldBack": False,
            "keiki": payload["keiki"],
            "sequence": 1,
            "messages": [{"text": "One more thing", "messageId": "msg-next"}],
        },
        {
            "type": "keiki.reaction",
            "version": 1,
            "agentId": "agent-456",
            "conversationId": "+12025550101",
            "eventId": "event-1",
            "occurredAt": "2026-12-02T15:01:00Z",
            "reaction": {"emoji": None, "messageId": None, "removed": True, "on": "outbound"},
        },
    )


async def test_invalid_signature_is_rejected_before_parsing(client: httpx.AsyncClient) -> None:
    raw = b"not JSON"
    response = await client.post("/keiki/turn", content=raw, headers={"Keiki-Signature": "bad"})
    assert response.status_code == 401
    response = await client.post(
        "/keiki/turn", content=raw, headers={"Keiki-Signature": sign(raw, int(time.time()))}
    )
    assert response.status_code == 400
    raw, headers = signed(turn())
    assert (
        await client.post("/keiki/turn", content=raw + b" ", headers=headers)
    ).status_code == 401
    headers["Keiki-Signature"] = sign(raw, int(time.time()) - 301)
    assert (await client.post("/keiki/turn", content=raw, headers=headers)).status_code == 401


async def test_rejects_wrong_id_token_url_and_payload(client: httpx.AsyncClient) -> None:
    payload = turn()
    raw, headers = signed(payload)
    assert (
        await client.post(
            "/keiki/turn",
            content=raw,
            headers={
                **headers,
                "Keiki-Turn-Id": "trace-999",
            },
        )
    ).status_code == 400
    headers.pop("Keiki-Turn-Token")
    assert (await client.post("/keiki/turn", content=raw, headers=headers)).status_code == 401
    assert (await send(client, {**payload, "agentId": "wrong"})).status_code == 403
    assert (await send(client, {**payload, "version": 2})).status_code == 400
    assert (await send(client, {**payload, "deadline": "2020-01-01T00:00:00Z"})).status_code == 400
    payload["keiki"]["turnUrl"] = "https://unexpected.test/turns/trace-123"
    assert (await send(client, payload)).json() == {"error": "unexpected_keiki_url"}


async def test_non_start_events_are_acknowledged(client: httpx.AsyncClient) -> None:
    for event in events():
        assert (await send(client, event)).status_code == 204
    test = {"type": "keiki.webhook.test", "version": 1, "test": True, "eventId": "test"}
    assert (await send(client, test)).status_code == 204


async def test_fast_ack_dedup_history_and_tool_reply(
    client: httpx.AsyncClient,
    routes: respx.MockRouter,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    completions: list[dict[str, Any]] = []

    async def model(request: httpx.Request) -> httpx.Response:
        completions.append(json.loads(request.content))
        if len(completions) == 1:
            started.set()
            await release.wait()
            return model_response(None, tool("store_hours", {"day": "saturday"}))
        return model_response("Yep! We're open Saturday from 11 am to 4 pm.")

    routes.post(MODEL).mock(side_effect=model)
    reply = routes.post(f"{TURN}/messages").respond(200, json={"ok": True, "messageId": "out-1"})
    complete, finished = record_complete(routes)
    payload = turn()
    assert (await asyncio.wait_for(send(client, payload), 1)).status_code == 202
    await asyncio.wait_for(started.wait(), 1)
    assert (await send(client, payload)).status_code == 202
    assert not reply.called
    release.set()
    await asyncio.wait_for(finished.wait(), 1)
    assert (await send(client, payload)).status_code == 202
    assert len(completions) == 2
    messages = completions[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == payload["instructions"]
    assert messages[3] == {"role": "assistant", "content": "Which day?"}
    assert "flagged" in messages[4]["content"]
    assert "msg-789" in messages[4]["content"]
    assert json.loads(completions[1]["messages"][-1]["content"]) == {
        "day": "saturday",
        "hours": "11 am to 4 pm",
    }
    assert_turn_call(
        reply, {"text": "Yep! We're open Saturday from 11 am to 4 pm.", "idempotencyKey": "reply"}
    )
    assert_turn_call(complete, {"status": "completed", "usage": {"model": MODEL_NAME}})


async def test_tapback_targets_latest_real_message_and_runs_once(
    client: httpx.AsyncClient,
    routes: respx.MockRouter,
) -> None:
    model = routes.post(MODEL).mock(
        side_effect=[
            model_response(
                None,
                tool("react_to_message", {"emoji": "bogus"}, "call_bad"),
                tool("react_to_message", {"emoji": "like"}),
                tool("react_to_message", {"emoji": "love"}, "call_2"),
            ),
            model_response("Done!"),
        ]
    )
    action = routes.post(f"{TURN}/actions").respond(200, json={"ok": True, "result": {}})
    routes.post(f"{TURN}/messages").respond(200, json={"ok": True})
    _, finished = record_complete(routes)
    payload = turn()
    payload["messages"].append(
        {"text": "notice", "messageId": "notice-1", "notice": {"text": "notice"}, "silent": True}
    )
    assert (await send(client, payload)).status_code == 202
    await asyncio.wait_for(finished.wait(), 1)
    assert_turn_call(
        action,
        {"action": "react", "messageId": "msg-789", "emoji": "like", "idempotencyKey": "tapback"},
    )
    tool_outputs = json.loads(model.calls.last.request.content)["messages"][-3:]
    assert ["error" in json.loads(result["content"]) for result in tool_outputs] == [
        True,
        False,
        True,
    ]


async def test_held_back_turn_captures_reply_but_does_not_offer_tapback(
    client: httpx.AsyncClient,
    routes: respx.MockRouter,
) -> None:
    model = routes.post(MODEL).mock(return_value=model_response("Saturday, 11 to 4."))
    reply = routes.post(f"{TURN}/messages").respond(200, json={"ok": True, "held": True})
    _, finished = record_complete(routes)
    assert (await send(client, {**turn(), "heldBack": True})).status_code == 202
    await asyncio.wait_for(finished.wait(), 1)
    tools = json.loads(model.calls.last.request.content)["tools"]
    assert [entry["function"]["name"] for entry in tools] == ["store_hours"]
    assert_turn_call(reply, {"text": "Saturday, 11 to 4.", "idempotencyKey": "reply"})


async def test_model_failure_still_completes(
    client: httpx.AsyncClient, routes: respx.MockRouter
) -> None:
    routes.post(MODEL).respond(503, json={"error": {"message": "sensitive upstream detail"}})
    reply = routes.post(f"{TURN}/messages")
    complete, finished = record_complete(routes)
    assert (await send(client, turn())).status_code == 202
    await asyncio.wait_for(finished.wait(), 1)
    assert not reply.called
    assert_turn_call(
        complete,
        {
            "status": "failed",
            "error": "Model did not produce a reply",
            "usage": {"model": MODEL_NAME},
        },
    )


async def test_silent_notice_only_turn_completes_without_a_reply(
    client: httpx.AsyncClient,
    routes: respx.MockRouter,
) -> None:
    model = routes.post(MODEL).mock(return_value=model_response("The background job finished."))
    messages = routes.post(f"{TURN}/messages").respond(200, json={"ok": True})
    complete, finished = record_complete(routes)
    payload = {
        **turn(),
        "silent": True,
        "messages": [
            {
                "text": "Background job finished",
                "notice": {"text": "Background job finished"},
                "silent": True,
            },
        ],
    }
    assert (await send(client, payload)).status_code == 202
    await asyncio.wait_for(finished.wait(), 1)
    assert not messages.called
    assert not model.called
    assert_turn_call(complete, {"status": "completed", "usage": {"model": MODEL_NAME}})


async def test_delivery_failure_is_not_retried(
    client: httpx.AsyncClient,
    routes: respx.MockRouter,
) -> None:
    routes.post(MODEL).mock(return_value=model_response("Hello!"))
    reply = routes.post(f"{TURN}/messages").respond(502, json={"error": "ambiguous delivery"})
    complete, finished = record_complete(routes)
    assert (await send(client, turn())).status_code == 202
    await asyncio.wait_for(finished.wait(), 1)
    assert reply.call_count == 1
    assert_turn_call(
        complete,
        {
            "status": "failed",
            "error": "message_delivery_failed: Keiki messages failed (HTTP 502)",
            "usage": {"model": MODEL_NAME},
        },
    )


@pytest.mark.parametrize("first_failure", [httpx.ReadTimeout("timed out"), 502])
async def test_completion_retries_transient_failures(
    routes: respx.MockRouter, first_failure: httpx.RequestError | int
) -> None:
    failure = httpx.Response(first_failure) if isinstance(first_failure, int) else first_failure
    complete = routes.post(f"{TURN}/complete").mock(
        side_effect=[failure, httpx.Response(200, json={"ok": True})]
    )
    async with httpx.AsyncClient() as http:
        await TurnClient(http, TURN, TOKEN).complete(model=MODEL_NAME)
    assert complete.call_count == 2
    first, second = complete.calls
    assert first.request.content == second.request.content
    assert first.request.headers["Authorization"] == second.request.headers["Authorization"]


@pytest.mark.parametrize("status, expected_calls", [(403, 1), (503, 2), (200, 1)])
async def test_completion_does_not_retry_past_limit_or_on_permanent_failure(
    routes: respx.MockRouter, status: int, expected_calls: int
) -> None:
    complete = routes.post(f"{TURN}/complete").respond(status, json={"ok": False})
    async with httpx.AsyncClient() as http:
        with pytest.raises(KeikiError):
            await TurnClient(http, TURN, TOKEN).complete()
    assert complete.call_count == expected_calls


@pytest.mark.parametrize("include_turn_id", [True, False])
async def test_cancellation_stops_inflight_model_without_sending(
    client: httpx.AsyncClient,
    routes: respx.MockRouter,
    include_turn_id: bool,
) -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def model(_request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return model_response("Never sent")

    routes.post(MODEL).mock(side_effect=model)
    reply = routes.post(f"{TURN}/messages")
    complete = routes.post(f"{TURN}/complete")
    assert (await send(client, turn())).status_code == 202
    await asyncio.wait_for(started.wait(), 1)
    body, headers = signed(events()[0])
    mismatch = {**headers, "Keiki-Turn-Id": "trace-wrong"}
    assert (await client.post("/keiki/turn", content=body, headers=mismatch)).status_code == 400
    if not include_turn_id:
        del headers["Keiki-Turn-Id"]
    assert (await client.post("/keiki/turn", content=body, headers=headers)).status_code == 204
    await asyncio.wait_for(stopped.wait(), 1)
    assert not reply.called
    assert not complete.called
