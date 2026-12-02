import hmac
import re
import time
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, Field, StringConstraints, TypeAdapter

NonEmpty = Annotated[str, StringConstraints(min_length=1)]
TurnId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
SIGNATURE_TOLERANCE = 300


def valid_signature(raw: bytes, header: str, secret: str, *, now: float | None = None) -> bool:
    timestamps: list[str] = []
    signatures: list[str] = []
    for part in header.split(","):
        name, separator, value = part.strip().partition("=")
        if not separator:
            return False
        if name.strip() == "t":
            timestamps.append(value.strip())
        elif name.strip() == "v1":
            signatures.append(value.strip())
    if len(timestamps) != 1 or not signatures:
        return False
    timestamp = timestamps[0]
    if not re.fullmatch(r"[0-9]{1,16}", timestamp):
        return False
    if abs((time.time() if now is None else now) - int(timestamp)) > SIGNATURE_TOLERANCE:
        return False
    if not all(re.fullmatch(r"[0-9a-fA-F]{64}", signature) for signature in signatures):
        return False

    expected = hmac.digest(secret.encode(), timestamp.encode() + b"." + raw, "sha256")
    return any(hmac.compare_digest(expected, bytes.fromhex(value)) for value in signatures)


class Screening(BaseModel):
    flagged: bool


class Notice(BaseModel):
    text: str


class Message(BaseModel):
    text: str
    content: str | None = None
    message_id: NonEmpty | None = Field(default=None, alias="messageId")
    screening: Screening | None = None
    notice: Notice | None = None
    silent: bool = False


class HistoryEntry(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Links(BaseModel):
    api_base: NonEmpty = Field(alias="apiBase")
    turn_url: NonEmpty = Field(alias="turnUrl")
    mcp_url: NonEmpty = Field(alias="mcpUrl")


class Channel(BaseModel):
    channel: NonEmpty


class TurnIdentity(BaseModel):
    turn_id: TurnId = Field(alias="turnId")
    agent_id: NonEmpty = Field(alias="agentId")
    conversation_id: NonEmpty = Field(alias="conversationId")


class Turn(TurnIdentity):
    type: Literal["keiki.turn"]
    version: Literal[1]
    held_back: bool = Field(alias="heldBack")
    silent: bool
    quiet_loop: bool = Field(alias="quietLoop")
    channel: Channel
    messages: list[Message]
    history: list[HistoryEntry]
    context: dict[str, object]
    instructions: str
    keiki: Links
    deadline: AwareDatetime


class Arrival(TurnIdentity):
    type: Literal["keiki.turn.arrival"]
    version: Literal[1]
    held_back: bool = Field(alias="heldBack")
    channel: NonEmpty
    keiki: Links
    sequence: Annotated[int, Field(gt=0)]
    messages: list[Message]


class Cancellation(TurnIdentity):
    type: Literal["keiki.turn.cancelled"]


class ReactionDetail(BaseModel):
    emoji: str | None
    removed: bool
    message_id: NonEmpty | None = Field(alias="messageId")
    on: Literal["inbound", "outbound"]


class Reaction(BaseModel):
    type: Literal["keiki.reaction"]
    version: Literal[1]
    event_id: NonEmpty = Field(alias="eventId")
    agent_id: NonEmpty = Field(alias="agentId")
    conversation_id: NonEmpty = Field(alias="conversationId")
    occurred_at: AwareDatetime = Field(alias="occurredAt")
    reaction: ReactionDetail


class WebhookTest(BaseModel):
    type: Literal["keiki.webhook.test"]
    version: Literal[1]
    event_id: NonEmpty = Field(alias="eventId")
    test: Literal[True]


Dispatch = Annotated[
    Turn | Arrival | Cancellation | Reaction | WebhookTest, Field(discriminator="type")
]
DISPATCH: TypeAdapter[Dispatch] = TypeAdapter(Dispatch)
