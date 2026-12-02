# How do I connect my AI agent to iMessage?

Connect your Python AI agent to iMessage with Keiki: point a Keiki agent at your Python server, and Keiki sends it signed turns and delivers its replies in the same conversation.

Put your product in iMessage. Your code, model, and tools stay on your server; Keiki runs the line, conversation, and team inbox.

<!-- Add the live demo when it is recorded: https://www.youtube.com/watch?v=VIDEO_ID -->
<!-- Add "Text it now" only when a real inbox line and join code replace K-XXXX. -->

## How do I run the Python starter?

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Python 3.11 or later.

```sh
git clone https://github.com/Mail-0/imessage-python-agent.git
cd imessage-python-agent
cp .env.example .env
uv sync --locked
uv run --env-file .env uvicorn imessage_agent.app:create_app --factory --port 8000
```

Fill in `OPENAI_API_KEY` and `KEIKI_SIGNING_SECRET` before starting the server. Edit `OPENAI_MODEL` if needed. The app listens for `POST /keiki/turn`; `GET /` is the health check.

## How do I deploy it and attach my iMessage line?

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Mail-0/imessage-python-agent)

1. Deploy with Render or run the included Dockerfile on a long-lived host. For local development, expose your port with a public HTTPS tunnel. Use the final URL, including `/keiki/turn`, without a redirect.
2. In Keiki, create or select an external agent, then [configure push mode](https://onkeiki.com/docs/external-harness#configure-an-agent) with that URL. Generate the agent's signing secret and set `KEIKI_SIGNING_SECRET` on your host. Set `KEIKI_AGENT_ID` to the agent ID to pin the receiver to it. Set the model credentials and restart the server.
3. [Attach an iMessage line](https://onkeiki.com/docs/channels#imessage-lines) and text it. Try “Are you open Saturday?” The demo agent looks up the example shop's hours. Try “Give this message a thumbs up” on an iMessage line that supports tapbacks.

## How does a text reach my Python agent?

Keiki sends a signed external-harness turn with the current messages and recent conversation history. The server verifies the raw JSON bytes and timestamp, acknowledges the request, then calls the model in the background. The model can look up shop hours or send a requested tapback to the latest inbound text. The server sends the answer and closes the turn with its short-lived bearer token. It does not need a Keiki management API key at runtime.

| File | What to replace |
| --- | --- |
| [`imessage_agent/agent.py`](imessage_agent/agent.py) | The prompt, demo shop hours, and tool loop. Keep the wire code and call your own Python agent here. |
| [`imessage_agent/app.py`](imessage_agent/app.py) | Signed dispatch, duplicate suppression, cancellation, and turn lifecycle. |
| [`imessage_agent/keiki.py`](imessage_agent/keiki.py) | Turn-scoped reply, tapback, and completion requests. |

Run the local tests and static checks without API keys:

```sh
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

## FAQ

### Can I keep my existing Python agent or use OpenRouter?

Yes. Replace `run_agent` with a call to your agent that returns the reply text. For an OpenAI-compatible provider, set `OPENAI_BASE_URL` to its API base and use its key and a model that supports function calling. For OpenRouter, use `https://openrouter.ai/api/v1` with the model's OpenRouter identifier.

### Does my model key go to Keiki?

No. The server sends it only to your configured model endpoint. The Keiki signing secret verifies incoming dispatches; the short-lived turn token authorizes replies, actions, and completion. Do not put either credential in a prompt or log.

### Why use a long-lived process?

The receiver acknowledges a turn before running it. In-flight work and duplicate suppression live in memory, so run one worker and one replica for the starter. A restart can interrupt accepted work. For multiple replicas or restart-safe processing, use a durable queue and shared turn deduplication.

### What does this starter support on iMessage?

It sends plain-text replies and can send a requested tapback on eligible conversations. Keiki's line integration handles provider typing where available; this server does not control it. The starter acknowledges arrival events without merging them into the running model request, so Keiki can queue those messages for a later turn. It does not forward attachment bytes to the model.

## Links

- [Keiki template](https://onkeiki.com/templates/imessage-python-agent?ref=gh-imessage-python-agent)
- [External harness docs](https://onkeiki.com/docs/external-harness)
- [iMessage line setup](https://onkeiki.com/docs/channels#imessage-lines)

## License

[MIT](LICENSE).
