FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev
COPY imessage_agent ./imessage_agent
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
USER 65532
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn imessage_agent.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
