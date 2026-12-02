import os
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    signing_secret: str
    openai_api_key: str
    model: str = "gpt-4.1-mini"
    openai_base_url: str | None = None
    keiki_api_base: str = "https://onkeiki.com/api/v1"
    agent_id: str | None = None

    def __post_init__(self) -> None:
        url = urlsplit(self.keiki_api_base)
        local = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (
            (url.scheme != "https" and not (local and url.scheme == "http"))
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path.rstrip("/") != "/api/v1"
        ):
            raise ValueError("KEIKI_API_BASE must be an HTTPS Keiki /api/v1 URL (or local HTTP)")
        object.__setattr__(self, "keiki_api_base", self.keiki_api_base.rstrip("/"))

    @classmethod
    def from_env(cls) -> "Settings":
        def required(name: str) -> str:
            value = os.getenv(name)
            if not value:
                raise RuntimeError(f"Set {name} before starting the agent")
            return value

        return cls(
            signing_secret=required("KEIKI_SIGNING_SECRET"),
            openai_api_key=required("OPENAI_API_KEY"),
            model=os.getenv("OPENAI_MODEL") or "gpt-4.1-mini",
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            keiki_api_base=os.getenv("KEIKI_API_BASE") or "https://onkeiki.com/api/v1",
            agent_id=os.getenv("KEIKI_AGENT_ID") or None,
        )
