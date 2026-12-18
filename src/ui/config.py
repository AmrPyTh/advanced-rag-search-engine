from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping
from urllib.parse import urlparse


@dataclass(frozen=True)
class FrontendConfig:
    api_base_url: str = "http://127.0.0.1:8000"
    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        parsed = urlparse(self.api_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("RAG_API_BASE_URL must be an HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("RAG_API_BASE_URL must not contain credentials, query, or fragment")
        if self.connect_timeout_seconds <= 0 or self.read_timeout_seconds <= 0:
            raise ValueError("frontend HTTP timeouts must be positive")
        object.__setattr__(self, "api_base_url", self.api_base_url.rstrip("/"))

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "FrontendConfig":
        values = os.environ if environ is None else environ
        try:
            connect = float(values.get("RAG_UI_CONNECT_TIMEOUT_SECONDS", "5"))
            read = float(values.get("RAG_UI_READ_TIMEOUT_SECONDS", "120"))
        except ValueError as exc:
            raise ValueError("frontend HTTP timeouts must be numeric") from exc
        return cls(
            api_base_url=values.get("RAG_API_BASE_URL", "http://127.0.0.1:8000"),
            connect_timeout_seconds=connect,
            read_timeout_seconds=read,
        )
