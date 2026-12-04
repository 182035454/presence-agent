from dataclasses import dataclass, field
from pathlib import Path
import os
import re
from urllib.parse import SplitResult, urlparse, urlsplit
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
if os.getenv("PRESENCE_SKIP_DOTENV", "") != "1":
    load_dotenv(ROOT_DIR / ".env")

DEFAULT_CLOUD_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
)


def is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _default_llm_url(provider_mode: str, env_key: str) -> str:
    explicit = os.getenv(env_key, "").strip()
    if explicit:
        return explicit
    return DEFAULT_LOCAL_BASE_URL if provider_mode == "local" else DEFAULT_CLOUD_BASE_URL


def _parse_cors_origins() -> tuple[str, ...]:
    raw = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_CORS_ORIGINS
    items = tuple(item.strip() for item in raw.split(",") if item.strip())
    return items or DEFAULT_CORS_ORIGINS


def _resolve_data_dir() -> Path:
    raw = os.getenv("DATA_DIR", "./backend/data").strip() or "./backend/data"
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (ROOT_DIR / p).resolve()


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


_PROVIDER_MODE = os.getenv("PROVIDER_MODE", "replay").lower()


@dataclass(frozen=True)
class Settings:
    provider_mode: str = _PROVIDER_MODE
    chat_base_url: str = _default_llm_url(_PROVIDER_MODE, "CHAT_BASE_URL")
    chat_api_key: str = os.getenv("CHAT_API_KEY", "")
    chat_model: str = os.getenv("CHAT_MODEL", "qwen-flash-2025-07-28")

    vision_base_url: str = _default_llm_url(_PROVIDER_MODE, "VISION_BASE_URL")
    vision_api_key: str = os.getenv("VISION_API_KEY", "")
    vision_model: str = os.getenv("VISION_MODEL", "qwen3-vl-flash-2026-01-22")

    tts_provider: str = os.getenv("TTS_PROVIDER", "synthetic").lower()
    tts_base_url: str = os.getenv("TTS_BASE_URL", "http://127.0.0.1:9880/v1")
    tts_api_key: str = os.getenv("TTS_API_KEY", "")
    tts_ws_url: str = os.getenv("TTS_WS_URL", "wss://dashscope.aliyuncs.com/api-ws/v1/inference")
    dashscope_api_key: str = os.getenv("DASHSCOPE_API_KEY", "")
    tts_model: str = os.getenv("TTS_MODEL", "cosyvoice-v3-flash")
    tts_voice: str = os.getenv("TTS_VOICE", "auto")
    tts_speed: float = _env_float("TTS_SPEED", 1.0)

    stt_base_url: str = field(default_factory=lambda: os.getenv("STT_BASE_URL", "").strip())
    stt_api_key: str = field(default_factory=lambda: os.getenv("STT_API_KEY", "").strip(), repr=False)

    max_input_tokens: int = _env_int("MAX_INPUT_TOKENS", 2400)
    admin_reset_token: str = os.getenv("PRESENCE_ADMIN_RESET_TOKEN", "").strip()
    cors_origins: tuple[str, ...] = field(default_factory=_parse_cors_origins)
    data_dir: Path = field(default_factory=_resolve_data_dir)

    def effective_chat_base_url(self) -> str:
        if self.provider_mode == "local" and self.chat_base_url == DEFAULT_CLOUD_BASE_URL:
            return DEFAULT_LOCAL_BASE_URL
        return self.chat_base_url

    def effective_vision_base_url(self) -> str:
        if self.provider_mode == "local" and self.vision_base_url == DEFAULT_CLOUD_BASE_URL:
            return DEFAULT_LOCAL_BASE_URL
        return self.vision_base_url

    def local_stt_endpoint(self) -> SplitResult | None:
        address = self.stt_base_url or (self.tts_base_url if self.tts_provider == "jingjing" else "")
        try:
            url = urlsplit(address)
            if (url.scheme not in ("http", "https") or not re.fullmatch(
                    r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]+)?", url.netloc, re.IGNORECASE)
                    or not address.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in address)
                    or any(c in address for c in "\\?#") or url.port == 0):
                return None
            # An audio upload must never depend on resolving a hostname through DNS.
            host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
            return url._replace(netloc=f"{host}:{url.port}" if url.port else host)
        except ValueError:
            return None

    def effective_dashscope_voice(self) -> str:
        voice = (self.tts_voice or "").strip()
        if not voice or voice.lower() == "auto":
            return "longanyang"
        return voice

    def endpoint_summary(self) -> dict[str, str]:
        chat_url = self.effective_chat_base_url()
        vision_url = self.effective_vision_base_url()
        if self.provider_mode == "replay":
            chat_host = "offline:replay"
            vision_host = "offline:replay"
        else:
            chat_host = urlparse(chat_url).netloc or chat_url
            vision_host = urlparse(vision_url).netloc or vision_url

        if self.tts_provider == "dashscope" and self.dashscope_api_key:
            host = urlparse(self.tts_ws_url).netloc or self.tts_ws_url
            if self.provider_mode in ("local", "replay") and not is_loopback_url(self.tts_ws_url):
                tts_host = f"blocked:non-loopback({host})"
            else:
                tts_host = host
        elif self.tts_provider in ("openai", "jingjing") and self.tts_base_url:
            host = urlparse(self.tts_base_url).netloc or self.tts_base_url
            if self.provider_mode in ("local", "replay") and not is_loopback_url(self.tts_base_url):
                tts_host = f"blocked:non-loopback({host})"
            else:
                tts_host = host
        else:
            tts_host = "offline:synthetic"

        return {
            "provider_mode": self.provider_mode,
            "tts_provider": self.tts_provider,
            "chat_host": chat_host,
            "vision_host": vision_host,
            "tts_host": tts_host,
        }


settings = Settings()
