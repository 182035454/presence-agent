"""On-demand provider reachability. Probes never send conversation data, images or speech."""
import asyncio
import base64
from contextlib import closing
import hashlib
import http.client
from ipaddress import ip_address
import json
import os
import re
import unicodedata
from time import monotonic
from urllib.parse import urlsplit

from .config import Settings, is_loopback_url


_TIMEOUT = 3.0
_MAX_CATALOG = 256 * 1024
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_READY = {"ready", "offline_replay", "offline_synthetic"}


def _public_host(host, secrets):
    if not host or any(k in host.casefold() for k in secrets):
        return None
    try:
        return str(ip_address(host)) if "%" not in host else None
    except ValueError:
        labels = host.rstrip(".").split(".")
        if len(host) <= 253 and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", s) for s in labels):
            return host
        return None


def _exchange(url, kind, headers):
    # http.client connects directly, does not use environment proxies or follow redirects.
    tls = url.scheme in {"https", "wss"}
    cls = http.client.HTTPSConnection if tls else http.client.HTTPConnection
    method = "HEAD" if kind in {"speech", "transcriptions"} else "GET"
    with closing(cls(url.hostname, url.port, timeout=_TIMEOUT)) as conn:
        conn.set_debuglevel(0)
        conn.request(method, url.path or "/", headers=headers)
        with conn.getresponse() as response:
            body = response.read(_MAX_CATALOG + 1) if kind in {"models", "health"} and response.status == 200 else b""
            return response.status, response.headers, body


def _interpret(kind, code, headers, body, model, nonce):
    if code in (401, 403):
        return "degraded", "auth_rejected"
    if 300 <= code < 400:
        return "degraded", "redirect_refused"
    if kind == "websocket" and code == 101:
        digest = hashlib.sha1((nonce + _WS_GUID).encode("ascii")).digest()
        accept = base64.b64encode(digest).decode("ascii")
        tokens = {v.strip().lower() for v in headers.get("Connection", "").split(",")}
        if (headers.get("Sec-WebSocket-Accept") == accept
                and headers.get("Upgrade", "").lower() == "websocket" and "upgrade" in tokens):
            return "ready", None
        return "degraded", "invalid_handshake"
    if kind == "speech":
        allowed = {m.strip().upper() for m in headers.get("Allow", "").split(",")}
        if 200 <= code < 300 or (code == 405 and "POST" in allowed):
            return "ready", None
    if kind == "models" and code == 200:
        if len(body) > _MAX_CATALOG:
            return "degraded", "catalog_too_large"
        try:
            doc = json.loads(body)
        except (ValueError, RecursionError):
            return "degraded", "invalid_catalog"
        items = doc.get("data") if isinstance(doc, dict) else None
        if not isinstance(items, list):
            return "degraded", "invalid_catalog"
        if any(isinstance(item, dict) and item.get("id") == model for item in items):
            return "ready", None
        return "degraded", "model_not_listed"
    return "degraded", "handshake_rejected" if kind == "websocket" else "endpoint_rejected"


def _health_document(code, body):
    if code == 200 and len(body) <= _MAX_CATALOG:
        try:
            doc = json.loads(body)
            if isinstance(doc, dict):
                return doc
        except (ValueError, RecursionError):
            pass
    return None


def _advertises_stt(health):
    capabilities = health.get("capabilities") if health else None
    return (isinstance(capabilities, dict) and health.get("ok") is True and capabilities.get("stt") is True
            and all(health.get(flag, True) is True for flag in ("stt", "stt_available", "asr_available", "asr_enabled")))


async def probe_providers(cfg: Settings, *, exchange=None) -> dict:
    send = _exchange if exchange is None else exchange
    def folded(value: str) -> str:
        return unicodedata.normalize("NFKC", value).casefold()

    secrets = tuple(folded(key.strip()) for key in (
        cfg.chat_api_key, cfg.vision_api_key, cfg.tts_api_key, cfg.stt_api_key, cfg.dashscope_api_key, cfg.admin_reset_token
    ) if key and key.strip())
    deadline = monotonic() + _TIMEOUT
    stt_url = cfg.local_stt_endpoint()
    shared_gate = (stt_url is not None and cfg.tts_provider == "jingjing"
                   and (not cfg.stt_base_url or cfg.stt_base_url == cfg.tts_base_url))
    shared_health = None

    async def probe_stt(known_health=None):
        if stt_url is None:
            return False
        key = cfg.stt_api_key.strip()
        headers = {"Authorization": "Bearer " + key} if key else {}
        async def request(path, kind):
            return await asyncio.wait_for(asyncio.to_thread(send, stt_url._replace(path=path), kind, headers),
                                          max(0.0, deadline - monotonic()))

        try:
            code, metadata, _ = await request(stt_url.path.rstrip("/") + "/audio/transcriptions", "transcriptions")
            allow = metadata.get("Allow", metadata.get("allow", ""))
            methods = {method.strip().upper() for method in allow.split(",")}
            if code == 200:
                return {"POST", "HEAD"} <= methods
            if not cfg.stt_base_url or code != 405 or "POST" not in methods:
                return False
            # Standalone ASR exposes a POST-only FastAPI route and reports model loading in /health.
            if known_health is None:
                code, _, body = await request("/health", "health")
                known_health = _health_document(code, body)
            return bool(known_health and known_health.get("stt") is True and known_health.get("ok", True) is True)
        except Exception:
            return False

    def safe_id(value):
        if not isinstance(value, str) or not 0 < len(value) <= 192:
            return None
        normalized = folded(value)
        if (not value[0].isalnum() or not all(c.isalnum() or c in "._:/-" for c in value)
                or not all(c.isalnum() or c in "._:/-" for c in normalized)
                or normalized.startswith(("sk-", "bearer")) or any(k in normalized for k in secrets)):
            return None
        return value

    async def one(channel):
        nonlocal shared_health
        start = monotonic()
        row = {"channel": channel, "host": None, "model": None}
        if channel == "tts":
            row["voice"] = None

        def finish(status, error_code=None):
            row.update(status=status, latency_ms=round((monotonic() - start) * 1000))
            if error_code:
                row["error_code"] = error_code
            return row

        mode = cfg.provider_mode
        if mode not in {"replay", "local", "cloud"}:
            return finish("misconfigured", "invalid_mode")
        if channel != "tts" and mode == "replay":
            return finish("offline_replay")
        if channel == "tts":
            provider = cfg.tts_provider
            if provider == "synthetic":
                return finish("offline_synthetic")
            if provider not in {"openai", "jingjing", "dashscope"}:
                return finish("misconfigured", "invalid_tts_provider")
            ws = provider == "dashscope"
            kind = "websocket" if ws else "speech"
            address = cfg.tts_ws_url if ws else cfg.tts_base_url
            key = cfg.dashscope_api_key if ws else cfg.tts_api_key
            row["model"] = safe_id(cfg.tts_model)
            row["voice"] = safe_id(cfg.effective_dashscope_voice() if ws else cfg.tts_voice)
        else:
            kind = "models"
            if channel == "chat":
                address, key, model = cfg.effective_chat_base_url(), cfg.chat_api_key, cfg.chat_model
            else:
                address, key, model = cfg.effective_vision_base_url(), cfg.vision_api_key, cfg.vision_model
            row["model"] = safe_id(model)

        try:
            url = urlsplit(address)
            row["host"] = _public_host(url.hostname, secrets)
            local = is_loopback_url(address)
            if url.hostname and mode in {"local", "replay"} and not local:
                return finish("blocked_non_loopback", "non_loopback")
            if kind == "websocket" and not key.strip():
                return finish("degraded", "missing_key_synthetic_fallback")
            schemes = {"ws", "wss"} if kind == "websocket" else {"http", "https"}
            if (url.scheme not in schemes or not row["host"] or url.port == 0 or url.username is not None
                    or url.password is not None or url.query or url.fragment or "\\" in address
                    or any(ord(c) <= 32 or ord(c) == 127 for c in address)):
                return finish("misconfigured", "invalid_endpoint")
            if kind == "models" and not local and not key.strip():
                return finish("misconfigured", "missing_key")
            if not local and key and url.scheme in {"http", "ws"}:
                return finish("misconfigured", "tls_required")
            if not row["model"] or (kind == "websocket" and not row["voice"]):
                return finish("misconfigured", "invalid_model_or_voice")
            headers = {"Authorization": "Bearer " + key.strip()} if key.strip() else {}
            nonce = ""
            if kind == "websocket":
                nonce = base64.b64encode(os.urandom(16)).decode("ascii")
                headers.update({"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13",
                                "Sec-WebSocket-Key": nonce})
            else:
                suffix = "/models" if kind == "models" else "/audio/speech"
                url = url._replace(path=url.path.rstrip("/") + suffix)
            response = await asyncio.wait_for(asyncio.to_thread(send, url, kind, headers), _TIMEOUT)
            if kind == "speech" and local and response[0] in (405, 501):
                # Check the same local gate without waking its GPU worker.
                if shared_gate:
                    shared_health = {}
                health_url = url._replace(path="/health")
                response = await asyncio.wait_for(
                    asyncio.to_thread(send, health_url, "health", headers), max(0, _TIMEOUT - (monotonic() - start))
                )
                code, _, body = response
                if code == 200:
                    health = _health_document(code, body)
                    if shared_gate and cfg.stt_api_key == cfg.tts_api_key:
                        shared_health = health or {}
                    if health is None or health.get("ok") is not True:
                        return finish("degraded", "invalid_health")
                    for field in ("backend_ready", "warming"):
                        if isinstance(health.get(field), bool):
                            row[field] = health[field]
                # A second 405 means the health path itself was rejected.
                if code != 200:
                    return finish("degraded", "health_rejected")
            status, error = _interpret(kind, *response, row["model"], nonce)
        except (asyncio.TimeoutError, TimeoutError):
            return finish("unreachable", "timeout")
        except (ValueError, UnicodeError):
            return finish("misconfigured", "invalid_endpoint")
        except Exception:
            return finish("unreachable", "connection_failed")
        return finish(status, error)

    async def speech_channels():
        if shared_gate:
            tts = await one("tts")
            if shared_health is not None:
                if cfg.stt_base_url and shared_health.get("gate") is not True and "stt" in shared_health:
                    return tts, await probe_stt(shared_health)
                return tts, _advertises_stt(shared_health)
            if tts["status"] != "ready":
                return tts, False
            return tts, await probe_stt()
        return await asyncio.gather(one("tts"), probe_stt())

    chat, vision, (tts, stt_ready) = await asyncio.gather(one("chat"), one("vision"), speech_channels())
    rows = (chat, vision, tts)
    return {"overall_ready": all(r["status"] in _READY for r in rows),
            "live_ready": all(r["status"] == "ready" and r.get("backend_ready", True) for r in rows),
            "is_replay": cfg.provider_mode == "replay",
            "capabilities": {"local_stt": stt_ready},
            "providers": {r["channel"]: r for r in rows}}
