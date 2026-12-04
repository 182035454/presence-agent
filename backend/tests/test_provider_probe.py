import asyncio
import base64
import hashlib
import http.client
from io import BytesIO
import json
import logging
import threading

import httpx
import pytest

from app import main, provider_probe as probe
from app.config import DEFAULT_CLOUD_BASE_URL, Settings


def config(mode="replay", provider="synthetic", **changes):
    base = dict(provider_mode=mode, tts_provider=provider,
                chat_base_url="http://127.0.0.1:8101/v1", vision_base_url="http://localhost:8102/v1",
                tts_base_url="http://[::1]:8103/v1", tts_ws_url="wss://speech.example.test/inference",
                chat_model="chat-model", vision_model="vision-model", tts_model="tts-model", tts_voice="auto",
                chat_api_key="", vision_api_key="", tts_api_key="", dashscope_api_key="", admin_reset_token="")
    return Settings(**(base | changes))


@pytest.fixture(autouse=True)
def no_wire(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("Unexpected provider connection")
    for cls in (http.client.HTTPConnection, http.client.HTTPSConnection):
        monkeypatch.setattr(cls, "connect", forbid)


def run(cfg, send=None):
    return asyncio.run(probe.probe_providers(cfg, exchange=send))


def forbidden(*args):
    pytest.fail("Guarded endpoint reached the transport")


def test_replay_and_synthetic_do_not_dial():
    out = run(config(), forbidden)
    assert out["overall_ready"] is True
    assert out["is_replay"] is True and out["live_ready"] is False
    rows = out["providers"]
    assert {k: r["status"] for k, r in rows.items()} == {
        "chat": "offline_replay", "vision": "offline_replay", "tts": "offline_synthetic"}
    for channel, row in rows.items():
        assert row["channel"] == channel and row["latency_ms"] >= 0
        assert set(row) == {"channel", "host", "model", "latency_ms", "status"} | ({"voice"} if channel == "tts" else set())


@pytest.mark.parametrize("mode", ["local", "replay"])
@pytest.mark.parametrize("provider", ["openai", "jingjing", "dashscope"])
def test_remote_in_restricted_modes(mode, provider):
    cloud = "https://outside.example.test/v1"
    out = run(config(mode, provider, chat_base_url=cloud, vision_base_url=cloud, tts_base_url=cloud), forbidden)
    assert not out["overall_ready"]
    rows = out["providers"]
    assert rows["tts"]["status"] == "blocked_non_loopback"
    for name in ("chat", "vision"):
        assert rows[name]["status"] == ("offline_replay" if mode == "replay" else "blocked_non_loopback")


@pytest.mark.parametrize("provider", ["openai", "jingjing"])
@pytest.mark.parametrize("head_status", [405, 501])
def test_replay_probes_only_local_tts(provider, head_status, monkeypatch):
    calls = []
    class Reply(BytesIO):
        headers = {"Allow": "POST"}
    class Direct:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("::1", 8103) and timeout <= 5
        def set_debuglevel(self, value):
            assert value == 0
        def request(self, method, path, headers):
            calls.append((method, path))
        def getresponse(self):
            reply = Reply(b'{"ok":true,"backend_ready":false,"warming":true}')
            reply.status = head_status if calls[-1][0] == "HEAD" else 200
            return reply
        def close(self):
            pass
    monkeypatch.setenv("HTTP_PROXY", "http://forbidden.example.test:8888")
    monkeypatch.setattr(probe.http.client, "HTTPConnection", Direct)
    out = run(config("replay", provider))
    assert calls == [("HEAD", "/v1/audio/speech"), ("GET", "/health")]
    assert out["overall_ready"] and out["providers"]["tts"]["status"] == "ready"
    assert out["providers"]["tts"]["backend_ready"] is False
    assert out["providers"]["tts"]["warming"] is True
    assert not out["live_ready"]


def test_independent_effective_endpoints_and_concurrency():
    barrier = threading.Barrier(3)
    expected = {"127.0.0.1": "chat-model", "localhost": "vision-model"}
    def send(url, kind, headers):
        barrier.wait(timeout=2)
        if kind == "speech":
            return 204, {}, b""
        assert url.path == "/v1/models" and not headers
        if url.hostname == "127.0.0.1":
            assert url.port == 11434
        return 200, {}, json.dumps({"data": [{"id": expected[url.hostname]}]}).encode()
    out = run(config("local", "jingjing", chat_base_url=DEFAULT_CLOUD_BASE_URL), send)
    assert out["overall_ready"]
    assert out["live_ready"] and not out["is_replay"]
    assert out["providers"]["vision"]["model"] == "vision-model"


@pytest.mark.parametrize("health", [(200, {}, b'{"ok":false}'), (503, {}, b"private diagnostic")])
def test_rejected_local_health_does_not_report_a_live_voice(health):
    def send(url, kind, headers):
        if kind == "speech":
            return 501, {}, b""
        assert kind == "health" and url.path == "/health"
        return health
    out = run(config("replay", "jingjing"), send)
    assert not out["live_ready"] and not out["overall_ready"]
    assert out["providers"]["tts"]["status"] == "degraded"
    assert "private diagnostic" not in json.dumps(out)


def test_cloud_keys_and_catalogs_are_independent():
    def send(url, kind, headers):
        assert url.hostname == "chat.example.test" and headers == {"Authorization": "Bearer example-chat-key"}
        return 200, {}, b'{"data":[{"id":"chat-model"}]}'
    out = run(config("cloud", chat_base_url="https://chat.example.test/v1", chat_api_key="example-chat-key",
                     vision_base_url="https://vision.example.test/v1"), send)
    assert not out["overall_ready"]
    assert out["providers"]["chat"]["status"] == "ready"
    assert out["providers"]["vision"]["error_code"] == "missing_key"


@pytest.mark.parametrize(("code", "body", "error"), [
    (302, b"", "redirect_refused"), (401, b"", "auth_rejected"),
    (200, b"private-error", "invalid_catalog"), (200, b'{"data":[]}', "model_not_listed"),
    (200, b"x" * (256 * 1024 + 1), "catalog_too_large")], ids=["redirect", "invalid-key", "bad-json", "absent-model", "oversize"])
def test_responses_only_return_safe_codes(code, body, error):
    def send(*args):
        return code, {"Location": "https://outside.example.test/private-error"}, body
    out = run(config("local"), send)
    assert not out["overall_ready"] and out["providers"]["vision"]["error_code"] == error
    assert "private-error" not in json.dumps(out)


def test_dashscope_missing_key_and_auto_voice():
    def send(url, *args):
        assert url.scheme != "wss"
        return 200, {}, b'{"data":[]}'
    row = run(config("cloud", "dashscope"), send)["providers"]["tts"]
    assert (row["status"], row["error_code"], row["voice"]) == ("degraded", "missing_key_synthetic_fallback", "longanyang")


@pytest.mark.parametrize(("valid", "status"), [(True, "ready"), (False, "degraded")])
def test_dashscope_upgrade_only(valid, status):
    def send(url, kind, headers):
        if kind != "websocket":
            return 200, {}, b'{"data":[{"id":"chat-model"},{"id":"vision-model"}]}'
        assert url.scheme == "wss" and headers["Authorization"] == "Bearer example-dash-key"
        assert headers["Upgrade"] == "websocket" and headers["Sec-WebSocket-Version"] == "13"
        digest = hashlib.sha1((headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        return 101, {"Upgrade": "websocket", "Connection": "Upgrade",
                     "Sec-WebSocket-Accept": base64.b64encode(digest).decode() if valid else "wrong"}, b""
    out = run(config("cloud", "dashscope", dashscope_api_key="example-dash-key", tts_voice="custom-voice"), send)
    assert out["providers"]["tts"]["status"] == status and out["providers"]["tts"]["voice"] == "custom-voice"
    assert out["overall_ready"] == valid


@pytest.mark.parametrize("address", ["https://user:private-token@svc.example.test/v1",
                                     "https://svc.example.test/v1?auth=private-token", "http://[bad",
                                     "https://svc.example.test:99999/v1"])
def test_invalid_urls_never_dial_or_disclose(address, caplog):
    caplog.set_level(logging.DEBUG)
    cfg = config("cloud", chat_base_url=address, vision_base_url=address, chat_api_key="private-token")
    out = run(cfg, forbidden)
    assert out["providers"]["chat"]["status"] == "misconfigured"
    assert "private-token" not in json.dumps(out) + caplog.text


@pytest.mark.parametrize(("exc", "error"), [(TimeoutError, "timeout"), (OSError, "connection_failed")])
def test_exceptions_and_metadata_are_redacted(exc, error, caplog):
    def send(*args):
        raise exc("Authorization: Bearer private-token private dialog")
    caplog.set_level(logging.DEBUG)
    out = run(config("local", "openai", chat_api_key="private-token", tts_voice="private-token"), send)
    assert out["providers"]["chat"]["error_code"] == error and out["providers"]["tts"]["voice"] is None
    assert "private" not in json.dumps(out) + caplog.text


def test_aggregate_deadline(monkeypatch):
    event = threading.Event()
    async def scenario():
        monkeypatch.setattr(probe, "_TIMEOUT", 0.05)
        try:
            out = await asyncio.wait_for(probe.probe_providers(config("local", "jingjing"),
                                        exchange=lambda *args: event.wait(2)), 0.5)
            assert all(r["error_code"] == "timeout" for r in out["providers"].values())
        finally:
            event.set()
    asyncio.run(scenario())


def test_round1_bug10_unicode_model_and_voice_names_survive_the_probe():
    names = {"chat": "文字模型-甲2", "vision": "图像模型-乙3", "tts": "语音模型-丙4"}
    voice = "温柔"
    cfg = config("local", "openai", chat_model=names["chat"], vision_model=names["vision"],
                 tts_model=names["tts"], tts_voice=voice, stt_base_url="")

    def exchange(url, kind, headers):
        if kind == "speech":
            return 204, {}, b""
        assert kind == "models"
        catalog = {"data": [{"id": names["chat"]}, {"id": names["vision"]}]}
        return 200, {}, json.dumps(catalog, ensure_ascii=False).encode()

    result = run(cfg, exchange)
    rows = result["providers"]
    assert {k: (row["model"], row["status"]) for k, row in rows.items()} == {
        k: (name, "ready") for k, name in names.items()
    }
    assert rows["tts"]["voice"] == voice


@pytest.mark.parametrize("identifier", [
    pytest.param("safe-fixture-probe-947-v2", id="ascii-embedded-secret"),
    pytest.param("测试-FiXtUrE-PrObE-947-音色", id="embedded-secret"),
    pytest.param("音色-ＦＩＸＴＵＲＥ-ＰＲＯＢＥ-９４７-乙", id="fullwidth-embedded-secret"),
    pytest.param("测试音色\n伪造换行", id="newline"),
    pytest.param("测试音色\u202e倒序", id="bidi-control"),
    pytest.param("音" * 193, id="too-long"),
    pytest.param("sk-测试", id="key-prefix"),
    pytest.param("Bearer中文", id="auth-prefix"),
])
def test_round1_bug10_unsafe_identifiers_are_never_published(identifier, caplog):
    secret = "fixture-probe-947"
    cfg = config("local", "openai", chat_model=identifier, vision_model=identifier,
                 tts_model=identifier, tts_voice=identifier, admin_reset_token=secret, stt_base_url="")
    caplog.set_level(logging.DEBUG)
    result = run(cfg, forbidden)
    rows = result["providers"]
    assert all(row["model"] is None for row in rows.values()) and rows["tts"]["voice"] is None
    public = json.dumps(result, ensure_ascii=False) + caplog.text
    assert secret not in public.casefold() and identifier not in public


def test_route_uses_client_peer_and_leaves_health_light(monkeypatch):
    calls = []
    async def fake(cfg):
        calls.append(1)
        return await probe.probe_providers(config(), exchange=forbidden)
    monkeypatch.setattr(main, "probe_providers", fake)
    async def scenario():
        for peer in ("198.51.100.7", "127.0.0.1", "::1"):
            transport = httpx.ASGITransport(app=main.app, client=(peer, 40000))
            async with httpx.AsyncClient(transport=transport, base_url="http://test", trust_env=False) as client:
                count = len(calls)
                assert (await client.get("/health")).status_code == 200 and len(calls) == count
                response = await client.get("/api/health/providers", headers={"X-Forwarded-For": "127.0.0.1"})
                if peer == "198.51.100.7":
                    assert response.status_code == 403 and len(calls) == count
                else:
                    assert response.status_code == 200 and response.json()["overall_ready"] and len(calls) == count + 1
    asyncio.run(scenario())
