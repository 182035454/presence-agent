"""D06 through the ASGI entry points. Only the upstream gate is simulated."""
import asyncio
from dataclasses import replace
import io
import json
import logging
import struct
import wave

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.routing import Route

from app import main, provider_probe
from app.config import Settings


ROUTE = "/api/stt/transcribe"
PATH = ROUTE + "?mode_epoch=7"
HEADERS = {"X-Control-Token": "fixture-controller", "Content-Type": "audio/wav"}
LIMIT = 10 * 1024 * 1024


def wav(samples=10, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(b"\x01\x00" * samples)
    return buf.getvalue()


@pytest.fixture
def cfg():
    return Settings(provider_mode="replay", tts_provider="synthetic", stt_base_url="http://localhost:8104/v1",
                    tts_api_key="unused-tts-secret", stt_api_key="fixture-stt-key")


def handler_app(cfg, authorize=lambda token, epoch: token == "fixture-controller" and epoch == 7, **options):
    from app.local_stt import handle_local_stt

    async def route(request):
        return await handle_local_stt(request, cfg, authorize=authorize, **options)

    return Starlette(routes=[Route(ROUTE, route, methods=["POST"])])


def upstream(monkeypatch, respond):
    from app import local_stt

    def open_client(**options):
        assert options["trust_env"] is False and options["follow_redirects"] is False
        return httpx.AsyncClient(**options, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(local_stt, "AsyncClient", open_client)


def forbidden(*args):
    pytest.fail("a guarded request reached the upstream")


def client(app, peer="127.0.0.1"):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 40001)),
        base_url="http://local.test", trust_env=False,
    )


def test_provider_health_negotiates_stt_without_sending_audio(monkeypatch):
    cfg = Settings(provider_mode="replay", tts_provider="jingjing", tts_base_url="http://127.0.0.1:8103/v1")
    monkeypatch.setattr(main, "settings", cfg)
    calls = []

    def gate(url, kind, headers):
        calls.append((kind, url.path))
        if kind == "speech":
            return 405, {}, b""
        assert kind == "health"
        return 200, {}, b'{"ok":true,"capabilities":{"stt":true},"stt_available":true,"debug":"private upstream data"}'

    monkeypatch.setattr(provider_probe, "_exchange", gate)

    async def check():
        async with client(main.app) as api:
            result = await api.get("/api/health/providers")
        assert result.status_code == 200
        health = result.json()
        assert set(health["providers"]) == {"chat", "vision", "tts"}
        assert health.get("capabilities", {}).get("local_stt") is True
        assert "private upstream data" not in result.text
        assert calls == [("speech", "/v1/audio/speech"), ("health", "/health")]

    asyncio.run(check())


def test_authorized_wav_goes_only_to_the_local_gate_and_returns_text(cfg, monkeypatch):
    async def gate(request):
        assert str(request.url) == "http://127.0.0.1:8104/v1/audio/transcriptions"
        assert request.headers["authorization"] == "Bearer fixture-stt-key"
        assert "X-Control-Token" not in request.headers
        assert request.method == "POST"
        assert request.headers["content-type"] == "audio/wav"
        assert await request.aread() == wav()
        return httpx.Response(200, json={"text": "  你好  ", "debug": "private diagnostic"})

    monkeypatch.setenv("HTTP_PROXY", "http://forbidden.invalid:8111")
    upstream(monkeypatch, gate)

    async def check():
        async with client(handler_app(cfg)) as api:
            result = await api.post(PATH, content=wav(), headers=HEADERS)
        assert result.status_code == 200
        assert result.json() == {"text": "你好", "mode_epoch": 7}
        assert result.headers.get("cache-control") == "no-store"

    asyncio.run(check())


@pytest.mark.parametrize("empty", ["", " \t\r\n"])
def test_successful_no_speech_does_not_surface_as_an_unavailable_whisper(cfg, monkeypatch, empty):
    upstream(monkeypatch, lambda req: httpx.Response(200, json={"text": empty}))

    async def check():
        async with client(handler_app(cfg)) as api:
            result = await api.post(PATH, content=wav(), headers=HEADERS)
        assert result.status_code == 200
        assert result.json() == {"text": "", "mode_epoch": 7}

    asyncio.run(check())


@pytest.mark.parametrize(("code", "allow", "expected"), [
    (200, "POST, HEAD", True), (200, "head, post", True), (404, "POST, HEAD", False),
    (200, "", False), (200, "HEAD, GET", False), (307, "POST, HEAD", False),
])
def test_current_gate_advertises_transcription_with_head_on_the_exact_path(cfg, monkeypatch, code, allow, expected):
    cfg = replace(cfg, stt_base_url="", tts_provider="jingjing", tts_base_url="http://127.0.0.1:8104/v1",
                  stt_api_key="", tts_api_key="")
    monkeypatch.setattr(main, "settings", cfg)
    calls = []

    # Exercise the actual method selection. This fixture accepts no audio and starts no service.
    class Gate:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 8104)

        def request(self, method, path, headers):
            calls.append((method, path))
            assert not headers

        def getresponse(self):
            reply = io.BytesIO()
            reply.status, reply.headers = (code, {"Allow": allow}) if calls[-1][1].endswith("/transcriptions") else (200, {})
            return reply

        def set_debuglevel(self, level): pass
        def close(self): pass

    monkeypatch.setattr(provider_probe.http.client, "HTTPConnection", Gate)

    async def check():
        async with client(main.app) as api:
            result = (await api.get("/api/health/providers")).json()
        assert result["capabilities"]["local_stt"] is expected
        assert set(result["providers"]) == {"chat", "vision", "tts"} and result["overall_ready"]
        assert calls == [("HEAD", "/v1/audio/speech"), ("HEAD", "/v1/audio/transcriptions")]

    asyncio.run(check())


@pytest.mark.parametrize("advertised", [
    {}, {"stt_available": True}, {"capabilities": {"stt": False}, "stt_available": True},
    {"capabilities": {"stt": True}, "stt_available": False},
])
def test_old_gate_without_enabled_stt_probes_only_speech_and_health(cfg, advertised):
    cfg = replace(cfg, stt_base_url="", stt_api_key="", tts_api_key="", tts_provider="jingjing")
    calls = []

    def gate(url, kind, headers):
        calls.append((kind, url.path))
        if kind == "speech":
            return 501, {}, b""
        return 200, {}, json.dumps({"ok": True, **advertised}).encode()

    result = asyncio.run(provider_probe.probe_providers(cfg, exchange=gate))
    assert result["capabilities"]["local_stt"] is False
    assert calls == [("speech", "/v1/audio/speech"), ("health", "/health")]


@pytest.mark.parametrize(("head", "allow", "health_code", "health", "expected", "reads_health"), [
    (405, "POST", 200, {"stt": True}, True, True),
    (405, "POST", 200, {"stt": False}, False, True),
    (405, "POST", 200, {"ok": True}, False, True),
    (405, "POST", 200, {"stt": "true"}, False, True),
    (405, "POST", 302, {"stt": True}, False, True),
    (405, "HEAD", 200, {"stt": True}, False, False),
    (404, "POST", 200, {"stt": True}, False, False),
])
def test_explicit_fastapi_requires_both_the_post_route_and_loaded_asr(cfg, head, allow, health_code,
                                                                     health, expected, reads_health):
    requests = []

    def server(url, kind, headers):
        assert url.hostname == "127.0.0.1" and url.port == 8104
        assert headers == {"Authorization": "Bearer fixture-stt-key"}
        requests.append((kind, url.path))
        if kind == "transcriptions":
            return head, {"Allow": allow}, b""
        return health_code, {}, json.dumps(health).encode()

    result = asyncio.run(provider_probe.probe_providers(cfg, exchange=server))
    assert result["capabilities"]["local_stt"] is expected
    expected_calls = [("transcriptions", "/v1/audio/transcriptions")]
    if reads_health:
        expected_calls.append(("health", "/health"))
    assert requests == expected_calls


def test_exactly_ten_mib_is_valid_and_has_no_multipart_overhead(cfg, monkeypatch):
    body = wav((LIMIT - 44) // 2)
    assert len(body) == LIMIT

    async def gate(request):
        assert request.headers["Content-Type"] == "audio/wav"
        assert int(request.headers["Content-Length"]) == LIMIT
        assert await request.aread() == body
        return httpx.Response(200, json={"text": "收到"})

    upstream(monkeypatch, gate)

    async def check():
        async with client(handler_app(cfg)) as api:
            assert (await api.post(PATH, content=body, headers=HEADERS)).status_code == 200

    asyncio.run(check())


def test_only_an_absent_epoch_uses_the_route_snapshot(cfg, monkeypatch):
    calls = []

    async def gate(request):
        calls.append(1)
        return httpx.Response(200, json={"text": "收到"})

    upstream(monkeypatch, gate)

    async def check():
        async with client(handler_app(cfg, default_epoch=7)) as api:
            good = await api.post(ROUTE, content=wav(), headers=HEADERS)
            assert good.status_code == 200 and good.json()["mode_epoch"] == 7
            for query in ("mode_epoch=", "mode_epoch=7&mode_epoch=7", "mode_epoch=+7", "mode_epoch=0",
                          "mode_epoch=-2", "mode_epoch=false", "mode_epoch=6"):
                bad = await api.post(ROUTE + "?" + query, content=wav(), headers=HEADERS)
                assert bad.status_code in (400, 403, 409)
            for headers in ({"Authorization": "Bearer fixture-controller"}, {"X-Control-Token": "observer"}):
                bad = await api.post(PATH, content=wav(), headers={"Content-Type": "audio/wav", **headers})
                assert bad.status_code == 403
            assert len(calls) == 1

    asyncio.run(check())


@pytest.mark.parametrize("damage", ["garbage", "truncated", "fake-riff-size", "odd-data", "wrong-rate",
                                    "float", "bad-block-align", "bad-byte-rate", "empty", "no-data", "trailing"])
def test_rejects_malformed_or_unsupported_pcm_before_dial(cfg, monkeypatch, damage):
    audio = bytearray(wav())
    if damage == "garbage": audio = b"RIFFxxx private diagnostic"
    elif damage == "truncated": del audio[-2:]
    elif damage == "fake-riff-size": struct.pack_into("<I", audio, 4, 5)
    elif damage == "odd-data": struct.pack_into("<I", audio, 40, 19)
    elif damage == "wrong-rate": audio = wav(rate=44100)
    elif damage == "float": struct.pack_into("<H", audio, 20, 3)
    elif damage == "bad-block-align": struct.pack_into("<H", audio, 32, 1)
    elif damage == "bad-byte-rate": struct.pack_into("<I", audio, 28, 1)
    elif damage == "empty": audio = wav(0)
    elif damage == "no-data": audio[36:40] = b"JUNK"
    elif damage == "trailing": audio += b"private diagnostic"
    upstream(monkeypatch, forbidden)

    async def check():
        async with client(handler_app(cfg)) as api:
            result = await api.post(PATH, content=bytes(audio), headers=HEADERS)
        assert result.status_code == 400 and "private diagnostic" not in result.text

    asyncio.run(check())


def test_limit_applies_to_declared_and_streamed_sizes(cfg, monkeypatch):
    upstream(monkeypatch, forbidden)

    async def chunks():
        for _ in range(10):
            yield b"x" * (1024 * 1024)
        yield b"x"
        pytest.fail("kept reading after crossing the limit")

    async def unread():
        pytest.fail("read audio after the declared length exceeded the limit")
        yield b""

    async def check():
        async with client(handler_app(cfg)) as api:
            declared = await api.post(PATH, content=unread(), headers={**HEADERS, "Content-Length": str(LIMIT + 1)})
            streamed = await api.post(PATH, content=chunks(), headers=HEADERS)
        assert declared.status_code == streamed.status_code == 413

    asyncio.run(check())


@pytest.mark.parametrize("address", ["https://outside.invalid/v1", "http://user:secret@127.0.0.1/v1",
                                    "http://[::1].outside.invalid/v1", "http://127.0.0.1:99999/v1",
                                    "http://localhost/v1?key=secret", "ftp://localhost/v1"])
def test_even_cloud_mode_rejects_unsafe_stt_urls_without_dial(cfg, monkeypatch, address):
    upstream(monkeypatch, forbidden)
    invalid = replace(cfg, provider_mode="cloud", stt_base_url=address)

    async def check():
        async with client(handler_app(invalid)) as api:
            result = await api.post(PATH, content=wav(), headers=HEADERS)
        assert result.status_code == 503
        assert all(s not in result.text for s in ("outside", "secret", "fixture-controller", "fixture-stt-key"))

    asyncio.run(check())


@pytest.mark.parametrize("reply", ["redirect", "upstream-error", "bad-json", "no-text", "timeout", "oversize", "transport-error"])
def test_upstream_failures_are_redacted_and_never_redirect(cfg, monkeypatch, caplog, reply):
    caplog.set_level(logging.DEBUG)
    calls = []

    async def gate(request):
        calls.append(1)
        assert len(calls) == 1
        if reply == "redirect":
            return httpx.Response(307, headers={"Location": "https://outside.invalid/private-diagnostic"})
        if reply == "upstream-error":
            return httpx.Response(500, text="private-diagnostic", extensions={"reason_phrase": b"private-diagnostic"})
        if reply == "bad-json": return httpx.Response(200, content=b"private-diagnostic")
        if reply == "no-text": return httpx.Response(200, json={"message": "private-diagnostic"})
        if reply == "timeout": raise httpx.ReadTimeout("private-diagnostic")
        if reply == "transport-error": raise RuntimeError("private-diagnostic")
        return httpx.Response(200, json={"text": "x" * (256 * 1024)})

    upstream(monkeypatch, gate)

    async def check():
        async with client(handler_app(cfg)) as api:
            result = await api.post(PATH, content=wav(), headers=HEADERS)
        assert len(calls) == 1 and result.status_code in (502, 503, 504)
        for private in ("private-diagnostic", "fixture-controller", "fixture-stt-key", "outside.invalid"):
            assert private not in result.text + caplog.text

    asyncio.run(check())


def test_privacy_revocation_during_input_or_upstream_discards_private_data(cfg, monkeypatch):
    async def scenario():
        active = True
        started, stopped = asyncio.Event(), asyncio.Event()

        async def gate(request):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stopped.set()
                return httpx.Response(200, json={"text": "late private words"})

        upstream(monkeypatch, gate)
        async with client(handler_app(cfg, authorize=lambda *_: active)) as api:
            async def revoked():
                nonlocal active
                yield wav()[:20]
                active = False
                yield wav()[20:]

            mid_upload = await api.post(PATH, content=revoked(), headers=HEADERS)
            assert mid_upload.status_code == 409 and not started.is_set()
            active = True
            waiting = asyncio.create_task(api.post(PATH, content=wav(), headers=HEADERS))
            await asyncio.wait_for(started.wait(), 1)
            active = False
            late = await asyncio.wait_for(waiting, 2)
            assert late.status_code == 409 and "late private words" not in late.text
            assert stopped.is_set()

    asyncio.run(scenario())


def test_private_scope_loss_during_a_stalled_upload_releases_it_before_more_bytes(cfg, monkeypatch):
    upstream(monkeypatch, forbidden)

    async def check():
        active = True
        stalled, closed = asyncio.Event(), asyncio.Event()

        async def slow_client():
            try:
                yield wav()[:30]
                stalled.set()
                await asyncio.Event().wait()
                yield wav()[30:]
            finally:
                closed.set()

        async with client(handler_app(cfg, authorize=lambda *_: active)) as api:
            posting = asyncio.create_task(api.post(PATH, headers=HEADERS, content=slow_client()))
            await asyncio.wait_for(stalled.wait(), 1)
            active = False
            result = await asyncio.wait_for(posting, 1)
            assert result.status_code == 409 and closed.is_set()

    asyncio.run(check())


@pytest.mark.parametrize(("peer", "extra"), [
    ("198.51.100.2", {"X-Forwarded-For": "127.0.0.1"}),
    ("127.0.0.1", {"Origin": "https://elsewhere.invalid"}),
    ("127.0.0.1", {}),
    ("127.0.0.1", {"Authorization": "Bearer fixture-controller"}),
])
def test_main_rejects_unauthorized_stt_before_reading_audio(peer, extra):
    async def unread():
        pytest.fail("unauthorized request read its audio")
        yield b""

    async def check():
        async with client(main.app, peer) as api:
            result = await api.post("/api/stt/transcribe?mode_epoch=1", content=unread(),
                                    headers={"Content-Type": "audio/wav", **extra})
        assert result.status_code == 403
        assert "text" not in result.json()

    asyncio.run(check())


def test_public_hands_free_grant_is_bound_to_live_socket_mode_and_epoch(cfg, monkeypatch, tmp_path):
    from contextlib import closing
    from app.memory import DomainMemoryStore
    from app.state import PresenceSession

    calls = []
    def gate(request):
        calls.append(request.url.path)
        assert "X-Control-Token" not in request.headers
        return httpx.Response(200, json={"text": "听到了"})

    upstream(monkeypatch, gate)
    monkeypatch.setattr(main, "settings", cfg)
    monkeypatch.setattr(main, "_connected_clients", {})
    with closing(DomainMemoryStore(tmp_path / "p.db")) as private, closing(DomainMemoryStore(tmp_path / "u.db")) as public:
        monkeypatch.setattr(main, "session", PresenceSession(private, public))
        with TestClient(main.app) as api, api.websocket_connect("/ws") as owner:
            first = owner.receive_json()
            assert "public_stt_token" not in first
            owner.send_json({"type": "privacy.cut", "mode_epoch": first["mode_epoch"]})
            public_state = owner.receive_json()
            epoch = public_state["mode_epoch"]
            url = f"{ROUTE}?mode=public&mode_epoch={epoch}"
            def post(token, path=url):
                return api.post(path, headers={**HEADERS, "X-Control-Token": token}, content=wav())
            with api.websocket_connect("/ws") as guest:
                observer = guest.receive_json()
                grant = observer["public_stt_token"]
                assert not observer["is_controller"] and grant != public_state["public_stt_token"]
                assert post(first["control_token"]).status_code == 403
                assert post(grant, f"{ROUTE}?mode_epoch={epoch}").status_code == 403
                assert post(grant, f"{ROUTE}?mode=public&mode_epoch={epoch+1}").status_code == 403
                assert post(grant).json() == {"text": "听到了", "mode_epoch": epoch}
            assert post(grant).status_code == 403
            owner.send_json({"type": "resume.private", "mode_epoch": epoch})
            resumed = owner.receive_json()
            assert resumed["mode"] == "private" and "public_stt_token" not in resumed
            assert post(public_state["public_stt_token"]).status_code == 403
            assert post(public_state["public_stt_token"], f"{ROUTE}?mode_epoch={resumed['mode_epoch']}").status_code == 403
            assert calls == ["/v1/audio/transcriptions"]
