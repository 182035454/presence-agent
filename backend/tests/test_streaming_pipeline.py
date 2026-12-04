import asyncio
import base64
import json
import struct
from contextlib import aclosing

import httpx
import pytest

from app.config import Settings
from app.providers import ModelAdapters


@pytest.mark.parametrize("provider", ["jingjing", "openai"])
@pytest.mark.parametrize("rate,channels", [(24000, 1), (32000, 3)])
@pytest.mark.parametrize("unknown", [True, False])
def test_native_pcm_before_tail_with_fragmented_wav(monkeypatch, rate, channels, unknown, provider):
    async def run():
        released = asyncio.Event()
        ended = asyncio.Event()
        fmt = struct.pack("<HHIIHH", 1, channels, rate, rate * channels * 2, channels * 2, 16)
        frame = struct.pack("<" + "h" * channels, *range(100, 100 + channels))
        payload = frame * 5
        body = (b"WAVEJUNK" + struct.pack("<I", 3) + b"odd\0fmt " + struct.pack("<I", 16)
                + fmt + b"data" + struct.pack("<I", 0xffffffff if unknown else len(payload)) + payload)
        wav = b"RIFF" + struct.pack("<I", 0xffffffff if unknown else len(body)) + body

        class Slow(httpx.AsyncByteStream):
            async def __aiter__(self):
                for byte in wav[:-len(frame)*2]:
                    yield bytes([byte])
                await released.wait()
                yield wav[-len(frame)*2:]

            async def aclose(self):
                ended.set()

        def endpoint(request):
            body = json.loads(request.content)
            expected = {"model", "input", "voice", "response_format", "speed"}
            if provider == "jingjing":
                expected.update(("stream", "stream_mode"))
                assert body["stream"] is True and body["stream_mode"] == "chunks"
            assert set(body) == expected
            return httpx.Response(200, stream=Slow())

        client = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(
            transport=httpx.MockTransport(endpoint), **kw))
        adapter = ModelAdapters(Settings(provider_mode="local", tts_provider=provider))
        async with aclosing(adapter.stream_voice_pcm_with_rate("测试", chunk_samples=3)) as stream:
            first = await asyncio.wait_for(anext(stream), 1)
            assert first == (0, base64.b64encode(struct.pack("<h", 100 + (channels-1)//2)*3).decode(), 3, rate)
            assert not ended.is_set()
            released.set()
            rest = [x async for x in stream]
            assert [(x[0], x[2], x[3]) for x in rest] == [(3, 5, rate)]
        assert ended.is_set()
    asyncio.run(run())


def test_first_natural_phrase_before_sentence_end(monkeypatch):
    async def run():
        adapter = ModelAdapters(Settings(provider_mode="local"))
        gate = asyncio.Event()

        async def tokens(*args, **kwargs):
            yield "好，"
            yield "我们先把这一小步做好，"
            await gate.wait()
            yield "再商量，然后一起出发。"

        monkeypatch.setattr(adapter, "_chat_tokens", tokens)
        async with aclosing(adapter.generate_reply([], "private")) as stream:
            assert await asyncio.wait_for(anext(stream), 1) == "好，我们先把这一小步做好，"
            gate.set()
            assert [s async for s in stream] == ["再商量，然后一起出发。"]
    asyncio.run(run())


@pytest.mark.parametrize("prefix", ["我听见你了，", "我来陪着你、", "你好呀朋友,"])
def test_five_spoken_characters_release_tts_before_next_token(prefix, monkeypatch):
    async def run():
        adapter = ModelAdapters(Settings(provider_mode="local"))
        release = asyncio.Event()

        async def tokens(*a, **kw):
            for ch in prefix:
                yield ch
            await release.wait()
            yield "先喝水，慢慢说。"

        monkeypatch.setattr(adapter, "_chat_tokens", tokens)
        async with aclosing(adapter.generate_reply([], "private")) as stream:
            assert await asyncio.wait_for(anext(stream), .5) == prefix
            release.set()
            assert [s async for s in stream] == ["先喝水，慢慢说。"]
    asyncio.run(run())


def test_opening_comma_does_not_split_short_fillers_markup_or_numeric_groups():
    from app.providers import take_phrases
    for short in ("嗯，", "好啊、", "  **好**  ，", "12,345"):
        assert take_phrases(short, True) == ([], short)
    assert take_phrases("嗯，我知道了，后面", True) == (["嗯，我知道了，"], "后面")
    assert take_phrases("先听你说。然后慢慢聊，", True) == (["先听你说。"], "然后慢慢聊，")



def test_bounded_prefetch_backpressure_order_and_numeric_diagnostics(tmp_path, monkeypatch, caplog):
    import json
    from app import main
    from app.memory import DomainMemoryStore
    from app.state import PresenceSession
    from app.providers import _mark

    async def run():
        stores = [DomainMemoryStore(tmp_path / name) for name in ("private.db", "public.db")]
        session = PresenceSession(*stores)
        monkeypatch.setattr(main, "session", session)
        adapters = ModelAdapters(Settings(provider_mode="local"))
        monkeypatch.setattr(main, "adapters", adapters)
        ahead = asyncio.Event()
        second_voice_started = asyncio.Event()
        fetched, synthesized, sent = [], [], []
        audio_leads = []
        secret = "PRIVATE_MARKER"

        async def tokens(*a, **k):
            for n in range(8):
                fetched.append(n)
                yield f"{secret}{n}。"

        async def voice(text):
            _mark("tts_request_ms")
            synthesized.append(text)
            audio_leads.append(len(synthesized) - sum(m["type"] == "segment.end" for m in sent))
            if len(synthesized) == 2:
                second_voice_started.set()
            yield 0, "AAA=", 1, 32000
            if text == f"{secret}0。":
                await ahead.wait()
            yield 1, "AAA=", 2, 32000

        class Socket:
            async def send_json(self, message):
                sent.append(message)
                if message["type"] == "segment.begin" and message["segment_id"] == 1:
                    await second_voice_started.wait()
                    assert fetched == list(range(len(fetched))) and len(fetched) >= 2
                    assert synthesized == [f"{secret}0。", f"{secret}1。"]
                    ahead.set()

        monkeypatch.setattr(adapters, "_chat_tokens", tokens)
        monkeypatch.setattr(adapters, "stream_voice_pcm_with_rate", voice)
        caplog.set_level("INFO", logger="uvicorn.error")
        try:
            turn = session.start_user_turn(secret, 1)
            await asyncio.wait_for(main._stream_turn_reply(Socket(), turn, 1,
                                   adapters.generate_reply([], "private"), "private"), 2)
            assert fetched == list(range(8))
            assert [m["text"] for m in sent if m["type"] == "segment.text"] == [
                f"{secret}{n}。" for n in fetched
            ]
            assert max(audio_leads) == 2
            assert [m["segment_id"] for m in sent if m["type"] == "segment.end"] == list(range(1, 9))
            records = [r for r in caplog.records if r.msg.startswith("turn.timing ")]
            assert len(records) == 1 and secret not in records[0].getMessage()
            metrics = json.loads(records[0].args[-1])
            keys = ["llm_first_token_ms", "first_phrase_ms", "tts_request_ms", "tts_first_pcm_ms", "first_ws_chunk_ms"]
            assert set(metrics) == set(keys)
            points = [metrics[k] for k in keys]
            assert all(type(v) in (float, int) and v >= 0 for v in points)
            assert points == sorted(points)
        finally:
            for store in stores:
                store.close()
    asyncio.run(run())


@pytest.mark.parametrize("action", ["turn.interrupt", "user.message", "privacy.cut"])
def test_interruption_closes_inflight_streams_and_drops_stale_ack(action, tmp_path, monkeypatch):
    from fastapi import WebSocketDisconnect
    from app import main
    from app.memory import DomainMemoryStore
    from app.state import PresenceSession

    class Socket:
        def __init__(self):
            self.inbox = asyncio.Queue()
            self.out = []

        async def accept(self):
            pass

        async def send_json(self, msg):
            self.out.append(msg)

        async def receive_json(self):
            msg = await self.inbox.get()
            if msg is None:
                raise WebSocketDisconnect()
            return msg

        def send(self, kind, **fields):
            self.inbox.put_nowait(dict(type=kind, mode_epoch=1, **fields))

    async def run():
        stores = [DomainMemoryStore(tmp_path / name) for name in ("priv", "pub")]
        session = PresenceSession(*stores)
        monkeypatch.setattr(main, "session", session)
        adapters = ModelAdapters(Settings(provider_mode="local"))
        monkeypatch.setattr(main, "adapters", adapters)
        source_closed = asyncio.Event()
        started = [asyncio.Event(), asyncio.Event()]
        closed = [asyncio.Event(), asyncio.Event()]
        gate = asyncio.Event()

        async def tokens(messages, **kw):
            if messages[-1]["content"] == "replace":
                return
            try:
                yield "one."
                yield "two."
                await gate.wait()
            finally:
                source_closed.set()

        async def voice(text):
            n = ["one.", "two."].index(text)
            try:
                if n == 0:
                    yield 0, "AAA=", 1, 24000
                started[n].set()
                await gate.wait()
            finally:
                closed[n].set()

        monkeypatch.setattr(adapters, "_chat_tokens", tokens)
        monkeypatch.setattr(adapters, "stream_voice_pcm_with_rate", voice)
        ws, observer = Socket(), Socket()
        endpoint = asyncio.create_task(main.websocket_endpoint(ws))
        ws.send("user.message", text="test")
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in started)), 2)
        bystander = asyncio.create_task(main.websocket_endpoint(observer))
        turn = session.turn_id
        try:
            observer.send("turn.interrupt", turn_id=turn)
            ws.send("turn.interrupt", turn_id=turn + 1)
            ws.inbox.put_nowait(dict(type="turn.interrupt", mode_epoch=0, turn_id=turn))
            await asyncio.sleep(0)
            assert session.is_active_turn(turn, 1) and not source_closed.is_set()
            assert any(m["type"] == "control.denied" for m in observer.out)

            before = len(ws.out)
            ws.send(action, turn_id=turn, text="replace")
            await asyncio.wait_for(asyncio.gather(source_closed.wait(), *(e.wait() for e in closed)), 2)
            ws.send("playback.ack", turn_id=turn, segment_id=1, status="spoken")
            await asyncio.sleep(0)
            assert not session.is_active_turn(turn, 1)
            assert not any(m["type"] in ("segment.text", "segment.begin", "segment.end", "audio.chunk", "turn.error") and
                           m["turn_id"] == turn for m in ws.out[before:])
            assert all(row.role != "assistant" for store in stores for row in store.load_recent_turns())
        finally:
            gate.set()
            ws.inbox.put_nowait(None)
            observer.inbox.put_nowait(None)
            await asyncio.gather(endpoint, bystander)
            for store in stores:
                store.close()
    asyncio.run(run())



@pytest.mark.parametrize("mode", ["local", "replay"])
def test_voice_websocket_pins_loopback_host_and_disables_environment_proxy(mode, monkeypatch):
    from app import providers
    from contextlib import asynccontextmanager

    seen = {}

    @asynccontextmanager
    async def dial(url, *, proxy=True, **kwargs):
        seen.update(kwargs, proxy=proxy)
        raise ConnectionError("test dial")
        yield

    monkeypatch.setattr(providers, "connect", dial)
    adapter = ModelAdapters(Settings(provider_mode=mode, tts_provider="dashscope", dashscope_api_key="fake",
                                     tts_ws_url="ws://127.0.0.1:9999/tts"))
    with pytest.raises(ConnectionError):
        asyncio.run(anext(adapter.stream_voice_pcm("test")))
    assert seen.get("host") == "127.0.0.1" and seen["proxy"] is None



@pytest.mark.parametrize("scenario", ["private", "public", "observation", "expired", "obs_revoked", "during_send", "no_phrase"])
def test_stage_is_scoped_text_free_and_before_first_synthesis(monkeypatch, scenario):
    from types import SimpleNamespace
    from app import main

    async def run():
        mode = "public" if scenario == "public" else "private"
        obs = "obs-scope" if scenario in ("observation", "obs_revoked") else None
        active = True
        events, calls = [], []
        current = SimpleNamespace(mode=mode, is_active_turn=lambda t, e: active and (t, e) == (7, 3),
                                  can_accept_observation=lambda o, e: scenario != "obs_revoked" and (o, e) == (obs, 3),
                                  register_segments=lambda *a, **k: True, mark_segment_stream_complete=lambda *a: None,
                                  log_event=lambda *a, **k: None)
        monkeypatch.setattr(main, "session", current)
        async def phrases():
            nonlocal active
            if scenario == "no_phrase":
                return
            if scenario == "expired":
                active = False
            yield "PRIVATE-MARKER"
            yield "second"

        async def voice(text):
            calls.append(text)
            assert events and events[0]["type"] == "turn.stage"
            yield 0, "AAA=", 1, 32000

        async def send(message):
            nonlocal active
            events.append(message)
            if message["type"] == "turn.stage":
                assert not calls
                if scenario == "during_send":
                    active = False
                await asyncio.sleep(0)

        monkeypatch.setattr(main, "_voice_chunks_with_rate", voice)
        await main._stream_turn_reply(SimpleNamespace(send_json=send), 7, 3, phrases(), mode, obs)
        if scenario in ("expired", "obs_revoked"):
            assert not events and not calls
            return
        if scenario == "no_phrase":
            assert not calls
            assert events == [{"type": "turn.done", "mode": mode, "mode_epoch": 3,
                               "turn_id": 7, "segment_count": 0}]
            return
        tag = {"type": "turn.stage", "mode": mode, "mode_epoch": 3, "turn_id": 7, "stage": "synthesizing"}
        if obs:
            tag["obs_id"] = obs
        assert [e for e in events if e["type"] == "turn.stage"] == [tag]
        if scenario == "during_send":
            assert not calls and events == [tag]
        else:
            assert len(calls) == 2
    asyncio.run(run())



def test_jingjing_short_first_packet_precedes_delayed_native_tail(monkeypatch):
    async def run():
        release = asyncio.Event()
        async def body():
            yield bytes.fromhex("52494646ffffffff57415645666d74201000000001000100007d000000fa00000200100064617461ffffffff")
            yield b"\x01"
            yield b"\x00\x02\x00\x03"
            await release.wait()
            yield b"\x00"
        native = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: native(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, headers={"X-Stream-Mode":"chunks"}, content=body())), **kw))
        adapter = ModelAdapters(Settings(provider_mode="local", tts_provider="jingjing"))
        async with aclosing(adapter._openai_speech_pcm("短首块", 2400)) as stream:
            assert await asyncio.wait_for(anext(stream), .7) == (b"\x01\x00\x02\x00", 32000)
            release.set()
            assert [x async for x in stream] == [(b"\x03\x00", 32000)]
    asyncio.run(run())


def test_remote_cloud_compat_endpoint_gets_standard_fields(monkeypatch):
    async def run():
        def endpoint(req):
            assert req.url.host == "example.invalid"
            assert set(json.loads(req.content)) == {"model","voice","speed","response_format","input"}
            return httpx.Response(401)
        native = httpx.AsyncClient
        monkeypatch.setattr(httpx,"AsyncClient",lambda **kw: native(transport=httpx.MockTransport(endpoint),**kw))
        adapter = ModelAdapters(Settings(provider_mode="cloud",tts_provider="jingjing",tts_base_url="https://example.invalid/v1"))
        with pytest.raises(httpx.HTTPStatusError):
            await anext(adapter._openai_speech_pcm("fixture",1))
    asyncio.run(run())


def test_jingjing_lookahead_reads_text_without_holding_next_gpu_stream():
    from app import main

    async def run():
        text_ready, opened = [], []
        async def sentences():
            for item in ("one", "two"):
                text_ready.append(item)
                yield item
        async def audio(sentence):
            opened.append(sentence)
            yield 0, "AAA=", 1, 32000
            yield 1, "AAA=", 2, 32000
        async with aclosing(main._prefetch_phrases(sentences(), lambda: True, audio, False)) as pairs:
            for idx in (1,2):
                text, stream = await anext(pairs)
                async with aclosing(stream):
                    assert await anext(stream) == (0,"AAA=",1,32000)
                    await asyncio.sleep(0)
                    assert text_ready == ["one","two"]
                    assert opened == ["one","two"][:idx]
                    assert len([x async for x in stream]) == 1
    asyncio.run(run())

