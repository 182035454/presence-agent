import asyncio
import base64
import struct
from contextlib import aclosing

import httpx
import pytest

from app.config import Settings
from app.providers import ModelAdapters


@pytest.mark.parametrize("rate,channels", [(24000, 1), (32000, 3)])
@pytest.mark.parametrize("unknown", [True, False])
def test_native_pcm_before_tail_with_fragmented_wav(monkeypatch, rate, channels, unknown):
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

        client = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Slow())), **kw))
        adapter = ModelAdapters(Settings(provider_mode="local", tts_provider="openai"))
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
        fetched, synthesized, sent = [], [], []
        secret = "PRIVATE_MARKER"

        async def tokens(*a, **k):
            for n in range(8):
                fetched.append(n)
                yield f"{secret}{n}。"

        async def voice(text):
            _mark("tts_request_ms")
            synthesized.append(text)
            yield 0, "AAA=", 1, 32000
            if len(synthesized) == 1:
                await ahead.wait()
            yield 1, "AAA=", 2, 32000

        class Socket:
            async def send_json(self, message):
                sent.append(message)
                if message["type"] == "segment.begin" and message["segment_id"] == 1:
                    await asyncio.sleep(0)
                    assert fetched == [0, 1] and len(synthesized) == 2
                    ahead.set()

        monkeypatch.setattr(adapters, "_chat_tokens", tokens)
        monkeypatch.setattr(adapters, "stream_voice_pcm_with_rate", voice)
        caplog.set_level("INFO", logger="uvicorn.error")
        try:
            turn = session.start_user_turn(secret, 1)
            await asyncio.wait_for(main._stream_turn_reply(Socket(), turn, 1,
                                   adapters.generate_reply([], "private"), "private"), 2)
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
            assert not any(m["type"] in ("segment.begin", "segment.end", "audio.chunk") and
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

