"""Wire-level control, text, playback and TTFA regressions with temporary SQLite stores."""

import asyncio
from contextlib import asynccontextmanager, closing
from inspect import signature
import json
import re
import socket
import struct
from time import perf_counter

import httpx
import pytest
import uvicorn
from websockets.asyncio.client import connect

from app import main
from app import local_stt
from app import state
from app.config import Settings
from app.memory import DomainMemoryStore
from app.providers import ModelAdapters
from app.state import PresenceSession
from scripts import bench_streaming_ttfa as bench


ORIGIN = "http://127.0.0.1:5173"
PHRASES = ("第一段文字。", "第二段文字。", "第三段文字。", "最后一段文字。")
QUESTION = "私聊测试暗号-P42"
DETAIL = "fixture-provider-diagnostic-929"
API_KEY = "fixture-key-never-send"
DIAGNOSTIC = f"{DETAIL} /v1/request?api_key={API_KEY} {QUESTION}"
TOKEN = re.compile(r"ctl-[0-9a-f]{32}")
TURN_EVENTS = {"turn.stage", "segment.text", "segment.begin", "audio.chunk", "segment.end", "turn.error", "turn.done"}


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    config = Settings(data_dir=tmp_path, provider_mode="replay", tts_provider="synthetic",
                      cors_origins=(ORIGIN,), admin_reset_token="")
    with closing(DomainMemoryStore(tmp_path / "private.db")) as private, \
            closing(DomainMemoryStore(tmp_path / "public.db")) as public:
        monkeypatch.setattr(main, "settings", config)
        monkeypatch.setattr(main, "private_memory", private)
        monkeypatch.setattr(main, "public_memory", public)
        monkeypatch.setattr(main, "session", PresenceSession(private, public))
        monkeypatch.setattr(main, "adapters", ModelAdapters(config))
        monkeypatch.setattr(main, "_connected_clients", {})
        monkeypatch.setattr(main, "_ws_send_locks", {})
        monkeypatch.setattr(main, "_active_reply_tasks", set())
        monkeypatch.setattr(main, "_active_vision_tasks", {})
        yield main


@asynccontextmanager
async def loopback(app=main.app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off",
                                               log_config=None, access_log=False))
        serving = asyncio.create_task(server.serve(sockets=[listener]))

        async def ready():
            while not server.started:
                if serving.done():
                    await serving
                    pytest.fail("Loopback server exited before startup")
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(ready(), 5)
            yield address
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 5)


async def send(ws, kind, **fields):
    await ws.send(json.dumps({"type": kind, **fields}))


async def through(ws, kind, **fields):
    frames = []

    async def read():
        while True:
            frame = json.loads(await ws.recv())
            frames.append(frame)
            if frame["type"] == kind and all(frame.get(k) == v for k, v in fields.items()):
                return frames

    try:
        return await asyncio.wait_for(read(), 3)
    except asyncio.TimeoutError:
        pytest.fail(f"Waiting for {kind} {fields}, received {[f['type'] for f in frames]}")


@asynccontextmanager
async def tab(address):
    options = {"proxy": None} if "proxy" in signature(connect).parameters else {}
    async with connect(f"ws://{address}/ws", origin=ORIGIN, **options) as ws:
        initial = (await through(ws, "mode.state"))[-1]
        yield ws, initial


async def barrier(ws):
    # The denied in-band auth is a FIFO fence for earlier frames on this socket.
    await send(ws, "control.auth", control_token="invalid-test-barrier")
    return (await through(ws, "control.denied", action="control.auth"))[:-1]


async def inspect_state(address):
    async with httpx.AsyncClient(trust_env=False) as client:
        result = await client.get(f"http://{address}/api/inspect")
        result.raise_for_status()
        return result.json()


def spoken(store):
    return [(row.turn_id, row.text) for row in store.load_recent_turns() if row.role == "assistant"]


@pytest.fixture
def observation_clock(monkeypatch):
    # Only advance the session's wall clock. Socket and task timeouts keep real time.
    class Clock:
        elapsed = 0.0

        def time(self):
            return 1000.0 + self.elapsed

    clock = Clock()
    monkeypatch.setattr(state, "time", clock)
    return clock


def test_unaccepted_automatic_observation_expires_at_15_seconds(backend, observation_clock):
    async def run():
        async with loopback() as address, tab(address) as (ws, initial):
            tag = {"obs_id": "auto-unaccepted", "mode_epoch": initial["mode_epoch"]}
            await send(ws, "obs.begin", **tag, label="杯子")
            await barrier(ws)
            observation_clock.elapsed = 14.999
            await send(ws, "obs.frame", **tag, crop_b64="AQ==")
            await through(ws, "obs.candidate", **tag)
            observation_clock.elapsed = 15.001
            await send(ws, "obs.accept", **tag)
            frames = await barrier(ws)

            events = [e["kind"] for e in backend.session.event_log if e.get("obs_id") == tag["obs_id"]]
            assert "obs.expired_ttl" in events and "obs.committed" not in events
            assert backend.session.turn_id == initial["turn_id"]
            assert backend.private_memory.count() == backend.public_memory.count() == 0
            assert not any(f["type"] in TURN_EVENTS for f in frames)
    asyncio.run(run())


@pytest.mark.parametrize("stop", ["obs.end", "privacy.cut"])
@pytest.mark.parametrize("elapsed", [14.999, 15.001], ids=["before-ttl", "after-ttl"])
def test_accepted_automatic_observation_can_reply_until_stopped(
    backend, monkeypatch, observation_clock, elapsed, stop
):
    async def run():
        release_phrase, processed, after_stop, closed = (asyncio.Event() for _ in range(4))
        first, delayed, stale = "看见杯子了。", "杯口有一圈蓝色。", "这句出现在观察结束后。"

        async def slow_reply(*args, **kwargs):
            try:
                yield first
                await release_phrase.wait()
                try:
                    yield delayed
                finally:
                    processed.set()  # The consumer has handled this phrase or closed the iterator.
                try:
                    await after_stop.wait()
                except asyncio.CancelledError:
                    pass  # An in-flight provider result can arrive during cancellation.
                yield stale
            finally:
                closed.set()

        monkeypatch.setattr(backend.adapters, "generate_reply", slow_reply)
        async with loopback() as address, tab(address) as (ws, initial):
            tag = {"obs_id": "auto-accepted", "mode_epoch": initial["mode_epoch"]}
            await send(ws, "obs.begin", **tag, label="杯子")
            await send(ws, "obs.frame", **tag, crop_b64="AQ==")
            await through(ws, "obs.candidate", **tag)
            await send(ws, "obs.accept", **tag)
            await through(ws, "segment.text", **tag, text=first)
            assert backend.private_memory.count() == 1

            observation_clock.elapsed = elapsed
            release_phrase.set()
            await asyncio.wait_for(processed.wait(), 3)
            frames = await barrier(ws)
            observed = [f["text"] for f in frames
                        if f["type"] == "segment.text" and f.get("obs_id") == tag["obs_id"]]
            events = [e["kind"] for e in backend.session.event_log if e.get("obs_id") == tag["obs_id"]]
            assert observed == [delayed], f"Recorded observation events were {events}"
            assert "obs.expired_ttl" not in events

            if stop == "obs.end":
                await send(ws, stop, **tag)
            else:
                await send(ws, stop, mode_epoch=tag["mode_epoch"])
            frames = await barrier(ws)
            after_stop.set()
            await asyncio.wait_for(closed.wait(), 3)
            frames.extend(await barrier(ws))
            if stop == "privacy.cut":
                assert any(f["type"] == "mode.state" and f["mode"] == "public" for f in frames)
            assert not backend.session.can_accept_observation(tag["obs_id"], tag["mode_epoch"])
            assert not any(f.get("text") == stale for f in frames)
    asyncio.run(run())


@pytest.mark.parametrize("action", ["turn.interrupt", "user.message"])
@pytest.mark.parametrize("with_pcm", [False, True], ids=["before-first-pcm", "mid-phrase"])
def test_cancel_closes_real_tts_socket_while_old_model_is_still_closing(backend, monkeypatch, record_property, action, with_pcm):
    async def run():
        received, eof, release_model = asyncio.Event(), asyncio.Event(), asyncio.Event()
        requests = []
        eof_at = None
        pcm = b"\0\x10" * 2400
        wav = (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
               + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
               + b"data" + struct.pack("<I", len(pcm)) + pcm)

        async def tts(reader, writer):
            nonlocal eof_at
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                size = int(re.search(rb"(?im)^content-length: (\d+)", headers)[1])
                requests.append(json.loads(await reader.readexactly(size))["input"])
                if len(requests) == 1:
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nTransfer-Encoding: chunked\r\n\r\n")
                    if with_pcm:
                        open_wav = wav[:4] + b"\xff"*4 + wav[8:40] + b"\xff"*4 + pcm
                        writer.write(b"%x\r\n" % len(open_wav) + open_wav + b"\r\n")
                    await writer.drain()
                    received.set()
                    # The old response never finishes. Only the client can release this slot.
                    if not await reader.read(1):
                        eof_at = perf_counter()
                        eof.set()
                else:
                    await eof.wait()
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: %d\r\n\r\n" % len(wav) + wav)
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async def reply(messages, *a, **kw):
            if messages[-1]["content"] == "下一轮":
                yield "新的声音。"
                return
            try:
                yield "上轮没说完。"
                await asyncio.Event().wait()
            finally:
                # Slow LLM transport cleanup must never delay closing the TTS transport.
                await release_model.wait()

        async with await asyncio.start_server(tts, "127.0.0.1", 0) as listener:
            base = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}/v1"
            adapter = ModelAdapters(Settings(provider_mode="local", tts_provider="jingjing", tts_base_url=base))
            monkeypatch.setattr(adapter, "generate_reply", reply)
            monkeypatch.setattr(backend, "adapters", adapter)
            async with loopback() as address, tab(address) as (ws, _):
                try:
                    await send(ws, "user.message", mode_epoch=1, text="上一轮")
                    turn = (await through(ws, "segment.text"))[-1]["turn_id"]
                    await asyncio.wait_for(received.wait(), 2)
                    if with_pcm:
                        await through(ws, "audio.chunk", turn_id=turn)
                    assert not eof.is_set()
                    cancel_at = perf_counter()
                    if action == "turn.interrupt":
                        await send(ws, action, mode_epoch=1, turn_id=turn)
                        await through(ws, "turn.interrupted", turn_id=turn)
                    else:
                        await send(ws, "user.message", mode_epoch=1, text="下一轮")
                    # Explicit interrupt must close the socket on its own, even
                    # when the user has not yet said anything else.
                    await asyncio.wait_for(eof.wait(), 1)
                    record_property("cancel_to_tts_eof_ms", round((eof_at - cancel_at) * 1000, 2))
                    if action == "turn.interrupt":
                        await send(ws, "user.message", mode_epoch=1, text="下一轮")
                    frames = await through(ws, "turn.done")
                    assert any(f["type"] == "audio.chunk" and f["turn_id"] > turn for f in frames)
                    assert not any(f["type"] in TURN_EVENTS and f["turn_id"] == turn for f in frames)
                    assert requests == ["上轮没说完。", "新的声音。"]
                    assert not spoken(backend.private_memory)
                finally:
                    release_model.set()
    asyncio.run(run())


def test_public_observer_can_barge_only_into_its_own_current_public_reply(backend, monkeypatch):
    async def waiting_reply(*args, **kwargs):
        await asyncio.Event().wait()
        yield "fixture"

    monkeypatch.setattr(backend.adapters, "generate_reply", waiting_reply)

    async def run():
        async with loopback() as address, tab(address) as (owner, _), tab(address) as (peer, _), tab(address) as (other, _):
            await send(owner, "privacy.cut", mode_epoch=1)
            await through(peer, "mode.state", mode="public")
            await through(other, "mode.state", mode="public")
            await send(peer, "user.message", mode_epoch=2, text="公开发言")
            current = (await through(peer, "mode.state", mode_epoch=2))[-1]["turn_id"]
            await send(other, "turn.interrupt", mode_epoch=2, turn_id=current)
            await through(other, "control.denied", action="turn.interrupt")
            assert backend.session.is_active_turn(current, 2)
            await send(peer, "turn.interrupt", mode_epoch=2, turn_id=current)
            await through(peer, "turn.interrupted", mode_epoch=2, turn_id=current)
            assert not backend.session.is_active_turn(current, 2)
            await send(owner, "resume.private", mode_epoch=2)
            await through(peer, "mode.state", mode="private")
            await send(peer, "turn.interrupt", mode_epoch=3, turn_id=backend.session.turn_id)
            await through(peer, "control.denied", action="turn.interrupt")

    asyncio.run(run())


def test_private_memory_management_is_unicast_and_epoch_bound(backend):
    store = backend.private_memory
    backend.session.start_user_turn("我喜欢薄荷茶", 1)

    async def run():
        async with loopback() as address, tab(address) as (owner, _), tab(address) as (peer, _):
            key = "pref:user_like:薄荷茶"
            for action in ("memory.list", "memory.delete"):
                await send(peer, action, mode_epoch=1, slot_key=key)
                frames = await barrier(peer)
                assert any(f["type"] == "control.denied" and f["action"] == action for f in frames)
                assert "薄荷茶" not in json.dumps(frames, ensure_ascii=False)
            await send(owner, "memory.list", mode_epoch=1)
            listed = (await through(owner, "memory.items"))[-1]
            assert (listed["mode"], listed["mode_epoch"]) == ("private", 1)
            key = next(i["slot_key"] for i in listed["items"] if "薄荷茶" in i["content"])
            await send(peer, "privacy.cut", mode_epoch=1)
            await through(owner, "mode.state", mode="public")
            for action, epoch in (("memory.delete", 1), ("memory.list", 2)):
                await send(owner, action, mode_epoch=epoch, slot_key=key)
                frames = await barrier(owner)
                assert any(f["type"] == "control.denied" and f["action"] == action for f in frames)
                assert "薄荷茶" not in json.dumps(frames, ensure_ascii=False)
            await send(owner, "resume.private", mode_epoch=2)
            await through(owner, "mode.state", mode_epoch=3)
            await send(owner, "memory.delete", mode_epoch=1, slot_key=key)
            await through(owner, "control.denied", action="memory.delete")
            assert store.search("薄荷茶")
            await send(owner, "memory.delete", mode_epoch=3, slot_key=key)
            assert (await through(owner, "memory.items"))[-1]["items"] == []
            assert (await through(owner, "mode.state"))[-1]["private_memory_count"] == 0
            assert not store.search("薄荷茶")
            assert "我喜欢薄荷茶" not in str(backend.session.build_chat_messages("我平时喝什么？"))
            assert not any(f["type"] == "memory.items" for f in await barrier(peer))
            assert "薄荷茶" not in json.dumps(await inspect_state(address), ensure_ascii=False)
    asyncio.run(run())


def test_auto_observation_waits_for_playback_ack_but_manual_can_replace_turn(backend, monkeypatch):
    async def reply(*args, **kwargs):
        yield "正在给你讲一个故事。"

    monkeypatch.setattr(backend.adapters, "generate_reply", reply)

    async def run():
        async with loopback() as address, tab(address) as (ws, _):
            await send(ws, "user.message", mode_epoch=1, text="讲故事吧")
            await through(ws, "turn.done", turn_id=1)
            for obs_id, manual in (("auto", False), ("manual", True)):
                tag = {"mode_epoch": 1, "obs_id": obs_id}
                await send(ws, "obs.begin", **tag, label="cup", manual=manual)
                await send(ws, "obs.frame", **tag, label="book", crop_b64="AQ==")
                # The initial declaration owns both the label and the manual flag.
                await through(ws, "obs.candidate", **tag)
                await send(ws, "obs.accept", **tag, manual=True, summary="伪造的眼镜")
                if manual:
                    frames = await through(ws, "turn.done", obs_id=obs_id)
                    assert any(f["type"] == "segment.begin" for f in frames)
                else:
                    assert not any(f["type"] == "segment.text" for f in await barrier(ws))
                    assert backend.session.turn_id == 1
                    assert not backend.private_memory.search("陶瓷杯")
            contents = [row["content"] for row in backend.private_memory.list_recent()]
            assert any("陶瓷杯" in item for item in contents)
            assert not any("伪造" in item or "书" in item for item in contents)
    asyncio.run(run())


def test_observation_context_uses_recent_topic_and_keeps_distinct_instances(backend):
    s = backend.session
    s.private_memory.add_fact("cat", "室友生日礼物预算200元", "private_chat", "old", slot_key="pref:budget")
    s.private_memory.add_fact("orchid", "用户的蝴蝶兰在书房", "private_chat", "plant", slot_key="plant")
    s.start_user_turn("刚才那盆蝴蝶兰长新根了吗？", 1)
    system = s.build_observation_reply_messages("potted plant", "叶子边长出一小截新根")[0]["content"]
    assert "蝴蝶兰在书房" in system
    assert "生日礼物预算200元" not in system
    for index, summary in enumerate(("红盖保温瓶", "蓝色透明水瓶", "蓝色透明水瓶")):
        oid = f"bottle-{index}"
        assert s.begin_observation(oid, "bottle", 1)
        assert s.commit_observation(oid, summary, epoch=1)
    bottles = [r["content"] for r in s.private_memory.list_recent() if r["source_type"] == "visual_observation"]
    assert len(bottles) == 2 and all(any(term in row for row in bottles) for term in ("红盖", "蓝色"))


def test_automatic_object_can_respond_after_a_partly_streamed_voice_fails(backend, monkeypatch):
    async def broken_audio(sentence):
        yield 0, "AAA=", 1, 24000
        raise RuntimeError("synthetic voice stopped")

    monkeypatch.setattr(backend.adapters, "stream_voice_pcm_with_rate", broken_audio)

    async def run():
        async with loopback() as address, tab(address) as (ws, _):
            await send(ws, "user.message", mode_epoch=1, text="继续聊")
            await through(ws, "turn.error", source="tts")
            await through(ws, "turn.done", failed=True, audio_segments=0)
            tag = {"mode_epoch": 1, "obs_id": "after-failed-audio"}
            await send(ws, "obs.begin", **tag, label="cup")
            await send(ws, "obs.frame", **tag, crop_b64="AQ==")
            await through(ws, "obs.candidate")
            await send(ws, "obs.accept", **tag)
            await through(ws, "segment.text", **tag)
            assert not spoken(backend.private_memory)
    asyncio.run(run())


def test_manual_replay_does_not_invent_a_book(backend):
    result = asyncio.run(backend.adapters.inspect_object("物品", "AQ=="))
    assert "书" not in result.summary and ("演示" in result.summary or "不确定" in result.summary)


def test_replay_answers_the_asked_budget_even_after_forgetting_another(backend):
    s = backend.session
    for text in ("生日礼物预算200元", "租房预算3000元"):
        s.start_user_turn(text, 1)
    def ask(text):
        s.start_user_turn(text, 1)
        return ModelAdapters._replay_reply(s.build_chat_messages(text), "private")
    assert "200" in ask("生日礼物预算多少？")
    s.start_user_turn("忘掉我的租房预算", 1)
    missing = ask("现在租房预算是多少？")
    assert "没" in missing and "200" not in missing and "3000" not in missing


def test_real_controller_binding_guards_http_audio_through_cut_disconnect_and_reclaim(backend, monkeypatch, tmp_path):
    import io
    import math
    import wave

    cfg = Settings(data_dir=tmp_path, provider_mode="replay", tts_provider="synthetic",
                   stt_base_url="http://127.0.0.1:1/v1", cors_origins=(ORIGIN,))
    monkeypatch.setattr(backend, "settings", cfg)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        period = struct.pack("<80h", *(round(6000 * math.sin(math.tau * i / 80)) for i in range(80)))
        wav.writeframes(period * 80)
    audio = buf.getvalue()

    async def run():
        entered, finish = asyncio.Event(), asyncio.Event()
        calls = []

        async def transcribe(base, settings, wav):
            assert wav.read() == audio
            calls.append(1)
            entered.set()
            await finish.wait()
            return "隔离测试转写"

        monkeypatch.setattr(local_stt, "_transcribe", transcribe)
        async with loopback() as address, tab(address) as (owner, first), tab(address) as (peer, _), \
                httpx.AsyncClient(base_url=f"http://{address}", trust_env=False) as http:
            async def upload(token, epoch, mode=None):
                params = {"mode_epoch": epoch}
                if mode:
                    params["mode"] = mode
                return await http.post("/api/stt/transcribe", params=params, content=audio,
                                       headers={"X-Control-Token": token, "Content-Type": "audio/wav", "Origin": ORIGIN})
            token = first["control_token"]
            assert (await upload("invalid", 1)).status_code == 403 and not calls
            pending = asyncio.create_task(upload(token, 1))
            await asyncio.wait_for(entered.wait(), 2)
            await send(peer, "privacy.cut", mode_epoch=1)
            await through(owner, "mode.state", mode="public")
            finish.set()
            response = await pending
            assert response.status_code == 409 and "转写" not in response.text
            assert (await upload(token, 2)).status_code == 403
            grant = (await through(peer, "mode.state", mode="public"))[-1]["public_stt_token"]
            entered.clear()
            finish.clear()
            public_upload = asyncio.create_task(upload(grant, 2, "public"))
            await asyncio.wait_for(entered.wait(), 2)
            await send(owner, "resume.private", mode_epoch=2)
            await through(owner, "mode.state", mode_epoch=3)
            finish.set()
            expired = await public_upload
            assert expired.status_code == 409 and "转写" not in expired.text
            assert (await upload(token, 1)).status_code == 403
            assert (await upload(token, 3)).json()["text"] == "隔离测试转写"
            await owner.close()
            await through(peer, "mode.state", controller_online=False)
            assert (await upload(token, 3)).status_code == 403
            await send(peer, "control.reclaim", mode_epoch=3)
            renewed = (await through(peer, "control.granted"))[-1]["control_token"]
            assert (await upload(token, 3)).status_code == 403
            assert (await upload(renewed, 3)).json()["text"] == "隔离测试转写"
            assert len(calls) == 4
            assert "转写" not in json.dumps(await inspect_state(address), ensure_ascii=False)
    asyncio.run(run())


def test_controller_online_in_websocket_snapshots_tracks_the_connected_owner(backend):
    async def run():
        async with loopback() as address:
            async with tab(address) as (ws, owner), tab(address) as (peer, observer):
                assert owner["is_controller"] is True and observer["is_controller"] is False
                assert owner["controller_online"] is True and observer["controller_online"] is True
                await ws.close()
                offline = (await through(peer, "mode.state", controller_online=False))[-1]
                assert offline["controller_paired"] is True and offline["is_controller"] is False
            async with tab(address) as (_, waiting):
                assert waiting["controller_paired"] is True and waiting["controller_online"] is False
                assert waiting["is_controller"] is False and not waiting.get("control_token")
    asyncio.run(run())


def test_disappearing_during_first_snapshot_releases_pairing(backend):
    class Gone:
        headers = {}

        async def accept(self):
            pass

        async def send_json(self, message):
            raise main.WebSocketDisconnect()

    asyncio.run(backend.websocket_endpoint(Gone()))
    assert backend._connected_clients == {}
    assert backend.session.active_controller_conn_id is None
    assert backend.session.has_paired_controller()


def test_controller_online_in_inspect_snapshot_tracks_the_connected_owner(backend):
    async def run():
        async with loopback() as address:
            assert (await inspect_state(address))["controller_online"] is False
            async with tab(address) as (ws, first), tab(address) as (peer, _):
                snapshot = await inspect_state(address)
                assert snapshot["controller_online"] is True and first["control_token"] not in json.dumps(snapshot)
                await ws.close()
                await through(peer, "mode.state", controller_online=False)
                assert (await inspect_state(address))["controller_online"] is False
    asyncio.run(run())


def test_reclaim_cannot_displace_an_online_controller(backend):
    async def run():
        async with loopback() as address, tab(address) as (owner, first), tab(address) as (peer, _):
            epoch = first["mode_epoch"]
            await send(peer, "control.reclaim", mode_epoch=epoch)
            await send(peer, "user.message", mode_epoch=epoch, text=QUESTION)
            frames = await barrier(peer)
            reasons = [f.get("reason") for f in frames
                       if f["type"] == "control.denied" and f["action"] == "control.reclaim"]
            assert reasons == ["controller_online"]
            assert any(f["type"] == "control.denied" and f["action"] == "user.message" for f in frames)
            assert not any(f["type"] == "control.granted" for f in frames)
            assert first["control_token"] not in json.dumps(frames)
            await send(owner, "privacy.cut", mode_epoch=epoch)
            public = (await through(owner, "mode.state", mode="public"))[-1]
            await send(owner, "resume.private", mode_epoch=public["mode_epoch"])
            assert (await through(owner, "mode.state", mode="private"))[-1]["is_controller"] is True
    asyncio.run(run())


def test_local_reclaim_rotates_a_lost_token_only_for_the_requester(backend, monkeypatch):
    async def run():
        async with loopback() as address:
            async with tab(address) as (_, initial):
                old = initial["control_token"]
                assert TOKEN.fullmatch(old)
            async with tab(address) as (peer, observer), tab(address) as (claimant, first):
                assert not observer.get("control_token") and not first.get("control_token")
                await send(claimant, "control.reclaim", mode_epoch=first["mode_epoch"])
                frames = await barrier(claimant)
                grants = [f for f in frames if f["type"] == "control.granted"]
                assert len(grants) == 1
                new = grants[0]["control_token"]
                assert TOKEN.fullmatch(new) and old != new
                others = await barrier(peer)
                assert not any(f["type"] == "control.granted" or f.get("is_controller") for f in others)
                assert any(f["type"] == "mode.state" and f["controller_online"] is True for f in others)
                assert any(f["type"] == "mode.state" and f["is_controller"] is True for f in frames)
                snapshot = await inspect_state(address)
                visible = [observer, first, others, snapshot, [f for f in frames if f["type"] != "control.granted"]]
                assert not TOKEN.search(json.dumps(visible))

        # Rebuild from the same temporary databases and authenticate via the ordinary WS path.
        monkeypatch.setattr(backend, "session", PresenceSession(backend.private_memory, backend.public_memory))
        async with loopback() as address, tab(address) as (returning, first):
            assert first["is_controller"] is False
            await send(returning, "control.auth", control_token=old)
            denied = (await through(returning, "control.denied", action="control.auth"))[-1]
            assert denied["reason"] == "invalid_token"
            await send(returning, "control.auth", control_token=new)
            assert (await through(returning, "mode.state", is_controller=True))[-1]["controller_online"] is True
    asyncio.run(run())


def test_allowed_browser_origin_does_not_make_a_remote_peer_local(backend):
    async def remote_peer(scope, receive, send_frame):
        # Only the ASGI peer address changes. All actual traffic uses the temporary loopback port.
        await backend.app({**scope, "client": ("192.0.2.8", 12345)}, receive, send_frame)

    async def run():
        async with loopback() as address, tab(address) as (_, first):
            old = first["control_token"]
        backend.session.start_user_turn("我对海鲜过敏", first["mode_epoch"])
        async with loopback(remote_peer) as address, tab(address) as (remote, initial):
            assert initial["private_memory_count"] is None and not initial["recent_events"]
            await send(remote, "control.reclaim", mode_epoch=initial["mode_epoch"])
            await send(remote, "control.auth", control_token=old)
            await send(remote, "privacy.cut", mode_epoch=initial["mode_epoch"], turn_id=initial["turn_id"])
            await send(remote, "user.message", mode_epoch=initial["mode_epoch"], text=QUESTION)
            frames = await through(remote, "control.denied", action="user.message")
            assert any(f["type"] == "control.denied" and f["action"] == "control.reclaim" for f in frames)
            for action in ("control.auth", "privacy.cut"):
                assert any(f["type"] == "control.denied" and f["action"] == action and
                           f["reason"] == "loopback_required" for f in frames)
            assert not any(f["type"] == "control.granted" or f.get("is_controller") for f in frames)
            assert not TOKEN.search(json.dumps(frames))
            assert backend.session.mode == "private" and backend.session.mode_epoch == initial["mode_epoch"]
            assert backend.session.is_active_turn(initial["turn_id"], initial["mode_epoch"])
            assert any(e["kind"] == "control.denied" and e.get("action") == "privacy.cut"
                       for e in backend.session.event_log)
        async with loopback() as address, tab(address) as (owner, _):
            await send(owner, "control.auth", control_token=old)
            await through(owner, "mode.state", is_controller=True)
    asyncio.run(run())


def test_unregistered_socket_fallback_never_gets_private_metadata(backend):
    frames = []

    class Unregistered:
        async def send_json(self, frame):
            frames.append(frame)

    session = backend.session
    session.start_user_turn("我对海鲜过敏", session.mode_epoch)
    snapshot = session.state_snapshot()
    assert snapshot["private_memory_count"] == 1
    asyncio.run(backend._broadcast_mode_state(snapshot, fallback_ws=Unregistered()))
    received, = frames
    assert received["is_controller"] is False
    assert received["private_memory_count"] is None
    assert received["context_budget"] is None
    assert received["recent_events"] == []


def test_two_local_reclaims_grant_exactly_one_token(backend):
    async def run():
        async with loopback() as address:
            async with tab(address) as (owner, _), tab(address) as (left, waiting), tab(address) as (right, _):
                await owner.close()
                peers = (left, right)
                await asyncio.gather(*(through(ws, "mode.state", controller_online=False) for ws in peers))
                await asyncio.gather(*(send(ws, "control.reclaim", mode_epoch=waiting["mode_epoch"]) for ws in peers))
                outcomes = []
                for frames in await asyncio.gather(barrier(left), barrier(right)):
                    decision, = [f for f in frames if f["type"] in {"control.granted", "control.denied"}]
                    outcomes.append(decision["type"])
                    if decision["type"] == "control.granted":
                        assert TOKEN.fullmatch(decision["control_token"])
                    else:
                        assert (decision["action"], decision["reason"]) == ("control.reclaim", "controller_online")
                        assert not TOKEN.search(json.dumps(frames))
                assert sorted(outcomes) == ["control.denied", "control.granted"]
    asyncio.run(run())


async def start_reply(ws, initial, scope):
    state = initial
    if scope == "public":
        await send(ws, "privacy.cut", mode_epoch=state["mode_epoch"])
        state = (await through(ws, "mode.state", mode="public"))[-1]
    epoch = state["mode_epoch"]
    tag = {"mode": state["mode"], "mode_epoch": epoch, "turn_id": state["turn_id"] + 1}
    if scope == "observation":
        obs = {"obs_id": "fixture-cup", "mode_epoch": epoch}
        await send(ws, "obs.begin", **obs, label="杯子")
        await send(ws, "obs.frame", **obs, label="杯子", crop_b64="AA==")
        await through(ws, "obs.candidate", **obs)
        await send(ws, "obs.accept", **obs)
        tag["obs_id"] = obs["obs_id"]
    else:
        await send(ws, "user.message", mode_epoch=epoch, text="公开提问" if scope == "public" else QUESTION)
    return tag


def assert_scope(frame, tag):
    assert {k: frame[k] for k in tag} == tag
    assert frame.get("obs_id") == tag.get("obs_id")


@pytest.mark.parametrize("scope", ["private", "public", "observation"])
def test_text_and_pcm_share_segment_identity_and_only_spoken_ack_commits(backend, monkeypatch, scope):
    async def phrases(*args, **kwargs):
        for phrase in PHRASES:
            yield phrase

    monkeypatch.setattr(backend.adapters, "generate_reply", phrases)

    async def run():
        async with loopback() as address, tab(address) as (ws, initial), tab(address) as (peer, _):
            tag = await start_reply(ws, initial, scope)
            frames = await through(ws, "segment.end", segment_id=len(PHRASES))
            frames.extend(await barrier(ws))
            texts = [f for f in frames if f["type"] == "segment.text"]
            assert [(f["segment_id"], f["text"]) for f in texts] == list(enumerate(PHRASES, 1))
            for frame in frames:
                if frame["type"] in TURN_EVENTS:
                    assert_scope(frame, tag)
            for text in texts:
                kinds = [f["type"] for f in frames if f.get("segment_id") == text["segment_id"]]
                assert kinds.index("segment.text") < kinds.index("audio.chunk") < kinds.index("segment.end")

            ack = {"turn_id": tag["turn_id"], "mode_epoch": tag["mode_epoch"], "segment_id": 1, "status": "spoken"}
            if scope != "public":
                await send(peer, "playback.ack", **ack)
                other_frames = await barrier(peer)
                assert not any(f["type"] in TURN_EVENTS for f in other_frames)
                assert all(phrase not in json.dumps(other_frames, ensure_ascii=False) for phrase in PHRASES)
            await send(ws, "playback.ack", **{**ack, "mode_epoch": ack["mode_epoch"] - 1})
            await send(ws, "playback.ack", **{**ack, "turn_id": ack["turn_id"] + 1})
            await barrier(ws)
            assert spoken(backend.private_memory) == spoken(backend.public_memory) == []
            await send(ws, "playback.ack", **ack)
            await barrier(ws)
            prefix = [(tag["turn_id"], PHRASES[0])]
            assert spoken(backend.private_memory) == ([] if scope == "public" else prefix)
            assert spoken(backend.public_memory) == (prefix if scope == "public" else [])
    asyncio.run(run())


def assert_safe_error(frame, tag, source, exception_type):
    assert_scope(frame, tag)
    assert frame["source"] == source and frame["error"] == exception_type.__name__
    assert isinstance(frame["message"], str) and re.search(r"[\u4e00-\u9fff]", frame["message"])
    code = frame["error_code"]
    assert isinstance(code, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", code)
    if code.startswith(("chat_", "tts_")):
        assert code.startswith(source + "_")
    wire = json.dumps(frame, ensure_ascii=False)
    assert all(value not in wire for value in (DETAIL, API_KEY, QUESTION))


@pytest.mark.parametrize("scope,exception_type", [("private", httpx.ConnectError), ("observation", RuntimeError)])
def test_first_pcm_failure_keeps_text_before_and_after_failure_without_spoken_memory(
    backend, monkeypatch, caplog, scope, exception_type
):
    caplog.set_level("INFO")

    async def run():
        first_pcm = asyncio.get_running_loop().create_future()
        voice_started, voice_failed, release_last_phrase = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def phrases(*args, **kwargs):
            for phrase in PHRASES[:-1]:
                yield phrase
            await release_last_phrase.wait()
            yield PHRASES[-1]

        async def voice(sentence):
            voice_started.set()
            try:
                yield await asyncio.shield(first_pcm)
            except exception_type:
                voice_failed.set()
                raise

        monkeypatch.setattr(backend.adapters, "generate_reply", phrases)
        monkeypatch.setattr(backend.adapters, "stream_voice_pcm_with_rate", voice)
        async with loopback() as address, tab(address) as (ws, initial), tab(address) as (peer, _):
            tag = await start_reply(ws, initial, scope)
            await asyncio.wait_for(voice_started.wait(), 3)
            frames = await through(ws, "segment.text", segment_id=len(PHRASES) - 1)
            assert [f["text"] for f in frames if f["type"] == "segment.text"] == list(PHRASES[:-1])
            ack = {"mode_epoch": tag["mode_epoch"], "turn_id": tag["turn_id"], "segment_id": 1, "status": "spoken"}
            await send(ws, "playback.ack", **ack)
            frames.extend(await barrier(ws))
            assert spoken(backend.private_memory) == spoken(backend.public_memory) == []

            first_pcm.set_exception(exception_type(DIAGNOSTIC))
            await asyncio.wait_for(voice_failed.wait(), 3)
            release_last_phrase.set()
            frames.extend(await through(ws, "segment.text", segment_id=len(PHRASES)))
            if not any(f["type"] == "turn.error" for f in frames):
                frames.extend(await through(ws, "turn.error"))
            frames.extend(await barrier(ws))
            texts = [f for f in frames if f["type"] == "segment.text"]
            assert [(f["segment_id"], f["text"]) for f in texts] == list(enumerate(PHRASES, 1))
            for frame in texts:
                assert_scope(frame, tag)
            for error in (f for f in frames if f["type"] == "turn.error"):
                assert_safe_error(error, tag, "tts", exception_type)
            assert not any(f["type"] in {"segment.begin", "audio.chunk", "segment.end", "playback.ack"} for f in frames)

            await send(ws, "playback.ack", **ack)
            await barrier(ws)
            assert spoken(backend.private_memory) == spoken(backend.public_memory) == []
            await send(ws, "privacy.cut", mode_epoch=tag["mode_epoch"], turn_id=tag["turn_id"],
                       last_full_segment_id=len(PHRASES))
            public = (await through(ws, "mode.state", mode="public"))[-1]
            assert spoken(backend.private_memory) == spoken(backend.public_memory) == []
            observer = await barrier(peer)
            assert not any(f["type"] in TURN_EVENTS for f in observer)
            exposed = json.dumps([public, observer, await inspect_state(address)], ensure_ascii=False) + caplog.text
            assert all(value not in exposed for value in (DETAIL, API_KEY, QUESTION, *PHRASES))
    asyncio.run(run())


@pytest.mark.parametrize("scope", ["private", "public"])
def test_chat_failure_before_first_phrase_has_safe_chinese_error_and_no_text(backend, monkeypatch, caplog, scope):
    caplog.set_level("INFO")

    async def unavailable(messages, **kwargs):
        if messages:
            raise httpx.ConnectError(DIAGNOSTIC)
        yield "unexpected empty prompt"

    monkeypatch.setattr(backend.adapters, "generate_reply", unavailable)

    async def run():
        async with loopback() as address, tab(address) as (ws, initial), tab(address) as (observer, _):
            tag = await start_reply(ws, initial, scope)
            frames = await through(ws, "turn.error")
            assert_safe_error(frames[-1], tag, "chat", httpx.ConnectError)
            await asyncio.gather(*tuple(backend._active_reply_tasks))
            frames.extend(await barrier(ws))
            assert not any(f["type"] in {"segment.text", "audio.chunk", "segment.end", "playback.ack", "turn.done"}
                           for f in frames)
            other = await barrier(observer)
            assert not any(f["type"] in TURN_EVENTS for f in other)
            exposed = json.dumps([other, await inspect_state(address)], ensure_ascii=False) + caplog.text
            assert all(value not in exposed for value in (DETAIL, API_KEY, QUESTION))
            assert spoken(backend.private_memory) == spoken(backend.public_memory) == []
    asyncio.run(run())


def test_turn_vision_and_control_share_the_socket_send_lock(backend, monkeypatch):
    async def run():
        entered, release, inspected, control_received = (asyncio.Event() for _ in range(4))
        in_flight, overlaps = set(), []
        original_send, original_receive = main.WebSocket.send_json, main.WebSocket.receive_json
        original_store = backend.session.store_observation_candidate

        async def observed_send(ws, message, *args, **kwargs):
            kind = message["type"]
            if in_flight:
                overlaps.append((kind, tuple(in_flight)))
            in_flight.add(kind)
            try:
                if kind == "turn.stage":
                    entered.set()
                    await release.wait()
                return await original_send(ws, message, *args, **kwargs)
            finally:
                in_flight.discard(kind)

        async def observed_receive(ws, *args, **kwargs):
            message = await original_receive(ws, *args, **kwargs)
            if message["type"] == "memory.list":
                control_received.set()
            return message

        def observed_store(*args):
            stored = original_store(*args)
            if stored:
                inspected.set()
            return stored

        monkeypatch.setattr(main.WebSocket, "send_json", observed_send)
        monkeypatch.setattr(main.WebSocket, "receive_json", observed_receive)
        monkeypatch.setattr(backend.session, "store_observation_candidate", observed_store)
        async with loopback() as address, tab(address) as (ws, initial):
            epoch = initial["mode_epoch"]
            await send(ws, "user.message", mode_epoch=epoch, text=QUESTION)
            try:
                await asyncio.wait_for(entered.wait(), 3)
                tag = {"obs_id": "concurrent-candidate", "mode_epoch": epoch}
                await send(ws, "obs.begin", **tag, label="杯子")
                await send(ws, "obs.frame", **tag, crop_b64="AQ==")
                await send(ws, "memory.list", mode_epoch=epoch)
                await asyncio.wait_for(asyncio.gather(inspected.wait(), control_received.wait()), 3)
                assert in_flight == {"turn.stage"}
                assert overlaps == []
            finally:
                release.set()
            received = {}
            while not {"turn.done", "obs.candidate", "memory.items"} <= received.keys():
                message = json.loads(await asyncio.wait_for(ws.recv(), 3))
                received[message["type"]] = message
            assert received["obs.candidate"]["obs_id"] == tag["obs_id"]
            assert overlaps == []
    asyncio.run(run())


@pytest.mark.parametrize("disconnected", [main.WebSocketDisconnect, OSError])
def test_vision_send_disconnect_is_not_a_provider_failure(backend, disconnected):
    async def run():
        class ClosingSocket:
            async def send_json(self, message):
                assert message["type"] == "obs.candidate"
                raise disconnected()

        session = backend.session
        assert session.claim_initial_controller("owner")
        assert session.begin_observation("window-closed", "杯子", 1, owner_conn_id="owner")
        await backend._inspect_frame(ClosingSocket(), "owner", "window-closed", 1, "杯子", "AQ==")
        assert session.get_observation("window-closed").candidate_ready
        assert not any(e["kind"] == "vision.failed" for e in session.event_log)
    asyncio.run(run())


@pytest.mark.parametrize("request_id,fail", [("local-request-success", False), ("local-request-error", True),
                                              (None, False)])
def test_client_request_id_round_trips_only_to_its_own_turn(backend, monkeypatch, request_id, fail):
    async def broken_chat(*args, **kwargs):
        raise httpx.ConnectError("fixture connection closed")
        yield

    if fail:
        monkeypatch.setattr(backend.adapters, "generate_reply", broken_chat)

    async def run():
        async with loopback() as address, tab(address) as (ws, _), tab(address) as (peer, _):
            data = {"client_req_id": request_id} if request_id is not None else {}
            await send(ws, "user.message", mode_epoch=1, text=QUESTION, **data)
            frames = await through(ws, "turn.error" if fail else "turn.done")
            expected = {"turn.error"} if fail else {"turn.stage", "segment.text", "segment.begin", "turn.done"}
            assert expected <= {f["type"] for f in frames}
            for frame in frames:
                if frame["type"] in TURN_EVENTS or (frame["type"] == "mode.state" and frame["turn_id"] == 1):
                    assert ("client_req_id" in frame) == (request_id is not None)
                    assert frame.get("client_req_id") == request_id
            assert all("client_req_id" not in f for f in await barrier(peer))
    asyncio.run(run())


@pytest.mark.parametrize("action", ["privacy.cut", "user.message", "turn.interrupt", "obs.end"])
@pytest.mark.parametrize("late_result", ["text", "error"])
def test_revoked_scope_drops_a_late_model_result(backend, monkeypatch, action, late_result):
    async def run():
        waiting, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        replacement = "新一轮提问"

        async def delayed(messages, **kwargs):
            if messages[-1]["content"] == replacement:
                return
            waiting.set()
            try:
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    # A provider result already in flight can still arrive on cancellation.
                    pass
                if late_result == "error":
                    raise httpx.ConnectError(DETAIL)
                yield QUESTION
            finally:
                finished.set()

        monkeypatch.setattr(backend.adapters, "generate_reply", delayed)
        async with loopback() as address, tab(address) as (ws, initial), tab(address) as (peer, _):
            tag = await start_reply(ws, initial, "observation" if action == "obs.end" else "private")
            await asyncio.wait_for(waiting.wait(), 3)
            bystander = []
            if action == "privacy.cut":
                await send(peer, action, mode_epoch=tag["mode_epoch"])
                bystander = await through(peer, "mode.state", mode="public")
            elif action == "obs.end":
                await send(ws, action, mode_epoch=tag["mode_epoch"], obs_id=tag["obs_id"])
            elif action == "user.message":
                await send(ws, action, mode_epoch=tag["mode_epoch"], text=replacement)
            else:
                await send(ws, action, mode_epoch=tag["mode_epoch"], turn_id=tag["turn_id"])
            frames = await barrier(ws)
            release.set()
            await asyncio.wait_for(finished.wait(), 3)
            frames.extend(await barrier(ws))
            bystander.extend(await barrier(peer))
            assert not any(f["type"] in TURN_EVENTS and f.get("turn_id") == tag["turn_id"] for f in frames)
            assert not any(f["type"] in TURN_EVENTS for f in bystander)
            visible = json.dumps([frames, bystander, await inspect_state(address)], ensure_ascii=False)
            assert DETAIL not in visible and QUESTION not in visible
            assert spoken(backend.private_memory) == spoken(backend.public_memory) == []
    asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True], ids=["serial-baseline", "prefetch"])
def test_ttfa_bench_latency_uses_current_phrase_and_voice_interface(backend, monkeypatch, streaming):
    async def run():
        fixture = bench.Service()
        async with await asyncio.start_server(fixture.handle, "127.0.0.1", 0) as upstream:
            base = f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}/v1"
            adapter = ModelAdapters(Settings(provider_mode="local", chat_base_url=base, chat_api_key="",
                                             tts_provider="openai", tts_base_url=base, tts_api_key=""))
            monkeypatch.setattr(backend, "adapters", adapter)
            if not streaming:
                monkeypatch.setattr(backend, "_prefetch_phrases", bench.serial)
                monkeypatch.setattr(adapter, "_openai_speech_pcm", bench.whole_wav.__get__(adapter))
            async with loopback() as address, tab(address) as (ws, initial):
                elapsed, turn = await bench.latency(ws, fixture, streaming)
                assert elapsed > 0 and turn == initial["turn_id"] + 1
                assert spoken(backend.private_memory) == spoken(backend.public_memory) == []
    asyncio.run(run())
