"""Loopback-only comparison at the receiving WebSocket, plus cancellation/SQLite checks."""
import asyncio
from contextlib import aclosing
from inspect import signature
import json
import logging
import os
from pathlib import Path
import socket
import sqlite3
from statistics import median
import struct
import sys
import tempfile
from time import perf_counter

import httpx
import uvicorn
from websockets.asyncio.client import connect

P1, P2, P3 = "第一句话。", "第二句话。", "第三句话。"
BLOCK = b"\x10\x00" * 2400
WAV = (b"RIFF" + struct.pack("<I", 36 + 2 * len(BLOCK)) + b"WAVEfmt "
       + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
       + b"data" + struct.pack("<I", 2 * len(BLOCK)))


class TimingRecords(logging.Handler):
    def __init__(self):
        super().__init__()
        self.by_turn = {}

    def emit(self, record):
        _, turn, payload = record.args
        self.by_turn[turn] = json.loads(payload)


class Round:
    def __init__(self, interrupt=False):
        self.interrupt = interrupt
        self.tail_sent = set()
        self.overlap = None
        self.started = {key: asyncio.Event() for key in ("sse", P1, P2, P3)}
        self.closed = {key: asyncio.Event() for key in self.started}


class Service:
    """Send partial HTTP bodies. In interrupt rounds EOF can only come from the client."""
    def __init__(self):
        self.round = None

    async def handle(self, reader, writer):
        r = self.round
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode("ascii").split("\r\n")
            length = next(int(h.split(":")[1]) for h in headers if h.lower().startswith("content-length:"))
            payload = json.loads(await reader.readexactly(length))
            if "/chat/completions " in headers[0]:
                phrases = [P1, P2, P3] if r.interrupt else [P1, P2]
                sse = "".join("data: " + json.dumps({"choices": [{"delta": {"content": p}}]}) + "\n\n"
                              for p in phrases).encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + sse)
                r.started["sse"].set()
                if r.interrupt:
                    await writer.drain()
                    assert await reader.read(1) == b""
                    r.closed["sse"].set()
                else:
                    writer.write(b"data: [DONE]\n\n")
            else:
                assert "/audio/speech " in headers[0]
                key = payload["input"]
                r.started[key].set()
                if key == P2:
                    r.overlap = P1 not in r.tail_sent
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {len(WAV)+2*len(BLOCK)}\r\nConnection: close\r\n\r\n".encode())
                writer.write(WAV)
                if key != P3:
                    writer.write(BLOCK)
                await writer.drain()
                if r.interrupt and key in (P2, P3):
                    assert await reader.read(1) == b""
                    r.closed[key].set()
                else:
                    await asyncio.sleep(0.12 if not r.interrupt else 0.005)
                    r.tail_sent.add(key)
                    writer.write(BLOCK)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


async def serial(sentences, current, mark):
    from app.main import _voice_chunks_with_rate
    async with aclosing(sentences):
        async for sentence in sentences:
            if not current():
                return
            async with aclosing(_voice_chunks_with_rate(sentence)) as stream:
                yield sentence, stream


async def whole_wav(self, sentence, chunk_samples):
    from app.providers import wav_bytes_to_mono_pcm
    url = self.cfg.tts_base_url + "/audio/speech"
    self._assert_voice_target_allowed(url, "openai")
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        resp = await client.post(url, json={"input": sentence, "response_format": "wav",
                                            "model": self.cfg.tts_model, "voice": "auto", "speed": 1})
        resp.raise_for_status()
    pcm, rate = wav_bytes_to_mono_pcm(resp.content)
    for i in range(0, len(pcm), 2 * chunk_samples):
        yield pcm[i:i+2*chunk_samples], rate


async def message(ws):
    msg = json.loads(await asyncio.wait_for(ws.recv(), 4))
    assert msg["type"] != "turn.error", msg.get("error")
    return msg


async def send(ws, kind, **fields):
    await ws.send(json.dumps({"type": kind, "mode_epoch": 1, **fields}))


async def latency(ws, fixture, streaming):
    fixture.round = r = Round()
    start = perf_counter()
    await send(ws, "user.message", text="基准")
    elapsed = None
    ends = []
    while len(ends) < 2:
        m = await message(ws)
        if m["type"] == "audio.chunk" and elapsed is None:
            elapsed = (perf_counter() - start) * 1000
            assert (P1 not in r.tail_sent) == streaming
        if m["type"] == "segment.end":
            ends.append(m["segment_id"])
            assert m["total_samples"] == 4800
    assert r.overlap is streaming
    assert ends == [1, 2] and elapsed is not None
    return elapsed, m["turn_id"]


async def interrupt(ws, fixture):
    from app import main
    fixture.round = r = Round(True)
    await send(ws, "user.message", text="抢话基准")
    while True:
        m = await message(ws)
        if m["type"] == "segment.end" and m["segment_id"] == 1:
            await send(ws, "playback.ack", turn_id=m["turn_id"], segment_id=1, status="spoken")
        if m["type"] == "audio.chunk" and m["segment_id"] == 2:
            turn = m["turn_id"]
            break
    await asyncio.wait_for(r.started[P3].wait(), 4)
    active, = main._active_reply_tasks
    await send(ws, "turn.interrupt", turn_id=turn)
    late = 0
    while True:
        m = await message(ws)
        if m["type"] == "turn.interrupted":
            assert (m["mode_epoch"], m["turn_id"]) == (1, turn)
            break
        late += int(m.get("turn_id") == turn and m["type"] in ("segment.begin", "audio.chunk", "segment.end"))
    await asyncio.wait_for(asyncio.gather(*(r.closed[k].wait() for k in ("sse", P2, P3))), 3)
    await asyncio.wait_for(asyncio.gather(active, return_exceptions=True), 3)
    assert active.cancelled()
    await send(ws, "playback.ack", turn_id=turn, segment_id=2, status="spoken")
    # FIFO barrier after the stale ACK and TCP EOF on all three outstanding streams.
    await send(ws, "control.auth", control_token="invalid")
    while True:
        m = await message(ws)
        if m["type"] == "control.denied":
            break
        late += int(m.get("turn_id") == turn and m["type"] in ("segment.begin", "audio.chunk", "segment.end"))
    assert late == 0
    for domain in ("private", "public"):
        with sqlite3.connect(Path(os.environ["DATA_DIR"]) / (domain + ".db")) as db:
            rows = db.execute("SELECT text FROM turns WHERE role='assistant' AND turn_id=?", (turn,)).fetchall()
        db.close()
        assert rows == ([(P1,)] if domain == "private" else [])
    return late


async def bench():
    from app import main
    from app.config import Settings
    from app.providers import ModelAdapters

    fixture = Service()
    http = await asyncio.start_server(fixture.handle, "127.0.0.1", 0)
    http_url = f"http://127.0.0.1:{http.sockets[0].getsockname()[1]}/v1"
    adapter = ModelAdapters(Settings(provider_mode="local", chat_base_url=http_url, chat_api_key="",
                                     tts_provider="openai", tts_base_url=http_url, tts_api_key=""))
    main.adapters = adapter
    main.session.compact_threshold = 10**6
    real_prefetch = main._prefetch_phrases

    async with http:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            server = uvicorn.Server(uvicorn.Config(main.app, log_level="error", access_log=False))
            task = asyncio.create_task(server.serve(sockets=[listener]))
            try:
                while not server.started:
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)
                options = {"proxy": None} if "proxy" in signature(connect).parameters else {}
                records = TimingRecords()
                timing_log = logging.getLogger("uvicorn.error.presence.timing")
                timing_log.setLevel(logging.INFO)
                timing_log.propagate = False
                timing_log.addHandler(records)
                async with connect(f"ws://127.0.0.1:{listener.getsockname()[1]}/ws", **options) as ws:
                    assert (await message(ws))["is_controller"]
                    old, new, new_turns = [], [], []
                    # Alternating paired trials on the same warmed WebSocket and endpoints.
                    for i in range(51):
                        for streaming in ([False, True] if i % 2 == 0 else [True, False]):
                            if streaming:
                                main._prefetch_phrases = real_prefetch
                                adapter.__dict__.pop("_openai_speech_pcm", None)
                            else:
                                main._prefetch_phrases = serial
                                adapter._openai_speech_pcm = whole_wav.__get__(adapter)
                            t, turn = await latency(ws, fixture, streaming)
                            if i:
                                (new if streaming else old).append(t)
                                if streaming:
                                    new_turns.append(turn)
                    main._prefetch_phrases = real_prefetch
                    adapter.__dict__.pop("_openai_speech_pcm", None)
                    leaks = sum([await interrupt(ws, fixture) for _ in range(30)])
                    assert len(old) == len(new) == 50 and median(new) < 0.75 * median(old)
                    measurements = [records.by_turn[t] for t in new_turns]
                    assert all(set(row) == main._TIMING_FIELDS for row in measurements)
                    def stats(series):
                        return {"p50_ms": round(median(series), 2), "p95_ms": round(sorted(series)[47], 2)}
                    print(json.dumps({"paired_warm_trials": len(new), "whole_serial": stats(old),
                                      "stream_prefetch": stats(new), "early_pcm": len(new),
                                      "preloaded_second": len(new), "interrupt_trials": 30,
                                      "three_peer_EOF_and_task_cancelled": 30, "late_frames": leaks,
                                      "db_prefix_only": 30, "stage_p50_ms": {
                                          k: round(median(row[k] for row in measurements), 2)
                                          for k in sorted(main._TIMING_FIELDS)}}, indent=2))
            finally:
                main._prefetch_phrases = real_prefetch
                server.should_exit = True
                await task
                main.private_memory.close()
                main.public_memory.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Benchmark acceptance checks require Python without -O")
    with tempfile.TemporaryDirectory(prefix="presence-ttfa-") as data:
        os.environ.update(DATA_DIR=data, PRESENCE_SKIP_DOTENV="1", PROVIDER_MODE="replay", TTS_PROVIDER="synthetic")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        asyncio.run(bench())

