import asyncio
import base64
import io
import json
import math
import struct
import wave

import httpx
import pytest
from websockets.asyncio.server import serve

from app import main
from app.config import Settings
from app.memory import DomainMemoryStore
from app.providers import ModelAdapters, SAMPLE_RATE, wav_bytes_to_pcm24k
from app.state import PresenceSession


def _delta(text):
    return {"choices": [{"delta": {"content": text}}]}


def _chat_with_sse(monkeypatch, events):
    requests = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for event in events:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()
            yield b"data: [DONE]\n\n"

    def upstream(request):
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Stream())

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(upstream), **kw))
    cfg = Settings(provider_mode="local", chat_base_url="http://127.0.0.1:0/v1",
                   chat_api_key="", chat_model="fixture-model", tts_provider="synthetic")
    return ModelAdapters(cfg), requests


@pytest.mark.parametrize(("operation", "limit"), [("chat", 180), ("summary", 420)])
def test_chat_and_summary_send_their_token_limits(monkeypatch, operation, limit):
    adapter, requests = _chat_with_sse(monkeypatch, [_delta("收到了。")])
    prompt = "这次测试的对话。"

    async def run():
        if operation == "summary":
            return await adapter.summarize_private("上一段摘要。", prompt)
        messages = [{"role": "user", "content": prompt}]
        return "".join([part async for part in adapter.generate_reply(messages, "private")])

    assert asyncio.run(run()) == "收到了。"
    assert len(requests) == 1
    payload = requests[0]
    assert prompt in payload["messages"][-1]["content"]
    assert payload["max_tokens"] == limit


@pytest.mark.parametrize("event", [
    pytest.param({"id": "fixture-chunk"}, id="no-choices"),
    pytest.param({"choices": []}, id="empty-choices"),
    pytest.param({"choices": [{"finish_reason": "stop"}]}, id="missing-delta"),
    pytest.param({"choices": [{"delta": None}]}, id="null-delta"),
    pytest.param({"choices": ["metadata"]}, id="non-dict-choice"),
    pytest.param({"choices": [None]}, id="null-choice"),
    pytest.param({"choices": [], "usage": {"total_tokens": 9}}, id="usage-before-more-content"),
])
def test_sse_continues_past_non_content_frames(monkeypatch, event):
    events = [_delta("看到"), event, _delta("杯子了。"), {"usage": {"total_tokens": 12}, "choices": []}]
    adapter, _ = _chat_with_sse(monkeypatch, events)

    async def run():
        messages = [{"role": "user", "content": "你看到了什么？"}]
        return "".join([part async for part in adapter.generate_reply(messages, "private")])

    assert asyncio.run(run()) == "看到杯子了。"


@pytest.mark.parametrize(("body", "tokens", "failure"), [
    pytest.param(
        b': wire-comment\n\ndata: :keepalive\n\ndata: {"choices":[{"delta":{"content":"one"}}]}\n\n'
        b'data: heartbeat\n\ndata: :ok\n\ndata: {"choices":[{"delta":{"content":"two"}}]}\n\ndata: [DONE]\n\n',
        ["one", "two"], None, id="non-json-heartbeats",
    ),
    pytest.param(
        b'data: {"choices":[{"delta":{"content":"one"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        ["one"], None, id="finish-reason-without-done",
    ),
    pytest.param(b"data: heartbeat\n\ndata: [DONE]\n\n", [], ValueError, id="empty-stream"),
    pytest.param(
        b'data: {"choices":[{"delta":{"content":"one"}}]}\n\ndata: heartbeat\n\n',
        ["one"], ValueError, id="missing-terminator",
    ),
    pytest.param(
        b'data: {"choices":[{"delta":{"content":"one"}}]}\n\ndata: {"choices":[',
        ["one"], json.JSONDecodeError, id="truncated-json",
    ),
])
def test_sse_ignores_heartbeat_lines_but_reports_empty_or_truncated_replies(monkeypatch, body, tokens, failure):
    client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))
    adapter = ModelAdapters(Settings(provider_mode="local", chat_base_url="http://127.0.0.1:0/v1"))
    received, stages = [], []

    async def run():
        async for token in adapter._chat_tokens(
            [{"role": "user", "content": "test"}],
            on_http_request=lambda _url, _payload, sent, stage, status, err: stages.append((sent, stage, status, err)),
        ):
            received.append(token)

    if failure is None:
        asyncio.run(run())
        assert stages == [(True, "accepted", 200, None)]
    else:
        with pytest.raises(failure):
            asyncio.run(run())
        assert stages == [(True, "accepted", 200, None), (True, "stream_failed", 200, failure.__name__)]
    assert received == tokens


@pytest.mark.parametrize("mode", ["cloud", "local"])
def test_first_audio_precedes_last_sse_token(mode, tmp_path, monkeypatch):
    async def run():
        heard = asyncio.Event()
        sent = []

        def delta(token):
            return ('data: ' + json.dumps({'choices': [{'delta': {'content': token}}]}, ensure_ascii=False) + '\n\n').encode()

        class DelayedTokens(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b': keepalive\n\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                first = delta('第') + delta('一句。')
                yield first[:55]
                yield first[55:]
                await heard.wait()
                yield delta('温度是 3.') + delta('5 度！Second.') + delta('尾句')
                yield b'data: {"choices":[]}\n\ndata: [DONE]\n\n'

        class Socket:
            async def send_json(self, message):
                sent.append(message)
                if message['type'] == 'audio.chunk':
                    heard.set()

        def chat(request):
            assert request.method == 'POST' and request.url.path.endswith('/chat/completions')
            assert json.loads(request.content)['stream'] is True
            return httpx.Response(200, stream=DelayedTokens(), headers={'Content-Type': 'text/event-stream'})

        factory = httpx.AsyncClient
        monkeypatch.setattr(httpx, 'AsyncClient', lambda **kwargs: factory(transport=httpx.MockTransport(chat), **kwargs))
        adapters = ModelAdapters(Settings(provider_mode=mode, tts_provider='synthetic'))
        stores = [DomainMemoryStore(tmp_path / f'{name}.db') for name in ('private', 'public')]
        session = PresenceSession(*stores)
        monkeypatch.setattr(main, 'session', session)
        monkeypatch.setattr(main, 'adapters', adapters)
        turn = session.start_user_turn('你好', 1)
        try:
            await asyncio.wait_for(main._stream_turn_reply(Socket(), turn, 1,
                adapters.generate_reply(session.build_chat_messages('你好'), 'private'), 'private'), 3)
            assert [m['text'] for m in sent if m['type'] == 'segment.begin'] == ['第一句。', '温度是 3.5 度！', 'Second.', '尾句']
            for end in (m for m in sent if m['type'] == 'segment.end'):
                offset = 0
                for chunk in (m for m in sent if m['type'] == 'audio.chunk' and m['segment_id'] == end['segment_id']):
                    assert chunk['sample_offset'] == offset
                    offset += len(base64.b64decode(chunk['pcm_b64'])) // 2
                assert end['total_samples'] == offset > 0
        finally:
            for store in stores:
                store.close()

    asyncio.run(run())


def test_cosyvoice_websocket_protocol_and_keyless_fallback(monkeypatch):
    async def run():
        received = []
        headers = []

        async def service(ws):
            headers.append(ws.request.headers['Authorization'])
            start = json.loads(await ws.recv())
            received.append(start)
            await ws.send(json.dumps({'header': {'event': 'task-started'}}))
            received.extend([json.loads(await ws.recv()), json.loads(await ws.recv())])
            await ws.send(b'\x10\x00\x20\x00')
            await ws.send(b'\x30\x00')
            await ws.send(json.dumps({'header': {'event': 'task-finished'}}))

        monkeypatch.setenv('no_proxy', '127.0.0.1,localhost')
        async with serve(service, '127.0.0.1', 0) as server:
            url = f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/api-ws/v1/inference'
            adapters = ModelAdapters(Settings(tts_provider='dashscope', dashscope_api_key='test-key', tts_ws_url=url))
            chunks = [chunk async for chunk in adapters.stream_voice_pcm('开口了。')]
        assert headers == ['Bearer test-key']
        assert [cmd['header']['action'] for cmd in received] == ['run-task', 'continue-task', 'finish-task']
        assert len({cmd['header']['task_id'] for cmd in received}) == 1
        params = received[0]['payload']['parameters']
        assert (params['sample_rate'], params['format']) == (SAMPLE_RATE, 'pcm') == (24000, 'pcm')
        assert received[1]['payload']['input']['text'] == '开口了。'
        assert [(offset, base64.b64decode(pcm), total) for offset, pcm, total in chunks] == [
            (0, b'\x10\x00\x20\x00', 2), (2, b'\x30\x00', 3)]

        fallback = ModelAdapters(Settings(tts_provider='dashscope', dashscope_api_key='', tts_ws_url=url))
        synthetic = ModelAdapters(Settings(tts_provider='synthetic'))
        assert [c async for c in fallback.stream_voice_pcm('你好')] == [c async for c in synthetic.stream_voice_pcm('你好')]

    asyncio.run(run())


def _make_wav_bytes(sample_rate: int, channels: int, duration_sec: float = 0.25) -> bytes:
    frames = int(sample_rate * duration_sec)
    raw = bytearray()
    for i in range(frames):
        val = int(12000 * math.sin(2 * math.pi * 440 * i / sample_rate))
        for _ in range(channels):
            raw.extend(struct.pack('<h', val))
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(raw))
    return buf.getvalue()


def test_wav_bytes_to_pcm24k_resamples_stereo_and_mono():
    mono_32k = _make_wav_bytes(32000, 1, 0.25)
    pcm_mono = wav_bytes_to_pcm24k(mono_32k, SAMPLE_RATE)
    assert len(pcm_mono) // 2 == int(SAMPLE_RATE * 0.25)

    stereo_48k = _make_wav_bytes(48000, 2, 0.25)
    pcm_stereo = wav_bytes_to_pcm24k(stereo_48k, SAMPLE_RATE)
    assert len(pcm_stereo) // 2 == int(SAMPLE_RATE * 0.25)


def test_openai_http_tts_protocol_and_chunking(monkeypatch):
    async def run():
        seen = []
        wav_32k = _make_wav_bytes(32000, 1, 0.3)

        def handler(request: httpx.Request):
            seen.append((request.method, str(request.url), json.loads(request.content)))
            return httpx.Response(200, content=wav_32k, headers={'Content-Type': 'audio/wav'})

        trust_envs = []
        real_client = httpx.AsyncClient

        def fake_client(**kwargs):
            trust_envs.append(kwargs.get('trust_env'))
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, 'AsyncClient', fake_client)
        adapters = ModelAdapters(Settings(
            tts_provider='openai',
            tts_base_url='http://127.0.0.1:9880/v1',
            tts_voice='温柔',
            tts_speed=0.95,
        ))
        chunks = [c async for c in adapters.stream_voice_pcm('你好呀。', chunk_samples=2000)]

        assert trust_envs == [False]
        assert len(seen) == 1
        assert seen[0][0] == 'POST' and seen[0][1] == 'http://127.0.0.1:9880/v1/audio/speech'
        assert seen[0][2]['input'] == '你好呀。'
        assert seen[0][2]['voice'] == '温柔'
        assert seen[0][2]['response_format'] == 'wav'
        assert seen[0][2]['speed'] == 0.95

        offset = 0
        for start, b64, total in chunks:
            assert start == offset
            offset += len(base64.b64decode(b64)) // 2
            assert total == offset
        assert adapters.last_sample_rate == 32000
        assert offset == int(32000 * 0.3)

    asyncio.run(run())


@pytest.mark.parametrize('resume_before_return', [False, True])
def test_rolling_summary_preserves_new_turns_and_drops_old_epoch(resume_before_return, tmp_path):
    async def run():
        stores = [DomainMemoryStore(tmp_path / f'{name}.db') for name in ('private', 'public')]
        session = PresenceSession(*stores, compact_threshold=6)
        adapters = ModelAdapters(Settings(provider_mode='replay'))
        for i in range(6):
            session.start_user_turn(f'消息{i}', 1)
        gate = asyncio.Event()

        async def delayed(old, text):
            try:
                await gate.wait()
            except asyncio.CancelledError:
                await gate.wait()
            return await adapters.summarize_private(old, text)

        try:
            session.schedule_summary(delayed)
            pending = session.summary_task
            await asyncio.sleep(0)
            session.start_user_turn('摘要运行期间的新消息', 1)
            session.schedule_summary(delayed)
            assert session.summary_task is pending
            if resume_before_return:
                session.cut_to_public()
                session.resume_private(2)
            gate.set()
            await pending
            if resume_before_return:
                assert len(session.private_history) == 7 and stores[0].latest_summary() == ('', 0)
            else:
                summary, count = stores[0].latest_summary()
                assert count == 2 and '消息0' in summary and '消息1' in summary
                assert [m.text for m in session.private_history] == ['消息2', '消息3', '消息4', '消息5', '摘要运行期间的新消息']
            assert stores[1].latest_summary() == ('', 0)
        finally:
            for store in stores:
                store.close()

    asyncio.run(run())
