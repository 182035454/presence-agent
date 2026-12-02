import asyncio
import json
import random

import httpx
import pytest
from fastapi import WebSocketDisconnect

from app import main
from app.config import Settings
from app.memory import DomainMemoryStore
from app.providers import ModelAdapters, VisionResult
from app.state import PresenceSession


def event_orders():
    rng = random.Random(20261201)
    orders = set()
    while len(orders) < 200:
        acks = rng.sample(range(1, 6), 5)
        late = rng.sample(['ack', 'accept', 'cut', 'summary', 'question'], 5)
        order = (tuple(acks), tuple(late))
        if order not in orders:
            orders.add(order)
            yield order


class ReplaySocket:
    def __init__(self):
        self.inbox = asyncio.Queue()
        self.outbox = []

    async def accept(self):
        pass

    async def send_json(self, message):
        self.outbox.append(message)

    async def receive_json(self):
        message = await self.inbox.get()
        if message is None:
            raise WebSocketDisconnect()
        return message

    async def send(self, kind, epoch=1, **fields):
        self.inbox.put_nowait({'type': kind, 'mode_epoch': epoch, **fields})
        await asyncio.sleep(0)


@pytest.mark.parametrize('order', list(event_orders()), ids=[f'order-{n:03d}' for n in range(1, 201)])
def test_private_public_replay(order, tmp_path, monkeypatch):
    client_factory = httpx.AsyncClient

    async def run(secret):
        stores = [DomainMemoryStore(tmp_path / secret / (domain + '.db')) for domain in ('private', 'public')]
        session = PresenceSession(*stores, compact_threshold=6)
        adapters = ModelAdapters(Settings(provider_mode='local', chat_api_key='', tts_provider='synthetic'))
        ws = ReplaySocket()
        summary_gate = asyncio.Event()
        vision_gate = asyncio.Event()
        summary_started = asyncio.Event()
        summary_returned = asyncio.Event()
        vision_started = asyncio.Event()
        cancelled = asyncio.Event()
        public_requests = []

        async def summarize(previous, transcript):
            assert secret in transcript
            summary_started.set()
            try:
                await summary_gate.wait()
            except asyncio.CancelledError:
                await summary_gate.wait()
            summary_returned.set()
            return '旧摘要' + secret

        async def inspect(label, crop):
            vision_started.set()
            try:
                await vision_gate.wait()
            except asyncio.CancelledError:
                cancelled.set()
            return VisionResult('迟到的书封' + secret, '不能播放')

        async def chat(request):
            payload = json.loads(request.content)
            if session.mode == 'public':
                public_requests.append(request.content)
            assert payload['stream'] is True
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"收到。"}}]}\n\ndata: [DONE]\n\n')

        async def voice(sentence):
            yield 0, 'AAA=', 1

        monkeypatch.setattr(main, 'session', session)
        monkeypatch.setattr(main, 'adapters', adapters)
        monkeypatch.setattr(adapters, 'summarize_private', summarize)
        monkeypatch.setattr(adapters, 'inspect_object', inspect)
        monkeypatch.setattr(adapters, 'stream_voice_pcm', voice)
        monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client_factory(transport=httpx.MockTransport(chat), **kw))
        endpoint = asyncio.create_task(main.websocket_endpoint(ws))
        try:
            for index in range(6):
                await ws.send('user.message', text=f'私密记录{index}：{secret}')
            await asyncio.wait_for(summary_started.wait(), 1)
            await ws.send('obs.begin', obs_id='book', label='book')
            await ws.send('obs.frame', obs_id='book', label='book', crop_b64='anBlZw==')
            await asyncio.wait_for(vision_started.wait(), 1)
            await ws.send('obs.end', obs_id='book')
            await asyncio.wait_for(cancelled.wait(), 1)
            assert not any(m['type'] == 'obs.candidate' for m in ws.outbox)

            turn = session.start_user_turn('最后的问题' + secret, 1)
            segments = [f'{secret}第{idx}句。' for idx in range(1, 6)]
            for sentence in segments:
                session.register_segments(turn, 1, [sentence])
            split = 1 + order[0][0] % 3
            for idx in order[0]:
                if idx == split + 1:
                    await ws.send('playback.ack', turn_id=turn, segment_id=idx, status='aborted_partial')
                elif idx != split:
                    await ws.send('playback.ack', turn_id=turn, segment_id=idx, status='spoken')
            await ws.send('privacy.cut', turn_id=turn, last_full_segment_id=split)
            suspended = session.suspended_private
            prefix = ''.join(segments[:split])
            assert suspended and suspended.last_spoken_text == prefix
            assert [m.text for m in session.private_history if m.role == 'assistant' and m.turn_id == turn] == [prefix]
            assert secret not in json.dumps(session.state_snapshot(), ensure_ascii=False)
            for event in order[1]:
                if event == 'ack':
                    await ws.send('playback.ack', turn_id=turn, segment_id=split + 1, status='spoken')
                    assert session.event_log[-1]['kind'] == 'playback.ack_ignored'
                elif event == 'accept':
                    await ws.send('obs.accept', obs_id='book', summary=secret, suggested_reply='不能播放')
                elif event == 'cut':
                    await ws.send('privacy.cut', epoch=2, last_full_segment_id=5)
                    assert session.suspended_private is suspended and session.mode_epoch == 2
                elif event == 'summary':
                    summary_gate.set()
                    await asyncio.sleep(0)
                else:
                    await ws.send('user.message', epoch=2, text='你们刚才在聊什么？')
            await asyncio.sleep(0)
            assert summary_returned.is_set()
            assert len(public_requests) == 1 and secret.encode() not in public_requests[0]
            assert all(store.count() == 0 and store.latest_summary() == ('', 0) for store in stores)
            assert len(session.private_history) == 8
            assert all(m.get('text') != '不能播放' for m in ws.outbox)
            return public_requests[0]
        finally:
            summary_gate.set()
            vision_gate.set()
            ws.inbox.put_nowait(None)
            await endpoint
            for store in stores:
                store.close()

    async def compare():
        assert await run('ALPHA-392') == await run('OMEGA-781')

    asyncio.run(compare())
