from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from app.config import Settings, _env_float, _env_int
from app.memory import DomainMemoryStore, tokenize_text
from app.providers import ModelAdapters
from app.state import PresenceSession


def test_s2_1_suspended_private_refreshes_on_second_cut_and_consumes_without_tts_ack(tmp_path: Path):
    priv = DomainMemoryStore(tmp_path / "private.db")
    pub = DomainMemoryStore(tmp_path / "public.db")
    try:
        s = PresenceSession(priv, pub)
        s.start_user_turn("聊话题A", 1)
        s.cut_to_public(last_full_segment_id=0, local_cut_ms=1.0)
        assert s.suspended_private is not None
        assert s.suspended_private.pending_user_text == "聊话题A"

        s.resume_private(2)
        # User moves to topic B, but TTS fails (no spoken ACK), then cuts to public again
        s.start_user_turn("聊话题B", 3)
        s.build_chat_messages("聊话题B")
        s.cut_to_public(last_full_segment_id=0, local_cut_ms=1.0)
        assert s.suspended_private is not None
        assert s.suspended_private.pending_user_text == "聊话题B"

        # On resume, first turn gets resume note, second turn consumes it even if TTS never ACKed
        s.resume_private(4)
        s.start_user_turn("第一句恢复", 5)
        msgs1 = s.build_chat_messages("第一句恢复")
        assert "刚才旁人短暂来过" in msgs1[0]["content"]
        s.start_user_turn("第二句新话题", 5)
        assert s.suspended_private is None
    finally:
        priv.close()
        pub.close()


def test_s2_2_tight_budget_preserves_old_summary_and_fact_correction_cancels_compaction(tmp_path: Path):
    async def run():
        priv = DomainMemoryStore(tmp_path / "private.db")
        pub = DomainMemoryStore(tmp_path / "public.db")
        try:
            s = PresenceSession(priv, pub, max_input_tokens=80)
            priv.save_summary("【已确认事实】旧摘要必须保留", 2)
            for i in range(6):
                s.start_user_turn(f"超长消息{i}：" + "测" * 400, 1)

            async def fake_summarize(prev: str, transcript: str) -> str:
                return "不应覆盖旧摘要"

            s.schedule_summary(fake_summarize)
            if s.private_summary_task is not None:
                await s.private_summary_task
            summary_after, _ = priv.latest_summary()
            assert "旧摘要必须保留" in summary_after

            # Ordinary fact update cancels an in-flight private summary task
            s2 = PresenceSession(priv, pub, max_input_tokens=2400)
            for j in range(10):
                s2.start_user_turn(f"日常对话第{j}轮，记录一下进度", 1)
            gate = asyncio.Event()

            async def slow_summarize(prev: str, transcript: str) -> str:
                await gate.wait()
                return "迟到旧摘要"

            s2.schedule_summary(slow_summarize)
            task = s2.private_summary_task
            assert task is not None and not task.done()
            s2.start_user_turn("我的生日礼物预算改成300元", 1)
            await asyncio.sleep(0)
            assert s2.private_summary_task is None
            assert task.cancelled()
        finally:
            priv.close()
            pub.close()

    asyncio.run(run())


def test_s2_4_provider_null_safety_sse_heartbeat_env_defaults_and_short_tokens(monkeypatch):
    # Empty env strings must not crash float/int parsing
    monkeypatch.setenv("TEST_EMPTY_FLOAT", "")
    monkeypatch.setenv("TEST_EMPTY_INT", "   ")
    assert _env_float("TEST_EMPTY_FLOAT", 1.0) == 1.0
    assert _env_int("TEST_EMPTY_INT", 2400) == 2400

    # Short meaningful tokens ("C++", "猫", "虾") are indexed even as single-char queries
    assert "c++" in tokenize_text("我喜欢用 C++ 写代码")
    assert "猫" in tokenize_text("猫")
    assert "虾" in tokenize_text("虾")
    assert "猫" in tokenize_text("我喜欢猫", expand_aliases=True)
    assert "虾" in tokenize_text("我对虾过敏", expand_aliases=True)

    # inspect_object handles null content / empty choices without AttributeError/IndexError
    real_client = httpx.AsyncClient

    def null_vision(_request):
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    adapters = ModelAdapters(Settings(provider_mode="local", vision_base_url="http://127.0.0.1:11434/v1"))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(null_vision), **kw))

    from PIL import Image
    import base64, io

    img = Image.new("RGB", (64, 64), (20, 20, 20))
    for x in range(16, 48):
        for y in range(16, 48):
            img.putpixel((x, y), (220, 220, 220))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    crop_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    res = asyncio.run(adapters.inspect_object("cup", crop_b64))
    assert "不确定" in res.summary

    # SSE heartbeat lines ("data: ping") are ignored cleanly while real deltas stream
    def sse_with_heartbeat(_request):
        body = (
            "data: ping\n\n"
            'data: {"choices":[{"delta":{"content":"你好"}}]}\n\n'
            "data: keepalive\n\n"
            'data: {"choices":[{"delta":{"content":"呀！"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(sse_with_heartbeat), **kw))
    chat_adapters = ModelAdapters(Settings(provider_mode="local", chat_base_url="http://127.0.0.1:11434/v1"))

    async def collect():
        return [tok async for tok in chat_adapters._chat_tokens([{"role": "user", "content": "hi"}])]

    assert "".join(asyncio.run(collect())) == "你好呀！"
