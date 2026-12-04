from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import struct
import time

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect

from app import main
from app.config import Settings
from app.facts import extract_private_fact_ops, extract_private_forget_ops, is_question_text, split_private_forget_ops
from app.local_stt import _has_voice_energy
from app.memory import DomainMemoryStore
from app.providers import ModelAdapters, _read_wav_pcm, take_sentences, text_sentences
from app.state import PresenceSession, sanitize_event_record


def test_s0_1_non_finite_cut_ms_and_event_sanitization(tmp_path: Path):
    priv = DomainMemoryStore(tmp_path / "private.db")
    pub = DomainMemoryStore(tmp_path / "public.db")
    try:
        s = PresenceSession(priv, pub)
        snap = s.cut_to_public(last_full_segment_id=0, local_cut_ms=float("inf"))
        assert snap["last_cut_ms"] is None
        assert s.cut_to_public(last_full_segment_id=0, local_cut_ms=float("nan"))["last_cut_ms"] is None
        clean = sanitize_event_record({"local_cut_ms": float("inf"), "turn_id": 1, "kind": "privacy.cut"})
        assert clean["local_cut_ms"] is None
        # Must serialize cleanly with allow_nan=False (same as FastAPI JSONResponse)
        json.dumps(snap, allow_nan=False)
        json.dumps(clean, allow_nan=False)
        assert main._safe_cut_ms(float("inf")) is None
        assert main._safe_cut_ms(float("nan")) is None
        assert main._safe_cut_ms(True) is None
        assert main._safe_cut_ms(-5.0) is None
        assert main._safe_cut_ms(12.5) == 12.5
    finally:
        priv.close()
        pub.close()


def test_s0_3_safe_int_and_safe_str():
    assert main._safe_int(True, 0) == 0
    assert main._safe_int(False, 9) == 9
    assert main._safe_int(float("inf"), 0) == 0
    assert main._safe_int(1.5, 0) == 0
    assert main._safe_int("1", 0) == 0
    assert main._safe_int(10**30, 0) == 0
    assert main._safe_int(42, 0) == 42
    assert main._safe_str(None) == ""
    assert main._safe_str(12345) == ""
    assert main._safe_str(["a"]) == ""
    assert len(main._safe_str("测" * 20000)) == main._MAX_USER_TEXT_CHARS


def test_s0_2_remote_peer_cannot_auto_claim_initial_controller_and_s1_2_private_redaction(tmp_path: Path, monkeypatch):
    async def run():
        priv = DomainMemoryStore(tmp_path / "private.db")
        pub = DomainMemoryStore(tmp_path / "public.db")
        s = PresenceSession(priv, pub)
        monkeypatch.setattr(main, "private_memory", priv)
        monkeypatch.setattr(main, "public_memory", pub)
        monkeypatch.setattr(main, "session", s)
        monkeypatch.setattr(main, "adapters", ModelAdapters(Settings(provider_mode="replay", tts_provider="synthetic")))
        main._connected_clients.clear()
        main._ws_send_locks.clear()
        main._active_reply_tasks.clear()
        main._active_vision_tasks.clear()

        class FakeWS:
            def __init__(self, host: str):
                self.client = type("C", (), {"host": host})()
                self.headers = {}
                self.inbox: asyncio.Queue = asyncio.Queue()
                self.outbox: list[dict] = []
                self.closed_code = None

            async def accept(self):
                pass

            async def send_json(self, data):
                self.outbox.append(data)

            async def receive_json(self):
                item = await self.inbox.get()
                if item is None:
                    raise WebSocketDisconnect()
                if isinstance(item, Exception):
                    raise item
                return item

            async def close(self, code=1000):
                self.closed_code = code

        # 1. Remote peer connects FIRST on an unpaired backend -> MUST NOT auto-claim controller
        remote_ws = FakeWS("192.0.2.55")
        t_remote = asyncio.create_task(main.websocket_endpoint(remote_ws))
        await asyncio.sleep(0.02)
        assert remote_ws.outbox[0]["is_controller"] is False
        assert remote_ws.outbox[0].get("control_token") is None
        assert s.has_paired_controller() is False

        # 2. Local peer connects -> auto-claims controller & adds private fact
        local_ws = FakeWS("127.0.0.1")
        t_local = asyncio.create_task(main.websocket_endpoint(local_ws))
        await asyncio.sleep(0.02)
        assert local_ws.outbox[0]["is_controller"] is True
        token = local_ws.outbox[0]["control_token"]
        assert token
        s.start_user_turn("我对海鲜过敏", 1)

        # 3. Non-controller bystander connects in private mode -> private metadata MUST be redacted
        bystander_ws = FakeWS("127.0.0.1")
        t_by = asyncio.create_task(main.websocket_endpoint(bystander_ws))
        await asyncio.sleep(0.02)
        snap_by = bystander_ws.outbox[0]
        assert snap_by["is_controller"] is False
        assert snap_by["private_memory_count"] is None
        assert snap_by["has_suspended"] is False
        assert snap_by["context_budget"] is None
        assert snap_by["recent_events"] == []

        # 4. /api/inspect without token in private mode redacts private metadata; with valid token exposes it
        class FakeReq:
            def __init__(self, headers):
                self.client = type("C", (), {"host": "127.0.0.1"})()
                self.headers = headers

        unauth_inspect = await main.inspect_state(FakeReq({}))
        assert unauth_inspect["private_memory_count"] is None
        assert unauth_inspect["recent_events"] == []
        auth_inspect = await main.inspect_state(FakeReq({"x-control-token": token}))
        assert auth_inspect["private_memory_count"] == 1

        # 5. Malformed JSON frame closes cleanly with 1003 instead of crashing task
        bad_ws = FakeWS("127.0.0.1")
        t_bad = asyncio.create_task(main.websocket_endpoint(bad_ws))
        await asyncio.sleep(0.02)
        await bad_ws.inbox.put(json.JSONDecodeError("bad", "{", 0))
        await asyncio.wait_for(t_bad, timeout=2.0)
        assert bad_ws.closed_code == 1003

        for ws_item, task in ((remote_ws, t_remote), (local_ws, t_local), (bystander_ws, t_by)):
            await ws_item.inbox.put(None)
            await task
        priv.close()
        pub.close()

    asyncio.run(run())


def test_s1_6_and_s1_7_chinese_facts_and_forget_edge_cases(tmp_path: Path):
    # Everyday past-tense Chinese MUST NOT be hijacked as forget commands
    assert extract_private_forget_ops("忘记带钥匙了") is None
    assert extract_private_forget_ops("把旧文件删掉了") is None

    # Compound forget + new preference preserves follow-up clause
    f_ops, remainder = split_private_forget_ops("忘了我喜欢猫，我现在喜欢狗")
    assert f_ops == [("supersede", "pref:user_like:猫", ())]
    assert remainder == "我现在喜欢狗"

    # Negated preference must NOT become pref:preference:不
    ops, _ = extract_private_fact_ops("我喜欢红茶，不喜欢绿茶", "ev-1")
    slots = [op[3] if op[0] == "add" else op[1] for op in ops]
    assert "pref:preference:不" not in slots
    assert "pref:user_like:红茶" in slots
    assert ("supersede", "pref:user_like:绿茶", ("绿茶",)) in ops

    # Budget units & ranges & before-budget
    for text, expected in [
        ("我的买车预算是15万", "15万"),
        ("房租预算3千左右", "3千"),
        ("礼物预算200到300元", "200到300"),
        ("300元的预算", "300"),
    ]:
        b_ops, _ = extract_private_fact_ops(text, "ev-b")
        contents = [op[2] for op in b_ops if op[0] == "add"]
        assert any(expected in c for c in contents), f"{text} -> {b_ops}"

    # Allergens containing "无" (无花果 / 无糖可乐) must be preserved
    a_ops, _ = extract_private_fact_ops("我对无花果过敏", "ev-a")
    assert any(op[0] == "add" and op[3] == "pref:allergy:无花果" for op in a_ops)

    # Declarative clause ending with "呢" must NOT be dropped as question
    assert is_question_text("住在海淀区呢") is False
    addr_ops, _ = extract_private_fact_ops("我叫小明，住在海淀区呢。", "ev-addr")
    assert any(op[0] == "add" and op[3] == "pref:identity:address" for op in addr_ops)

    # Forgetting a non-existent memory must NOT lie "我已经忘掉"
    priv = DomainMemoryStore(tmp_path / "private.db")
    pub = DomainMemoryStore(tmp_path / "public.db")
    try:
        s = PresenceSession(priv, pub)
        s.start_user_turn("忘掉我叫张三", 1)
        assert s.last_forget_reply == "没找到能确定匹配的记忆，你可以在记忆管理里查看。"

        # Compound forget + new preference actually saves new preference
        s.start_user_turn("我喜欢猫", 1)
        s.start_user_turn("忘了我喜欢猫，我现在喜欢狗", 1)
        active = {row["slot_key"] for row in priv.list_recent()}
        assert "pref:user_like:猫" not in active
        assert "pref:user_like:狗" in active
    finally:
        priv.close()
        pub.close()


@pytest.mark.parametrize(("text", "question"), [
    ("我为什么对海鲜过敏", True), ("租房预算几块钱", True), ("能不能记住我喜欢猫", True),
    ("怎么去海淀区", True), ("有哪些偏好", True), ("有几个", True), ("能否记得", True),
    ("住在海淀区呢。", False), ("预算呢", True), ("你呢", True), ("那他呢", True),
    ("我不怎么喜欢薄荷", False),
])
def test_chinese_question_words_without_question_mark(text, question):
    assert is_question_text(text) is question
    if question:
        assert extract_private_fact_ops(text, "question")[0] == []


@pytest.mark.parametrize("text", ["忘记带钥匙", "忘了带伞", "删掉旧文件啦", "帮我删掉旧文件"])
def test_everyday_actions_are_kept_for_the_chat_model(text):
    assert split_private_forget_ops(text) == (None, text)


@pytest.mark.parametrize("remainder", ["", "，我现在喜欢狗"])
def test_forgetting_an_unsaved_name_writes_no_revoke(tmp_path: Path, remainder):
    priv = DomainMemoryStore(tmp_path / "private.db")
    pub = DomainMemoryStore(tmp_path / "public.db")
    try:
        s = PresenceSession(priv, pub)
        assert s.start_user_turn("忘掉我叫张三" + remainder, s.mode_epoch) is not None
        revoked = [r[0] for r in priv._conn.execute("SELECT slot_key FROM slot_events WHERE action='revoke'")]
        assert "pref:identity:name" not in revoked
        if remainder:
            assert [(r["slot_key"], r["content"]) for r in priv.list_recent(10)] == [("pref:user_like:狗", "我喜欢狗")]
        else:
            assert revoked == []
            assert s.last_forget_reply.startswith("没找到")
    finally:
        priv.close()
        pub.close()


def test_s1_8_multi_topic_search_and_observation_recall(tmp_path: Path):
    priv = DomainMemoryStore(tmp_path / "private.db")
    pub = DomainMemoryStore(tmp_path / "public.db")
    try:
        s = PresenceSession(priv, pub)
        s.start_user_turn("我的租房预算是3000元", 1)
        s.start_user_turn("我对海鲜过敏", 1)
        s.start_user_turn("室友特别喜欢猫", 1)
        hits = priv.search("我的租房预算是多少？还有我对什么过敏？", limit=5)
        contents = " ".join(h.content for h in hits)
        assert "3000" in contents
        assert "海鲜" in contents

        # Observation context recall must not be blinded by an earlier budget mention
        msgs = s.build_observation_reply_messages("cup", "浅色小猫图案陶瓷杯")
        sys_prompt = msgs[0]["content"]
        assert "猫" in sys_prompt
    finally:
        priv.close()
        pub.close()


def test_s1_9_and_s1_11_sentence_splitter_and_streaming_wav():
    # Ellipsis, URL, abbreviation, numbered list, emoji-only must not produce single-char "." or unpronounceable segments
    s1, t1 = take_sentences("嗯...让我想想")
    assert s1 == ["嗯..."] and t1 == "让我想想"

    s2, t2 = take_sentences("访问 https://example.com/a.html 看看")
    assert s2 == [] and "https://example.com/a.html" in t2

    s3, t3 = take_sentences("Mr. Smith 来了。")
    assert s3 == ["Mr. Smith 来了。"] and t3 == ""

    s4, t4 = take_sentences("1. 咖啡\n2. 红茶")
    assert all(seg != "1." and seg != "2." for seg in [*s4, t4])

    async def collect(text: str) -> list[str]:
        return [seg async for seg in text_sentences(text)]

    assert asyncio.run(collect("😊\n你好呀")) == ["你好呀"]
    assert asyncio.run(collect('他说："你好！"')) == ['他说："你好！"']

    # Streaming WAV with data_size == 0 and data_size == 0x7fffffff
    for data_size in (0, 0x7fffffff):
        pcm_payload = struct.pack("<8h", 100, -100, 200, -200, 300, -300, 400, -400)
        wav = (
            struct.pack("<4sI8sI", b"RIFF", 36, b"WAVEfmt ", 16)
            + struct.pack("<HHIIHH", 1, 1, 32000, 64000, 2, 16)
            + struct.pack("<4sI", b"data", data_size)
            + pcm_payload
        )

        async def chunks(raw=wav):
            yield raw[:20]
            yield raw[20:]

        async def read_all():
            out = []
            async for block, rate in _read_wav_pcm(chunks(), 4, native_chunks=True):
                out.append((block, rate))
            return out

        got = asyncio.run(read_all())
        assert b"".join(b for b, _ in got) == pcm_payload
        assert all(r == 32000 for _, r in got)
