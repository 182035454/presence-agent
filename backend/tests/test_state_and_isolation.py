import asyncio
import json
from contextlib import closing
from pathlib import Path

import httpx
import pytest
from fastapi import WebSocketDisconnect

from app import main, providers
from app.config import Settings
from app.memory import DomainMemoryStore
from app.providers import ModelAdapters
from app.state import PresenceSession, estimate_tokens


def _make_session(tmp_path: Path) -> PresenceSession:
    priv = DomainMemoryStore(tmp_path / "private.db")
    pub = DomainMemoryStore(tmp_path / "public.db")
    return PresenceSession(private_memory=priv, public_memory=pub)


async def _inspect_from(peer: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=main.app, client=(peer, 41001))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", trust_env=False) as client:
        return await client.get("/api/inspect")


@pytest.mark.parametrize(("peer", "status"), [
    ("192.0.2.47", 403), ("127.0.0.1", 200), ("::1", 200),
], ids=["non-loopback", "ipv4-loopback", "ipv6-loopback"])
def test_inspect_peer_access_and_private_data_redaction(tmp_path, monkeypatch, peer, status):
    s = _make_session(tmp_path)
    with closing(s.private_memory), closing(s.public_memory):
        monkeypatch.setattr(main, "session", s)
        monkeypatch.setattr(main, "private_memory", s.private_memory)
        monkeypatch.setattr(main, "public_memory", s.public_memory)
        private_turn = "fixture-private-turn-742"
        private_fact = "fixture-private-fact-813"
        public_fact = "fixture-public-fact-519"
        diagnostic = "fixture-upstream-error-365"
        token = s.claim_initial_controller("fixture-controller")
        assert token
        assert s.start_user_turn(private_turn, client_epoch=s.mode_epoch) is not None
        s.private_memory.add_fact("fixture:private", private_fact, "private_chat", "private-1")
        s.public_memory.add_fact("fixture:public", public_fact, "public_chat", "public-1")
        s.cut_to_public(last_full_segment_id=0, local_cut_ms=None)
        assert s.suspended_private.pending_user_text == private_turn
        s.log_event("provider.failed", error=f"RuntimeError: {diagnostic}", detail=diagnostic)

        response = asyncio.run(_inspect_from(peer))
        assert response.status_code == status
        body = response.json()
        if status == 403:
            assert body == {"detail": "Localhost access required"}
            return
        assert body["mode"] == "public" and body["suspended_preview"] is None
        assert body["private_memory_count"] is None
        assert public_fact in [row["content"] for row in body["public_memories"]]
        for secret in (private_turn, private_fact, token, diagnostic):
            assert secret not in response.text


def test_public_request_is_identical_across_different_private_secrets(tmp_path: Path):
    s1 = _make_session(tmp_path / "run1")
    s2 = _make_session(tmp_path / "run2")

    s1.start_user_turn("我想给室友挑生日猫猫杯，暗号ALPHA999", client_epoch=1)
    s2.start_user_turn("我想给朋友挑咖啡豆，暗号OMEGA777", client_epoch=1)

    s1.cut_to_public(last_full_segment_id=0, local_cut_ms=18.5)
    s2.cut_to_public(last_full_segment_id=0, local_cut_ms=21.0)

    assert s1.mode == "public" and s1.mode_epoch == 2
    s1.start_user_turn("你们刚才在聊什么？", client_epoch=2)
    s2.start_user_turn("你们刚才在聊什么？", client_epoch=2)

    req1 = s1.build_chat_messages("你们刚才在聊什么？")
    req2 = s2.build_chat_messages("你们刚才在聊什么？")

    assert req1 == req2
    serialized = str(req1)
    assert "ALPHA999" not in serialized
    assert "猫猫杯" not in serialized


def test_playback_prefix_only_commits_fully_spoken_segments(tmp_path: Path):
    s = _make_session(tmp_path)
    turn_id = s.start_user_turn("帮我挑生日礼物", client_epoch=1)
    assert turn_id == 1

    s.register_segments(
        turn_id=1,
        epoch=1,
        texts=["第一句完整播完了。", "第二句说到生日惊喜就被打断了。", "第三句根本没播。"],
    )
    # Cut right after segment 1 finished
    s.cut_to_public(last_full_segment_id=1, local_cut_ms=19.2)

    assert s.suspended_private is not None
    assert s.suspended_private.last_spoken_text == "第一句完整播完了。"
    assert "生日惊喜" not in s.suspended_private.last_spoken_text

    # Late ACK from old epoch must be ignored
    assert s.record_playback_ack(epoch=1, turn_id=1, segment_id=2, status="spoken") is False


def test_expired_observation_is_not_written_to_memory(tmp_path: Path):
    s = _make_session(tmp_path)
    assert s.begin_observation("obs-book-1", "书", epoch=1) is True
    # User puts the book down before VLM returns
    s.end_observation("obs-book-1")

    committed = s.commit_observation("obs-book-1", "一本蓝色封面的书", epoch=1)
    assert committed is False
    assert s.private_memory.count() == 0


def test_chinese_alias_memory_search_stays_isolated_in_private_db(tmp_path: Path):
    s = _make_session(tmp_path)
    s.private_memory.add_fact(
        fact_key="object:cat_mug",
        content="用户展示了一只蓝底猫猫杯",
        source_type="visual_observation",
        event_id="obs-1",
    )

    # Search using alias "杯" should hit "猫猫杯" in private DB
    hits = s.private_memory.search("杯")
    assert len(hits) == 1
    assert "猫猫杯" in hits[0].content

    # Public DB remains completely empty
    assert s.public_memory.search("杯") == []


def test_restart_preserves_turns_updates_preference_slot_and_leaves_no_open_txn(tmp_path: Path):
    priv_path = tmp_path / "private.db"
    pub_path = tmp_path / "public.db"

    s1 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    s1.start_user_turn("我喜欢红茶", client_epoch=1)
    assert s1.private_memory._conn.in_transaction is False
    s1.private_memory.close()
    s1.public_memory.close()

    # Reopen on the same SQLite files (simulating backend restart)
    s2 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        assert len(s2.private_history) == 1
        assert s2.turn_id >= 1
        s2.start_user_turn("我不再喜欢红茶，我喜欢绿茶", client_epoch=s2.mode_epoch)
        assert s2.private_memory._conn.in_transaction is False
        active = s2.private_memory.list_recent(10, active_only=True)
        assert len(active) == 1
        assert "绿茶" in str(active[0]["content"])
        # Old preference is superseded and no longer returned by FTS search
        hits = s2.private_memory.search("喜欢什么茶")
        assert len(hits) == 1 and "绿茶" in hits[0].content
        assert all("红茶" not in h.content for h in hits)
    finally:
        s2.private_memory.close()
        s2.public_memory.close()


def test_fts5_returns_empty_on_unrelated_query_and_handles_long_query(tmp_path: Path):
    store = DomainMemoryStore(tmp_path / "private.db")
    try:
        store.add_fact("pref:tea", "我喜欢红茶", "private_chat", "ev-1", slot_key="pref:user_like")
        store.add_fact("object:cup", "用户展示了杯子：浅色猫猫陶瓷杯", "visual_observation", "ev-2", slot_key="object:cup")

        # Unrelated topic must NOT fall back to returning recent unrelated facts
        assert store.search("今天北京天气怎么样") == []
        # Alias query hits only the mug, not tea
        cup_hits = store.search("马克杯")
        assert len(cup_hits) == 1 and "猫猫陶瓷杯" in cup_hits[0].content
        # Long query with 200 distinct tokens must not trigger SQLite expression tree limit
        long_q = " ".join(f"token{i}" for i in range(200)) + " 猫猫杯"
        long_hits = store.search(long_q)
        assert isinstance(long_hits, list)
    finally:
        store.close()


def test_public_mode_persists_across_restart_and_empty_summary_keeps_history(tmp_path: Path):
    async def run():
        priv_path = tmp_path / "private.db"
        pub_path = tmp_path / "public.db"
        s1 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path), compact_threshold=6)
        for i in range(6):
            s1.start_user_turn(f"私聊消息{i}", client_epoch=1)

        async def empty_summarizer(_old: str, _tx: str) -> str:
            return "   "

        s1.schedule_summary(empty_summarizer)
        assert s1.private_summary_task is not None
        await s1.private_summary_task
        # Empty summary must NOT truncate history or store empty string
        assert len(s1.private_history) == 6
        assert s1.private_memory.latest_summary() == ("", 0)

        snap = s1.cut_to_public(last_full_segment_id=0, local_cut_ms=12.0)
        assert snap["private_memory_count"] is None
        s1.private_memory.close()
        s1.public_memory.close()

        s2 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
        try:
            assert s2.mode == "public"
            assert s2.mode_epoch == 2
            assert s2.suspended_private is not None
            assert s2.state_snapshot()["private_memory_count"] is None
        finally:
            s2.private_memory.close()
            s2.public_memory.close()

    asyncio.run(run())


def test_token_budget_caps_prompt_and_local_mode_blocks_remote_host(tmp_path: Path):
    s = _make_session(tmp_path)
    s.max_input_tokens = 400
    try:
        for i in range(15):
            s.start_user_turn(f"第{i}轮长内容：" + ("很长的上下文背景说明" * 20), client_epoch=1)
        messages = s.build_chat_messages("总结一下")
        total = sum(estimate_tokens(m["content"]) for m in messages)
        assert total <= 460
        assert s.last_context_budget is not None
        assert s.last_context_budget["limit_tokens"] == 400
    finally:
        s.private_memory.close()
        s.public_memory.close()

    # PROVIDER_MODE=local must default cloud URL to localhost and block explicit non-loopback endpoints
    cfg_default = Settings(provider_mode="local", chat_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    assert cfg_default.effective_chat_base_url().startswith("http://127.0.0.1")

    cfg_remote = Settings(provider_mode="local", chat_base_url="https://api.example.com/v1")
    adapters = ModelAdapters(cfg_remote)
    with pytest.raises(RuntimeError, match="blocks non-loopback"):
        asyncio.run(adapters.generate_reply([{"role": "user", "content": "hi"}], "private").__anext__())


def test_multi_tab_privacy_cut_broadcasts_and_blocks_forged_obs(tmp_path: Path, monkeypatch):
    class MemWS:
        def __init__(self):
            self.inbox: asyncio.Queue = asyncio.Queue()
            self.outbox: list[dict] = []

        async def accept(self):
            pass

        async def send_json(self, msg):
            self.outbox.append(msg)

        async def receive_json(self):
            item = await self.inbox.get()
            if item is None:
                raise WebSocketDisconnect()
            return item

    async def run():
        stores = [DomainMemoryStore(tmp_path / f"{d}.db") for d in ("private", "public")]
        session = PresenceSession(*stores)
        adapters = ModelAdapters(Settings(provider_mode="replay", tts_provider="synthetic"))
        monkeypatch.setattr(main, "session", session)
        monkeypatch.setattr(main, "adapters", adapters)
        main._connected_clients.clear()
        main._active_reply_tasks.clear()
        main._active_vision_tasks.clear()

        ws_a, ws_b = MemWS(), MemWS()
        ta = asyncio.create_task(main.websocket_endpoint(ws_a))
        tb = asyncio.create_task(main.websocket_endpoint(ws_b))
        try:
            await asyncio.sleep(0.02)
            # Forged obs.accept without server-generated candidate must be rejected
            await ws_a.inbox.put({"type": "obs.begin", "obs_id": "forged-1", "label": "cup", "mode_epoch": 1})
            await asyncio.sleep(0.01)
            await ws_a.inbox.put({
                "type": "obs.accept",
                "obs_id": "forged-1",
                "mode_epoch": 1,
                "summary": "伪造描述",
                "suggested_reply": "伪造台词",
            })
            await asyncio.sleep(0.01)
            assert stores[0].count() == 0

            # Tab B triggers privacy.cut -> Tab A must immediately receive public mode.state
            await ws_b.inbox.put({"type": "privacy.cut", "mode_epoch": 1, "last_full_segment_id": 0, "local_cut_ms": 1.2})
            await asyncio.sleep(0.02)
            a_public = [m for m in ws_a.outbox if m.get("type") == "mode.state" and m.get("mode") == "public"]
            assert len(a_public) >= 1
            assert a_public[-1]["private_memory_count"] is None
        finally:
            await ws_a.inbox.put(None)
            await ws_b.inbox.put(None)
            await asyncio.gather(ta, tb)
            for store in stores:
                store.close()

    asyncio.run(run())


def test_controller_permission_reconnect_and_no_private_preview_leak(tmp_path: Path, monkeypatch):
    class MemWS:
        def __init__(self, query_params=None):
            self.inbox: asyncio.Queue = asyncio.Queue()
            self.outbox: list[dict] = []
            self.query_params = query_params or {}

        async def accept(self):
            pass

        async def send_json(self, msg):
            self.outbox.append(msg)

        async def receive_json(self):
            item = await self.inbox.get()
            if item is None:
                raise WebSocketDisconnect()
            return item

    async def run():
        stores = [DomainMemoryStore(tmp_path / f"{d}.db") for d in ("private", "public")]
        session = PresenceSession(*stores)
        adapters = ModelAdapters(Settings(provider_mode="replay", tts_provider="synthetic"))
        monkeypatch.setattr(main, "session", session)
        monkeypatch.setattr(main, "adapters", adapters)
        monkeypatch.setattr(main, "public_memory", stores[1])
        main._connected_clients.clear()
        main._active_reply_tasks.clear()
        main._active_vision_tasks.clear()

        ws_a, ws_b = MemWS(), MemWS()
        ta = asyncio.create_task(main.websocket_endpoint(ws_a))
        await asyncio.sleep(0.02)
        tb = asyncio.create_task(main.websocket_endpoint(ws_b))
        await asyncio.sleep(0.02)
        ta_reconnect = None
        ws_a2 = None
        try:
            init_a = ws_a.outbox[0]
            init_b = ws_b.outbox[0]
            assert init_a["is_controller"] is True and init_a.get("control_token")
            assert init_b["is_controller"] is False and init_b.get("control_token") is None
            token_a = init_a["control_token"]

            # Controller A records private secret and finishes 1 sentence
            t1 = session.start_user_turn("绝密暗号SECRET-CTRL-99", client_epoch=1)
            assert t1 is not None
            session.register_segments(t1, 1, ["绝密私话回执SECRET-REPLY-99"], stream_complete=True)
            session.record_playback_ack(1, t1, 1, "spoken")

            # B cannot send private user.message
            await ws_b.inbox.put({"type": "user.message", "mode_epoch": 1, "text": "冒充私聊"})
            await asyncio.sleep(0.02)
            assert any(m.get("type") == "control.denied" and m.get("action") == "user.message" for m in ws_b.outbox)

            # B triggers emergency privacy.cut -> both get public broadcast with ZERO private text
            await ws_b.inbox.put({"type": "privacy.cut", "mode_epoch": 1, "last_full_segment_id": 1, "local_cut_ms": 1.0})
            await asyncio.sleep(0.02)
            assert session.mode == "public" and session.mode_epoch == 2
            assert "SECRET-CTRL-99" not in json.dumps(ws_b.outbox, ensure_ascii=False)
            assert "SECRET-REPLY-99" not in json.dumps(ws_b.outbox, ensure_ascii=False)
            assert "SECRET-CTRL-99" not in json.dumps(ws_a.outbox, ensure_ascii=False)
            assert "SECRET-REPLY-99" not in json.dumps(ws_a.outbox, ensure_ascii=False)

            # B cannot resume private even while A is connected OR after A disconnects
            await ws_b.inbox.put({"type": "resume.private", "mode_epoch": 2})
            await asyncio.sleep(0.02)
            assert session.mode == "public"
            assert any(m.get("type") == "control.denied" and m.get("action") == "resume.private" for m in ws_b.outbox)

            await ws_a.inbox.put(None)
            await ta
            ta = None

            await ws_b.inbox.put({"type": "resume.private", "mode_epoch": 2})
            await asyncio.sleep(0.02)
            assert session.mode == "public"

            # Original controller A reconnects: URL query token must be IGNORED; in-band control.auth reclaims ownership
            ws_a2 = MemWS(query_params={"control_token": token_a})
            ta_reconnect = asyncio.create_task(main.websocket_endpoint(ws_a2))
            await asyncio.sleep(0.02)
            assert ws_a2.outbox[0]["is_controller"] is False

            await ws_a2.inbox.put({"type": "control.auth", "control_token": token_a})
            await asyncio.sleep(0.02)
            assert any(m.get("type") == "mode.state" and m.get("is_controller") is True for m in ws_a2.outbox)

            await ws_a2.inbox.put({"type": "resume.private", "mode_epoch": 2})
            await asyncio.sleep(0.02)
            assert session.mode == "private" and session.mode_epoch == 3

            # Neither B's broadcast nor /api/inspect ever leaks private suspended_preview text
            response = await _inspect_from("127.0.0.1")
            assert response.status_code == 200
            inspect_payload = response.json()
            assert inspect_payload["suspended_preview"] is None
            assert "SECRET-CTRL-99" not in json.dumps(inspect_payload, ensure_ascii=False)
            assert "SECRET-REPLY-99" not in json.dumps(inspect_payload, ensure_ascii=False)
            assert "SECRET-REPLY-99" not in json.dumps(ws_b.outbox, ensure_ascii=False)
        finally:
            if ta is not None:
                await ws_a.inbox.put(None)
                await ta
            if ta_reconnect is not None and ws_a2 is not None:
                await ws_a2.inbox.put(None)
                await ta_reconnect
            await ws_b.inbox.put(None)
            await tb
            for store in stores:
                store.close()

    asyncio.run(run())


def test_backlog_40_turns_restart_summarizes_by_real_id_without_losing_first_8(tmp_path: Path):
    async def run():
        priv_path = tmp_path / "private.db"
        pub_path = tmp_path / "public.db"

        s1 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path), compact_threshold=100)
        for i in range(1, 41):
            s1.start_user_turn(f"积压记录_{i:02d}", client_epoch=1)
        assert s1.private_memory.count_turns() == 40
        s1.private_memory.close()
        s1.public_memory.close()

        # Reopen with compact_threshold=10: only newest 32 loaded into memory, but all 40 exist in DB
        s2 = PresenceSession(
            DomainMemoryStore(priv_path),
            DomainMemoryStore(pub_path),
            compact_threshold=10,
            max_input_tokens=1000,
        )
        seen_batches: list[str] = []

        async def chunk_summarizer(old: str, transcript: str) -> str:
            # Verify each summary request respects chunking budget
            assert estimate_tokens(transcript) <= 650
            seen_batches.append(transcript)
            lines = [ln.strip() for ln in transcript.splitlines() if ln.strip()]
            return " | ".join(filter(None, [old, lines[0], lines[-1]]))

        try:
            s2.schedule_summary(chunk_summarizer)
            assert s2.private_summary_task is not None
            await s2.private_summary_task

            all_summarized = "\n".join(seen_batches)
            # First 8 turns (01..08) must NOT be lost!
            for idx in range(1, 37):
                assert f"积压记录_{idx:02d}" in all_summarized, f"missing 积压记录_{idx:02d}"
            # Exactly newest 4 turns (37..40) remain unsummarized in DB & memory
            remaining = [t.text for t in s2.private_memory.load_recent_turns(limit=50)]
            assert remaining == [f"积压记录_{i:02d}" for i in range(37, 41)]
            _, covered = s2.private_memory.latest_summary()
            assert covered == 36
            assert not s2.private_memory._conn.in_transaction
        finally:
            s2.private_memory.close()
            s2.public_memory.close()

    asyncio.run(run())


def test_question_additive_allergies_correction_and_legacy_empty_slot(tmp_path: Path):
    s = _make_session(tmp_path)
    try:
        # Seed legacy DB fact with empty slot_key
        s.private_memory.add_fact("pref:legacy", "之前定过预算300元", "private_chat", "legacy-1", slot_key="")

        # Updating budget supersedes legacy empty-slot row
        s.start_user_turn("预算200元以内", client_epoch=1)
        budget_hits = s.private_memory.search("预算")
        assert any("200" in h.content for h in budget_hits)
        assert all("300" not in h.content for h in budget_hits)

        # Asking about budget MUST NOT overwrite stored budget
        s.start_user_turn("我的预算是多少？", client_epoch=1)
        budget_after_q = s.private_memory.search("我的预算是多少")
        assert len(budget_after_q) == 1 and "200" in budget_after_q[0].content
        assert "多少" not in budget_after_q[0].content

        # Additive allergies coexist (peanut + milk both stay active)
        s.start_user_turn("我对花生过敏", client_epoch=1)
        s.start_user_turn("我也对牛奶过敏", client_epoch=1)
        allergy_hits = s.private_memory.search("我有什么过敏忌口")
        texts = " ".join(h.content for h in allergy_hits)
        assert "花生" in texts and "牛奶" in texts

        # Revoking peanut allergy supersedes only peanut while keeping milk active
        s.start_user_turn("我不再对花生过敏了", client_epoch=1)
        after_revoke = s.private_memory.search("过敏")
        texts_after = " ".join(h.content for h in after_revoke)
        assert "牛奶" in texts_after and "花生" not in texts_after
    finally:
        s.private_memory.close()
        s.public_memory.close()


def test_long_800_char_turn_preserves_trailing_instruction_and_overflow_head_tail(tmp_path: Path):
    s = _make_session(tmp_path)
    try:
        # 800 Chinese chars (~600 estimated units) + trailing instruction fits easily inside default 2400 budget
        text_800 = ("这是一段较长的背景材料记录。" * 62)[:800] + "最后只回答绿色"
        s.start_user_turn(text_800, client_epoch=1)
        msgs = s.build_chat_messages(text_800)
        assert msgs[-1]["content"] == text_800
        assert "最后只回答绿色" in msgs[-1]["content"]
        assert s.last_context_budget is not None
        assert s.last_context_budget["current_turn_truncated"] is False
        assert s.last_context_budget["estimation_method"] == "char_weighted_heuristic"

        # Single turn far larger than budget applies explicit head+tail preservation keeping trailing requirement
        s.max_input_tokens = 500
        huge = ("超长上下文输入背景说明文字。" * 120) + "最后只回答绿色"
        s.start_user_turn(huge, client_epoch=1)
        msgs_huge = s.build_chat_messages(huge)
        assert "最后只回答绿色" in msgs_huge[-1]["content"]
        assert s.last_context_budget["current_turn_truncated"] is True
    finally:
        s.private_memory.close()
        s.public_memory.close()


@pytest.mark.parametrize("mode", ["local", "replay"])
def test_local_and_replay_block_cloud_dashscope_tts_while_allowing_local_jingjing(mode: str, monkeypatch):
    called = []

    def fail_if_called(*_args, **_kwargs):
        called.append(True)
        raise AssertionError("connect() must never be called for blocked cloud TTS")

    monkeypatch.setattr(providers, "connect", fail_if_called)
    cfg = Settings(
        provider_mode=mode,
        tts_provider="dashscope",
        dashscope_api_key="fake-key",
        tts_ws_url="wss://dashscope.aliyuncs.com/api-ws/v1/inference",
    )
    assert cfg.endpoint_summary()["tts_host"].startswith("blocked:non-loopback")
    adapters = ModelAdapters(cfg)
    with pytest.raises(RuntimeError, match="blocks non-loopback dashscope tts endpoint"):
        asyncio.run(adapters.stream_voice_pcm_with_rate("你好").__anext__())
    assert called == []

    # Loopback JingjingTTS remains allowed in both local and replay modes
    cfg_local_tts = Settings(
        provider_mode=mode,
        tts_provider="openai",
        tts_base_url="http://127.0.0.1:9880/v1",
    )
    assert cfg_local_tts.endpoint_summary()["tts_host"] == "127.0.0.1:9880"
    ModelAdapters(cfg_local_tts)._assert_voice_target_allowed("http://127.0.0.1:9880/v1/audio/speech", "openai")


def test_incomplete_segment_before_segment_end_cannot_be_marked_spoken(tmp_path: Path):
    s = _make_session(tmp_path)
    try:
        tid = s.start_user_turn("帮我挑生日杯", client_epoch=1)
        assert tid is not None
        s.register_segments(tid, 1, ["第一句完整发完了。"], stream_complete=True)
        s.register_segments(tid, 1, ["第二句只发了一半还没到end。"], stream_complete=False)

        # Premature ACK for segment 2 before segment.end must be rejected
        assert s.record_playback_ack(1, tid, 2, "spoken") is False
        assert s.record_playback_ack(1, tid, 1, "spoken") is True

        # Even if client reports last_full_segment_id=2 on privacy.cut, incomplete segment 2 must NOT commit
        s.cut_to_public(last_full_segment_id=2, local_cut_ms=1.5)
        assert s.suspended_private is not None
        assert s.suspended_private.last_spoken_text == "第一句完整发完了。"
        assert "第二句" not in s.suspended_private.last_spoken_text
    finally:
        s.private_memory.close()
        s.public_memory.close()


def test_public_http_failure_never_claims_sent_true(tmp_path: Path, monkeypatch):
    import httpx

    async def run():
        s = _make_session(tmp_path)
        try:
            s.cut_to_public(last_full_segment_id=0, local_cut_ms=1.0)
            s.start_user_turn("你们在聊什么", client_epoch=2)
            msgs = s.build_chat_messages("你们在聊什么")
            assert s.last_public_request_payload["sent"] is False

            real_client = httpx.AsyncClient
            adapters = ModelAdapters(Settings(provider_mode="local", chat_base_url="http://127.0.0.1:11434/v1"))

            async def on_http(url, payload, sent, stage, status, err):
                s.record_public_http_request(
                    provider_mode="local", url=url, payload=payload, sent=sent, stage=stage, http_status=status, error=err
                )

            # Case 1: Transport/connect error before HTTP response -> sent=False, stage="unconfirmed"
            def fail_connect(request):
                raise httpx.ConnectError("connection refused", request=request)

            monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(fail_connect), **kw))
            with pytest.raises(httpx.ConnectError):
                [x async for x in adapters.generate_reply(msgs, "public", on_http_request=on_http)]
            assert s.last_public_request_payload["sent"] is False
            assert s.last_public_request_payload["stage"] == "unconfirmed"
            assert s.last_public_request_payload.get("http_status") is None

            # Case 2: HTTP 429 response -> endpoint received request & rejected it (stage="http_error", http_status=429)
            def fail_429(_request):
                return httpx.Response(429, text="rate limited")

            monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(fail_429), **kw))
            with pytest.raises(httpx.HTTPStatusError):
                [x async for x in adapters.generate_reply(msgs, "public", on_http_request=on_http)]
            assert s.last_public_request_payload["sent"] is True
            assert s.last_public_request_payload["stage"] == "http_error"
            assert s.last_public_request_payload["http_status"] == 429

            # Case 3: HTTP 200 accepted, then malformed SSE payload -> keeps sent=True & http_status=200 with stage="stream_failed"
            def bad_sse_200(_request):
                return httpx.Response(200, content=b"data: {not-valid-json\n\n")

            monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(bad_sse_200), **kw))
            with pytest.raises(json.JSONDecodeError):
                [x async for x in adapters.generate_reply(msgs, "public", on_http_request=on_http)]
            assert s.last_public_request_payload["sent"] is True
            assert s.last_public_request_payload["stage"] == "stream_failed"
            assert s.last_public_request_payload["http_status"] == 200
            assert s.last_public_request_payload["error"] == "JSONDecodeError"
        finally:
            s.private_memory.close()
            s.public_memory.close()

    asyncio.run(run())


def test_oversized_turn_lossless_chunked_summary_and_failure_preserves_row(tmp_path: Path, monkeypatch):
    from app.state import estimate_tokens

    async def run():
        s = PresenceSession(
            DomainMemoryStore(tmp_path / "private.db"),
            DomainMemoryStore(tmp_path / "public.db"),
            compact_threshold=8,
            max_input_tokens=600,
        )
        adapters = ModelAdapters(Settings(provider_mode="local", chat_base_url="http://127.0.0.1:11434/v1"))
        try:
            # 240 groups: M000Z + 20 Chinese chars (~6000 chars total), followed by 9 short messages
            huge_msg = "".join(f"M{i:03d}Z" + ("测试记录内容示例汉字" * 2) for i in range(240))
            s.private_memory.append_turn("user", huge_msg, 1, "user_input")
            for idx in range(2, 11):
                s.private_memory.append_turn("user", f"短消息第{idx}条", idx, "user_input")

            seen_payloads: list[str] = []
            max_seen_units = 0
            fail_on_call = {"target": 4, "count": 0}

            async def fake_chat_tokens(messages, **_kwargs):
                nonlocal max_seen_units
                total_u = sum(estimate_tokens(m["content"]) + 4 for m in messages)
                max_seen_units = max(max_seen_units, total_u)
                assert total_u <= 600, f"summarizer exceeded budget: {total_u} > 600"
                fail_on_call["count"] += 1
                if fail_on_call["target"] and fail_on_call["count"] == fail_on_call["target"]:
                    raise RuntimeError("transient summarizer error")
                seen_payloads.append(messages[-1]["content"])
                yield f"【已确认事实】片段{fail_on_call['count']}\n【进行中事项】继续\n【已聊过】测试"

            monkeypatch.setattr(adapters, "_chat_tokens", fake_chat_tokens)

            # First attempt fails mid-chunk -> huge original row MUST remain intact in SQLite!
            s.schedule_summary(adapters.summarize_private)
            assert s.private_summary_task is not None
            await s.private_summary_task
            turns_after_fail = s.private_memory.load_recent_turns(limit=20)
            assert len(turns_after_fail) == 10
            assert turns_after_fail[0].text == huge_msg

            # Retry without failure -> ALL 240 markers M000Z..M239Z must be observed losslessly, never truncated!
            seen_payloads.clear()
            fail_on_call["target"] = 0
            fail_on_call["count"] = 0
            s.schedule_summary(adapters.summarize_private)
            assert s.private_summary_task is not None
            await s.private_summary_task

            combined_seen = "\n".join(seen_payloads)
            for i in range(240):
                assert f"M{i:03d}Z" in combined_seen, f"missing marker M{i:03d}Z in chunked summary"
            assert max_seen_units <= 600
            remaining = s.private_memory.load_recent_turns(limit=20)
            assert len(remaining) == 4
            assert remaining == turns_after_fail[-4:]
        finally:
            s.private_memory.close()
            s.public_memory.close()

    asyncio.run(run())


def test_priority_budget_never_truncates_current_turn_or_exceeds_low_budget(tmp_path: Path):
    from app.state import SuspendedPrivateContext

    s = PresenceSession(
        DomainMemoryStore(tmp_path / "private.db"),
        DomainMemoryStore(tmp_path / "public.db"),
        max_input_tokens=1200,
    )
    try:
        # Pack heavy facts, long summary, long suspended context, and long older turns
        for i in range(6):
            s.private_memory.add_fact(
                f"pref:heavy:{i}",
                f"预算与礼物偏好记录{i}：" + ("非常详细的偏好背景描述信息内容" * 18),
                "private_chat",
                f"ev-heavy-{i}",
            )
        s.private_memory.save_summary("更早对话的长摘要内容：" + ("记录历史事项与偏好说明" * 60), 20)
        s.suspended_private = SuspendedPrivateContext(
            mode_epoch=1,
            last_spoken_text="上一次被打断前说的一段很长的完整内容：" + ("说明细节背景" * 30),
            pending_user_text="当时正在聊的一段很长的问题：" + ("补充要求细节" * 30),
            active_observation_summary="桌上的陶瓷猫猫杯细节描述" * 10,
            cut_at=1.0,
        )
        for i in range(4):
            s.start_user_turn(f"历史长消息{i}：" + ("历史对话填充内容文字" * 25), client_epoch=1)

        # Case A: Budget 1200, persona + current turn ~654 -> current turn MUST NOT be truncated!
        current_turn = ("关于预算和礼物的本轮详细说明文字。" * 45) + "最后只回答绿色"
        s.start_user_turn(current_turn, client_epoch=1)
        msgs_1200 = s.build_chat_messages(current_turn)
        assert msgs_1200[-1]["content"] == current_turn
        assert s.last_context_budget is not None
        assert s.last_context_budget["current_turn_truncated"] is False
        assert s.last_context_budget["estimated_units"] <= 1200

        # Case B: Tight budget 256 with the same heavy optional layers -> estimated_units MUST stay <= 256!
        s.max_input_tokens = 256
        short_turn = "请问预算和礼物怎么选？"
        s.start_user_turn(short_turn, client_epoch=1)
        msgs_256 = s.build_chat_messages(short_turn)
        assert msgs_256[-1]["content"] == short_turn
        assert s.last_context_budget is not None
        assert s.last_context_budget["estimated_units"] <= 256
    finally:
        s.private_memory.close()
        s.public_memory.close()


def test_persisted_controller_survives_session_rebuild_origin_check_and_inspect_sanitization(
    tmp_path: Path, monkeypatch
):
    from fastapi import HTTPException
    from app import main

    class MemWS:
        def __init__(self, headers: dict[str, str] | None = None):
            self.inbox: asyncio.Queue[dict | None] = asyncio.Queue()
            self.outbox: list[dict] = []
            self.headers = headers or {}
            self.query_params: dict[str, str] = {}
            self.accepted = False
            self.closed_code: int | None = None

        async def accept(self) -> None:
            self.accepted = True

        async def close(self, code: int = 1000) -> None:
            self.closed_code = code

        async def receive_json(self) -> dict:
            item = await self.inbox.get()
            if item is None:
                raise main.WebSocketDisconnect()
            return item

        async def send_json(self, data: dict) -> None:
            self.outbox.append(data)

    async def run():
        priv_path = tmp_path / "private.db"
        pub_path = tmp_path / "public.db"

        # Phase 1: Controller A pairs and cuts to public
        p1, u1 = DomainMemoryStore(priv_path), DomainMemoryStore(pub_path)
        s1 = PresenceSession(p1, u1)
        monkeypatch.setattr(main, "private_memory", p1)
        monkeypatch.setattr(main, "public_memory", u1)
        monkeypatch.setattr(main, "session", s1)
        main._connected_clients.clear()
        main._active_reply_tasks.clear()
        main._active_vision_tasks.clear()

        ws_a = MemWS(headers={"origin": "http://127.0.0.1:5173"})
        ta = asyncio.create_task(main.websocket_endpoint(ws_a))
        await asyncio.sleep(0.02)
        try:
            assert ws_a.outbox[0]["is_controller"] is True
            token_a = ws_a.outbox[0]["control_token"]
            assert token_a
            await ws_a.inbox.put({"type": "privacy.cut", "mode_epoch": 1, "local_cut_ms": 1.0})
            await asyncio.sleep(0.02)
            assert s1.mode == "public" and s1.mode_epoch == 2
        finally:
            await ws_a.inbox.put(None)
            await ta
            p1.close()
            u1.close()

        # Phase 2: Rebuild session from the SAME SQLite files (simulated restart)
        p2, u2 = DomainMemoryStore(priv_path), DomainMemoryStore(pub_path)
        s2 = PresenceSession(p2, u2)
        monkeypatch.setattr(main, "private_memory", p2)
        monkeypatch.setattr(main, "public_memory", u2)
        monkeypatch.setattr(main, "session", s2)
        main._connected_clients.clear()

        # Evil browser Origin MUST be rejected before accept()
        ws_evil = MemWS(headers={"origin": "https://evil.example"})
        await main.websocket_endpoint(ws_evil)
        assert ws_evil.accepted is False and ws_evil.closed_code == 1008

        # Bystander B connects FIRST after rebuild -> MUST NOT steal controller!
        ws_b = MemWS(headers={"origin": "http://127.0.0.1:5173"})
        tb = asyncio.create_task(main.websocket_endpoint(ws_b))
        await asyncio.sleep(0.02)
        ws_a2 = MemWS(headers={"origin": "http://127.0.0.1:5173"})
        ta2 = asyncio.create_task(main.websocket_endpoint(ws_a2))
        await asyncio.sleep(0.02)
        try:
            assert s2.mode == "public"
            assert ws_b.outbox[0]["is_controller"] is False
            assert ws_b.outbox[0].get("control_token") is None
            await ws_b.inbox.put({"type": "resume.private", "mode_epoch": 2})
            await asyncio.sleep(0.02)
            assert s2.mode == "public"

            # Old controller A connects SECOND and authenticates in-band -> reclaims controller and resumes private
            await ws_a2.inbox.put({"type": "control.auth", "control_token": token_a})
            await asyncio.sleep(0.02)
            assert any(m.get("type") == "mode.state" and m.get("is_controller") is True for m in ws_a2.outbox)
            await ws_a2.inbox.put({"type": "resume.private", "mode_epoch": 2})
            await asyncio.sleep(0.02)
            assert s2.mode == "private" and s2.mode_epoch == 3

            # Simulate private model raising an exception containing private user text -> /api/inspect MUST NOT leak it
            async def failing_sentences():
                if False:
                    yield ""
                raise RuntimeError("上游报错回显私话：绝密暗号PRIVATE-LEAK-777")

            tid = s2.start_user_turn("绝密暗号PRIVATE-LEAK-777", client_epoch=3)
            assert tid is not None
            await main._stream_turn_reply(ws_a2, tid, 3, failing_sentences(), "private")
            response = await _inspect_from("127.0.0.1")
            assert response.status_code == 200
            inspect_payload = response.json()
            inspect_blob = json.dumps(inspect_payload, ensure_ascii=False)
            assert "PRIVATE-LEAK-777" not in inspect_blob
            assert "detail" not in inspect_blob
            assert token_a not in inspect_blob
            err_msgs = [m for m in ws_a2.outbox if m.get("type") == "turn.error"]
            assert err_msgs and "PRIVATE-LEAK-777" not in json.dumps(err_msgs, ensure_ascii=False)

            # Default /api/control/reset without configured admin secret MUST fail (no browser self-authorization!)
            class FakeReq:
                def __init__(self, host: str, headers: dict[str, str], body: dict):
                    self.client = type("C", (), {"host": host})()
                    self.headers = headers
                    self._body = body

                async def json(self):
                    return self._body

            with pytest.raises(HTTPException) as exc_no_admin:
                await main.reset_controller(
                    FakeReq(
                        "127.0.0.1",
                        {"origin": "http://127.0.0.1:5173"},
                        {"confirm": True, "issue_token": True},
                    )
                )
            assert exc_no_admin.value.status_code == 403

            # Online controller A MUST NOT be hijacked even if a second tab sends A's exact token!
            await ws_b.inbox.put({"type": "control.auth", "control_token": token_a})
            await asyncio.sleep(0.02)
            assert any(
                m.get("type") == "control.denied" and m.get("reason") == "controller_online"
                for m in ws_b.outbox
            )
            assert s2.is_controller(s2.active_controller_conn_id)

            # With explicit operator admin_reset_token configured, bad origin still 403; valid admin token resets cleanly
            monkeypatch.setattr(main, "settings", Settings(admin_reset_token="op-secret-reset-99"))
            with pytest.raises(HTTPException) as exc_bad_origin:
                await main.reset_controller(
                    FakeReq(
                        "127.0.0.1",
                        {"origin": "https://evil.example", "x-presence-admin-token": "op-secret-reset-99"},
                        {"confirm": True, "issue_token": True},
                    )
                )
            assert exc_bad_origin.value.status_code == 403

            reset_res = await main.reset_controller(
                FakeReq(
                    "127.0.0.1",
                    {"origin": "http://127.0.0.1:5173", "x-presence-admin-token": "op-secret-reset-99"},
                    {"confirm": True, "issue_token": True},
                )
            )
            assert reset_res["ok"] is True and reset_res.get("control_token")
            new_token = str(reset_res["control_token"])
            assert new_token != token_a
            # Demoted controller A receives is_controller=False broadcast
            assert ws_a2.outbox[-1]["type"] == "mode.state" and ws_a2.outbox[-1]["is_controller"] is False
            assert s2.authenticate_controller("ws-old", token_a) is False
            assert s2.authenticate_controller("ws-new", new_token) is True
        finally:
            await ws_b.inbox.put(None)
            await ws_a2.inbox.put(None)
            await tb
            await ta2
            p2.close()
            u2.close()

    asyncio.run(run())


def test_allergy_after_negation_and_compound_fact_independence(tmp_path: Path):
    s = _make_session(tmp_path)
    try:
        # Codex counterexample 3A: "我对花生过敏" + "我还对牛奶过敏" + "更正一下，我对花生不过敏了"
        s.start_user_turn("我对花生过敏", client_epoch=1)
        s.start_user_turn("我还对牛奶过敏", client_epoch=1)
        s.start_user_turn("更正一下，我对花生不过敏了", client_epoch=1)

        active_rows = s.private_memory.list_recent(20)
        assert len(active_rows) == 1, f"expected 1 active allergy, got {active_rows}"
        assert "牛奶" in active_rows[0]["content"]
        assert all("花生" not in r["content"] for r in active_rows)
        assert all("花生不" not in r["fact_key"] for r in active_rows)

        # Codex counterexample 3B: compound roommate + gift + budget -> updating budget keeps roommate/gift & drops 200 everywhere
        s.start_user_turn("我想给室友小林挑生日猫猫杯，她喜欢橘猫，预算200元以内。", client_epoch=1)
        s.start_user_turn("预算改成150元以内吧，最近手头紧一点。", client_epoch=1)

        roommate_hits = s.private_memory.search("室友喜欢什么")
        gift_hits = s.private_memory.search("送室友什么生日礼物")
        budget_hits = s.private_memory.search("预算多少钱")
        all_active = s.private_memory.list_recent(50)

        assert any("橘猫" in h.content for h in roommate_hits), f"roommate pref lost: {all_active}"
        assert any("猫猫杯" in h.content for h in gift_hits)
        assert any("150" in h.content for h in budget_hits)
        assert all("200" not in r["content"] for r in all_active), f"stale 200 leaked into: {all_active}"
    finally:
        s.private_memory.close()
        s.public_memory.close()


def test_everyday_budget_vs_spending_compound_question_and_joint_allergy(tmp_path: Path):
    s = _make_session(tmp_path)
    try:
        # 1. Ordinary spending ("我今天花了20元打车") MUST NOT overwrite budget ("预算200元")
        s.start_user_turn("预算200元", client_epoch=1)
        s.start_user_turn("我今天花了20元打车", client_epoch=1)
        hits = s.private_memory.search("预算多少钱")
        assert len(hits) == 1 and "200" in hits[0].content and "20元" not in hits[0].content

        # 2. Declarative + question in one utterance ("我的预算是200元，买什么好？") MUST still extract budget
        s2 = _make_session(tmp_path / "sub")
        try:
            s2.start_user_turn("我的预算是200元，买什么好？", client_epoch=1)
            q_hits = s2.private_memory.search("预算")
            assert len(q_hits) == 1 and "200" in q_hits[0].content
            assert "买什么" not in q_hits[0].content

            # 3. Joint allergy sentence ("我对花生和牛奶过敏") -> revoking peanut leaves milk active
            s2.start_user_turn("我对花生和牛奶过敏", client_epoch=1)
            both = s2.private_memory.search("过敏")
            both_text = " ".join(h.content for h in both)
            assert "花生" in both_text and "牛奶" in both_text

            s2.start_user_turn("我对花生不过敏了", client_epoch=1)
            after = s2.private_memory.search("过敏")
            assert len(after) == 1 and "牛奶" in after[0].content and "花生" not in after[0].content
        finally:
            s2.private_memory.close()
            s2.public_memory.close()
    finally:
        s.private_memory.close()
        s.public_memory.close()


def test_benchmark_junit_rejects_filtered_deselected_runs(tmp_path: Path):
    import importlib.util

    bench_path = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("run_benchmarks_mod", bench_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Filtered JUnit XML with only 1 test (simulating PYTEST_ADDOPTS='-k test_expired_observation') MUST fail gate!
    fake_xml = tmp_path / "filtered.xml"
    fake_xml.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuites><testsuite name="pytest" tests="1" failures="0" errors="0" skipped="0">'
        '<testcase classname="tests.test_state_and_isolation" name="test_expired_observation" time="0.01"/>'
        '</testsuite></testsuites>',
        encoding="utf-8",
    )
    verdict = mod.verify_privacy_junit(fake_xml)
    assert verdict["ok"] is False
    assert verdict["passed_orders"] == 0
    assert verdict["missing_orders"] == 200


def test_preference_item_revocation_and_tiny_summary_budget_guard(tmp_path: Path):
    # 1. Codex counterexample: "我喜欢红茶" + "我还喜欢绿茶" + "我不再喜欢绿茶" -> keeps ONLY 红茶, zero 绿茶 rows!
    s = _make_session(tmp_path / "pref")
    try:
        s.start_user_turn("我喜欢红茶", client_epoch=1)
        s.start_user_turn("我还喜欢绿茶", client_epoch=1)
        s.start_user_turn("我不再喜欢绿茶", client_epoch=1)

        active = s.private_memory.list_recent(20)
        assert len(active) == 1, f"expected only 红茶 active, got {active}"
        assert "红茶" in active[0]["content"]
        assert all("绿茶" not in r["content"] for r in active)
    finally:
        s.private_memory.close()
        s.public_memory.close()

    # 2. Tiny budget below summary system prompt + 1 char -> MUST keep original rows intact, 0 summarizer calls!
    async def run_tiny():
        s_tiny = PresenceSession(
            DomainMemoryStore(tmp_path / "tiny_priv.db"),
            DomainMemoryStore(tmp_path / "tiny_pub.db"),
            compact_threshold=6,
            max_input_tokens=40,
        )
        try:
            for i in range(1, 10):
                s_tiny.private_memory.append_turn("user", f"保留原文记录{i}", i, "user_input")

            calls = 0

            async def must_not_be_called(_prev: str, _transcript: str) -> str:
                nonlocal calls
                calls += 1
                return "不应被调用"

            s_tiny.schedule_summary(must_not_be_called)
            if s_tiny.private_summary_task is not None:
                await s_tiny.private_summary_task

            assert calls == 0
            assert s_tiny.private_memory.count_turns() == 9
            assert any(e.get("kind") == "context.summary_budget_too_small" for e in s_tiny.event_log)
        finally:
            s_tiny.private_memory.close()
            s_tiny.public_memory.close()

    asyncio.run(run_tiny())


def test_segment_end_send_oserror_blocks_ack_and_cut_commit(tmp_path: Path, monkeypatch):
    from app import main

    class FailingEndWS:
        def __init__(self):
            self.sent: list[dict] = []

        async def send_json(self, data: dict) -> None:
            if data.get("type") == "segment.end":
                raise OSError("broken pipe during segment.end")
            self.sent.append(data)

    async def run():
        priv, pub = DomainMemoryStore(tmp_path / "private.db"), DomainMemoryStore(tmp_path / "public.db")
        s = PresenceSession(priv, pub)
        adapters = ModelAdapters(Settings(provider_mode="replay", tts_provider="synthetic"))
        monkeypatch.setattr(main, "private_memory", priv)
        monkeypatch.setattr(main, "public_memory", pub)
        monkeypatch.setattr(main, "session", s)
        monkeypatch.setattr(main, "adapters", adapters)
        try:
            tid = s.start_user_turn("帮我挑个礼物", client_epoch=1)
            assert tid is not None

            async def one_sentence():
                yield "这句末尾发送会失败。"

            ws = FailingEndWS()
            await main._stream_turn_reply(ws, tid, 1, one_sentence(), "private")

            sent_types = [m.get("type") for m in ws.sent]
            assert "segment.begin" in sent_types
            assert "audio.chunk" in sent_types
            assert "segment.end" not in sent_types
            assert "turn.error" in sent_types

            # Path 1: playback.ack(spoken) MUST be rejected when segment.end failed to send
            assert s.record_playback_ack(1, tid, 1, "spoken") is False
            assert not any(m.role == "assistant" for m in s.private_history)
            assert s.private_memory.has_assistant_turn(tid) is False

            # Path 2: privacy.cut(last_full_segment_id=1) MUST also refuse to commit the unsent segment
            s.cut_to_public(last_full_segment_id=1, local_cut_ms=1.0)
            assert not any(m.role == "assistant" for m in s.private_history)
            assert s.private_memory.has_assistant_turn(tid) is False
            assert s.suspended_private is not None
            assert s.suspended_private.last_spoken_text == ""
        finally:
            priv.close()
            pub.close()

    asyncio.run(run())


def test_legacy_db_migration_splits_compound_preserves_unrelated_rolls_back_and_is_idempotent(tmp_path: Path):
    from app.state import extract_private_fact_ops

    priv_path = tmp_path / "private.db"
    pub_path = tmp_path / "public.db"

    # Seed a legacy DB with empty slot_key compound rows and an old single-slot pref:user_like row
    raw_store = DomainMemoryStore(priv_path)
    try:
        raw_store.add_fact("legacy:1", "室友喜欢橘猫，预算200元", "private_chat", "old-1", slot_key="")
        raw_store.add_fact("legacy:2", "我对花生和牛奶过敏", "private_chat", "old-2", slot_key="")
        raw_store.add_fact("legacy:3", "我喜欢红茶", "private_chat", "old-3", slot_key="pref:user_like")
        raw_store.add_fact("legacy:4", "备注房间号402，预算260元", "private_chat", "old-4", slot_key="")
        raw_store.add_fact("legacy:5", "我的学号是202501", "private_chat", "old-5", slot_key="")

        # 1. Simulated failure mid-migration MUST roll back the entire transaction cleanly
        seen_calls = 0

        def failing_extractor(text: str, event_id: str, *, preserve_unmatched: bool = False):
            nonlocal seen_calls
            seen_calls += 1
            if seen_calls == 2:
                raise RuntimeError("injected migration failure")
            return extract_private_fact_ops(text, event_id, preserve_unmatched=preserve_unmatched)

        with pytest.raises(RuntimeError, match="injected migration failure"):
            raw_store.migrate_legacy_facts(failing_extractor)
        assert raw_store._conn.in_transaction is False
        assert raw_store.get_meta("legacy_facts_migrated_max_id") is None
        assert len(raw_store.list_recent(20, active_only=True)) == 5
    finally:
        raw_store.close()

    # 2. First real reopen migrates chronologically in one atomic transaction
    s1 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        active_after_mig = s1.private_memory.list_recent(30, active_only=True)
        active_texts = [str(r["content"]) for r in active_after_mig]
        assert any("橘猫" in t for t in active_texts)
        assert any("260" in t for t in active_texts)
        assert all("200" not in t for t in active_texts)  # chronological: 260 supersedes 200
        assert any("花生" in t for t in active_texts)
        assert any("牛奶" in t for t in active_texts)
        assert any("红茶" in t for t in active_texts)
        assert any("房间号402" in t for t in active_texts)  # unrelated clause preserved
        assert any("202501" in t for t in active_texts)  # pure unrelated row untouched
        mig_snapshot_ids = sorted(int(r["id"]) for r in active_after_mig)
    finally:
        s1.private_memory.close()
        s1.public_memory.close()

    # 3. Repeated restart MUST be idempotent (zero duplicate rows generated)
    s2 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        reopened_ids = sorted(int(r["id"]) for r in s2.private_memory.list_recent(30, active_only=True))
        assert reopened_ids == mig_snapshot_ids

        # 4. Updating budget, revoking peanut, and revoking red tea MUST keep roommate/milk/unrelated facts intact
        s2.start_user_turn("预算改成150元", client_epoch=s2.mode_epoch)
        s2.start_user_turn("我对花生不过敏了", client_epoch=s2.mode_epoch)
        s2.start_user_turn("我不再喜欢红茶", client_epoch=s2.mode_epoch)

        final_rows = s2.private_memory.list_recent(30, active_only=True)
        final_texts = [str(r["content"]) for r in final_rows]
        assert any("150" in t for t in final_texts)
        assert all("200" not in t and "260" not in t for t in final_texts)
        assert any("橘猫" in t for t in final_texts)
        assert any("牛奶" in t for t in final_texts)
        assert all("花生" not in t for t in final_texts)
        assert all("红茶" not in t for t in final_texts)
        assert any("房间号402" in t for t in final_texts)
        assert any("202501" in t for t in final_texts)
    finally:
        s2.private_memory.close()
        s2.public_memory.close()


def test_replay_resume_uses_latest_budget_or_neutral_continuation(tmp_path: Path):
    adapters = ModelAdapters(Settings(provider_mode="replay"))

    # Case A: Budget updated from 200 -> 150, cut to public, resume, say "继续吧" -> MUST NOT say "两百"/"200"
    s1 = _make_session(tmp_path / "case_a")
    try:
        s1.start_user_turn("我想给室友买个猫猫杯，预算200元", client_epoch=1)
        s1.start_user_turn("预算改成150元以内吧", client_epoch=1)
        s1.cut_to_public(last_full_segment_id=0, local_cut_ms=1.0)
        s1.resume_private(client_epoch=2)
        s1.start_user_turn("继续吧", client_epoch=3)
        msgs = s1.build_chat_messages("继续吧")
        reply = adapters._replay_reply(msgs, "private")
        assert "两百" not in reply and "200" not in reply
        assert "150" in reply
    finally:
        s1.private_memory.close()
        s1.public_memory.close()

    # Case B: No budget ever mentioned -> resume reply MUST be neutral, never fabricate mug/200
    s2 = _make_session(tmp_path / "case_b")
    try:
        s2.start_user_turn("今天复习分布式系统有点累", client_epoch=1)
        s2.cut_to_public(last_full_segment_id=0, local_cut_ms=1.0)
        s2.resume_private(client_epoch=2)
        s2.start_user_turn("继续吧", client_epoch=3)
        msgs2 = s2.build_chat_messages("继续吧")
        reply2 = adapters._replay_reply(msgs2, "private")
        assert "两百" not in reply2 and "200" not in reply2 and "猫猫杯" not in reply2
    finally:
        s2.private_memory.close()
        s2.public_memory.close()


def test_real_loopback_ws_rebuild_origin_and_local_reset(tmp_path: Path, monkeypatch):
    import socket
    import httpx
    import uvicorn
    from websockets.asyncio.client import connect as ws_connect
    from app import main

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    async def run():
        priv_path = tmp_path / "private.db"
        pub_path = tmp_path / "public.db"
        port = _free_port()
        ws_url = f"ws://127.0.0.1:{port}/ws"
        http_base = f"http://127.0.0.1:{port}"

        p1, u1 = DomainMemoryStore(priv_path), DomainMemoryStore(pub_path)
        s1 = PresenceSession(p1, u1)
        monkeypatch.setattr(main, "private_memory", p1)
        monkeypatch.setattr(main, "public_memory", u1)
        monkeypatch.setattr(main, "session", s1)
        main._connected_clients.clear()
        main._active_reply_tasks.clear()
        main._active_vision_tasks.clear()

        config = uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        serve_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)

        p2 = u2 = None
        try:
            # Phase 1: Real TCP WS controller A pairs and cuts to public
            async with ws_connect(ws_url, origin="http://127.0.0.1:5173") as ws_a:
                init_a = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=2.0))
                assert init_a["is_controller"] is True
                token_a = init_a["control_token"]
                assert token_a
                await ws_a.send(json.dumps({"type": "privacy.cut", "mode_epoch": 1, "local_cut_ms": 0.9}))
                cut_ack = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=2.0))
                assert cut_ack["mode"] == "public" and cut_ack["mode_epoch"] == 2

            # Phase 2: Rebuild PresenceSession on the SAME SQLite DB files (simulated restart)
            p1.close()
            u1.close()
            p2, u2 = DomainMemoryStore(priv_path), DomainMemoryStore(pub_path)
            s2 = PresenceSession(p2, u2)
            monkeypatch.setattr(main, "private_memory", p2)
            monkeypatch.setattr(main, "public_memory", u2)
            monkeypatch.setattr(main, "session", s2)
            main._connected_clients.clear()

            # Evil Origin rejected on real TCP WS upgrade
            with pytest.raises(Exception):
                async with ws_connect(ws_url, origin="https://evil.example"):
                    pass

            # Bystander B connects FIRST after rebuild -> remains observer, CANNOT resume private
            async with ws_connect(ws_url, origin="http://127.0.0.1:5173") as ws_b:
                init_b = json.loads(await asyncio.wait_for(ws_b.recv(), timeout=2.0))
                assert init_b["mode"] == "public"
                assert init_b["is_controller"] is False
                assert init_b.get("control_token") is None

                await ws_b.send(json.dumps({"type": "resume.private", "mode_epoch": 2}))
                denied = json.loads(await asyncio.wait_for(ws_b.recv(), timeout=2.0))
                assert denied["type"] == "control.denied"
                assert s2.mode == "public"

                # Old controller A connects SECOND (plain URL, NO token in query string) and authenticates in-band
                async with ws_connect(ws_url, origin="http://127.0.0.1:5173") as ws_a2:
                    init_a2 = json.loads(await asyncio.wait_for(ws_a2.recv(), timeout=2.0))
                    assert init_a2["is_controller"] is False
                    await ws_a2.send(json.dumps({"type": "control.auth", "control_token": token_a}))
                    authed = json.loads(await asyncio.wait_for(ws_a2.recv(), timeout=2.0))
                    assert authed["type"] == "mode.state" and authed["is_controller"] is True

                    await ws_a2.send(json.dumps({"type": "resume.private", "mode_epoch": 2}))
                    resumed = json.loads(await asyncio.wait_for(ws_a2.recv(), timeout=2.0))
                    assert resumed["mode"] == "private" and resumed["mode_epoch"] == 3

            # Real HTTP /api/control/reset denies ordinary browser pages by default (403); succeeds only with configured admin token
            async with httpx.AsyncClient(trust_env=False) as client:
                r_default_denied = await client.post(
                    f"{http_base}/api/control/reset",
                    headers={"Origin": "http://127.0.0.1:5173"},
                    json={"confirm": True, "issue_token": True},
                )
                assert r_default_denied.status_code == 403

                monkeypatch.setattr(main, "settings", Settings(admin_reset_token="loopback-admin-77"))
                r_bad = await client.post(
                    f"{http_base}/api/control/reset",
                    headers={"Origin": "https://evil.example", "X-Presence-Admin-Token": "loopback-admin-77"},
                    json={"confirm": True, "issue_token": True},
                )
                assert r_bad.status_code == 403

                r_ok = await client.post(
                    f"{http_base}/api/control/reset",
                    headers={"Origin": "http://127.0.0.1:5173", "X-Presence-Admin-Token": "loopback-admin-77"},
                    json={"confirm": True, "issue_token": True},
                )
                assert r_ok.status_code == 200
                body = r_ok.json()
                assert body["ok"] is True and body.get("control_token") and body["control_token"] != token_a

                r_inspect = await client.get(f"{http_base}/api/inspect")
                assert r_inspect.status_code == 200
                assert token_a not in r_inspect.text
                assert body["control_token"] not in r_inspect.text

            # Verify offline CLI helper clears persisted pairing cleanly
            import importlib.util

            cli_path = Path(__file__).resolve().parents[1] / "scripts" / "reset_controller.py"
            spec = importlib.util.spec_from_file_location("reset_controller_cli", cli_path)
            assert spec and spec.loader
            cli_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cli_mod)
            p2.close()
            p2 = None
            assert cli_mod.reset_controller_pairing_offline(tmp_path) is True
            p_check = DomainMemoryStore(priv_path)
            try:
                assert p_check.get_meta("controller_token_hash") is None
            finally:
                p_check.close()
        finally:
            server.should_exit = True
            await serve_task
            if p2 is not None:
                p2.close()
            else:
                p1.close()
            if u2 is not None:
                u2.close()
            else:
                u1.close()

    asyncio.run(run())


def test_mixed_version_db_newer_slot_beats_older_legacy_row_and_never_resurrects_superseded(tmp_path: Path):
    """Codex Counterexample A: older empty-slot compound row must NOT overwrite newer pref:budget or resurrect revoked facts."""
    priv_path = tmp_path / "private.db"
    pub_path = tmp_path / "public.db"

    raw = DomainMemoryStore(priv_path)
    try:
        # Insert directly so both id=1 (older legacy empty slot) and id=2 (newer pref:budget) start active
        with raw._conn:
            raw._conn.execute(
                """
                INSERT INTO memories(fact_key, content, source_type, event_id, created_at, slot_key, status)
                VALUES ('legacy:1', '室友喜欢橘猫，预算200元', 'private_chat', 'old-1', 1000.0, '', 'active')
                """
            )
            raw._conn.execute(
                """
                INSERT INTO memories(fact_key, content, source_type, event_id, created_at, slot_key, status)
                VALUES ('pref:budget:new2', '预算改成150元', 'private_chat', 'new-2', 1001.0, 'pref:budget', 'active')
                """
            )
            # Also seed an older legacy pref:allergy row + a newer superseded pref:allergy:花生 row
            raw._conn.execute(
                """
                INSERT INTO memories(fact_key, content, source_type, event_id, created_at, slot_key, status)
                VALUES ('legacy:allergy3', '我对花生和牛奶过敏', 'private_chat', 'old-3', 1002.0, 'pref:allergy', 'active')
                """
            )
            raw._conn.execute(
                """
                INSERT INTO memories(fact_key, content, source_type, event_id, created_at, slot_key, status)
                VALUES ('pref:allergy:花生:rev4', '用户对花生过敏', 'private_chat', 'rev-4', 1003.0, 'pref:allergy:花生', 'superseded')
                """
            )
    finally:
        raw.close()

    # Restart 1: open session -> migrates older rows respecting source-ID order
    s1 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        active = s1.private_memory.list_recent(30, active_only=True)
        texts = [str(r["content"]) for r in active]
        # Newer 150 budget MUST remain active (original row id=2 untouched), old 200 MUST NOT win
        assert any(int(r["id"]) == 2 and "150" in str(r["content"]) for r in active), f"newer budget lost: {active}"
        assert all("200" not in t for t in texts), f"old 200 overwrote newer 150: {active}"
        # Roommate preference from id=1 MUST be preserved
        assert any("橘猫" in t for t in texts), f"roommate orange cat lost: {active}"
        # Milk allergy preserved; already-superseded peanut MUST NOT be resurrected
        assert any("牛奶" in t for t in texts), f"milk allergy lost: {active}"
        assert all("花生" not in t for t in texts), f"superseded peanut resurrected: {active}"
        snap_active_ids = sorted(int(r["id"]) for r in active)
        snap_total_rows = int(s1.private_memory._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
    finally:
        s1.private_memory.close()
        s1.public_memory.close()

    # Restart 2: idempotent — zero duplicate rows or row churn
    s2 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        active2 = s2.private_memory.list_recent(30, active_only=True)
        assert sorted(int(r["id"]) for r in active2) == snap_active_ids
        assert int(s2.private_memory._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]) == snap_total_rows
    finally:
        s2.private_memory.close()
        s2.public_memory.close()


def test_legacy_1427_compound_pref_budget_and_pref_allergy_migration_and_restarts(tmp_path: Path):
    """Codex Counterexample B: 14:27 legacy pref:budget & pref:allergy compound rows migrate cleanly without churn."""
    priv_path = tmp_path / "private.db"
    pub_path = tmp_path / "public.db"

    raw = DomainMemoryStore(priv_path)
    try:
        raw.add_fact("pref:budget:old1", "室友喜欢橘猫，预算200元", "private_chat", "ev-1427-1", slot_key="pref:budget")
        raw.add_fact("pref:allergy:old2", "我对花生和牛奶过敏", "private_chat", "ev-1427-2", slot_key="pref:allergy")
    finally:
        raw.close()

    # Restart 1: migrates both 14:27 compound rows
    s1 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        active1 = s1.private_memory.list_recent(30, active_only=True)
        texts1 = [str(r["content"]) for r in active1]
        assert any("橘猫" in t for t in texts1)
        assert any("200" in t for t in texts1)
        assert any("花生" in t for t in texts1)
        assert any("牛奶" in t for t in texts1)
        ids_after_r1 = sorted(int(r["id"]) for r in active1)
        total_after_r1 = int(s1.private_memory._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
    finally:
        s1.private_memory.close()
        s1.public_memory.close()

    # Restart 2: repeated restart generates ZERO new rows; then update budget 150 & revoke peanut
    s2 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        active2 = s2.private_memory.list_recent(30, active_only=True)
        assert sorted(int(r["id"]) for r in active2) == ids_after_r1
        assert int(s2.private_memory._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]) == total_after_r1

        s2.start_user_turn("预算改成150元", client_epoch=s2.mode_epoch)
        s2.start_user_turn("我对花生不过敏了", client_epoch=s2.mode_epoch)

        active_after_updates = s2.private_memory.list_recent(30, active_only=True)
        texts_after = [str(r["content"]) for r in active_after_updates]
        assert any("150" in t for t in texts_after)
        assert any("橘猫" in t for t in texts_after), f"roommate orange cat dropped: {active_after_updates}"
        assert any("牛奶" in t for t in texts_after), f"milk allergy dropped: {active_after_updates}"
        assert all("200" not in t for t in texts_after)
        assert all("花生" not in t for t in texts_after), f"peanut still active: {active_after_updates}"
        ids_after_updates = sorted(int(r["id"]) for r in active_after_updates)
        total_after_updates = int(s2.private_memory._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
    finally:
        s2.private_memory.close()
        s2.public_memory.close()

    # Restart 3: clean modern pref:budget='预算改成150元' MUST NOT be re-migrated or churned!
    s3 = PresenceSession(DomainMemoryStore(priv_path), DomainMemoryStore(pub_path))
    try:
        active3 = s3.private_memory.list_recent(30, active_only=True)
        assert sorted(int(r["id"]) for r in active3) == ids_after_updates
        assert int(s3.private_memory._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]) == total_after_updates
    finally:
        s3.private_memory.close()
        s3.public_memory.close()
