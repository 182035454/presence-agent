"""D07 through real private turns, SQLite, retrieval and independent session reopenings."""
import asyncio
from contextlib import closing, contextmanager
import sqlite3

import pytest

from app.memory import DomainMemoryStore
from app.state import PresenceSession


@contextmanager
def opened(path):
    with closing(DomainMemoryStore(path / "private.db")) as private, closing(
        DomainMemoryStore(path / "public.db")
    ) as public:
        yield PresenceSession(private, public, max_input_tokens=4000)


def say(session, text):
    assert session.start_user_turn(text, session.mode_epoch) is not None


def active(store):
    return {row["slot_key"]: row["content"] for row in store.list_recent(100)}


def events(store, event_id):
    return [tuple(r) for r in store._conn.execute(
        "SELECT source_type,slot_key,action FROM slot_events WHERE event_id=? ORDER BY seq",
        (event_id,),
    )]


def index_ids(store):
    return [r[0] for r in store._conn.execute("SELECT fact_id FROM memories_fts_v2 ORDER BY fact_id")]


def test_three_budgets_through_turn_search_summary_and_reopen(tmp_path):
    with opened(tmp_path) as s:
        for msg in ("预算90元", "生日礼物预算260元，租房预算3200元", "生日礼物预算改成180元"):
            say(s, msg)
        s.private_memory.save_summary("预算90元。生日礼物预算260元。租房预算3200元。周日去看房。", 3)

    with opened(tmp_path) as s:
        store = s.private_memory
        slots = active(store)
        assert "90" in slots.get("pref:budget", "")
        assert "180" in slots.get("pref:budget:生日礼物", "")
        assert "3200" in slots.get("pref:budget:租房", "")
        for topic in ("生日礼物", "租房"):
            hits = store.search(f"{topic}预算多少？", limit=20)
            assert [h.slot_key for h in hits] == [f"pref:budget:{topic}"]
        assert all("260" not in r["content"] for r in store.list_recent(100))
        say(s, "我有哪些预算？")
        prompt = s.build_chat_messages("我有哪些预算？")[0]["content"]
        assert "260" not in prompt and all(x in prompt for x in ("90", "180", "3200", "周日去看房"))
        say(s, "请忘掉生日礼物预算")
        assert events(store, s._last_user_event_id) == [("private_chat", "pref:budget:生日礼物", "revoke")]
        assert store.search("生日礼物预算多少？") == []
        assert store.private_recall_text("生日礼物预算180元。租房预算180元。") == ""
        assert "3200" in store.private_recall_text("生日礼物预算260元。租房预算3200元。")


def test_explicit_topic_preferences_do_not_share_the_generic_or_each_others_slot(tmp_path):
    with opened(tmp_path) as s:
        for msg in ("我喜欢原木", "生日礼物偏好原木", "租房偏好原木", "租房偏好改成朝南"):
            say(s, msg)
        store = s.private_memory
        assert len(store.list_recent(20)) == 3
        assert all("朝南" in h.content for h in store.search("租房偏好是什么？"))
        say(s, "请忘记生日礼物偏好")
        assert len(events(store, s._last_user_event_id)) == 1
        assert events(store, s._last_user_event_id)[0][-1] == "revoke"
        assert store.search("生日礼物偏好是什么？") == []
        assert any("朝南" in h.content for h in store.search("租房偏好"))
        assert active(store)["pref:user_like:原木"] == "我喜欢原木"
        cleaned = store.private_recall_text("生日礼物偏好原木。租房偏好朝南。我喜欢原木。")
        assert cleaned == "租房偏好朝南。我喜欢原木。"


def test_liking_a_gift_item_never_replaces_the_independent_gift_plan(tmp_path):
    with opened(tmp_path) as s:
        for msg in ("打算买画册当生日礼物", "我喜欢猫猫杯", "室友喜欢猫猫杯", "忘掉我喜欢猫猫杯"):
            say(s, msg)
        store = s.private_memory
        assert active(store) == {"pref:gift": "打算买画册当生日礼物", "pref:roommate_like:猫猫杯": "室友喜欢猫猫杯"}
        assert {row.content for row in store.search("猫猫杯 礼物")} == {"打算买画册当生日礼物", "室友喜欢猫猫杯"}


def test_quoted_positive_in_forget_command_never_becomes_an_add(tmp_path):
    with opened(tmp_path) as s:
        for msg in ("我喜欢红茶", "室友喜欢红茶", "我喜欢红茶拿铁", "我对红茶过敏"):
            say(s, msg)
        say(s, "请忘掉我喜欢红茶这件事")
        store = s.private_memory
        assert events(store, s._last_user_event_id) == [("private_chat", "pref:user_like:红茶", "revoke")]
        assert set(active(store)) == {"pref:roommate_like:红茶", "pref:user_like:红茶拿铁", "pref:allergy:红茶"}
        text = "我喜欢红茶。室友喜欢红茶。我喜欢红茶拿铁。我对红茶过敏。"
        assert store.private_recall_text(text) == "室友喜欢红茶。我喜欢红茶拿铁。我对红茶过敏。"
        assert store.private_recall_text("我喜欢红茶和绿茶。") == "我喜欢绿茶。"
        assert store.private_recall_text("请忘掉我喜欢红茶这件事") == ""
        s.private_memory.save_summary(text, 4)
    with opened(tmp_path) as s:
        assert s.private_memory.private_recall_text(s.private_memory.latest_summary()[0]) == (
            "室友喜欢红茶。我喜欢红茶拿铁。我对红茶过敏。"
        )
        say(s, "忘掉我喜欢红茶这件事")
        assert events(s.private_memory, s._last_user_event_id) == [("private_chat", "pref:user_like:红茶", "revoke")]
        say(s, "我喜欢红茶")
        assert "pref:user_like:红茶" in active(s.private_memory)


def test_identity_from_already_migrated_empty_slot_and_exact_named_subject(tmp_path):
    with closing(DomainMemoryStore(tmp_path / "private.db")) as store:
        # A v2 live write already had a ledger entry and was certified despite its empty slot.
        store.add_fact("pref:general:old:0", "我叫小林", "private_chat", "old")
        store.add_fact("manual", "室友叫小林", "private_chat", "other")
        with store._conn:
            store._conn.execute("UPDATE memories SET extractor_version=2")
        store.set_meta("legacy_facts_migration_version", "2")
    with opened(tmp_path) as s:
        store = s.private_memory
        assert "小林" in active(store).get("pref:identity:name", "")
        say(s, "我叫小林子")
        say(s, "忘掉我叫小林这件事")
        assert "小林子" in active(store)["pref:identity:name"]
        say(s, "把我的名字忘掉")
        assert "pref:identity:name" not in active(store)
        assert any(x.content == "室友叫小林" for x in store.search("小林"))
        assert store.private_recall_text("我叫小林。用户叫小林子。室友叫小林。") == "室友叫小林。"
        before = index_ids(store)
    with opened(tmp_path) as s:
        assert index_ids(s.private_memory) == before
        assert all(h.content not in ("我叫小林", "我叫小林子") for h in s.private_memory.search("小林"))


def test_management_keys_include_visual_and_private_without_cross_source_or_row_deletion(tmp_path):
    with opened(tmp_path) as s:
        store = s.private_memory
        say(s, "我喜欢蓝杯")
        store.add_fact("vis", "用户展示了蓝杯：杯柄有银纹", "visual_observation", "vis", "pref:user_like:蓝杯")
        store.add_fact("loose", "视觉记录甲", "visual_observation", "loose")
        store.add_fact("outside", "公开蓝杯", "public_chat", "outside", "pref:user_like:蓝杯")
        listed = store.list_private_memories()
        assert all(set(item) == {"slot_key", "content"} for item in listed)
        keys = {item["content"]: item["slot_key"] for item in listed}
        assert set(keys) == {"我喜欢蓝杯", "用户展示了蓝杯：杯柄有银纹", "视觉记录甲"}
        private, visual = keys["我喜欢蓝杯"], keys["用户展示了蓝杯：杯柄有银纹"]
        assert private == "private_chat:slot:pref:user_like:蓝杯"
        assert visual == "visual_observation:slot:pref:user_like:蓝杯"
        assert keys["视觉记录甲"].startswith("visual_observation:row:")
        for invalid in ("", "pref:user_like:蓝杯", "public_chat:slot:pref:user_like:蓝杯",
                        keys["视觉记录甲"].replace("visual_observation:", "private_chat:")):
            assert store.delete_private_memory(invalid) is False
        assert store.delete_private_memory(visual, event_id="panel") is True
        assert store.delete_private_memory(visual) is False
        assert events(store, "panel") == [("visual_observation", "pref:user_like:蓝杯", "revoke")]
        assert store.delete_private_memory(keys["视觉记录甲"]) is True
        assert store.list_private_memories() == [{"slot_key": private, "content": "我喜欢蓝杯"}]
        assert store.private_recall_text("用户展示了蓝杯：杯柄有银纹。我喜欢蓝杯。") == "我喜欢蓝杯。"
        assert any(h.source_type == "public_chat" for h in store.search("蓝杯"))
    with opened(tmp_path) as s:
        assert len(s.private_memory.list_private_memories()) == 1
        assert all(h.source_type != "visual_observation" for h in s.private_memory.search("蓝杯 银纹 视觉记录甲"))


@pytest.mark.parametrize("utterance", ["我忘了租房预算是多少？", "别忘了租房预算是3100元", "假如忘掉租房预算会怎么样？"])
def test_question_reminder_and_hypothetical_are_not_forget_requests(tmp_path, utterance):
    with opened(tmp_path) as s:
        say(s, "租房预算3100元")
        say(s, utterance)
        assert all(e[-1] != "revoke" for e in events(s.private_memory, s._last_user_event_id))
        assert "3100" in active(s.private_memory).get("pref:budget:租房", "")


def test_user_defined_topics_keep_exact_chinese_keys_and_owners(tmp_path):
    with opened(tmp_path) as s:
        for msg in ("手冲器具预算480元", "手冲器具偏好陶瓷", "露营装备预算880元", "露营装备偏好轻便"):
            say(s, msg)
        store = s.private_memory
        assert set(active(store)) == {
            "pref:budget:手冲器具", "pref:preference:手冲器具",
            "pref:budget:露营装备", "pref:preference:露营装备",
        }
        say(s, "请忘掉手冲器具预算")
        assert events(store, s._last_user_event_id) == [("private_chat", "pref:budget:手冲器具", "revoke")]
        assert "陶瓷" in active(store)["pref:preference:手冲器具"]
        assert "880" in active(store)["pref:budget:露营装备"]
        assert "轻便" in active(store)["pref:preference:露营装备"]


def test_equally_named_people_and_same_item_in_two_roles_are_not_bulk_targets(tmp_path):
    with opened(tmp_path) as s:
        for msg in ("我叫青禾", "室友叫青禾", "租房时我喜欢朝南", "租房时室友喜欢朝南", "我喜欢朝南"):
            say(s, msg)
        store = s.private_memory
        before = store.list_private_memories()
        say(s, "忘掉青禾")
        assert events(store, s._last_user_event_id) == [] and store.list_private_memories() == before
        assert not store.has_private_revoke(s._last_user_event_id)
        say(s, "把我的名字忘了吧")
        say(s, "忘掉租房时室友喜欢朝南这件事")
        assert events(store, s._last_user_event_id) == [("private_chat", "pref:preference:租房:roommate", "revoke")]
        assert active(store) == {
            "pref:identity:roommate:name": "室友叫青禾",
            "pref:preference:租房": "租房时我喜欢朝南",
            "pref:user_like:朝南": "我喜欢朝南",
        }
        raw = "租房时室友喜欢朝南。租房时我喜欢朝南。我喜欢朝南。"
        assert store.private_recall_text(raw) == "租房时我喜欢朝南。我喜欢朝南。"


def test_forget_after_polite_intro_and_no_recall_from_cached_history_summary_or_resume(tmp_path):
    question = "我们之前聊过谁？"
    with opened(tmp_path) as s:
        say(s, "我叫青禾，室友叫青禾")
        assert s.register_segments(s.turn_id, s.mode_epoch, ["你叫青禾。"])
        assert s.record_playback_ack(epoch=s.mode_epoch, turn_id=s.turn_id, segment_id=1, status="spoken")
        s.private_memory.save_summary("【已确认事实】你叫青禾。室友叫青禾。", 2)
        s.cut_to_public(last_full_segment_id=1, local_cut_ms=1)
        s.resume_private(s.mode_epoch)
        say(s, "对了，请忘掉我叫青禾这件事。")
        assert events(s.private_memory, s._last_user_event_id) == [("private_chat", "pref:identity:name", "revoke")]
        for _ in range(2):
            say(s, question)
            for messages in (s.build_chat_messages(question), s.build_observation_reply_messages("书", "蓝色封面")):
                payload = "\n".join(m["content"] for m in messages)
                assert "室友叫青禾" in payload
                assert "我叫青禾" not in payload and "你叫青禾" not in payload
    with opened(tmp_path) as s:
        say(s, question)
        payload = "\n".join(m["content"] for m in s.build_chat_messages(question))
        assert "室友叫青禾" in payload and "我叫青禾" not in payload and "你叫青禾" not in payload


def test_withdrawn_visual_description_shared_by_another_object(tmp_path):
    with opened(tmp_path) as s:
        store = s.private_memory
        for label in ("茶杯", "花瓶"):
            store.add_fact(label, f"用户展示了{label}：蓝色陶瓷", "visual_observation", label, f"object:{label}")
        assert store.delete_private_memory("visual_observation:slot:object:茶杯")
        assert store.private_recall_text("用户展示了茶杯：蓝色陶瓷。用户展示了花瓶：蓝色陶瓷。") == "用户展示了花瓶：蓝色陶瓷。"
        assert [h.slot_key for h in store.search("蓝色陶瓷")] == ["object:花瓶"]


def test_preledger_quoted_name_withdrawal_is_ordered_by_original_utterance(tmp_path):
    with closing(DomainMemoryStore(tmp_path / "private.db")) as store, store._conn:
        store._conn.executemany("""
            INSERT INTO memories(fact_key,content,source_type,event_id,created_at)
            VALUES('legacy',?,'private_chat',?,1)
        """, [("我叫小满", "first"), ("忘掉我叫小满这件事", "second"), ("室友叫小满", "third")])
    with opened(tmp_path) as s:
        assert active(s.private_memory) == {"pref:identity:roommate:name": "室友叫小满"}
        assert [r[0] for r in s.private_memory._conn.execute(
            "SELECT action FROM slot_events WHERE source_type='private_chat' AND slot_key='pref:identity:name' ORDER BY seq"
        )] == ["add", "revoke"]
        ids = index_ids(s.private_memory)
    with opened(tmp_path) as s:
        assert index_ids(s.private_memory) == ids
        assert all(h.content == "室友叫小满" for h in s.private_memory.search("小满"))


def test_failed_delete_or_natural_forget_is_one_transaction(tmp_path):
    with opened(tmp_path) as s:
        say(s, "租房预算2300元")
        store = s.private_memory
        before = (store.count_turns(), index_ids(store), store.list_private_memories(), s.turn_id)
        with store._conn:
            store._conn.execute("""
                CREATE TRIGGER fail_retire BEFORE UPDATE OF status ON memories
                BEGIN SELECT RAISE(ABORT, 'withdraw failure'); END
            """)
        for revoke in (lambda: say(s, "请忘掉租房预算"),
                       lambda: store.delete_private_memory("private_chat:slot:pref:budget:租房")):
            with pytest.raises(sqlite3.IntegrityError, match="withdraw failure"):
                revoke()
            assert not store._conn.in_transaction
            assert before == (store.count_turns(), index_ids(store), store.list_private_memories(), s.turn_id)
            assert not store._conn.execute("SELECT 1 FROM slot_events WHERE action='revoke'").fetchone()


def test_summary_only_name_and_late_unsequenced_import_cannot_reappear(tmp_path):
    with opened(tmp_path) as s:
        store = s.private_memory
        store.save_summary("用户叫木棉。室友叫木棉。", 4)
        say(s, "请忘掉我叫木棉这件事")
        assert events(store, s._last_user_event_id) == [("private_chat", "pref:identity:name", "revoke")]
        assert store.has_private_revoke(s._last_user_event_id)
        assert store.private_recall_text(store.latest_summary()[0]) == "室友叫木棉。"
        with store._conn:
            store._conn.execute("""
                INSERT INTO memories(fact_key,content,source_type,event_id,created_at,extractor_version)
                VALUES('old','我叫木棉','private_chat','old',1,2)
            """)
    with opened(tmp_path) as s:
        assert s.private_memory.search("木棉") == []
        say(s, "我叫木棉")
        assert "pref:identity:name" in active(s.private_memory)


@pytest.mark.parametrize(("source", "command"), [
    ("summary", "忘掉我的名字"),
    ("summary", "忘掉我叫青禾"),
    ("history", "忘掉我叫青禾"),
])
def test_structured_forget_still_reaches_history_and_summary_without_a_live_slot(tmp_path, source, command):
    with opened(tmp_path) as s:
        store = s.private_memory
        if source == "summary":
            store.save_summary("【已确认事实】你叫青禾。周日还书。", 2)
        else:
            store.apply_fact_ops([], "legacy-turn", user_turn=(1, "我叫青禾"))
        assert not store.list_private_memories()
        say(s, command)
        assert events(store, s._last_user_event_id) == [("private_chat", "pref:identity:name", "revoke")]
        assert "已经忘掉" in s.last_forget_reply
        assert "青禾" not in store.private_recall_text("你叫青禾。")


def test_unrelated_history_with_the_same_name_does_not_create_a_revoke(tmp_path):
    with opened(tmp_path) as s:
        s.private_memory.save_summary("室友叫青禾。别人曾说过青禾。", 2)
        say(s, "忘掉我叫青禾")
        assert events(s.private_memory, s._last_user_event_id) == []
        assert s.last_forget_reply.startswith("没找到")


def test_forgetting_multiple_items_only_revokes_the_saved_slots(tmp_path):
    with opened(tmp_path) as s:
        say(s, "租房预算1800元")
        say(s, "忘掉我叫青禾，忘掉租房预算")
        assert events(s.private_memory, s._last_user_event_id) == [("private_chat", "pref:budget:租房", "revoke")]


def test_bare_forget_requires_memory_context_or_an_exact_stored_entity(tmp_path):
    with opened(tmp_path) as s:
        say(s, "我叫青禾")
        say(s, "忘掉无关文件")
        assert s.last_forget_reply is None
        say(s, "忘掉无关文件的记录")
        assert s.last_forget_reply.startswith("没找到")
        say(s, "忘掉青禾")
        assert events(s.private_memory, s._last_user_event_id) == [("private_chat", "pref:identity:name", "revoke")]


def test_question_about_forgetting_is_not_a_deletion(tmp_path):
    with opened(tmp_path) as s:
        say(s, "我叫小雪")
        say(s, "你忘记我的名字了吗？")
        assert events(s.private_memory, s._last_user_event_id) == []
        assert active(s.private_memory)["pref:identity:name"] == "我叫小雪"


def test_scoped_heading_and_summary_with_an_omitted_topic(tmp_path):
    with opened(tmp_path) as s:
        say(s, "租房，预算3200元")
        say(s, "生日礼物预算180元")
        say(s, "忘掉租房预算")
        store = s.private_memory
        assert store.private_recall_text("租房，预算3200元。生日礼物预算180元。") == "生日礼物预算180元。"
        assert store.private_recall_text("预算3200元。") == ""
        say(s, "手冲器具预算3200元")
        assert store.private_recall_text("手冲器具预算3200元。") == "手冲器具预算3200元。"
        say(s, "租房，偏好朝南")
        say(s, "忘掉租房偏好")
        assert store.private_recall_text("租房，偏好朝南。") == ""


def test_multisentence_slotless_observation_cannot_return_as_a_wrapped_summary(tmp_path):
    with opened(tmp_path) as s:
        store = s.private_memory
        store.add_fact("old", "用户展示了书：蓝色封面。书脊磨损。", "visual_observation", "old")
        entry, = store.list_private_memories()
        assert store.delete_private_memory(entry["slot_key"])
        assert store.private_recall_text("【进行中事项】蓝色封面。书脊磨损。周六还书。") == "周六还书。"


def test_v2_subjectless_name_and_labeled_budget_upgrade_without_guessing_missing_topic(tmp_path):
    with closing(DomainMemoryStore(tmp_path / "private.db")) as store:
        store.add_fact("name", "名字是白露", "private_chat", "one")
        store.add_fact("gift", "礼物预算240元", "private_chat", "two", "pref:budget")
        store.add_fact("note", "上游没有保存主题", "private_chat", "three")
        with store._conn:
            store._conn.execute("UPDATE memories SET extractor_version=2")
        store.set_meta("legacy_facts_migration_version", "2")
    with opened(tmp_path) as s:
        store = s.private_memory
        assert active(store)["pref:identity:name"] == "名字是白露"
        assert active(store)["pref:budget:生日礼物"] == "礼物预算240元"
        note, = [item for item in store.list_private_memories() if item["content"] == "上游没有保存主题"]
        assert note["slot_key"].startswith("private_chat:row:")
        assert store.delete_private_memory(note["slot_key"])
        say(s, "别再记我的名字了")
        assert store.has_private_revoke(s._last_user_event_id)
        say(s, "预算260元")
        snapshot = (active(store), index_ids(store))
    with opened(tmp_path) as s:
        assert (active(s.private_memory), index_ids(s.private_memory)) == snapshot
        assert set(snapshot[0]) == {"pref:budget:生日礼物", "pref:budget"}


def test_inflight_summary_return_and_next_compaction_cannot_reintroduce_forgotten_name(tmp_path):
    async def run(s):
        for text in ("我叫寒露", "室友叫寒露", *(f"今天聊了第{i}页。" for i in range(8))):
            say(s, text)
        started, release = asyncio.Event(), asyncio.Event()

        async def stale(previous, transcript):
            assert "我叫寒露" in transcript
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            return "用户叫寒露。室友叫寒露。"

        s.schedule_summary(stale)
        task = s.private_summary_task
        try:
            await asyncio.wait_for(started.wait(), 2)
            say(s, "忘掉我的名字")
        finally:
            release.set()
            await task
        seen = []

        async def after_forget(previous, transcript):
            seen.append(previous + transcript)
            return "室友叫寒露。"

        s.schedule_summary(after_forget)
        await s.private_summary_task
        assert seen and "室友叫寒露" in seen[0]
        assert all("我叫寒露" not in batch and "用户叫寒露" not in batch for batch in seen)
        assert s.private_memory.latest_summary()[1] > 0

    with opened(tmp_path) as s:
        asyncio.run(run(s))
    with opened(tmp_path) as s:
        say(s, "我们聊过谁？")
        payload = "\n".join(m["content"] for m in s.build_chat_messages("我们聊过谁？"))
        assert "室友叫寒露" in payload and "我叫寒露" not in payload and "用户叫寒露" not in payload


def _check_topic_change(path, before, changes, *, summary, expected, query, stale,
                        keep_history, keep_summary, scoped_queries=()):
    """Exercise real private turns. Collect both readbacks before reporting any mismatch."""
    question = "我们刚才聊过什么？"
    history_only, summary_only = "白瓷碗放在窗台上。", "抽屉里还有一枚邮票。"

    def readback(session):
        store = session.private_memory
        rows = store.list_recent(100)
        keys = [r["slot_key"] for r in rows]
        messages = session.build_chat_messages(question)
        history = "\n".join(m["content"] for m in messages if m["role"] != "system")
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        recalled_summary = store.private_recall_text(store.latest_summary()[0])
        # Compare raw index IDs too. search() can hide stale FTS rows behind its active-row JOIN.
        checks = {
            "active facts": (sorted(r["content"] for r in rows), sorted(expected)),
            "independent named slots": (len(set(keys) - {""}), len(rows)),
            "legacy generic slots": (set(keys) & {"pref:user_like", "pref:roommate_like"}, set()),
            "FTS fact IDs": (index_ids(store), sorted(r["id"] for r in rows)),
        }
        for q, wanted in ((query, expected), *scoped_queries):
            checks[f"search({q})"] = (sorted(h.content for h in store.search(q, limit=100)), sorted(wanted))
        for channel, text, kept in (
            ("history", history, (history_only, *keep_history)),
            ("summary", recalled_summary, (summary_only, *keep_summary)),
            ("system message", system, (summary_only, *keep_summary)),
        ):
            checks[f"{channel} leaked"] = (sorted(claim for claim in stale if claim in text), [])
            checks[f"{channel} missing"] = ([claim for claim in kept if claim not in text], [])
        return {label: pair for label, pair in checks.items() if pair[0] != pair[1]}

    with opened(path) as s:
        for utterance in (*before, history_only):
            say(s, utterance)
        assert s.private_memory.save_summary("。".join((*summary, summary_only)), len(before) + 1)
        for utterance in (*changes, question):
            say(s, utterance)
        live = readback(s)
    with opened(path) as s:
        reopened = readback(s)
    assert {"live": live, "reopened": reopened} == {"live": {}, "reopened": {}}


@pytest.mark.parametrize("who,other", [("我", "室友"), ("室友", "我")], ids=["self", "roommate"])
@pytest.mark.parametrize("was,now", [("喜欢", "讨厌"), ("讨厌", "喜欢")], ids=["to-dislike", "to-like"])
def test_item_polarity_switch_keeps_other_person_and_other_items(tmp_path, who, other, was, now):
    past, current = f"{who}{was}香菜", f"{who}{now}香菜"
    neighbors = (f"{other}{was}香菜", f"{who}讨厌薄荷", f"{who}喜欢桂花")
    earlier = (*neighbors, past)
    # A summarizer speaks about the user in the third person. History keeps the original voice.
    summary = tuple(t.replace("我", "用户") for t in earlier)
    _check_topic_change(
        tmp_path, earlier, (current,), summary=summary, expected=(*neighbors, current),
        query="香菜 薄荷 桂花", stale={past, summary[-1]}, keep_history=(*neighbors, current),
        keep_summary=summary[:-1],
    )


@pytest.mark.parametrize("who,other", [("我", "室友"), ("室友", "我")], ids=["self", "roommate"])
@pytest.mark.parametrize("command", ["请忘掉{}讨厌香菜这件事", "{}不再讨厌香菜了"], ids=["forget", "no-longer"])
@pytest.mark.parametrize("likes_now", [False, True], ids=["neutral", "already-likes"])
def test_item_dislike_withdrawal_only_removes_the_named_dislike(tmp_path, who, other, command, likes_now):
    old, like = f"{who}讨厌香菜", f"{who}喜欢香菜"
    neighbors = (f"{who}讨厌薄荷", f"{other}讨厌香菜")
    earlier = (*neighbors, old)
    summary = tuple(t.replace("我", "用户") for t in earlier)
    later_likes = (like,) if likes_now else ()
    stale = {old, summary[-1]}
    if not likes_now:
        # No longer disliking something does not assert that the person likes it.
        stale.update((like, like.replace("我", "用户")))
    _check_topic_change(
        tmp_path, earlier, (*later_likes, command.format(who)), summary=summary,
        expected=(*neighbors, *later_likes), query="薄荷 香菜", stale=stale,
        keep_history=(*neighbors, *later_likes), keep_summary=summary[:-1],
    )


def test_subjectless_no_longer_disliking_an_item_applies_only_to_self(tmp_path):
    others = ("室友讨厌香菜", "我讨厌薄荷")
    _check_topic_change(
        tmp_path, (*others, "我讨厌香菜"), ("不再讨厌香菜",),
        summary=("室友讨厌香菜", "用户讨厌薄荷", "用户讨厌香菜"),
        expected=others, query="香菜 薄荷", stale=("我讨厌香菜", "用户讨厌香菜", "我喜欢香菜", "用户喜欢香菜"),
        keep_history=others, keep_summary=("室友讨厌香菜", "用户讨厌薄荷"),
    )


@pytest.mark.parametrize("command,forget_plan", [
    pytest.param("忘掉生日礼物", True, id="birthday-gift"),
    pytest.param("忘掉我的生日礼物", True, id="my-birthday-gift"),
    pytest.param("忘掉生日礼物计划", True, id="birthday-gift-plan"),
    pytest.param("删掉礼物计划", True, id="delete-gift-plan"),
    pytest.param("忘掉礼物", True, id="gift"),
    pytest.param("请忘掉生日礼物预算", False, id="budget-only"),
])
def test_gift_plan_and_budget_forget_independently(tmp_path, command, forget_plan):
    plan, budget, preference = "打算买画册当生日礼物", "生日礼物预算260元", "室友喜欢画册"
    old, kept = (plan, budget) if forget_plan else (budget, plan)
    _check_topic_change(
        tmp_path, (plan, budget, preference), (command,), summary=(plan, budget, preference),
        expected=(kept, preference), query="画册 260", stale=(old,),
        keep_history=(kept, preference), keep_summary=(kept, preference),
        scoped_queries=(("生日礼物预算多少？", (budget,) if forget_plan else ()),),
    )


@pytest.mark.parametrize(("topic", "withdraw"), [
    pytest.param("租房", "我的租房", id="reported-rent-summary"),
    pytest.param("生日礼物", "生日礼物", id="known-topic"),
    pytest.param("咖啡机", "咖啡机", id="custom-topic"),
    pytest.param("咖啡机", "林晚咖啡机", id="known-name-in-withdrawal"),
])
def test_round1_bug03_withdrawn_named_budget_stays_out_after_restart(tmp_path, topic, withdraw):
    question = "我们还记得哪些开销？"
    # A genuine compound topic ends in 咖啡机 and even has the same amount.
    # Neither the suffix nor the amount alone identifies the withdrawn claim.
    retained = ("旅行咖啡机预算617元", "手冲器具预算823元")
    named = (f"林晚{topic}预算617元", f"林晚的{topic}预算617元")
    cached = "。".join((*named, *retained, "周日核对清单")) + "。"

    def readback(s):
        store = s.private_memory
        prompt = "\n".join(m["content"] for m in s.build_chat_messages(question))
        return {
            "facts": active(store),
            "target_hits": [h.content for h in store.search(f"{topic}预算多少？")],
            "compound_hits": [h.content for h in store.search("旅行咖啡机预算多少？")],
            "summary": store.private_recall_text(store.latest_summary()[0]),
            "prompt": prompt,
        }

    with opened(tmp_path) as s:
        for text in ("我叫林晚", f"{topic}预算617元", *retained):
            say(s, text)
        assert s.register_segments(s.turn_id, s.mode_epoch, [cached], stream_complete=True)
        assert s.record_playback_ack(s.mode_epoch, s.turn_id, 1, "spoken")
        assert s.private_memory.save_summary(cached, 4)
        say(s, f"请忘掉{withdraw}预算")
        say(s, question)
        live = readback(s)
    with opened(tmp_path) as reopened:
        restarted = readback(reopened)

    for phase, result in (("restarted", restarted), ("live", live)):
        assert f"pref:budget:{topic}" not in result["facts"], phase
        assert result["target_hits"] == [], phase
        assert result["compound_hits"] == [retained[0]], phase
        for channel in ("summary", "prompt"):
            text = result[channel]
            assert all(v in text for v in (*retained, "周日核对清单")), (phase, channel, text)
            assert "617" not in text.replace(retained[0], ""), (phase, channel, text)


def test_round1_bug03_compound_topics_with_a_familiar_suffix_keep_their_own_budgets(tmp_path):
    compound = {"毕业礼物": "719", "工作室租房": "951", "小型礼物": "185"}
    with opened(tmp_path) as s:
        for text in ("我叫林晚", "生日礼物预算260元", "租房预算3500元",
                     *(f"{topic}预算{value}元" for topic, value in compound.items())):
            say(s, text)
        say(s, "忘掉生日礼物预算")
        say(s, "忘掉租房预算")
    with opened(tmp_path) as s:
        for topic, value in compound.items():
            key = f"pref:budget:{topic}"
            assert value in active(s.private_memory).get(key, "")
            assert [h.slot_key for h in s.private_memory.search(f"{topic}预算多少？")] == [key]


def test_named_amounts_in_model_summary_after_withdrawal(tmp_path):
    with opened(tmp_path) as s:
        for text in ("我叫林晚", "租房预算1800元", "生日礼物预算150元", "咖啡机预算500元"):
            say(s, text)
        s.private_memory.save_summary("林晚租房预算1800元，小林生日礼物预算150元，咖啡机预算500元。", 3)
        say(s, "忘掉我的租房预算吧")
        say(s, "忘掉生日礼物预算")
    with opened(tmp_path) as s:
        recalled = s.private_memory.private_recall_text(s.private_memory.latest_summary()[0])
        prompt = "".join(m["content"] for m in s.build_chat_messages("我的预算是多少？"))
        for text in (recalled, prompt):
            assert "1800" not in text and "150" not in text and "500" in text


def test_spoken_dislike_replaces_like_and_can_be_withdrawn(tmp_path):
    with opened(tmp_path) as s:
        say(s, "我平时特别喜欢香菜")
        assert "pref:user_like:香菜" in active(s.private_memory)
        say(s, "我最近突然讨厌香菜了")
        assert set(active(s.private_memory)) == {"pref:user_dislike:香菜"}
        say(s, "其实我现在不再讨厌香菜了")
        assert not active(s.private_memory)


@pytest.mark.parametrize(("who", "other", "owner", "neighbor"), [
    ("我", "室友", "user", "roommate"), ("室友", "我", "roommate", "user"),
], ids=["self", "roommate"])
def test_round1_bug04_stacked_modifiers_and_repeated_preference_changes(tmp_path, who, other, owner, neighbor):
    stages = [
        ("喜欢青梅", "like"), ("突然有点讨厌青梅", "dislike"),
        ("最近开始特别喜欢青梅", "like"), ("现在确实不再喜欢青梅了", None),
        ("最近突然有些讨厌青梅", "dislike"), ("其实已经不再讨厌青梅了", None),
    ]
    kept = {f"pref:{owner}_like:青梅干", f"pref:{neighbor}_like:青梅"}
    mismatches = []

    def check(s, stage, polarity):
        wanted = kept | ({f"pref:{owner}_{polarity}:青梅"} if polarity else set())
        for source, keys in (("active", set(active(s.private_memory))),
                             ("search", {h.slot_key for h in s.private_memory.search("青梅 青梅干", limit=20)})):
            if keys != wanted:
                mismatches.append((stage, source, sorted(keys), sorted(wanted)))

    with opened(tmp_path) as s:
        say(s, f"{who}喜欢青梅干")
        say(s, f"{other}喜欢青梅")
        for utterance, polarity in stages:
            say(s, who + utterance)
            check(s, utterance, polarity)
    with opened(tmp_path) as s:
        check(s, "restart", None)
    assert not mismatches, mismatches


def test_prohibition_clause_does_not_relearn_revoked_preference(tmp_path):
    with opened(tmp_path) as s:
        say(s, "我平时特别喜欢香菜，吃面必加。")
        say(s, "对了，我最近突然讨厌香菜了，以后别提我喜欢香菜。")
        assert "pref:user_like:香菜" not in active(s.private_memory)
        assert active(s.private_memory).get("pref:user_dislike:香菜") == "我讨厌香菜"
        say(s, "其实我现在不再讨厌香菜了，只是普通无感。")
        assert "pref:user_like:香菜" not in active(s.private_memory)
        assert "pref:user_dislike:香菜" not in active(s.private_memory)
