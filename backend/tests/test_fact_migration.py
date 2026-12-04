"""Regression tests for versioned private facts. Every database is a temporary file."""
from contextlib import contextmanager
import sqlite3

import pytest

from app.memory import DomainMemoryStore
from app.state import PresenceSession, extract_private_fact_ops


@contextmanager
def opened(path):
    priv, pub = DomainMemoryStore(path / "private.db"), DomainMemoryStore(path / "public.db")
    try:
        yield PresenceSession(priv, pub)
    finally:
        priv.close()
        pub.close()


def old_db(path, rows, watermark=None):
    # Create the real pre-ledger shape, without relying on the current writer to emulate history.
    with sqlite3.connect(path / "private.db") as conn:
        conn.executescript(
            """
            CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, fact_key TEXT NOT NULL,
                content TEXT NOT NULL, source_type TEXT NOT NULL, event_id TEXT NOT NULL,
                created_at REAL NOT NULL, slot_key TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active',
                UNIQUE(source_type, event_id, fact_key));
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL NOT NULL);
        """
        )
        for i, (slot, text, status, source, event) in enumerate(rows, 1):
            conn.execute(
                "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (i, f"f{i}", text, source, event or f"old{i}", i, slot, status),
            )
        if watermark is not None:
            conn.execute("INSERT INTO meta VALUES ('legacy_facts_migrated_max_id', ?, 1)", (str(watermark),))
    conn.close()


def old(slot, text, status="active", source="private_chat", event=None):
    return slot, text, status, source, event


def turn(s, text):
    assert s.start_user_turn(text, s.mode_epoch) is not None


def verify(s, query, *, present=(), absent=()):
    d = s.private_memory
    # An actual next question makes the previous live event eligible for L1 retrieval.
    turn(s, query)
    seen = (
        "\n".join(x["content"] for x in d.list_recent(80)),
        "\n".join(x.content for x in d.search(query, limit=80)),
        s.build_chat_messages(query)[0]["content"],
    )
    for text in present:
        assert all(text in part for part in seen), (text, seen)
    for text in absent:
        assert all(text not in part for part in seen), (text, seen)


def stable(path, check, first=None):
    previous = first
    for _ in range(3):  # Initial open, followed by two independent reopenings.
        with opened(path) as s:
            check(s)
            current = [
                table(s.private_memory._conn, name)
                for name in ("memories", "memories_fts_v2", "slot_events")
            ]
            if previous is not None:
                assert current == previous
            previous = current


def table(conn, name):
    return [tuple(r) for r in conn.execute("SELECT * FROM " + name + " ORDER BY 1,2")]


@pytest.mark.parametrize(("slot", "identity", "name"), [
    ("pref:identity:name", "我叫林晚", "林晚"),
    ("pref:identity:nickname", "我的昵称是小晚", "小晚"),
    ("pref:identity:roommate:name", "室友叫陆晨", "陆晨"),
    ("pref:identity:roommate:nickname", "室友的昵称是小晨", "小晨"),
])
def test_old_identity_rows_normalize_named_budget_topics(tmp_path, slot, identity, name):
    old_db(tmp_path, [old(slot, identity), old("pref:budget", f"{name}租房预算1800元")])
    with opened(tmp_path) as s:  # Opening runs the private row migration on the pre-ledger SQLite schema.
        store = s.private_memory
        assert store.budget_owner_names() == (name,)
        assert {(r["slot_key"], r["content"]) for r in store.list_recent(10)} == {
            (slot, identity), ("pref:budget:租房", f"{name}租房预算1800元"),
        }
        assert [r.slot_key for r in store.search("租房预算多少？")] == ["pref:budget:租房"]


def test_live_revoke_scrubs_gift_and_never_returns_in_prompt(tmp_path):
    with opened(tmp_path) as s:
        turn(s, "我对花生过敏所以别送我花生糖当生日礼物")
        turn(s, "我对花生不过敏了")

    def check(s):
        verify(s, "我对花生还过敏吗？", present=("花生糖",), absent=("我对花生过敏", "用户对花生过敏"))
        assert all(x["slot_key"] != "pref:allergy:花生" for x in s.private_memory.list_recent(80))

    stable(tmp_path, check)


@pytest.mark.parametrize("revoke_last", [True, False])
def test_revoke_even_while_empty_and_later_reaffirm(tmp_path, revoke_last):
    positive, negative = "我对花生和牛奶过敏", "我对花生不过敏了"
    with opened(tmp_path) as s:
        for text in [positive, negative] if revoke_last else [negative, positive]:
            turn(s, text)
        events = list(
            s.private_memory._conn.execute(
                "SELECT seq,action FROM slot_events WHERE source_type='private_chat' AND slot_key='pref:allergy:花生' ORDER BY seq"
            )
        )
        assert [e["action"] for e in events] == (["add", "revoke"] if revoke_last else ["revoke", "add"])
        assert events[0]["seq"] < events[1]["seq"]
    peanut, milk = "用户对花生过敏", "用户对牛奶过敏"
    stable(
        tmp_path,
        lambda s: verify(
            s,
            "我有什么过敏？",
            present=(milk,) if revoke_last else (milk, peanut),
            absent=(peanut,) if revoke_last else (),
        ),
    )
    with opened(tmp_path) as s:
        turn(s, "我对花生过敏")
    stable(tmp_path, lambda s: verify(s, "我有什么过敏？", present=(peanut, milk)))


@pytest.mark.parametrize("retired, watermark", [(False, 1), (True, None)])
def test_preledger_budget_rescues_roommate_only(tmp_path, retired, watermark):
    compound = "室友喜欢橘猫，预算200元"
    rows = [old("pref:budget", compound, "superseded" if retired else "active")]
    if retired:
        rows.append(old("pref:budget", "预算改成150元"))
    old_db(tmp_path, rows, watermark)
    with opened(tmp_path) as s:
        if not retired:
            assert any(r["content"] == "室友喜欢橘猫" for r in s.private_memory.list_recent(20))
            turn(s, "预算改成150元")
        assert s.private_memory.get_meta("legacy_facts_migration_version")
    stable(tmp_path, lambda s: verify(s, "室友喜欢什么，预算多少？", present=("橘猫", "150"), absent=("200",)))


def test_ambiguous_preledger_allergy_is_pending_not_searchable(tmp_path):
    raw = "预算200元，我对花生和牛奶过敏"
    old_db(tmp_path, [old("pref:allergy:花生", "用户对花生过敏", "superseded"), old("pref:budget", raw)])

    def check(s):
        verify(s, "预算多少，我对什么过敏？", present=("200", "牛奶"), absent=("花生",))
        rows = s.private_memory.list_recent(30, active_only=False)
        assert any(r["status"] == "pending_confirm" and "花生" in r["content"] for r in rows)
        assert any(r["content"] == raw and r["status"] != "active" for r in rows)

    stable(tmp_path, check)


@pytest.mark.parametrize("joiner", ["而且", "并且", "但是", "可是", "所以", "因此", "另外", "同时", "顺便", ""])
@pytest.mark.parametrize("budget_first", [False, True])
def test_compound_tea_budget_in_both_orders(tmp_path, joiner, budget_first):
    bits = ["我喜欢红茶", "预算150元"]
    old_db(tmp_path, [old("", joiner.join(bits[::-1] if budget_first else bits))])
    stable(tmp_path, lambda s: verify(s, "我喜欢什么茶，预算多少？", present=("我喜欢红茶", "预算150元")))
    with opened(tmp_path) as s:
        turn(s, "预算改成260元")
    stable(tmp_path, lambda s: verify(s, "我喜欢什么茶，预算多少？", present=("我喜欢红茶", "260"), absent=("150",)))


def test_modern_shared_gift_preference_keeps_ids_and_ledger(tmp_path):
    with opened(tmp_path) as s:
        turn(s, "室友喜欢猫猫杯")
        d = s.private_memory
        initial = [(r["id"], r["slot_key"]) for r in d.list_recent(20)]
        ledger = table(d._conn, "slot_events")

    def check(s):
        verify(s, "室友喜欢什么礼物？", present=("猫猫杯",))
        assert [(r["id"], r["slot_key"]) for r in s.private_memory.list_recent(20)] == initial
        assert table(s.private_memory._conn, "slot_events") == ledger

    stable(tmp_path, check)


@pytest.mark.parametrize("duplicate", [False, True])
def test_fts_equal_size_with_wrong_or_duplicate_ids(tmp_path, duplicate):
    with opened(tmp_path) as s:
        turn(s, "我喜欢红茶，而且预算150元")
        c = s.private_memory._conn
        with c:
            c.execute("UPDATE memories_fts_v2 SET fact_id=? WHERE fact_id=1", (2 if duplicate else 999,))
        assert c.execute("SELECT count(*) FROM memories_fts_v2").fetchone()[0] == 2

    def check(s):
        verify(s, "我喜欢什么茶，预算多少？", present=("红茶", "150"))
        c = s.private_memory._conn
        assert sorted(r[0] for r in c.execute("SELECT fact_id FROM memories_fts_v2")) == [1, 2]

    stable(tmp_path, check)


@pytest.mark.parametrize("visual_first", [False, True])
def test_slot_collisions_are_source_scoped_for_migration_and_live_writes(tmp_path, visual_first):
    vis = old("pref:budget", "视觉标记蓝莓预算", "active", "visual_observation")
    raw = old("", "我喜欢红茶，预算150元")
    old_db(tmp_path, [vis, raw] if visual_first else [raw, vis])
    with opened(tmp_path) as s:
        verify(s, "预算多少？", present=("蓝莓", "150"))
        turn(s, "预算改成260元")
        s.private_memory.supersede_slot("pref:budget", source_type="visual_observation", event_id="withdraw")
    stable(tmp_path, lambda s: verify(s, "预算多少？", present=("260",), absent=("蓝莓", "150")))


def test_live_failed_second_slot_rolls_back_input_facts_index_and_events(tmp_path):
    with opened(tmp_path) as s:
        d = s.private_memory
        turn(s, "我对花生过敏")
        names = ("memories", "memories_fts_v2", "slot_events", "turns", "meta", "sqlite_sequence")
        with d._conn:
            d._conn.execute(
                """CREATE TRIGGER fail_budget BEFORE INSERT ON memories
                WHEN NEW.slot_key='pref:budget' BEGIN SELECT RAISE(ABORT,'injected failure'); END"""
            )
        before = {name: table(d._conn, name) for name in names}
        hist = list(s.private_history)
        with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
            turn(s, "我对花生不过敏了而且预算150元")
        assert not d._conn.in_transaction
        assert before == {name: table(d._conn, name) for name in names}
        assert s.private_history == hist
    stable(tmp_path, lambda s: verify(s, "我对什么过敏？", present=("用户对花生过敏",), absent=("150",)))


def test_migration_holds_writer_lock_and_rolls_back_at_final_marker(tmp_path):
    old_db(tmp_path, [old("", "室友喜欢橘猫，预算200元")], 1)
    d = DomainMemoryStore(tmp_path / "private.db")
    c = d._conn
    rival = sqlite3.connect(tmp_path / "private.db", timeout=0)
    names = ("memories", "memories_fts_v2", "slot_events", "meta", "sqlite_sequence")
    calls = []

    def extractor(*args, **kw):
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            rival.execute("BEGIN IMMEDIATE")
        calls.append(1)
        return extract_private_fact_ops(*args, **kw)

    try:
        with c:
            c.execute("UPDATE memories_fts_v2 SET fact_id=999 WHERE fact_id=1")
            c.execute(
                """CREATE TRIGGER fail_version BEFORE INSERT ON meta
                WHEN NEW.key='legacy_facts_migration_version' BEGIN SELECT RAISE(ABORT,'marker failure'); END"""
            )
        before = {name: table(c, name) for name in names}
        with pytest.raises(sqlite3.IntegrityError, match="marker failure"):
            d.migrate_legacy_facts(extractor)
        assert calls and not c.in_transaction
        assert before == {name: table(c, name) for name in names}
        with c:
            c.execute("DROP TRIGGER fail_version")
    finally:
        rival.close()
        d.close()
    stable(tmp_path, lambda s: verify(s, "室友喜欢什么，预算多少？", present=("橘猫", "200")))


def test_upgrade_after_v1_already_resurrected_the_allergy(tmp_path):
    source = "我对花生过敏所以别送我花生糖当生日礼物"
    old_db(
        tmp_path,
        [
            old("pref:allergy:花生", "用户对花生过敏", "superseded", event="live1"),
            old("pref:gift", source, "superseded", event="live1"),
            old("pref:allergy:花生", "用户对花生过敏", event="mig-live1-2"),
            old("pref:gift", source, event="mig-live1-2"),
        ],
        4,
    )
    with sqlite3.connect(tmp_path / "private.db") as c:
        c.execute("UPDATE memories SET fact_key=slot_key || ':' || event_id || ':0' WHERE id IN (3,4)")
    c.close()

    def check(s):
        verify(s, "我对花生还过敏吗？", present=("花生糖",), absent=("我对花生过敏", "用户对花生过敏"))
        assert any(
            r["slot_key"] == "pref:allergy:花生" and r["status"] == "pending_confirm"
            for r in s.private_memory.list_recent(60, active_only=False)
        )

    stable(tmp_path, check)


def test_stale_summary_cannot_reassert_a_pending_or_revoked_fact(tmp_path):
    old_db(
        tmp_path, [old("pref:allergy:花生", "用户对花生过敏", "superseded"), old("pref:budget", "我对花生和牛奶过敏，预算200元")]
    )
    with opened(tmp_path) as s:
        s.private_memory.save_summary("【已确认事实】用户对花生过敏。预算200元。\n【进行中事项】正在挑书。", 3)
        turn(s, "预算改成150元")

    def check(s):
        verify(s, "我有什么过敏，预算多少？", present=("牛奶", "150"), absent=("用户对花生过敏", "200"))
        assert "正在挑书" in s.build_chat_messages("预算多少？")[0]["content"]
        assert "用户对花生过敏" not in s.build_observation_reply_messages("书", "一本书")[0]["content"]

    stable(tmp_path, check)


@pytest.mark.parametrize("revoked_last", [True, False])
def test_raw_import_arrival_relative_to_real_standalone_revocation(tmp_path, revoked_last):
    d = DomainMemoryStore(tmp_path / "private.db")

    def add():
        d.add_fact("raw", "预算200元，我对花生和牛奶过敏", "private_chat", "raw", slot_key="pref:budget")

    def revoke():
        d.supersede_slot("pref:allergy:花生", ("花生",), event_id="correct")

    try:
        if revoked_last:
            add()
            revoke()
        else:
            assert d.count() == 0
            revoke()
            add()
    finally:
        d.close()
    stable(
        tmp_path,
        lambda s: verify(
            s,
            "我对什么过敏？",
            present=("牛奶",) if revoked_last else ("牛奶", "花生"),
            absent=("花生",) if revoked_last else (),
        ),
    )


def test_budget_and_allergy_spans_do_not_leak_to_gift_or_preference(tmp_path):
    with opened(tmp_path) as s:
        turn(s, "我对花生过敏预算200元买生日礼物")
        turn(s, "我喜欢红茶预算160元")
        turn(s, "我对花生不过敏了")
        turn(s, "预算150元")
    stable(
        tmp_path,
        lambda s: verify(s, "我喜欢什么、送什么礼物、预算多少？", present=("红茶", "生日礼物", "150"), absent=("过敏", "160", "200")),
    )


def test_old_active_identical_modern_siblings_are_not_reinserted(tmp_path):
    old_db(
        tmp_path,
        [old("pref:roommate_like:猫猫杯", "室友喜欢猫猫杯", event="same"), old("pref:gift", "室友喜欢猫猫杯", event="same")],
    )

    def check(s):
        verify(s, "室友喜欢什么礼物？", present=("猫猫杯",))
        assert {r["id"] for r in s.private_memory.list_recent(30)} == {1, 2}

    stable(tmp_path, check)


def test_shared_old_event_with_different_budget_values_uses_last_clause(tmp_path):
    old_db(tmp_path, [old("pref:budget", "预算200元", event="e"), old("", "室友喜欢橘猫，预算150元", event="e")])
    stable(tmp_path, lambda s: verify(s, "室友喜欢什么，预算多少？", present=("橘猫", "150"), absent=("200",)))


def test_filter_keeps_independent_history_with_same_item_and_current_budget(tmp_path):
    with opened(tmp_path) as s:
        turn(s, "我对花生过敏")
        turn(s, "我对花生不过敏了，而且预算150元")
        s.private_memory.save_summary("室友喜欢花生糖。用户对花生过敏。旅行预算150元。", 3)
        system = s.build_chat_messages("之前有什么计划？")[0]["content"]
        assert "室友喜欢花生糖" in system and "旅行预算150元" in system
        assert "用户对花生过敏" not in system


def test_mixed_checkpoint_never_shadows_newer_ledger_event(tmp_path):
    # A late import of an unsequenced old row must not claim to be a new user assertion.
    with opened(tmp_path) as s:
        turn(s, "我对花生不过敏了")
        turn(s, "预算150元")
        c = s.private_memory._conn
        with c:
            c.execute(
                """INSERT INTO memories(fact_key,content,source_type,event_id,created_at,slot_key)
               VALUES ('legacy','我对花生和牛奶过敏，预算200元','private_chat','older',1,'')"""
            )
    stable(tmp_path, lambda s: verify(s, "我对什么过敏，预算多少？", present=("牛奶", "150"), absent=("花生", "200")))


@pytest.mark.parametrize("last_positive", [False, True])
def test_one_old_utterance_retains_clause_order_across_restart(tmp_path, last_positive):
    positive, negative = "我对花生和牛奶过敏", "我对花生不过敏了"
    sentence = "，".join((positive, negative, positive) if last_positive else (negative, positive, negative))
    old_db(tmp_path, [old("", sentence)])
    stable(
        tmp_path,
        lambda s: verify(
            s,
            "我对什么过敏？",
            present=("牛奶", "花生") if last_positive else ("牛奶",),
            absent=() if last_positive else ("花生",),
        ),
    )


def test_public_input_and_fact_roll_back_together_without_private_changes(tmp_path):
    with opened(tmp_path) as s:
        turn(s, "我喜欢红茶")
        s.cut_to_public(last_full_segment_id=0, local_cut_ms=1)
        pub = s.public_memory._conn
        before = (table(pub, "turns"), table(s.private_memory._conn, "slot_events"), s.turn_id)
        with pub:
            pub.execute(
                """CREATE TRIGGER fail_public BEFORE INSERT ON memories
                BEGIN SELECT RAISE(ABORT,'fail public fact'); END"""
            )
        with pytest.raises(sqlite3.IntegrityError, match="fail public fact"):
            turn(s, "今天的公开课表变了")
        assert before == (table(pub, "turns"), table(s.private_memory._conn, "slot_events"), s.turn_id)
        assert not pub.in_transaction


def test_unknown_old_status_is_not_an_affirmative_event(tmp_path):
    raw = "我对花生和牛奶过敏，预算200元"
    old_db(tmp_path, [old("pref:budget", raw, "archived")])

    def check(s):
        verify(s, "我有什么过敏，预算多少？", absent=("花生", "牛奶", "200"))
        assert any(
            r["content"] == raw and r["status"] == "archived"
            for r in s.private_memory.list_recent(30, active_only=False)
        )

    stable(tmp_path, check)


def _write_v3_preference_history(path, rows):
    # Use the empty SQLite schema only. The extractor must never decide what v3 originally wrote.
    store = DomainMemoryStore(path / "private.db")
    try:
        with store._conn as db:
            for seq, (slot, text) in enumerate(rows, 1):
                event_id = f"ev-v3-{seq}"
                prefix = "pref:roommate" if slot == "pref:roommate_like" else slot
                db.execute("""
                    INSERT INTO memories(id,fact_key,content,source_type,event_id,created_at,slot_key,extractor_version)
                    VALUES(?,?,?,'private_chat',?,?,?,3)
                """, (seq, f"{prefix}:{event_id}:0", text, event_id, seq, slot))
            db.execute("""
                INSERT INTO slot_events(seq,source_type,slot_key,action,event_id,fact_id,created_at)
                SELECT id,source_type,slot_key,'add',event_id,id,created_at FROM memories ORDER BY id
            """)
            db.execute("UPDATE memories SET event_seq=id")
            db.execute("""
                INSERT INTO turns(role,text,turn_id,status,created_at)
                SELECT 'user',content,id,'user_input',created_at FROM memories ORDER BY id
            """)
            db.executemany("INSERT INTO meta(key,value,updated_at) VALUES(?,?,1)", [
                ("legacy_facts_migration_version", "3"), ("legacy_facts_migrated_max_id", str(len(rows))),
            ])
            store._ensure_fts_synced()
        store.save_summary("。".join(text.replace("我", "用户") for _, text in rows), len(rows))
    finally:
        store.close()


def _check_migrated_preferences(path, expected, stale):
    failures = []

    def check(s):
        d = s.private_memory
        rows = d.list_recent(80)
        question = "香菜和薄荷呢？"
        payload = "\n".join(m["content"] for m in s.build_chat_messages(question))
        checks = {
            "active facts": (sorted(r["content"] for r in rows), sorted(expected)),
            "remaining generic slots": (
                {r["slot_key"] for r in rows} & {"pref:user_like", "pref:roommate_like"}, set()),
            "FTS IDs": (
                [r[0] for r in d._conn.execute("SELECT fact_id FROM memories_fts_v2 ORDER BY fact_id")],
                sorted(r["id"] for r in rows)),
            "search": (sorted(h.content for h in d.search(question, limit=80)), sorted(expected)),
            "prompt leaked": ([claim for claim in stale if claim in payload], []),
            "prompt missing": ([claim for claim in expected if claim not in payload], []),
        }
        failures.append({name: pair for name, pair in checks.items() if pair[0] != pair[1]})

    stable(path, check)  # Also checks that two further opens leave the facts, FTS and ledger unchanged.
    assert not any(failures), failures


@pytest.mark.parametrize("version", ["preledger", "v3"])
@pytest.mark.parametrize("who,other,family,other_family", [
    ("我", "室友", "user_like", "roommate_like"), ("室友", "我", "roommate_like", "user_like"),
], ids=["self", "roommate"])
@pytest.mark.parametrize("dislike_last", [False, True], ids=["newer-like", "newer-dislike"])
def test_old_generic_dislike_and_item_like_follow_original_order(tmp_path, version, who, other, family,
                                                               other_family, dislike_last):
    dislike = (f"pref:{family}", f"{who}讨厌香菜")
    like = (f"pref:{family}:香菜", f"{who}喜欢香菜")
    neighbors = [(f"pref:{other_family}:香菜", f"{other}喜欢香菜"), (f"pref:{family}:薄荷", f"{who}喜欢薄荷")]
    older, newer = (like, dislike) if dislike_last else (dislike, like)
    rows = [older, *neighbors, newer]
    if version == "v3":
        _write_v3_preference_history(tmp_path, rows)
    else:
        old_db(tmp_path, [old(slot, text) for slot, text in rows])
    _check_migrated_preferences(tmp_path, [text for _, text in [*neighbors, newer]],
                                {older[1], older[1].replace("我", "用户")})


@pytest.mark.parametrize("new_event,keep_like", [("我喜欢香菜", True), ("我不再讨厌香菜了", False)],
                         ids=["live-like", "live-withdrawal"])
def test_late_old_generic_dislike_cannot_override_a_newer_live_event(tmp_path, new_event, keep_like):
    neighbors = ("室友喜欢香菜", "我喜欢薄荷")
    with opened(tmp_path) as s:
        for utterance in neighbors:
            turn(s, utterance)
        s.private_memory.save_summary("用户讨厌香菜。室友喜欢香菜。", 2)
        turn(s, new_event)
        # A delayed import has a larger physical ID but no ledger sequence from the original turn.
        with s.private_memory._conn as db:
            db.execute("""
                INSERT INTO memories(fact_key,content,source_type,event_id,created_at,slot_key,extractor_version)
                VALUES('old-dislike','我讨厌香菜','private_chat','old-unsequenced',1,'pref:user_like',0)
            """)
    expected = (*neighbors, "我喜欢香菜") if keep_like else neighbors
    _check_migrated_preferences(tmp_path, expected, ("我讨厌香菜", "用户讨厌香菜"))


@pytest.mark.parametrize("who,family", [("我", "user_like"), ("室友", "roommate_like")])
def test_live_dislike_replaces_a_like_in_a_v3_generic_slot(tmp_path, who, family):
    like, dislike = f"{who}喜欢香菜", f"{who}讨厌香菜"
    _write_v3_preference_history(tmp_path, [(f"pref:{family}", like)])
    with opened(tmp_path) as s:
        turn(s, dislike)
    _check_migrated_preferences(tmp_path, [dislike], {like, like.replace("我", "用户")})
