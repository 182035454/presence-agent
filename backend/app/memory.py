from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Iterator
from uuid import uuid4

from .facts import (
    BUDGET_OWNER_NAME_SLOTS, RecallRules, budget_values, extract_private_fact_ops, fact_value, filter_recalled_claims,
    historical_fact_claims, opposite_preference_slot, recall_fragments, same_value, topic_query_slots,
)
from .legacy_facts import FACT_VERSION, PRIVATE, Origin, migrate_private_rows


ENTITY_ALIASES: dict[str, list[str]] = {
    "杯": ["杯", "杯子", "猫猫杯", "马克杯", "水杯"],
    "杯子": ["杯", "杯子", "猫猫杯", "马克杯", "水杯"],
    "猫猫杯": ["猫猫杯", "杯子", "猫", "生日杯"],
    "马克杯": ["马克杯", "杯子", "杯"],
    "书": ["书", "书本", "课本", "笔记"],
    "室友": ["室友", "舍友", "生日"],
    "舍友": ["舍友", "室友"],
    "预算": ["预算", "价格", "价位", "块钱", "元"],
    "价格": ["价格", "预算", "价位"],
    "礼物": ["礼物", "生日", "惊喜", "送给"],
    "过敏": ["过敏", "忌口", "不能吃"],
    "忌口": ["忌口", "过敏", "不能吃"],
    "猫": ["猫", "猫咪", "小猫", "猫猫杯"],
    "狗": ["狗", "小狗", "狗狗"],
    "虾": ["虾", "海鲜", "大虾"],
}

STOP_BIGRAMS = {
    "什么", "怎么", "一下", "我们", "你们", "他们", "这个", "那个", "可以",
    "是不是", "有没有", "今天", "刚才", "现在", "觉得", "记得", "知道", "之前",
    "说过", "告诉", "问你", "帮我", "请问", "还是", "就是", "已经", "如果",
}

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RUN = re.compile(r"[a-z0-9_+#]+")
_SINGLE_CJK_STOP = frozenset("的我你他她它是在有了不这那也就都和与及吗呢吧啊呀哦嗯么把被给对让为以到从很挺蛮太更最还再")
MAX_QUERY_TERMS = 24
VISUAL = "visual_observation"


def _recall_surfaces(source: str, content: str) -> set[str]:
    surfaces = recall_fragments(content)
    if source == VISUAL and content.startswith("用户展示了"):
        _, sep, description = content.partition("：")
        if sep and description.strip():
            surfaces.update(recall_fragments(description))
    return surfaces


def tokenize_text(text: str, *, expand_aliases: bool = False) -> list[str]:
    """Tokenize Chinese (2-gram + short spans) and English/number words for FTS5."""
    lowered = text.lower()
    tokens: list[str] = []

    if expand_aliases:
        for key, aliases in ENTITY_ALIASES.items():
            if key in lowered:
                for alias in aliases:
                    tokens.append(alias.lower())
                    if len(alias) >= 2:
                        for i in range(len(alias) - 1):
                            tokens.append(alias[i : i + 2].lower())

    for word in _ALNUM_RUN.findall(lowered):
        if len(word) >= 2:
            tokens.append(word)

    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            if run in ENTITY_ALIASES or run not in _SINGLE_CJK_STOP:
                tokens.append(run)
        elif len(run) == 2:
            if run not in STOP_BIGRAMS:
                tokens.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in STOP_BIGRAMS:
                    tokens.append(bg)
            if len(run) <= 4:
                tokens.append(run)

    return list(dict.fromkeys(tokens))


@dataclass(frozen=True)
class MemoryItem:
    id: int
    fact_key: str
    content: str
    source_type: str
    event_id: str
    created_at: float
    slot_key: str = ""
    status: str = "active"
    score: float = 0.0


@dataclass(frozen=True)
class StoredTurn:
    id: int
    role: str
    text: str
    turn_id: int
    status: str
    created_at: float


class DomainMemoryStore:
    """Single-domain SQLite store. Private and public use two separate files."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._rules_revision: tuple[int, int] | None = None
        self._rules: RecallRules | None = None
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    slot_key TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    UNIQUE(source_type, event_id, fact_key)
                );

                CREATE TABLE IF NOT EXISTS slot_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT NOT NULL, slot_key TEXT NOT NULL,
                    action TEXT NOT NULL CHECK(action IN ('add','revoke')),
                    event_id TEXT NOT NULL, fact_id INTEGER, created_at REAL NOT NULL,
                    origin_seq INTEGER, origin_id INTEGER, origin_op INTEGER
                );
                CREATE INDEX IF NOT EXISTS slot_events_source_slot ON slot_events(source_type,slot_key,seq);
                CREATE INDEX IF NOT EXISTS private_revoke_event ON slot_events(event_id)
                    WHERE source_type='private_chat' AND action='revoke';
                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    summary_text TEXT NOT NULL,
                    covered_turns INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    turn_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute("BEGIN IMMEDIATE")
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(memories)").fetchall()}
            if "slot_key" not in cols:
                self._conn.execute("ALTER TABLE memories ADD COLUMN slot_key TEXT NOT NULL DEFAULT ''")
            if "status" not in cols:
                self._conn.execute("ALTER TABLE memories ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")

            if "event_seq" not in cols:
                self._conn.execute("ALTER TABLE memories ADD COLUMN event_seq INTEGER REFERENCES slot_events(seq)")
            if "extractor_version" not in cols:
                self._conn.execute("ALTER TABLE memories ADD COLUMN extractor_version INTEGER NOT NULL DEFAULT 0")
            self._conn.execute("CREATE INDEX IF NOT EXISTS facts_source_version ON memories(source_type,extractor_version,id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS facts_source_slot ON memories(source_type,slot_key,status)")

            # Standalone FTS5 index storing pre-tokenized CJK 2-grams + English words
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_v2 USING fts5(
                    fact_id UNINDEXED,
                    tokens,
                    fact_key,
                    tokenize='unicode61'
                )
                """
            )
            self._ensure_fts_synced()

    def _ensure_fts_synced(self) -> None:
        # fact_id is an UNINDEXED FTS5 column. Cardinality alone cannot detect stale or duplicate IDs.
        mismatch = self._conn.execute("""
            SELECT EXISTS(SELECT id FROM memories WHERE status='active'
                          EXCEPT SELECT fact_id FROM memories_fts_v2)
                OR EXISTS(SELECT fact_id FROM memories_fts_v2
                          EXCEPT SELECT id FROM memories WHERE status='active')
                OR EXISTS(SELECT 1 FROM memories_fts_v2 GROUP BY fact_id HAVING COUNT(*) > 1)
        """).fetchone()[0]
        if mismatch:
            self._conn.execute("DELETE FROM memories_fts_v2")
            for r in self._conn.execute("SELECT id,content,fact_key FROM memories WHERE status='active'"):
                self._index_fact(r["id"], r["content"], r["fact_key"])

    def _index_fact(self, row_id: int, content: str, fact_key: str) -> None:
        tokens = " ".join(tokenize_text(f"{content} {fact_key}", expand_aliases=True))
        self._conn.execute("INSERT INTO memories_fts_v2(fact_id,tokens,fact_key) VALUES (?,?,?)",
                           (row_id, tokens, fact_key))

    def _event(self, source: str, slot: str, action: str, event_id: str, fact_id: int | None,
               created_at: float, origin: Origin | None = None) -> int:
        seq = self._conn.execute("""
            INSERT INTO slot_events(source_type,slot_key,action,event_id,fact_id,created_at,
                                    origin_seq,origin_id,origin_op) VALUES (?,?,?,?,?,?,?,?,?)
        """, (source, slot, action, event_id, fact_id, created_at,
              *(origin if origin is not None else (None, None, None)))).lastrowid
        return int(seq)

    def _retire_slot(self, source: str, slot: str, except_id: int = -1) -> int:
        where = "source_type=? AND slot_key=? AND status='active' AND id<>?"
        args = (source, slot, except_id)
        self._conn.execute(f"DELETE FROM memories_fts_v2 WHERE fact_id IN (SELECT id FROM memories WHERE {where})",
                           args)
        return self._conn.execute(f"UPDATE memories SET status='superseded' WHERE {where}", args).rowcount

    def _add_fact_in_tx(self, fact_key: str, content: str, source: str, event_id: str, slot: str,
                        created_at: float, version: int, origin: Origin | None = None) -> int | None:
        content = content.strip()
        if not content:
            return None
        cur = self._conn.execute("""
            INSERT INTO memories(fact_key,content,source_type,event_id,created_at,slot_key,extractor_version)
            VALUES(?,?,?,?,?,?,?) ON CONFLICT(source_type,event_id,fact_key) DO NOTHING
        """, (fact_key, content, source, event_id, created_at, slot, version))
        if not cur.rowcount:
            return None
        row_id = int(cur.lastrowid)
        if slot:
            self._retire_slot(source, slot, except_id=row_id)
        seq = self._event(source, slot, "add", event_id, row_id, created_at, origin)
        self._conn.execute("UPDATE memories SET event_seq=? WHERE source_type=? AND id=?", (seq, source, row_id))
        self._index_fact(row_id, content, fact_key)
        return row_id

    def _supersede_slot_in_tx(self, source: str, slot: str, event_id: str, created_at: float,
                              origin: Origin | None = None) -> int:
        if not slot:
            raise ValueError("A revocation requires a named slot")
        self._event(source, slot, "revoke", event_id, None, created_at, origin)
        return self._retire_slot(source, slot)

    def _withdraw_in_tx(self, source: str, slot: str, row: sqlite3.Row | None, event_id: str,
                        now: float, origin: Origin | None = None) -> None:
        if slot:
            self._supersede_slot_in_tx(source, slot, event_id, now, origin)
        else:
            # Empty slots are independent facts. The ledger fact_id identifies this one row.
            if row is None:
                raise ValueError("A slotless withdrawal requires an existing fact")
            self._event(source, "", "revoke", event_id, row["id"], now, origin)
            self._conn.execute("UPDATE memories SET status='superseded' WHERE id=?", (row["id"],))
            self._conn.execute("DELETE FROM memories_fts_v2 WHERE fact_id=?", (row["id"],))

    def _private_forget_target(self, op: tuple) -> tuple[str, sqlite3.Row | None] | None:
        if op[0] == "forget_value":
            row = self._conn.execute(
                "SELECT * FROM memories WHERE source_type=? AND slot_key=? AND status='active'", (PRIVATE, op[1])
            ).fetchone()
            # An empty named slot may still have a claim in a summary or a late legacy import.
            if row is None or same_value(op[1], op[2], row["content"]):
                return op[1], row
            return None
        matches = self._forget_entity_matches(op[1])
        first = next(matches, None)
        if first is not None and next(matches, None) is None:
            return first["slot_key"], first
        return None

    def _forget_entity_matches(self, entity: str) -> Iterator[sqlite3.Row]:
        rows = self._conn.execute("SELECT * FROM memories WHERE source_type=? AND status='active'", (PRIVATE,))
        return (r for r in rows if entity in (r["content"], fact_value(r["slot_key"], r["content"])))

    def has_structured_forget_entity(self, entity: str) -> bool:
        return any(r["slot_key"] for r in self._forget_entity_matches(entity))

    def has_private_revoke(self, event_id: str) -> bool:
        return self._conn.execute("""
            SELECT 1 FROM slot_events WHERE source_type='private_chat'
            AND action='revoke' AND event_id=? LIMIT 1
        """, (event_id,)).fetchone() is not None

    def forget_target_exists(self, op: tuple) -> bool:
        """Require a matching assertion in an active slot, summary, or stored turn."""
        kind = op[0]
        value = None
        if kind == "supersede":
            slot = op[1]
            if self._conn.execute(
                "SELECT 1 FROM memories WHERE source_type=? AND slot_key=? AND status='active' LIMIT 1",
                (PRIVATE, slot),
            ).fetchone() is not None:
                return True
        else:
            target = self._private_forget_target(op)
            if target is None:
                return False
            slot, row = target
            if row is not None:
                return True
            value = op[2]
        owner_names = self.budget_owner_names()

        def matches(text: str) -> bool:
            return any(
                slot == claim_slot and (value is None or same_value(slot, value, claim))
                for claim_slot, claim in historical_fact_claims(text, owner_names)
            )

        summary_text, _ = self.latest_summary()
        if matches(summary_text):
            return True
        for row in self._conn.execute("SELECT text FROM turns"):
            if matches(row[0]):
                return True
        return False

    def list_private_memories(self) -> list[dict[str, str]]:
        """Wire keys are opaque and source-qualified, including independent slotless observations."""
        rules = self._recall_rules()
        rows = self._conn.execute("""
            SELECT id,slot_key,content,source_type FROM memories
            WHERE status='active' AND source_type IN (?,?) ORDER BY created_at DESC,id DESC
        """, (PRIVATE, VISUAL))
        items = []
        for row in rows:
            key = "slot:" + row["slot_key"] if row["slot_key"] else f"row:{row['id']}"
            content = filter_recalled_claims(row["content"], rules) if row["source_type"] == PRIVATE else row["content"]
            if content:
                items.append({"slot_key": f"{row['source_type']}:{key}", "content": content})
        return items

    def delete_private_memory(self, slot_key: str, *, event_id: str | None = None) -> bool:
        """Withdraw one listed private-chat or visual key atomically. Unknown keys are harmless."""
        if not isinstance(slot_key, str):
            return False
        source, _, tail = slot_key.partition(":")
        kind, _, target = tail.partition(":")
        if source not in (PRIVATE, VISUAL) or not target:
            return False
        if kind == "slot":
            where, value = "slot_key=?", target
        elif kind == "row" and re.fullmatch(r"[1-9][0-9]{0,18}", target) and int(target) < 2**63:
            where, value = "slot_key='' AND id=?", int(target)
        else:
            return False
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(f"""
                SELECT * FROM memories WHERE source_type=? AND status='active' AND {where}
            """, (source, value)).fetchone()
            if row is None:
                return False
            self._withdraw_in_tx(source, row["slot_key"], row, event_id or uuid4().hex, time.time())
            return True

    def add_fact(self, fact_key: str, content: str, source_type: str, event_id: str,
                 slot_key: str = "", legacy_match_terms: tuple[str, ...] = ()) -> bool:
        """Raw imports have a known arrival sequence but have not passed the private extractor."""
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            return self._add_fact_in_tx(fact_key, content, source_type, event_id, slot_key, time.time(),
                                        0 if source_type == PRIVATE else FACT_VERSION) is not None

    def supersede_slot(self, slot_key: str, legacy_match_terms: tuple[str, ...] = (), *,
                       source_type: str = PRIVATE, event_id: str | None = None) -> int:
        # Normalize old private rows first. Substring matching used to retire unrelated clauses.
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            if source_type == PRIVATE:
                self._normalize_new_imports()
            return self._supersede_slot_in_tx(source_type, slot_key, event_id or uuid4().hex, time.time())

    def _normalize_new_imports(self) -> None:
        if self._conn.execute(
            "SELECT 1 FROM memories WHERE source_type=? AND extractor_version<? LIMIT 1",
            (PRIVATE, FACT_VERSION),
        ).fetchone():
            self._migrate_in_tx(extract_private_fact_ops)

    def apply_fact_ops(self, ops: list[tuple], event_id: str, *, source_type: str = PRIVATE,
                       user_turn: tuple[int, str] | None = None) -> int | None:
        """Commit the domain input and all its ordered fact operations together."""
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            if source_type == PRIVATE:
                self._normalize_new_imports()
            now = time.time()
            turn_row = None
            if user_turn is not None:
                turn_id, text = user_turn
                turn_row = int(self._conn.execute("""
                    INSERT INTO turns(role,text,turn_id,status,created_at) VALUES ('user',?,?,'user_input',?)
                """, (text, turn_id, now)).lastrowid)
            for op in ops:
                if op[0] == "supersede":
                    self._supersede_slot_in_tx(source_type, op[1], event_id, now)
                elif op[0] in ("forget_entity", "forget_value") and source_type == PRIVATE:
                    target = self._private_forget_target(op)
                    if target is not None:
                        self._withdraw_in_tx(PRIVATE, *target, event_id, now)
                elif op[0] == "add":
                    self._add_fact_in_tx(op[1], op[2], source_type, event_id, op[3], now, FACT_VERSION)
                else:
                    raise ValueError("Unknown fact operation")
            return turn_row

    def migrate_legacy_facts(self, extractor) -> int:
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            return self._migrate_in_tx(extractor)

    def _migrate_in_tx(self, extractor) -> int:
        version_key = "legacy_facts_migration_version"
        installed = int(self.get_meta(version_key) or "0")
        if installed > FACT_VERSION:
            raise ValueError("Private facts were migrated by a newer application")
        # Versioned rows are indexed. The old max-id marker cannot prove which extractor visited a row.
        migrated = migrate_private_rows(self, extractor)
        self._ensure_fts_synced()
        high = self._conn.execute("SELECT coalesce(max(id),0) FROM memories WHERE source_type=?", (PRIVATE,)).fetchone()[0]
        for key, value in (("legacy_facts_migrated_max_id", high), (version_key, FACT_VERSION)):
            if self.get_meta(key) != str(value):
                self._conn.execute("""
                    INSERT INTO meta(key,value,updated_at) VALUES(?,?,?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """, (key, str(value), time.time()))
        return migrated


    def budget_owner_names(self) -> tuple[str, ...]:
        # A previous name can still prefix a claim in an old private summary.
        rows = self._conn.execute("""
            SELECT DISTINCT slot_key,content FROM memories WHERE source_type=? AND slot_key IN
            (?,?,?,?)
        """, (PRIVATE, *BUDGET_OWNER_NAME_SLOTS))
        return tuple(sorted({name for slot, content in rows if (name := fact_value(slot, content))}, key=len, reverse=True))

    def _recall_rules(self) -> RecallRules:
        # total_changes sees writes on this connection, data_version sees other committed writers.
        revision = (self._conn.total_changes, self._conn.execute("PRAGMA data_version").fetchone()[0])
        if self._rules_revision == revision and self._rules is not None and not self._conn.in_transaction:
            return self._rules
        active = {}
        supported = set()
        for row in self._conn.execute("""
            SELECT source_type,slot_key,content FROM memories WHERE source_type IN (?,?) AND status='active'
        """, (PRIVATE, VISUAL)):
            supported.update(_recall_surfaces(row["source_type"], row["content"]))
            if row["source_type"] == PRIVATE and row["slot_key"]:
                active[row["slot_key"]] = row["content"]
        inactive = {r[0] for r in self._conn.execute("""
            SELECT slot_key FROM memories WHERE source_type=? AND status!='active'
            UNION SELECT slot_key FROM slot_events WHERE source_type=? AND action='revoke'
        """, (PRIVATE, PRIVATE))}
        # Older writers recorded the affirmation without a revoke for the opposite
        # polarity. Apply the same rule to old summary/history text after migration.
        for row in self._conn.execute(
            "SELECT DISTINCT slot_key FROM slot_events WHERE source_type=? AND action='add'", (PRIVATE,)
        ):
            opposite = opposite_preference_slot(row[0])
            if opposite:
                inactive.add(opposite)
        inactive -= active.keys() | {""}
        withdrawn = set()
        for r in self._conn.execute("""
            SELECT m.source_type,m.content FROM memories m
            WHERE m.status!='active' AND m.source_type IN (?,?) AND EXISTS (
                SELECT 1 FROM slot_events e WHERE e.source_type=m.source_type AND e.slot_key=m.slot_key
                  AND e.action='revoke' AND (m.slot_key!='' OR e.fact_id=m.id)
            )
        """, (PRIVATE, VISUAL)):
            withdrawn.update(_recall_surfaces(r["source_type"], r["content"]))
        retired_amounts = set()
        for row in self._conn.execute("""
            SELECT content FROM memories WHERE source_type=? AND status!='active'
              AND (slot_key='pref:budget' OR slot_key LIKE 'pref:budget:%')
        """, (PRIVATE,)):
            retired_amounts.update(amount for amount, _ in budget_values(row[0]))
        for slot, content in active.items():
            if slot == "pref:budget" or slot.startswith("pref:budget:"):
                retired_amounts.difference_update(amount for amount, _ in budget_values(content))
        rules = RecallRules(active, inactive, withdrawn - supported, retired_amounts, self.budget_owner_names())
        if not self._conn.in_transaction:
            self._rules_revision, self._rules = revision, rules
        return rules

    def private_recall_text(self, text: str) -> str:
        return filter_recalled_claims(text, self._recall_rules()) if text else text

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        exclude_event_ids: set[str] | None = None,
        restrict_to_topic_slots: bool = True,
    ) -> list[MemoryItem]:
        """Search active facts via FTS5 BM25 + recency decay. Returns [] when nothing matches."""
        terms = tokenize_text(query, expand_aliases=True)[:MAX_QUERY_TERMS]
        if not terms:
            return []

        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in terms if t.strip())
        if not fts_query:
            return []

        fetch_limit = max(limit * 4, 20)
        owner_names = self.budget_owner_names()
        slots = sorted(topic_query_slots(query, owner_names)) if restrict_to_topic_slots else []
        strict_topic_scope = False
        if slots:
            # Restrict SQL strictly only when the whole query is focused on those topic slots.
            # Compound questions ("租房预算多少？还有我对什么过敏？") keep general recall open and boost topic slots.
            sub_clauses = [c.strip() for c in re.split(r"[，,。！？!?\n；;]+|(?:还有|另外|顺便)", query) if c.strip()]
            has_unscoped_clause = any(
                not topic_query_slots(c, owner_names)
                and len(re.sub(r"^(?:请问|那|还有|另外|顺便|我|你|的|呢|吗)+", "", c).strip()) >= 2
                for c in sub_clauses
            )
            strict_topic_scope = not has_unscoped_clause
        scope = ""
        params: list = [fts_query]
        if strict_topic_scope and slots:
            marks = ",".join("?" for _ in slots)
            scope = f"AND (m.source_type='public_chat' OR (m.source_type=? AND m.slot_key IN ({marks})))"
            params.extend((PRIVATE, *slots))
        rows = self._conn.execute(
            f"""
            SELECT m.id, m.fact_key, m.content, m.source_type, m.event_id,
                   m.created_at, m.slot_key, m.status,
                   bm25(memories_fts_v2) AS bm25_rank
            FROM memories_fts_v2
            JOIN memories AS m ON m.id = memories_fts_v2.fact_id
            WHERE memories_fts_v2 MATCH ?
              AND m.status = 'active'
              {scope}
            ORDER BY bm25_rank ASC, m.created_at DESC
            LIMIT ?
            """,
            (*params, fetch_limit),
        ).fetchall()

        if not rows:
            return []

        now = time.time()
        excluded = exclude_event_ids or set()
        slot_set = set(slots)
        scored: list[tuple[float, MemoryItem]] = []
        rules = None
        for r in rows:
            if r["event_id"] in excluded:
                continue
            content = r["content"]
            if r["source_type"] == PRIVATE:
                if rules is None:
                    rules = self._recall_rules()
                content = filter_recalled_claims(content, rules)
            if not content:
                continue
            # SQLite FTS5 bm25() returns more negative values for stronger matches
            bm25_strength = max(0.0, -float(r["bm25_rank"]))
            age_hours = max(0.0, (now - float(r["created_at"])) / 3600.0)
            recency_bonus = 0.35 * math.exp(-age_hours / 72.0)
            visual_bonus = 0.15 if r["source_type"] == "visual_observation" else 0.0
            slot_bonus = 1.2 if (slot_set and r["slot_key"] in slot_set) else 0.0
            final_score = bm25_strength + recency_bonus + visual_bonus + slot_bonus
            scored.append(
                (
                    final_score,
                    MemoryItem(
                        id=r["id"],
                        fact_key=r["fact_key"],
                        content=content,
                        source_type=r["source_type"],
                        event_id=r["event_id"],
                        created_at=r["created_at"],
                        slot_key=r["slot_key"],
                        status=r["status"],
                        score=round(final_score, 4),
                    ),
                )
            )

        scored.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
        return [item for _, item in scored[:limit]]

    def save_summary(self, summary_text: str, covered_turns: int) -> bool:
        clean = summary_text.strip()
        if not clean:
            return False
        with self._conn:
            self._conn.execute(
                "INSERT INTO summaries(summary_text, covered_turns, updated_at) VALUES (?, ?, ?)",
                (clean, covered_turns, time.time()),
            )
        return True

    def commit_summary_and_prune(
        self, summary_text: str, covered_turns: int, max_turn_row_id: int
    ) -> bool:
        """Atomically persist summary and delete ONLY the turns covered by this summary (id <= max_turn_row_id)."""
        clean = summary_text.strip()
        if not clean or max_turn_row_id <= 0:
            return False
        with self._conn:
            self._conn.execute(
                "INSERT INTO summaries(summary_text, covered_turns, updated_at) VALUES (?, ?, ?)",
                (clean, covered_turns, time.time()),
            )
            self._conn.execute(
                "DELETE FROM turns WHERE id <= ?",
                (max_turn_row_id,),
            )
        return True

    def latest_summary(self) -> tuple[str, int]:
        row = self._conn.execute(
            "SELECT summary_text, covered_turns FROM summaries ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return ("", 0)
        return (row["summary_text"], int(row["covered_turns"]))

    def summary_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM summaries").fetchone()
        return int(row["c"]) if row else 0

    def has_assistant_turn(self, turn_id: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM turns WHERE role = 'assistant' AND turn_id = ? LIMIT 1",
            (turn_id,),
        ).fetchone()
        return row is not None

    def append_turn(self, role: str, text: str, turn_id: int, status: str) -> int:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO turns(role, text, turn_id, status, created_at) VALUES (?, ?, ?, ?, ?)",
                (role, text, turn_id, status, time.time()),
            )
            return int(cur.lastrowid)

    def upsert_assistant_turn(self, turn_id: int, text: str, status: str = "spoken") -> int:
        with self._conn:
            row = self._conn.execute(
                "SELECT id FROM turns WHERE role = 'assistant' AND turn_id = ? ORDER BY id DESC LIMIT 1",
                (turn_id,),
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE turns SET text = ?, status = ?, created_at = ? WHERE id = ?",
                    (text, status, time.time(), row["id"]),
                )
                return int(row["id"])
            cur = self._conn.execute(
                "INSERT INTO turns(role, text, turn_id, status, created_at) VALUES ('assistant', ?, ?, ?, ?)",
                (text, turn_id, status, time.time()),
            )
            return int(cur.lastrowid)

    def count_turns(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM turns WHERE status IN ('spoken', 'user_input')"
        ).fetchone()
        return int(row["c"]) if row else 0

    def get_summary_watermark_id(self, keep_recent: int = 4) -> int:
        """Return the highest turn row ID that should be summarized right now, leaving newest keep_recent untouched."""
        row = self._conn.execute(
            """
            SELECT id FROM turns
            WHERE status IN ('spoken', 'user_input')
            ORDER BY id DESC
            LIMIT 1 OFFSET ?
            """,
            (keep_recent,),
        ).fetchone()
        return int(row["id"]) if row else 0

    def load_oldest_turns_for_summary(
        self, keep_recent: int = 4, max_batch: int = 16, max_row_id: int | None = None
    ) -> list[StoredTurn]:
        """Load the oldest unsummarized turns from SQLite by real row ID up to max_row_id."""
        if max_row_id is not None:
            if max_row_id <= 0:
                return []
            rows = self._conn.execute(
                """
                SELECT id, role, text, turn_id, status, created_at
                FROM turns
                WHERE status IN ('spoken', 'user_input') AND id <= ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (max_row_id, max_batch),
            ).fetchall()
        else:
            total = self.count_turns()
            available = total - keep_recent
            if available <= 0:
                return []
            take = min(available, max_batch)
            rows = self._conn.execute(
                """
                SELECT id, role, text, turn_id, status, created_at
                FROM turns
                WHERE status IN ('spoken', 'user_input')
                ORDER BY id ASC
                LIMIT ?
                """,
                (take,),
            ).fetchall()
        return [
            StoredTurn(
                id=int(r["id"]),
                role=r["role"],
                text=r["text"],
                turn_id=int(r["turn_id"]),
                status=r["status"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def load_recent_turns(self, limit: int = 32) -> list[StoredTurn]:
        rows = self._conn.execute(
            """
            SELECT id, role, text, turn_id, status, created_at
            FROM turns
            WHERE status IN ('spoken', 'user_input')
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            StoredTurn(
                id=int(r["id"]),
                role=r["role"],
                text=r["text"],
                turn_id=int(r["turn_id"]),
                status=r["status"],
                created_at=float(r["created_at"]),
            )
            for r in reversed(rows)
        ]

    def delete_oldest_turns(self, count: int) -> None:
        if count <= 0:
            return
        with self._conn:
            self._conn.execute(
                """
                DELETE FROM turns
                WHERE id IN (SELECT id FROM turns ORDER BY id ASC LIMIT ?)
                """,
                (count,),
            )

    def clear_turns(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM turns")

    def set_meta(self, key: str, value: str | None) -> None:
        with self._conn:
            if value is None:
                self._conn.execute("DELETE FROM meta WHERE key = ?", (key,))
            else:
                self._conn.execute(
                    """
                    INSERT INTO meta(key, value, updated_at) VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (key, value, time.time()),
                )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def count(self, *, active_only: bool = True) -> int:
        if active_only:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM memories WHERE status = 'active'"
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()
        return int(row["c"]) if row else 0

    def list_recent(self, limit: int = 10, *, active_only: bool = True) -> list[dict[str, object]]:
        where = "WHERE status = 'active'" if active_only else ""
        rows = self._conn.execute(
            f"""
            SELECT id, fact_key, content, source_type, event_id, created_at, slot_key, status
            FROM memories {where} ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
