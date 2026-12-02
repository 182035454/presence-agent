from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import sqlite3
import time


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
}

STOP_BIGRAMS = {
    "什么", "怎么", "一下", "我们", "你们", "他们", "这个", "那个", "可以",
    "是不是", "有没有", "今天", "刚才", "现在", "觉得", "记得", "知道", "之前",
    "说过", "告诉", "问你", "帮我", "请问", "还是", "就是", "已经", "如果",
}

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RUN = re.compile(r"[a-z0-9_]+")
MAX_QUERY_TERMS = 24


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
            if run in ENTITY_ALIASES:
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
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(memories)").fetchall()}
            if "slot_key" not in cols:
                self._conn.execute("ALTER TABLE memories ADD COLUMN slot_key TEXT NOT NULL DEFAULT ''")
            if "status" not in cols:
                self._conn.execute("ALTER TABLE memories ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")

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
        active_count = self._conn.execute(
            "SELECT COUNT(*) AS c FROM memories WHERE status = 'active'"
        ).fetchone()["c"]
        fts_count = self._conn.execute("SELECT COUNT(*) AS c FROM memories_fts_v2").fetchone()["c"]
        if active_count == fts_count:
            return
        self._conn.execute("DELETE FROM memories_fts_v2")
        rows = self._conn.execute(
            "SELECT id, fact_key, content FROM memories WHERE status = 'active'"
        ).fetchall()
        for r in rows:
            tok_str = " ".join(tokenize_text(f"{r['content']} {r['fact_key']}", expand_aliases=True))
            self._conn.execute(
                "INSERT INTO memories_fts_v2(fact_id, tokens, fact_key) VALUES (?, ?, ?)",
                (r["id"], tok_str, r["fact_key"]),
            )

    def _add_fact_in_tx(
        self,
        fact_key: str,
        content: str,
        source_type: str,
        event_id: str,
        slot_key: str = "",
        legacy_match_terms: tuple[str, ...] = (),
        created_at: float | None = None,
        source_order_id: int | None = None,
        row_origin_map: dict[int, int] | None = None,
    ) -> int | None:
        now = time.time() if created_at is None else created_at
        clean_content = content.strip()
        if not clean_content:
            return None
        tok_str = " ".join(tokenize_text(f"{clean_content} {fact_key}", expand_aliases=True))

        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO memories(
                fact_key, content, source_type, event_id, created_at, slot_key, status
            )
            VALUES (?, ?, ?, ?, ?, ?, 'active')
            """,
            (fact_key, clean_content, source_type, event_id, now, slot_key),
        )
        if cur.rowcount == 0:
            return None
        row_id = int(cur.lastrowid)
        if row_origin_map is not None and source_order_id is not None:
            row_origin_map[row_id] = source_order_id

        old_ids: list[int] = []
        if slot_key:
            for r in self._conn.execute(
                "SELECT id FROM memories WHERE slot_key = ? AND status = 'active' AND id != ?",
                (slot_key, row_id),
            ).fetchall():
                cand_id = int(r["id"])
                if source_order_id is not None and row_origin_map is not None:
                    cand_origin = row_origin_map.get(cand_id, cand_id)
                    if cand_origin > source_order_id:
                        continue
                old_ids.append(cand_id)
            if legacy_match_terms:
                legacy_rows = self._conn.execute(
                    "SELECT id, content, fact_key FROM memories WHERE slot_key = '' AND status = 'active' AND id != ?",
                    (row_id,),
                ).fetchall()
                for lr in legacy_rows:
                    hay = f"{lr['content']} {lr['fact_key']}"
                    if any(term in hay for term in legacy_match_terms):
                        old_ids.append(int(lr["id"]))

        old_ids = list(dict.fromkeys(old_ids))
        if old_ids:
            placeholders = ",".join("?" for _ in old_ids)
            self._conn.execute(
                f"UPDATE memories SET status = 'superseded' WHERE id IN ({placeholders})",
                old_ids,
            )
            self._conn.execute(
                f"DELETE FROM memories_fts_v2 WHERE fact_id IN ({placeholders})",
                old_ids,
            )

        self._conn.execute(
            "INSERT INTO memories_fts_v2(fact_id, tokens, fact_key) VALUES (?, ?, ?)",
            (row_id, tok_str, fact_key),
        )
        return row_id

    def _supersede_slot_in_tx(
        self,
        slot_key: str,
        legacy_match_terms: tuple[str, ...] = (),
        *,
        source_order_id: int | None = None,
        row_origin_map: dict[int, int] | None = None,
    ) -> int:
        if not slot_key:
            return 0
        old_ids: list[int] = []
        for r in self._conn.execute(
            "SELECT id FROM memories WHERE slot_key = ? AND status = 'active'",
            (slot_key,),
        ).fetchall():
            cand_id = int(r["id"])
            if source_order_id is not None and row_origin_map is not None:
                cand_origin = row_origin_map.get(cand_id, cand_id)
                if cand_origin > source_order_id:
                    continue
            old_ids.append(cand_id)
        if legacy_match_terms:
            for lr in self._conn.execute(
                "SELECT id, content, fact_key FROM memories WHERE slot_key IN ('', 'pref:allergy', 'pref:user_like', 'pref:roommate_like') AND status = 'active'"
            ).fetchall():
                hay = f"{lr['content']} {lr['fact_key']}"
                if any(term in hay for term in legacy_match_terms):
                    old_ids.append(int(lr["id"]))
        old_ids = list(dict.fromkeys(old_ids))
        if not old_ids:
            return 0
        placeholders = ",".join("?" for _ in old_ids)
        self._conn.execute(
            f"UPDATE memories SET status = 'superseded' WHERE id IN ({placeholders})",
            old_ids,
        )
        self._conn.execute(
            f"DELETE FROM memories_fts_v2 WHERE fact_id IN ({placeholders})",
            old_ids,
        )
        return len(old_ids)

    def add_fact(
        self,
        fact_key: str,
        content: str,
        source_type: str,
        event_id: str,
        slot_key: str = "",
        legacy_match_terms: tuple[str, ...] = (),
    ) -> bool:
        """Atomically insert an active fact; supersede older active facts in the same slot (and matching legacy empty-slot rows)."""
        with self._conn:
            return (
                self._add_fact_in_tx(
                    fact_key=fact_key,
                    content=content,
                    source_type=source_type,
                    event_id=event_id,
                    slot_key=slot_key,
                    legacy_match_terms=legacy_match_terms,
                )
                is not None
            )

    def supersede_slot(self, slot_key: str, legacy_match_terms: tuple[str, ...] = ()) -> int:
        """Mark active facts in slot_key (and optional legacy empty/single-slot matches) as superseded."""
        with self._conn:
            return self._supersede_slot_in_tx(slot_key, legacy_match_terms=legacy_match_terms)

    def migrate_legacy_facts(self, extractor) -> int:
        """Atomically and idempotently split legacy empty-slot / legacy compound-slot facts in true source-ID order.

        Guarantees:
        - Newer source records (higher original row ID) ALWAYS beat older migrated facts for the same slot.
        - Legacy compound rows stored in '', 'pref:allergy', 'pref:user_like', 'pref:roommate_like',
          'pref:budget', or 'pref:gift' are cleanly split while clean modern single-fact rows are left untouched.
        - Never resurrects facts whose slot was already acted upon/superseded by a newer source row.
        - Rolls back completely on any failure and never duplicates rows across repeated restarts.
        """
        last_migrated_id = int(self.get_meta("legacy_facts_migrated_max_id") or "0")
        pre_mig_max_id = int(
            self._conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM memories").fetchone()["m"]
        )
        if pre_mig_max_id <= last_migrated_id:
            return 0

        candidates = self._conn.execute(
            """
            SELECT id, fact_key, content, source_type, event_id, created_at, slot_key
            FROM memories
            WHERE id > ?
              AND id <= ?
              AND status = 'active'
              AND source_type = 'private_chat'
              AND slot_key IN ('', 'pref:allergy', 'pref:user_like', 'pref:roommate_like', 'pref:budget', 'pref:gift')
            ORDER BY id ASC
            """,
            (last_migrated_id, pre_mig_max_id),
        ).fetchall()
        if not candidates:
            return 0

        # Track true source-record order for all pre-existing rows (both active and superseded)
        slot_max_pre_id: dict[str, int] = {}
        row_origin_map: dict[int, int] = {}
        for existing in self._conn.execute(
            "SELECT id, slot_key FROM memories WHERE id <= ?",
            (pre_mig_max_id,),
        ).fetchall():
            eid = int(existing["id"])
            row_origin_map[eid] = eid
            sk = str(existing["slot_key"] or "")
            if sk and eid > slot_max_pre_id.get(sk, 0):
                slot_max_pre_id[sk] = eid

        obsolete_slots = {"", "pref:allergy", "pref:user_like", "pref:roommate_like"}
        migrated = 0

        with self._conn:
            for row in candidates:
                row_id = int(row["id"])
                row_slot = str(row["slot_key"] or "")
                mig_event_id = f"mig-{row['event_id']}-{row_id}"
                ops, has_structured = extractor(
                    str(row["content"]), mig_event_id, preserve_unmatched=True
                )
                if not has_structured or not ops:
                    continue

                # Skip clean modern single-fact rows (e.g. clean pref:budget="预算改成150元") to avoid churn
                if row_slot not in obsolete_slots:
                    if len(ops) == 1 and ops[0][0] == "add" and ops[0][3] == row_slot:
                        continue
                else:
                    # Also skip obsolete fallback row if extractor produces identical single slot+content
                    if (
                        len(ops) == 1
                        and ops[0][0] == "add"
                        and ops[0][3] == row_slot
                        and ops[0][2].strip() == str(row["content"]).strip()
                    ):
                        continue

                # Supersede original legacy row and apply extracted atomic ops in true source-ID order
                self._conn.execute(
                    "UPDATE memories SET status = 'superseded' WHERE id = ?",
                    (row_id,),
                )
                self._conn.execute(
                    "DELETE FROM memories_fts_v2 WHERE fact_id = ?",
                    (row_id,),
                )
                created_at = float(row["created_at"])
                for op in ops:
                    if op[0] == "supersede":
                        _, s_key, _leg_terms = op
                        self._supersede_slot_in_tx(
                            s_key,
                            legacy_match_terms=(),
                            source_order_id=row_id,
                            row_origin_map=row_origin_map,
                        )
                    elif op[0] == "add":
                        _, f_key, f_content, s_key, _leg_terms = op
                        # If a newer pre-existing source row (active OR superseded) already touched this slot,
                        # NEVER overwrite the newer value or resurrect an already-revoked fact!
                        if s_key and slot_max_pre_id.get(s_key, 0) > row_id:
                            continue
                        self._add_fact_in_tx(
                            fact_key=f_key,
                            content=f_content,
                            source_type="private_chat",
                            event_id=mig_event_id,
                            slot_key=s_key,
                            legacy_match_terms=(),
                            created_at=created_at,
                            source_order_id=row_id,
                            row_origin_map=row_origin_map,
                        )
                migrated += 1

            post_mig_max_id = int(
                self._conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM memories").fetchone()["m"]
            )
            self._conn.execute(
                """
                INSERT INTO meta(key, value, updated_at) VALUES ('legacy_facts_migrated_max_id', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (str(max(pre_mig_max_id, post_mig_max_id)), time.time()),
            )
        return migrated

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        exclude_event_ids: set[str] | None = None,
    ) -> list[MemoryItem]:
        """Search active facts via FTS5 BM25 + recency decay. Returns [] when nothing matches."""
        terms = tokenize_text(query, expand_aliases=True)[:MAX_QUERY_TERMS]
        if not terms:
            return []

        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in terms if t.strip())
        if not fts_query:
            return []

        fetch_limit = max(limit * 4, 20)
        rows = self._conn.execute(
            """
            SELECT m.id, m.fact_key, m.content, m.source_type, m.event_id,
                   m.created_at, m.slot_key, m.status,
                   bm25(memories_fts_v2) AS bm25_rank
            FROM memories_fts_v2
            JOIN memories AS m ON m.id = memories_fts_v2.fact_id
            WHERE memories_fts_v2 MATCH ?
              AND m.status = 'active'
            ORDER BY bm25_rank ASC, m.created_at DESC
            LIMIT ?
            """,
            (fts_query, fetch_limit),
        ).fetchall()

        if not rows:
            return []

        now = time.time()
        excluded = exclude_event_ids or set()
        scored: list[tuple[float, MemoryItem]] = []
        for r in rows:
            if r["event_id"] in excluded:
                continue
            # SQLite FTS5 bm25() returns more negative values for stronger matches
            bm25_strength = max(0.0, -float(r["bm25_rank"]))
            age_hours = max(0.0, (now - float(r["created_at"])) / 3600.0)
            recency_bonus = 0.35 * math.exp(-age_hours / 72.0)
            visual_bonus = 0.15 if r["source_type"] == "visual_observation" else 0.0
            final_score = bm25_strength + recency_bonus + visual_bonus
            scored.append(
                (
                    final_score,
                    MemoryItem(
                        id=r["id"],
                        fact_key=r["fact_key"],
                        content=r["content"],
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
