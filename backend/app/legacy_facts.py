"""One-time import of private fact rows that predate the current extractor."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from sqlite3 import Row
from typing import TYPE_CHECKING, NamedTuple

from .facts import BUDGET_OWNER_NAME_SLOTS, fact_value, needs_topic_upgrade, opposite_preference_slot

if TYPE_CHECKING:
    from .memory import DomainMemoryStore

PRIVATE = "private_chat"
FACT_VERSION = 5
RAW_SLOTS = {"", "pref:budget", "pref:gift", "pref:allergy", "pref:user_like", "pref:roommate_like"}


class Origin(NamedTuple):
    # seq is the source utterance's ledger sequence, or None if it predates the ledger.
    # Several operations split from one row are ordered by their position in that utterance.
    seq: int | None
    row_id: int
    op: int

    @property
    def order(self) -> tuple[int, int, int]:
        return (self.seq or 0, self.row_id, self.op)


def event_order(row: Row) -> tuple[int, int, int]:
    if row["origin_id"] is None:
        return (row["seq"], 0, 0)
    return Origin(row["origin_seq"], row["origin_id"], row["origin_op"]).order


@dataclass
class SourceRow:
    row: Row
    ops: list[tuple]
    structured: bool
    event: str

    def own_fact(self, op: tuple) -> bool:
        return (
            op[0] == "add" and op[3] == self.row["slot_key"] and op[2].strip() == self.row["content"].strip()
        )


def migrate_private_rows(store: DomainMemoryStore, extractor) -> int:
    """Called only under the caller's BEGIN IMMEDIATE. Never uses wall time as event order."""
    c = store._conn
    dirty = c.execute(
        """SELECT * FROM memories WHERE source_type=? AND extractor_version<?
                         ORDER BY id""",
        (PRIVATE, FACT_VERSION),
    ).fetchall()
    if not dirty:
        return 0
    # A certified row is already a projection, not another user utterance. Only upgrade
    # still-active rows with explicit new field evidence (including slotless names).
    certified = [r["id"] for r in dirty if r["extractor_version"] >= 2 and (
        r["status"] != "active" or not needs_topic_upgrade(r["slot_key"], r["content"],
                                                           from_version=r["extractor_version"])
    )]
    if certified:
        c.executemany("UPDATE memories SET extractor_version=? WHERE id=?", ((FACT_VERSION, i) for i in certified))
        certified_ids = set(certified)
        dirty = [r for r in dirty if r["id"] not in certified_ids]
        if not dirty:
            return 0

    all_rows = {r["id"]: r for r in c.execute("SELECT * FROM memories WHERE source_type=?", (PRIVATE,))}
    events = {e["seq"]: e for e in c.execute("SELECT * FROM slot_events WHERE source_type=?", (PRIVATE,))}
    # A v1 migration wrote mig-{parent.event_id}-{parent.id}. A generated row is evidence
    # about its parent, never a fresh utterance merely because its physical id is larger.
    parent_ids = {f"mig-{r['event_id']}-{r['id']}": r["id"] for r in dirty}
    parent_of = {
        r["id"]: parent_ids[r["event_id"]]
        for r in dirty
        if r["event_seq"] is None and r["event_id"] in parent_ids and r["event_id"] in r["fact_key"]
    }

    def row_order(r: Row) -> tuple[int, int, int]:
        seq = r["event_seq"]
        e = events.get(seq)
        if e is None and seq is not None:
            # A conditional forget may see an assertion just projected from an older source row.
            e = c.execute("SELECT * FROM slot_events WHERE seq=?", (seq,)).fetchone()
        return event_order(e) if e is not None else (0, parent_of.get(r["id"], r["id"]), 0)

    latest: dict[str, tuple[int, int, int]] = {}

    def observe(slot: str, order: tuple[int, int, int]) -> None:
        if slot:
            latest[slot] = max(latest.get(slot, (-1, 0, 0)), order)

    for e in events.values():
        observe(e["slot_key"], event_order(e))
        if e["action"] == "add":
            # A pre-v4 itemized like also contradicts an older broad dislike.
            observe(opposite_preference_slot(e["slot_key"]), event_order(e))
    siblings = defaultdict(set)
    retired_without_order = set()
    for r in all_rows.values():
        sk = r["slot_key"]
        if r["id"] not in parent_of:
            observe(sk, row_order(r))
            if r["event_seq"] is None and r["status"] in ("active", "superseded"):
                observe(opposite_preference_slot(sk), row_order(r))
            siblings[(r["event_id"], sk, r["content"].strip())].add(r["id"])
        if sk and r["event_seq"] is None and r["status"] != "active":
            retired_without_order.add(sk)

    owner_names: tuple[str, ...] = tuple(
        sorted(
            {
                name
                for r in all_rows.values()
                if r["slot_key"] in BUDGET_OWNER_NAME_SLOTS
                and (name := fact_value(r["slot_key"], r["content"]))
            },
            key=len,
            reverse=True,
        )
    )
    plans = {}
    for r in dirty:
        event = f"mig{FACT_VERSION}-{r['id']}-{r['event_id']}"
        ops, structured = ([], False)
        if r["slot_key"] in RAW_SLOTS and r["status"] in ("active", "superseded"):
            try:
                ops, structured = extractor(r["content"], event, preserve_unmatched=True, owner_names=owner_names)
            except TypeError:
                ops, structured = extractor(r["content"], event, preserve_unmatched=True)
            # Older writers also projected a pure preference into the gift slot. Preserve
            # an already materialized same-event pair without replaying either as a new plan.
            if r["slot_key"] == "pref:gift" and len(ops) == 2 and ops[1][0] == "add":
                _, _, content, slot, _ = ops[1]
                if (ops[0][:2] == ("supersede", opposite_preference_slot(slot))
                        and siblings.get((r["event_id"], slot, content.strip()))
                        and content.strip() == r["content"].strip()):
                    ops, structured = [], False
        plans[r["id"]] = SourceRow(r, ops, structured, event)

    # Only retire v1 products if we can actually reconstruct the originating row.
    projections = {child for child, parent in parent_of.items() if plans[parent].structured}
    split_parents = {parent_of[child] for child in projections}
    # A retired unsplit broad allergy can represent a later per-item withdrawal with
    # no event. Treat that evidence per allergen, not as a blanket veto on all allergies.
    for plan in plans.values():
        r = plan.row
        if r["status"] == "superseded" and r["event_seq"] is None and r["id"] not in split_parents:
            if r["slot_key"] in ("", "pref:allergy"):
                retired_without_order.update(
                    op[3] for op in plan.ops if op[0] == "add" and op[3].startswith("pref:allergy:")
                )

    def archive(r: Row, status: str = "superseded") -> None:
        c.execute("UPDATE memories SET status=? WHERE source_type=? AND id=?", (status, PRIVATE, r["id"]))
        c.execute("DELETE FROM memories_fts_v2 WHERE fact_id=?", (r["id"],))

    # Snapshot source text and status before changing any materialized active slot.
    for plan in plans.values():
        r = plan.row
        if r["id"] in projections or (
            plan.structured and r["status"] == "active" and not any(plan.own_fact(op) for op in plan.ops)
        ):
            archive(r)
        c.execute(
            "UPDATE memories SET extractor_version=? WHERE source_type=? AND id=?",
            (FACT_VERSION, PRIVATE, r["id"]),
        )

    def quarantine(plan: SourceRow, op: tuple) -> None:
        # Keep both the raw evidence and the particular uncertain slot. Neither
        # is indexed or entered as an affirmative event.
        r = plan.row
        archive(r, "pending_confirm")
        c.execute(
            """
            INSERT INTO memories(fact_key,content,source_type,event_id,created_at,slot_key,status,extractor_version)
            VALUES(?,?,?,?,?,?,'pending_confirm',?)
            ON CONFLICT(source_type,event_id,fact_key) DO NOTHING
        """,
            (op[1], op[2], PRIVATE, plan.event, r["created_at"], op[3], FACT_VERSION),
        )

    def link_existing(r: Row, origin: Origin) -> None:
        if r["event_seq"] is None:
            seq = store._event(
                PRIVATE, r["slot_key"], "add", r["event_id"], r["id"], r["created_at"], origin
            )
            c.execute(
                "UPDATE memories SET event_seq=? WHERE source_type=? AND id=?", (seq, PRIVATE, r["id"])
            )

    migrated = 0
    for plan in sorted(plans.values(), key=lambda p: row_order(p.row)):
        r = plan.row
        rid, primary = r["id"], r["slot_key"]
        if rid in projections or r["status"] not in ("active", "superseded"):
            continue
        if not plan.structured:
            if r["status"] == "active" and primary:
                if row_order(r) < latest.get(primary, (-1, 0, 0)):
                    archive(r)
                else:
                    link_existing(r, Origin(None, rid, 0))
            continue
        source_seq = row_order(r)[0] or None
        retired = r["status"] == "superseded" and rid not in split_parents
        primary_replaced = bool(primary) and latest.get(primary, (-1, 0, 0)) > row_order(r)
        for idx, op in enumerate(plan.ops, 1):
            origin = Origin(source_seq, rid, idx)
            if op[0] in ("forget_value", "forget_entity"):
                target = store._private_forget_target(op)
                if not retired and target is not None:
                    slot, match = target
                    if origin.order >= latest.get(slot, (-1, 0, 0)) and (match is None or origin.order >= row_order(match)):
                        store._withdraw_in_tx(PRIVATE, slot, match, plan.event, r["created_at"], origin)
                        observe(slot, origin.order)
                continue
            add = op[0] == "add"
            slot = op[3] if add else op[1]
            own = plan.own_fact(op)
            if retired and (slot == primary or not primary_replaced):
                # The original row was withdrawn. Leave it out of retrieval. Only
                # recover siblings when there is evidence the primary slot was replaced.
                if add and slot.startswith("pref:allergy:") and not source_seq:
                    quarantine(plan, op)
                continue
            item_preference = slot.startswith("pref:allergy:") or bool(opposite_preference_slot(slot))
            if (
                add
                and not source_seq
                and item_preference
                and (slot in retired_without_order or (retired and slot.startswith("pref:allergy:")))
            ):
                # No revocation timestamp survives. Never guess an allergy back into a prompt.
                quarantine(plan, op)
                continue
            if slot and origin.order < latest.get(slot, (-1, 0, 0)):
                if own and r["status"] == "active":
                    archive(r)
                continue
            if (
                add
                and not own
                and slot
                and siblings.get((r["event_id"], slot, op[2].strip()), set()) - {rid}
            ):
                # The old live extractor already emitted this slot separately, possibly
                # since revoked. Re-parsing a sibling must not recreate it.
                continue
            if add and own and r["status"] == "active":
                link_existing(r, origin)
            elif add:
                store._add_fact_in_tx(
                    op[1], op[2], PRIVATE, plan.event, slot, r["created_at"], FACT_VERSION, origin
                )
            else:
                store._supersede_slot_in_tx(PRIVATE, slot, plan.event, r["created_at"], origin)
            observe(slot, origin.order)
        if not (len(plan.ops) == 1 and plan.own_fact(plan.ops[0])):
            migrated += 1
    return migrated
