from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, replace
import hashlib
import hmac
import json
import math
import re
import secrets
import time
from typing import Literal
from uuid import uuid4

from .facts import (extract_private_fact_ops, extract_private_forget_ops, extract_public_fact_ops,
                    is_question_text as is_question_text, split_private_forget_ops, topic_query_slots)
from .memory import DomainMemoryStore

Mode = Literal["private", "public"]

SHARED_PERSONA = (
    "你是一个有真实物理在场感的3D数字生命伙伴。像熟人当面聊天，先用一句短话回应眼前的事。"
    "日常回答一到三句就好，一句说清就停，不必每次都用相同的开场白。对方想听细节时再展开。"
)

SUMMARY_SYSTEM_PROMPT = (
    "把旧摘要与新增对话合并为简洁中文结构化摘要，严格保留数字、预算、日期、人名和已改口后的最新偏好，"
    "不要编造。使用三行格式：\n【已确认事实】...\n【进行中事项】...\n【已聊过】..."
)

DEFAULT_MAX_INPUT_UNITS = 2400
OBSERVATION_TTL_SECONDS = 15.0
UNCERTAIN_VISION = re.compile(
    r"不确定|看不(?:太)?清|没(?:有)?看清|(?:无法|难以)(?:准确|清楚)?(?:辨认|识别|判断)|"
    r"清晰度不足|(?:太|过于|非常)模糊|(?:画面|图像|图片)(?:过暗|太暗|全黑|纯黑|空白)|未收到画面"
)

SAFE_EVENT_FIELDS = frozenset(
    {
        "ts",
        "kind",
        "mode",
        "mode_epoch",
        "turn_id",
        "text_len",
        "client_epoch",
        "ack_epoch",
        "segment_id",
        "last_full_segment_id",
        "local_cut_ms",
        "had_suspended",
        "limit_units",
        "domain",
        "pruned_to_id",
        "batch_size",
        "remaining_db_turns",
        "obs_id",
        "label",
        "reason",
        "error",
        "action",
        "conn_id",
        "stage",
        "http_status",
        "source",
    }
)
_SAFE_ERROR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,63}$")


def sanitize_event_record(event: dict[str, object]) -> dict[str, object]:
    """Keep only whitelisted diagnostic metadata; never allow raw private text or exception messages."""
    clean: dict[str, object] = {}
    for k, v in event.items():
        if k not in SAFE_EVENT_FIELDS:
            continue
        if k == "error":
            s = str(v).strip()
            clean[k] = s if _SAFE_ERROR_NAME_RE.match(s) else "Error"
        elif isinstance(v, bool) or isinstance(v, int) or v is None:
            clean[k] = v
        elif isinstance(v, float):
            clean[k] = v if math.isfinite(v) else None
        else:
            s = str(v).replace("\r", " ").replace("\n", " ").strip()
            clean[k] = s[:48]
    return clean


def _hash_control_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Heuristic character-weighted budget estimator (NOT an exact model tokenizer count)."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, math.ceil(cjk * 0.75 + other * 0.32))


def truncate_to_tokens(text: str, max_units: int) -> str:
    if max_units <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_units:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid] + "…") <= max_units:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo].rstrip() + "…") if lo > 0 else ""


def truncate_head_tail_to_units(text: str, max_units: int) -> tuple[str, bool]:
    """Preserve both the opening context and the trailing instruction without EVER exceeding max_units."""
    if max_units <= 0 or not text:
        return "", bool(text)
    if estimate_tokens(text) <= max_units:
        return text, False
    marker = "…[中间已按输入预算省略]…"
    marker_units = estimate_tokens(marker)
    if max_units <= marker_units + 8:
        return truncate_to_tokens(text, max_units), True
    avail = max_units - marker_units
    tail_budget = max(4, int(avail * 0.55))
    head_budget = max(2, avail - tail_budget)

    # Find longest prefix fitting head_budget
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= head_budget:
            lo = mid
        else:
            hi = mid - 1
    head = text[:lo].rstrip()

    # Find longest suffix fitting tail_budget (never overlap head)
    rem = text[lo:]
    lo2, hi2 = 0, len(rem)
    while lo2 < hi2:
        mid = (lo2 + hi2 + 1) // 2
        if estimate_tokens(rem[-mid:]) <= tail_budget:
            lo2 = mid
        else:
            hi2 = mid - 1
    tail = rem[-lo2:].lstrip() if lo2 > 0 else ""

    res = f"{head}{marker}{tail}"
    while head and estimate_tokens(res) > max_units:
        head = head[:-1]
        res = f"{head}{marker}{tail}"
    while tail and estimate_tokens(res) > max_units:
        tail = tail[1:]
        res = f"{head}{marker}{tail}"
    if estimate_tokens(res) > max_units:
        return truncate_to_tokens(text, max_units), True
    return res, True


def summary_prompt_units(previous: str, transcript: str) -> int:
    """Exact estimated units for the full summarizer request (system prompt + delimiters + previous + transcript)."""
    user_content = f"旧摘要：{previous or '（无）'}\n新增对话：\n{transcript}"
    return estimate_tokens(SUMMARY_SYSTEM_PROMPT) + 4 + estimate_tokens(user_content) + 4


@dataclass
class TurnMessage:
    role: Literal["user", "assistant"]
    text: str
    turn_id: int
    status: Literal["spoken", "aborted_partial", "user_input"] = "spoken"
    db_id: int = 0


@dataclass
class ActiveObservation:
    obs_id: str
    label: str
    mode_epoch: int
    started_at: float
    origin_turn_id: int = 0
    owner_conn_id: str = ""
    expires_at: float = 0.0
    summary: str = ""
    candidate_summary: str = ""
    candidate_reply: str = ""
    candidate_ready: bool = False
    accepted: bool = False
    manual: bool = False


@dataclass
class SuspendedPrivateContext:
    mode_epoch: int
    last_spoken_text: str
    pending_user_text: str
    active_observation_summary: str
    cut_at: float


@dataclass
class PendingSegment:
    segment_id: int
    text: str
    status: Literal["pending", "spoken", "aborted_partial"] = "pending"
    stream_complete: bool = True


class PresenceSession:
    """Single-session authoritative state machine with hard private/public DB split."""

    def __init__(
        self,
        private_memory: DomainMemoryStore,
        public_memory: DomainMemoryStore,
        compact_threshold: int = 8,
        max_input_tokens: int = DEFAULT_MAX_INPUT_UNITS,
    ):
        self.private_memory = private_memory
        self.public_memory = public_memory
        self.compact_threshold = compact_threshold
        self.max_input_tokens = max_input_tokens

        self.mode: Mode = "private"
        self.mode_epoch: int = 1
        self.turn_id: int = 0

        self.private_history: list[TurnMessage] = []
        self.public_history: list[TurnMessage] = []
        self.suspended_private: SuspendedPrivateContext | None = None

        self._active_turn_epoch: int = 0
        self._active_turn_id: int = 0
        self._last_user_event_id: str = ""
        self.last_forget_reply: str | None = None
        self._private_recall_revision = 0
        self._pending_segments: list[PendingSegment] = []
        self._playback_stopped = False
        self._observations: dict[str, ActiveObservation] = {}
        self.private_summary_task: asyncio.Task[None] | None = None
        self.public_summary_task: asyncio.Task[None] | None = None

        self.last_cut_ms: float | None = None
        self.last_public_request_payload: dict[str, object] | None = None
        self.last_context_budget: dict[str, object] | None = None
        self.event_log: list[dict[str, object]] = []
        self.controller_token_hash: str | None = None
        self.active_controller_conn_id: str | None = None

        self._restore_persisted_state()

    @property
    def summary_task(self) -> asyncio.Task[None] | None:
        return self.private_summary_task

    @summary_task.setter
    def summary_task(self, value: asyncio.Task[None] | None) -> None:
        self.private_summary_task = value

    def _restore_persisted_state(self) -> None:
        saved_mode = self.public_memory.get_meta("mode")
        saved_epoch = self.public_memory.get_meta("mode_epoch")
        if saved_mode in ("private", "public"):
            self.mode = saved_mode  # type: ignore[assignment]
        if saved_epoch and saved_epoch.isdigit():
            self.mode_epoch = max(1, int(saved_epoch))

        priv_turns = self.private_memory.load_recent_turns(limit=32)
        pub_turns = self.public_memory.load_recent_turns(limit=24) if self.mode == "public" else []
        self.private_history = [
            TurnMessage(
                role=t.role,  # type: ignore[arg-type]
                text=t.text,
                turn_id=t.turn_id,
                status=t.status,  # type: ignore[arg-type]
                db_id=t.id,
            )
            for t in priv_turns
        ]
        self.public_history = [
            TurnMessage(
                role=t.role,  # type: ignore[arg-type]
                text=t.text,
                turn_id=t.turn_id,
                status=t.status,  # type: ignore[arg-type]
                db_id=t.id,
            )
            for t in pub_turns
        ]
        max_priv = max((t.turn_id for t in priv_turns), default=0)
        max_pub = max((t.turn_id for t in pub_turns), default=0)
        saved_turn = int(self.public_memory.get_meta("turn_id") or "0")
        self.turn_id = max(max_priv, max_pub, saved_turn)

        raw_suspended = self.private_memory.get_meta("suspended_private")
        if raw_suspended:
            try:
                data = json.loads(raw_suspended)
                self.suspended_private = SuspendedPrivateContext(**data)
            except Exception:
                self.suspended_private = None

        saved_ctrl_hash = self.private_memory.get_meta("controller_token_hash")
        self.controller_token_hash = saved_ctrl_hash.strip() if saved_ctrl_hash else None

        # Migrate legacy empty-slot / single-value-slot compound private facts atomically and idempotently
        self.private_memory.migrate_legacy_facts(extract_private_fact_ops)

    def has_paired_controller(self) -> bool:
        return bool(self.controller_token_hash)

    def is_controller(self, conn_id: str | None) -> bool:
        return bool(conn_id) and self.active_controller_conn_id == conn_id and bool(self.controller_token_hash)

    def controller_token_matches(self, conn_id: str | None, token: str) -> bool:
        return bool(token and self.is_controller(conn_id) and self.controller_token_hash
                    and hmac.compare_digest(_hash_control_token(token), self.controller_token_hash))

    def claim_initial_controller(self, conn_id: str) -> str | None:
        """Pair the very first controller when no persistent pairing exists yet."""
        if self.controller_token_hash:
            return None
        raw_token = self._issue_controller_token(conn_id)
        self.log_event("control.paired", conn_id=conn_id)
        return raw_token

    def reclaim_controller(self, conn_id: str, active_connections: set[str]) -> str | None:
        """Replace an offline pairing. No await separates the membership check and the rotation."""
        if self.active_controller_conn_id in active_connections:
            return None
        raw_token = self._issue_controller_token(conn_id)
        self.log_event("control.reclaimed", conn_id=conn_id)
        return raw_token

    def _issue_controller_token(self, conn_id: str | None) -> str:
        raw_token = f"ctl-{secrets.token_hex(16)}"
        token_hash = _hash_control_token(raw_token)
        self.private_memory.set_meta("controller_token_hash", token_hash)
        self.controller_token_hash = token_hash
        self.active_controller_conn_id = conn_id
        return raw_token

    def authenticate_controller(
        self,
        conn_id: str,
        raw_token: str,
        *,
        active_connections: set[str] | None = None,
    ) -> bool:
        """Verify an in-band control_token against persisted SHA-256 hash without kicking an online controller."""
        candidate = raw_token.strip()
        if not candidate or not self.controller_token_hash:
            self.log_event("control.auth_failed", conn_id=conn_id)
            return False

        # Never let a second connection hijack an already-online controller!
        current_ctrl = self.active_controller_conn_id
        ctrl_is_online = (
            current_ctrl is not None
            and current_ctrl != conn_id
            and (active_connections is None or current_ctrl in active_connections)
        )
        if ctrl_is_online:
            self.log_event("control.denied", action="control.auth", conn_id=conn_id, reason="controller_online")
            return False

        if hmac.compare_digest(_hash_control_token(candidate), self.controller_token_hash):
            self.active_controller_conn_id = conn_id
            self.log_event("control.reclaimed", conn_id=conn_id)
            return True
        self.log_event("control.auth_failed", conn_id=conn_id)
        return False

    def release_controller_connection(self, conn_id: str) -> None:
        if self.active_controller_conn_id == conn_id:
            self.active_controller_conn_id = None

    def reset_controller_pairing(self, *, issue_token: bool = False) -> str | None:
        """Explicitly clear or rotate persisted controller pairing (local-only recovery)."""
        if issue_token:
            raw_token = self._issue_controller_token(None)
            self.log_event("control.rotated")
            return raw_token
        self.private_memory.set_meta("controller_token_hash", None)
        self.controller_token_hash = None
        self.active_controller_conn_id = None
        self.log_event("control.reset")
        return None

    def _persist_mode_meta(self) -> None:
        self.public_memory.set_meta("mode", self.mode)
        self.public_memory.set_meta("mode_epoch", str(self.mode_epoch))
        self.public_memory.set_meta("turn_id", str(self.turn_id))

    def _persist_suspended(self) -> None:
        if self.suspended_private is None:
            self.private_memory.set_meta("suspended_private", None)
        else:
            self.private_memory.set_meta(
                "suspended_private",
                json.dumps(asdict(self.suspended_private), ensure_ascii=False),
            )

    def log_event(self, kind: str, **detail: object) -> None:
        entry: dict[str, object] = {
            "ts": round(time.time(), 3),
            "kind": kind,
            "mode": self.mode,
            "mode_epoch": self.mode_epoch,
            **detail,
        }
        self.event_log.append(sanitize_event_record(entry))
        if len(self.event_log) > 100:
            self.event_log = self.event_log[-100:]

    def start_user_turn(self, text: str, client_epoch: int) -> int | None:
        if client_epoch != self.mode_epoch:
            self.log_event("turn.drop_stale_epoch", client_epoch=client_epoch)
            return None

        event_id = f"ev-{uuid4().hex[:12]}"
        next_id = self.turn_id + 1
        forget_reply = None
        if self.mode == "private":
            if (self.suspended_private is not None
                    and self.suspended_private.mode_epoch < self.mode_epoch
                    and any(m.role == "user" and m.turn_id > 0 for m in self.private_history[-2:])):
                # If a prior resumed turn already ran (e.g., TTS failed before spoken ACK),
                # consume the old suspended prompt so it does not repeat forever.
                if getattr(self, "_suspended_prompted_epoch", None) == self.mode_epoch:
                    self.consume_suspended_private()
            owner_names = self.private_memory.budget_owner_names()
            forget, remainder = split_private_forget_ops(text, owner_names)
            had_existing_for_forget = False
            if forget is None:
                ops, _ = extract_private_fact_ops(text, event_id, owner_names=owner_names)
            else:
                had_existing_for_forget = self.private_memory.forget_targets_exist(forget)
                if remainder:
                    extra_ops, _ = extract_private_fact_ops(remainder, event_id, owner_names=owner_names)
                    ops = [*forget, *extra_ops]
                    text = remainder
                else:
                    ops = forget
                    text = "用户请求管理已保存的记忆。"
            db_id = self.private_memory.apply_fact_ops(ops, event_id, user_turn=(next_id, text))
            if any(op[0] == "supersede" or (op[0] == "add" and len(op) > 3 and op[3]) for op in ops):
                self.cancel_private_compaction()
            if forget is not None:
                if self.private_memory.has_private_revoke(event_id):
                    self.cancel_private_compaction()
                    if not remainder:
                        forget_reply = (
                            "好，我已经忘掉这条记忆了。"
                            if had_existing_for_forget
                            else "没找到能确定匹配的记忆，你可以在记忆管理里查看。"
                        )
                elif not remainder:
                    forget_reply = "没找到能确定匹配的记忆，你可以在记忆管理里查看。"
            history = self.private_history
        else:
            ops = extract_public_fact_ops(text, event_id)
            db_id = self.public_memory.apply_fact_ops(
                ops, event_id, source_type="public_chat", user_turn=(next_id, text)
            )
            history = self.public_history

        # Publish in-memory turn state only after the domain transaction succeeded.
        self.start_reply_turn()
        self._observations.clear()
        self._last_user_event_id = event_id
        self.last_forget_reply = forget_reply
        history.append(TurnMessage(role="user", text=text, turn_id=next_id, status="user_input", db_id=db_id))

        self._persist_mode_meta()
        self.log_event("user.message", turn_id=self.turn_id, text_len=len(text))
        return self.turn_id

    def start_reply_turn(self) -> int:
        self.turn_id += 1
        self._active_turn_epoch = self.mode_epoch
        self._active_turn_id = self.turn_id
        self._pending_segments = []
        self._playback_stopped = False
        return self.turn_id

    def is_active_turn(self, turn_id: int, epoch: int) -> bool:
        return epoch == self.mode_epoch == self._active_turn_epoch and turn_id == self._active_turn_id

    def awaiting_playback(self) -> bool:
        return not self._playback_stopped and any(segment.status == "pending" for segment in self._pending_segments)

    def playback_stopped(self) -> None:
        # Already-sent end markers may still receive a valid final ACK.
        self._playback_stopped = True

    def register_segments(
        self, turn_id: int, epoch: int, texts: list[str], *, stream_complete: bool = True
    ) -> bool:
        if not self.is_active_turn(turn_id, epoch):
            return False
        for text in texts:
            self._pending_segments.append(
                PendingSegment(
                    len(self._pending_segments) + 1,
                    text,
                    stream_complete=stream_complete,
                )
            )
        return True

    def mark_segment_stream_complete(self, turn_id: int, epoch: int, segment_id: int) -> bool:
        if not self.is_active_turn(turn_id, epoch):
            return False
        if not 1 <= segment_id <= len(self._pending_segments):
            return False
        self._pending_segments[segment_id - 1].stream_complete = True
        return True

    def consume_suspended_private(self) -> None:
        if self.suspended_private is not None:
            self.suspended_private = None
            self._persist_suspended()

    def record_playback_ack(
        self,
        epoch: int,
        turn_id: int,
        segment_id: int,
        status: Literal["spoken", "aborted_partial"],
    ) -> bool:
        if not self.is_active_turn(turn_id, epoch):
            self.log_event(
                "playback.ack_ignored",
                ack_epoch=epoch,
                turn_id=turn_id,
                segment_id=segment_id,
            )
            return False

        if not 1 <= segment_id <= len(self._pending_segments) or status not in ("spoken", "aborted_partial"):
            return False
        segment = self._pending_segments[segment_id - 1]
        if status == "spoken" and not segment.stream_complete:
            # Never commit a segment whose audio stream has not finished sending segment.end
            self.log_event(
                "playback.ack_incomplete_rejected",
                turn_id=turn_id,
                segment_id=segment_id,
            )
            return False
        if segment.status != "pending":
            return segment.status == status
        segment.status = status
        if status == "spoken":
            self._commit_spoken_prefix()
            if self.mode == "private" and self.suspended_private is not None:
                self.consume_suspended_private()
        return True

    def _commit_spoken_prefix(self) -> str:
        spoken_parts: list[str] = []
        for seg in self._pending_segments:
            if seg.status == "spoken" and seg.stream_complete:
                spoken_parts.append(seg.text)
            else:
                break

        spoken_text = "".join(spoken_parts).strip()
        if not spoken_text:
            return ""

        target = self.private_history if self.mode == "private" else self.public_history
        store = self.private_memory if self.mode == "private" else self.public_memory
        db_id = store.upsert_assistant_turn(self._active_turn_id, spoken_text, "spoken")
        if target and target[-1].role == "assistant" and target[-1].turn_id == self._active_turn_id:
            target[-1].text = spoken_text
            target[-1].db_id = db_id
        else:
            target.append(
                TurnMessage(role="assistant", text=spoken_text, turn_id=self._active_turn_id, db_id=db_id)
            )
        return spoken_text

    def cut_to_public(
        self,
        last_full_segment_id: int = 0,
        local_cut_ms: float | None = None,
    ) -> dict[str, object]:
        if self.mode == "public":
            return self.state_snapshot()

        bounded = max(0, min(last_full_segment_id, len(self._pending_segments)))
        for seg in self._pending_segments:
            if seg.segment_id <= bounded and seg.status == "pending" and seg.stream_complete:
                seg.status = "spoken"
            elif seg.status == "pending":
                seg.status = "aborted_partial"

        last_spoken = self._commit_spoken_prefix()
        if not last_spoken:
            for m in reversed(self.private_history):
                if m.role == "assistant":
                    last_spoken = m.text
                    break

        pending_user = ""
        for m in reversed(self.private_history):
            if m.role == "user":
                pending_user = m.text
                break

        active_obs_summary = ""
        for obs in reversed(list(self._observations.values())):
            if obs.summary:
                active_obs_summary = obs.summary
                break

        should_refresh_suspended = (
            self.suspended_private is None
            or (pending_user and pending_user != self.suspended_private.pending_user_text)
            or (last_spoken and last_spoken != self.suspended_private.last_spoken_text)
            or bool(active_obs_summary)
        )
        if should_refresh_suspended:
            self.suspended_private = SuspendedPrivateContext(
                mode_epoch=self.mode_epoch,
                last_spoken_text=last_spoken,
                pending_user_text=pending_user,
                active_observation_summary=active_obs_summary,
                cut_at=time.time(),
            )
            self._persist_suspended()

        self._observations.clear()
        if self.private_summary_task is not None:
            self.private_summary_task.cancel()
            self.private_summary_task = None

        self.mode = "public"
        self.mode_epoch += 1
        self.public_history = []
        self.public_memory.clear_turns()
        self.last_public_request_payload = None
        self._pending_segments = []
        if (isinstance(local_cut_ms, bool) or not isinstance(local_cut_ms, (int, float))
                or not math.isfinite(local_cut_ms) or local_cut_ms < 0 or local_cut_ms > 600_000):
            local_cut_ms = None
        self.last_cut_ms = local_cut_ms
        self._persist_mode_meta()
        self.log_event(
            "privacy.cut",
            last_full_segment_id=bounded,
            local_cut_ms=local_cut_ms,
        )
        return self.state_snapshot()

    def resume_private(self, client_epoch: int) -> dict[str, object]:
        if self.mode != "public" or client_epoch != self.mode_epoch:
            return self.state_snapshot()

        if self.public_summary_task is not None:
            self.public_summary_task.cancel()
            self.public_summary_task = None

        self.mode = "private"
        self.mode_epoch += 1
        self.public_history = []
        self.public_memory.clear_turns()
        self.last_public_request_payload = None
        self._pending_segments = []
        self._persist_mode_meta()
        self.log_event("resume.private", had_suspended=self.suspended_private is not None)
        return self.state_snapshot()

    def build_chat_messages(self, user_text: str) -> list[dict[str, str]]:
        """Build budgeted model messages. Public mode NEVER touches private DB or private history."""
        if self.mode == "public":
            return self._build_public_messages(user_text, self.public_memory)
        return self._build_private_messages(user_text)

    def _assemble_budgeted_messages(
        self,
        *,
        domain: Mode,
        persona_parts: list[str],
        facts: list[str],
        summary_text: str,
        resume_note: str,
        history: list[TurnMessage],
    ) -> list[dict[str, str]]:
        budget = max(1, self.max_input_tokens)

        # Priority 1: L0 Persona
        sys_parts = [p for p in persona_parts if p.strip()]
        persona_text = "\n\n".join(sys_parts)
        l0_units = estimate_tokens(persona_text)
        if l0_units > max(1, budget - 8):
            persona_text = truncate_to_tokens(persona_text, max(1, budget - 8))
            sys_parts = [persona_text] if persona_text else []
            l0_units = estimate_tokens(persona_text)

        # Priority 2: L4 Current turn ALWAYS reserves budget BEFORE optional context (facts/summary/resume/older)
        current_turn_limit = max(0, budget - l0_units - 4)
        newest_msg: dict[str, str] | None = None
        newest_units = 0
        current_turn_truncated = False
        if history:
            newest = history[-1]
            if estimate_tokens(newest.text) <= current_turn_limit:
                newest_text = newest.text
            else:
                newest_text, current_turn_truncated = truncate_head_tail_to_units(newest.text, current_turn_limit)
            if newest_text:
                newest_msg = {"role": newest.role, "content": newest_text}
                newest_units = estimate_tokens(newest_text) + 4

        # Priority 3: Optional context shares ONLY remaining budget (ZERO forced floors!)
        optional_budget = max(0, budget - l0_units - newest_units)

        def _headroom() -> int:
            return max(0, budget - estimate_tokens("\n\n".join(sys_parts)) - newest_units)

        def _append_system_block(header: str, body: str, cap: int) -> tuple[bool, int]:
            avail = min(_headroom(), cap)
            clean_body = body.strip()
            if avail <= 2 or not clean_body:
                return False, 0
            base_sys = "\n\n".join(sys_parts)
            base_u = estimate_tokens(base_sys)
            prefix_text = f"{base_sys}\n\n{header}" if base_sys else header
            hdr_delta = estimate_tokens(prefix_text) - base_u
            body_cap = avail - hdr_delta
            if body_cap <= 2:
                return False, 0
            trimmed = truncate_to_tokens(clean_body, body_cap)
            while trimmed and (
                estimate_tokens(f"{prefix_text}{trimmed}") + newest_units > budget
                or estimate_tokens(f"{prefix_text}{trimmed}") - base_u > avail
            ):
                body_cap -= 2
                if body_cap <= 0:
                    trimmed = ""
                    break
                trimmed = truncate_to_tokens(clean_body, body_cap)
            if not trimmed:
                return False, 0
            sys_parts.append(f"{header}{trimmed}")
            return True, estimate_tokens(trimmed)

        # L1 Facts (proportional share of remaining optional budget, never exceeding headroom)
        fact_cap = min(_headroom(), int(optional_budget * 0.28))
        kept_facts: list[str] = []
        l1_units = 0
        if facts and fact_cap > 4:
            header = "你记住的私密记忆与共同经历：\n" if domain == "private" else "公开日常信息：\n"
            base_sys = "\n\n".join(sys_parts)
            base_u = estimate_tokens(base_sys)
            prefix_text = f"{base_sys}\n\n{header}" if base_sys else header
            for line in facts:
                candidate_lines = [*kept_facts, line]
                cand_sys = f"{prefix_text}" + "\n".join(candidate_lines)
                delta = estimate_tokens(cand_sys) - base_u
                if estimate_tokens(cand_sys) + newest_units <= budget and delta <= fact_cap:
                    kept_facts.append(line)
                    continue
                if kept_facts:
                    break
                # Try fitting a trimmed first line within remaining fact_cap
                hdr_delta = estimate_tokens(prefix_text) - base_u
                rem_for_line = min(fact_cap, _headroom()) - hdr_delta
                if rem_for_line > 2:
                    trimmed_line = truncate_to_tokens(line, rem_for_line)
                    while trimmed_line and (
                        estimate_tokens(f"{prefix_text}{trimmed_line}") + newest_units > budget
                        or estimate_tokens(f"{prefix_text}{trimmed_line}") - base_u > fact_cap
                    ):
                        rem_for_line -= 2
                        trimmed_line = truncate_to_tokens(line, rem_for_line) if rem_for_line > 0 else ""
                    if trimmed_line:
                        kept_facts.append(trimmed_line)
                break
            if kept_facts:
                body_str = "\n".join(kept_facts)
                sys_parts.append(header + body_str)
                l1_units = estimate_tokens(body_str)

        # L2 Summary
        summary_cap = min(_headroom(), int(optional_budget * 0.28))
        _, l2_units = _append_system_block("更早对话摘要：\n", summary_text, summary_cap)

        # L3 Resume note
        resume_cap = min(_headroom(), int(optional_budget * 0.16))
        _, l3_units = _append_system_block("", resume_note, resume_cap)

        system_content = "\n\n".join(sys_parts)
        sys_units = estimate_tokens(system_content)

        # Priority 4: L4 Older history uses whatever budget strictly remains
        packed: list[dict[str, str]] = []
        l4_units = 0
        if newest_msg is not None:
            packed.append(newest_msg)
            l4_units += newest_units

            older_remaining = max(0, budget - sys_units - l4_units)
            for msg in reversed(history[:-1]):
                if older_remaining <= 8:
                    break
                per_msg_cap = max(1, min(600, int(older_remaining * 0.6)))
                text = self.private_memory.private_recall_text(msg.text) if domain == "private" else msg.text
                if not text:
                    continue
                clipped = truncate_to_tokens(text, min(per_msg_cap, older_remaining - 4))
                if not clipped:
                    break
                t = estimate_tokens(clipped) + 4
                if sys_units + l4_units + t > budget:
                    break
                packed.append({"role": msg.role, "content": clipped})
                l4_units += t
                older_remaining = max(0, budget - sys_units - l4_units)
            packed.reverse()

        if current_turn_truncated:
            self.log_event("context.current_turn_truncated", domain=domain, limit_units=budget)

        self.last_context_budget = {
            "domain": domain,
            "estimation_method": "char_weighted_heuristic",
            "limit_units": budget,
            "estimated_units": sys_units + l4_units,
            "limit_tokens": budget,
            "total_tokens": sys_units + l4_units,
            "l0_persona_tokens": l0_units,
            "l1_facts_tokens": l1_units,
            "l1_facts_count": len(kept_facts),
            "l2_summary_tokens": l2_units,
            "l3_resume_tokens": l3_units,
            "l4_history_tokens": l4_units,
            "l4_history_messages": len(packed),
            "current_turn_truncated": current_turn_truncated,
        }
        return [{"role": "system", "content": system_content}, *packed]

    def _build_public_messages(
        self, user_text: str, public_store: DomainMemoryStore
    ) -> list[dict[str, str]]:
        excluded = {self._last_user_event_id} if self._last_user_event_id else None
        pub_facts = public_store.search(user_text, limit=3, exclude_event_ids=excluded)
        summary_text, _ = public_store.latest_summary()
        messages = self._assemble_budgeted_messages(
            domain="public",
            persona_parts=[
                SHARED_PERSONA,
                "当前有旁人在场，处于公开聊天模式。只基于当前公开对话自然搭话，保持轻松友好。",
            ],
            facts=[f"- {f.content}" for f in pub_facts],
            summary_text=summary_text,
            resume_note="",
            history=self.public_history,
        )
        self.last_public_request_payload = {
            "sent": False,
            "stage": "assembled",
            "messages": [dict(m) for m in messages],
        }
        return messages

    def record_public_http_request(
        self,
        *,
        provider_mode: str,
        url: str,
        payload: dict[str, object],
        sent: bool,
        stage: str = "prepared",
        http_status: int | None = None,
        error: str | None = None,
    ) -> None:
        if self.mode != "public":
            return
        record: dict[str, object] = {
            "sent": sent,
            "stage": stage,
            "provider_mode": provider_mode,
            "url": url,
            "model": payload.get("model"),
            "temperature": payload.get("temperature"),
            "max_tokens": payload.get("max_tokens"),
            "stream": payload.get("stream"),
            "messages": payload.get("messages"),
        }
        if http_status is not None:
            record["http_status"] = http_status
        if error is not None:
            record["error"] = error
        self.last_public_request_payload = record

    def has_valid_controller_token(self, raw_token: str) -> bool:
        if not raw_token:
            return False
        stored_hash = self.private_memory.get_meta("controller_token_hash")
        if not stored_hash:
            return False
        return hmac.compare_digest(_hash_control_token(raw_token), stored_hash)

    def _build_private_messages(self, user_text: str) -> list[dict[str, str]]:
        excluded = {self._last_user_event_id} if self._last_user_event_id else None
        priv_facts = self.private_memory.search(user_text, limit=5, exclude_event_ids=excluded)
        summary_text, _ = self.private_memory.latest_summary()
        persona = [SHARED_PERSONA, "当前处于独处私聊模式。"]
        if is_question_text(user_text) and topic_query_slots(user_text):
            persona.append("按提问的主题回答，只引用该主题的已确认记忆。如果没有记下，就告诉对方。")

        resume_note = ""
        if self.suspended_private is not None:
            self._suspended_prompted_epoch = self.mode_epoch
            ctx = self.suspended_private
            resume_note = (
                f"刚才旁人短暂来过现已离开。你上次完整说完的话是：「{ctx.last_spoken_text or '（刚准备开口）'}」；"
                f"用户当时在聊：「{ctx.pending_user_text}」。"
            )
            if ctx.active_observation_summary:
                resume_note += f" 当时正在看的物品：{ctx.active_observation_summary}。"
            resume_note += " 请自然接回话题，不要把没说完的半句当成已经说过。"

        history = self.private_history
        if user_text and (not history or history[-1].role != "user" or history[-1].text != user_text):
            # A lookup after a deletion/reopen must treat the last stored row as
            # history, so it passes through the same recall filter as older rows.
            current = "用户请求管理已保存的记忆。" if extract_private_forget_ops(user_text) is not None else user_text
            history = [*history, TurnMessage(role="user", text=current, turn_id=self.turn_id, status="user_input")]
        return self._assemble_budgeted_messages(
            domain="private",
            persona_parts=persona,
            facts=[f"- [{f.source_type}] {f.content}" for f in priv_facts],
            summary_text=self.private_memory.private_recall_text(summary_text),
            resume_note=self.private_memory.private_recall_text(resume_note),
            history=history,
        )

    def build_observation_reply_messages(self, label: str, summary: str) -> list[dict[str, str]]:
        """Recall the object and the conversation it was shown in."""
        if self.mode != "private":
            raise ValueError("Visual context requires private mode")
        recent = [self.private_memory.private_recall_text(m.text) for m in self.private_history[-4:] if m.role == "user"]
        priv_facts = self.private_memory.search(f"{label} {summary}", limit=5)
        if recent:
            remembered = {f.id for f in priv_facts}
            contextual = self.private_memory.search(" ".join(reversed(recent)), limit=3, restrict_to_topic_slots=False)
            priv_facts.extend(f for f in contextual if f.id not in remembered)
        summary_text, _ = self.private_memory.latest_summary()
        obs_prompt = (
            f"用户刚刚把一个物品（{label}）举到摄像头旁边。视觉模型只看到了客观外观：「{summary}」。"
            "先说你看到了什么。如果和刚才聊的事有关，可以自然接上一句。"
            "如果视觉描述说看不清或不确定，就坦诚说看不太清、请对方再凑近一点。"
        )
        history_with_obs = [
            *self.private_history,
            TurnMessage(role="user", text=obs_prompt, turn_id=self.turn_id, status="user_input"),
        ]
        return self._assemble_budgeted_messages(
            domain="private",
            persona_parts=[SHARED_PERSONA, "当前处于独处私聊模式，正在近距离看用户举起的物品。"],
            facts=[f"- [{f.source_type}] {f.content}" for f in priv_facts[:5]],
            summary_text=self.private_memory.private_recall_text(summary_text),
            resume_note="",
            history=history_with_obs,
        )

    def begin_observation(
        self,
        obs_id: str,
        label: str,
        epoch: int,
        *,
        owner_conn_id: str = "",
        ttl_seconds: float = OBSERVATION_TTL_SECONDS,
        manual: bool = False,
    ) -> bool:
        if epoch != self.mode_epoch or self.mode != "private" or not obs_id or obs_id in self._observations:
            return False
        now = time.time()
        self._observations[obs_id] = ActiveObservation(
            obs_id=obs_id,
            label=label,
            mode_epoch=epoch,
            started_at=now,
            origin_turn_id=self.turn_id,
            owner_conn_id=owner_conn_id,
            expires_at=now + ttl_seconds,
            manual=manual,
        )
        self.log_event("obs.begin", obs_id=obs_id)
        return True

    def end_observation(self, obs_id: str) -> None:
        obs = self._observations.pop(obs_id, None)
        if obs:
            self.log_event("obs.end", obs_id=obs_id)

    def end_observations_for_connection(self, conn_id: str) -> list[str]:
        removed = [oid for oid, obs in self._observations.items() if obs.owner_conn_id == conn_id]
        for oid in removed:
            self._observations.pop(oid, None)
            self.log_event("obs.end", obs_id=oid, reason="disconnect")
        return removed

    def store_observation_candidate(
        self, obs_id: str, epoch: int, summary: str, suggested_reply: str
    ) -> bool:
        if not self.can_accept_observation(obs_id, epoch):
            return False
        obs = self._observations[obs_id]
        obs.candidate_summary = summary.strip()
        obs.candidate_reply = suggested_reply.strip()
        obs.candidate_ready = True
        return True

    def get_observation(self, obs_id: str) -> ActiveObservation | None:
        return self._observations.get(obs_id)

    def can_accept_observation(
        self, obs_id: str, epoch: int, *, owner_conn_id: str | None = None
    ) -> bool:
        obs = self._observations.get(obs_id)
        if obs is None:
            return False
        if not obs.accepted and obs.expires_at and time.time() > obs.expires_at:
            self._observations.pop(obs_id, None)
            self.log_event("obs.expired_ttl", obs_id=obs_id)
            return False
        if owner_conn_id is not None and obs.owner_conn_id and obs.owner_conn_id != owner_conn_id:
            return False
        return (
            obs.mode_epoch == self.mode_epoch
            and epoch == self.mode_epoch
            and self.mode == "private"
            and obs.origin_turn_id == self.turn_id
        )

    def commit_observation(
        self,
        obs_id: str,
        summary: str | None = None,
        epoch: int = 0,
        *,
        owner_conn_id: str | None = None,
        require_server_candidate: bool = False,
    ) -> bool:
        if not self.can_accept_observation(obs_id, epoch, owner_conn_id=owner_conn_id):
            self.log_event("obs.expired_drop", obs_id=obs_id)
            return False
        obs = self._observations[obs_id]
        if obs.accepted:
            self.log_event("obs.expired_drop", obs_id=obs_id)
            return False
        if require_server_candidate and not obs.candidate_ready:
            self.log_event("obs.unverified_drop", obs_id=obs_id)
            return False

        authoritative_summary = obs.candidate_summary if obs.candidate_ready else (summary or "").strip()
        if not authoritative_summary:
            return False

        obs.summary = authoritative_summary
        obs.accepted = True
        if not UNCERTAIN_VISION.search(authoritative_summary):
            # A category can contain several objects. Identical descriptions refresh
            # one memory; a new appearance gets its own addressable slot.
            appearance = re.sub(r"[\W_]+", "", authoritative_summary.casefold())
            digest = hashlib.sha256(appearance.encode("utf-8")).hexdigest()[:16]
            slot = f"object:{obs.label}:{digest}"
            self.private_memory.add_fact(
                fact_key=slot,
                content=f"用户展示了{obs.label}：{authoritative_summary}",
                source_type="visual_observation",
                event_id=f"obs-{obs_id}",
                slot_key=slot,
            )
        self.log_event("obs.committed", obs_id=obs_id)
        return True

    def cancel_private_compaction(self) -> None:
        self._private_recall_revision += 1
        if self.private_summary_task is not None:
            self.private_summary_task.cancel()
            self.private_summary_task = None

    def schedule_summary(self, summarize: Callable[[str, str], Awaitable[str]]) -> None:
        domain: Mode = self.mode
        history = self.private_history if domain == "private" else self.public_history
        store = self.private_memory if domain == "private" else self.public_memory
        current_task = self.private_summary_task if domain == "private" else self.public_summary_task

        if store.count_turns() < self.compact_threshold:
            return
        if current_task is not None and not current_task.done():
            return

        epoch = self.mode_epoch
        revision = self._private_recall_revision

        def current() -> bool:
            return epoch == self.mode_epoch and self.mode == domain and (domain != "private" or revision == self._private_recall_revision)

        def recalled(text: str) -> str:
            return store.private_recall_text(text) if domain == "private" else text

        watermark_id = store.get_summary_watermark_id(keep_recent=4)
        if watermark_id <= 0:
            return

        total_budget = max(1, self.max_input_tokens)
        base_overhead = summary_prompt_units("", "")
        min_viable_budget = summary_prompt_units("", "用户（片段1）：字")
        if total_budget < min_viable_budget:
            # Budget cannot even hold summary system prompt + 1 character: keep all original rows intact
            self.log_event(
                "context.summary_budget_too_small",
                domain=domain,
                limit_units=total_budget,
            )
            return

        def _clip_previous_summary(old_text: str) -> str:
            clean_old = old_text.strip()
            if not clean_old:
                return ""
            payload_budget = max(0, total_budget - base_overhead)
            old_cap = int(payload_budget * 0.30)
            if old_cap <= 0:
                return ""
            return truncate_to_tokens(clean_old, old_cap)

        def _take_lossless_chunk(full_text: str, start: int, prev_clipped: str, prefix: str) -> str:
            """Return longest non-empty slice full_text[start:end] fitting total_budget, or '' if even 1 char cannot fit."""
            lo, hi = start + 1, len(full_text)
            if summary_prompt_units(prev_clipped, f"{prefix}{full_text[start:lo]}") > total_budget:
                return ""
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if summary_prompt_units(prev_clipped, f"{prefix}{full_text[start:mid]}") <= total_budget:
                    lo = mid
                else:
                    hi = mid - 1
            return full_text[start:lo]

        async def compact_backlog() -> None:
            while current():
                candidates = store.load_oldest_turns_for_summary(
                    keep_recent=4, max_batch=16, max_row_id=watermark_id
                )
                if not candidates:
                    break
                if domain == "private":
                    candidates = [replace(item, text=recalled(item.text) or "（已忘记）") for item in candidates]

                old, count = store.latest_summary()
                old = recalled(old)
                old_clipped = _clip_previous_summary(old)
                first = candidates[0]
                first_prefix = f"{'用户' if first.role == 'user' else '角色'}："
                first_line = f"{first_prefix}{first.text}"

                # Case 1: Single turn exceeds summarizer prompt budget -> lossless sequential chunking.
                # Original row is NEVER deleted unless ALL chunks succeed cleanly.
                if summary_prompt_units(old_clipped, first_line) > total_budget:
                    running_summary = old
                    pos = 0
                    part_idx = 0
                    while pos < len(first.text):
                        if not current():
                            return
                        part_idx += 1
                        prev_clipped = _clip_previous_summary(running_summary)
                        part_prefix = f"{'用户' if first.role == 'user' else '角色'}（片段{part_idx}）："
                        chunk = _take_lossless_chunk(first.text, pos, prev_clipped, part_prefix)
                        if not chunk:
                            self.log_event(
                                "context.summary_budget_too_small",
                                domain=domain,
                                limit_units=total_budget,
                            )
                            return
                        pos += len(chunk)
                        transcript = f"{part_prefix}{chunk}"
                        try:
                            next_summary = (await summarize(prev_clipped, transcript)).strip()
                        except Exception as exc:
                            self.log_event("context.summary_failed", domain=domain, error=type(exc).__name__)
                            return
                        if not next_summary:
                            self.log_event("context.summary_empty_skipped", domain=domain)
                            return
                        running_summary = next_summary

                    if not current():
                        return
                    if store.commit_summary_and_prune(running_summary, count + 1, first.id):
                        history[:] = [msg for msg in history if msg.db_id == 0 or msg.db_id > first.id]
                        self.log_event(
                            "context.compacted",
                            domain=domain,
                            pruned_to_id=first.id,
                            batch_size=1,
                            remaining_db_turns=store.count_turns(),
                        )
                    else:
                        return
                    continue

                # Case 2: Pack as many FULL untruncated turns as fit inside total_budget
                batch = []
                lines: list[str] = []
                for item in candidates:
                    line = f"{'用户' if item.role == 'user' else '角色'}：{item.text}"
                    candidate_transcript = "\n".join([*lines, line])
                    if summary_prompt_units(old_clipped, candidate_transcript) > total_budget:
                        break
                    batch.append(item)
                    lines.append(line)

                if not batch:
                    break

                transcript = "\n".join(lines)
                max_row_id = batch[-1].id

                try:
                    summary = (await summarize(old_clipped, transcript)).strip()
                except Exception as exc:
                    self.log_event("context.summary_failed", domain=domain, error=type(exc).__name__)
                    return
                if not summary:
                    self.log_event("context.summary_empty_skipped", domain=domain)
                    return

                if not current():
                    return

                # Atomically save summary and prune ONLY rows with id <= max_row_id in one SQLite transaction
                if store.commit_summary_and_prune(summary, count + len(batch), max_row_id):
                    history[:] = [msg for msg in history if msg.db_id == 0 or msg.db_id > max_row_id]
                    self.log_event(
                        "context.compacted",
                        domain=domain,
                        pruned_to_id=max_row_id,
                        batch_size=len(batch),
                        remaining_db_turns=store.count_turns(),
                    )
                else:
                    return

        task = asyncio.create_task(compact_backlog())

        def _on_summary_done(t: asyncio.Task[None], dom: str = domain) -> None:
            if not t.cancelled() and (err := t.exception()) is not None:
                self.log_event("context.summary_failed", domain=dom, error=type(err).__name__)

        task.add_done_callback(_on_summary_done)
        if domain == "private":
            self.private_summary_task = task
        else:
            self.public_summary_task = task

    def state_snapshot(self) -> dict[str, object]:
        is_private = self.mode == "private"
        # NEVER put raw private chat text (suspended_preview) or unsanitized event details in snapshots
        return {
            "mode": self.mode,
            "mode_epoch": self.mode_epoch,
            "turn_id": self.turn_id,
            "has_suspended": self.suspended_private is not None if is_private else False,
            "suspended_preview": None,
            "controller_paired": self.has_paired_controller(),
            "last_cut_ms": self.last_cut_ms,
            "private_memory_count": self.private_memory.count() if is_private else None,
            "public_memory_count": self.public_memory.count(),
            "last_public_request_payload": self.last_public_request_payload,
            "context_budget": (
                self.last_context_budget
                if self.last_context_budget and self.last_context_budget.get("domain") == self.mode
                else None
            ),
            "recent_events": [
                sanitize_event_record(e) for e in self.event_log if e.get("mode") == self.mode
            ][-12:],
        }
