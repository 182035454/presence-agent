from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
import hmac
import json
import logging
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .provider_probe import probe_providers
from .memory import DomainMemoryStore
from .providers import ModelAdapters, SAMPLE_RATE, turn_timing
from .state import PresenceSession, sanitize_event_record

app = FastAPI(title="Presence Agent Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Presence-Admin-Token"],
)

private_memory = DomainMemoryStore(settings.data_dir / "private.db")
public_memory = DomainMemoryStore(settings.data_dir / "public.db")
session = PresenceSession(
    private_memory=private_memory,
    public_memory=public_memory,
    max_input_tokens=settings.max_input_tokens,
)
adapters = ModelAdapters(settings)

# Process-wide connection registry so a privacy.cut in any tab immediately stops all tabs
_connected_clients: dict[str, WebSocket] = {}
_active_reply_tasks: set[asyncio.Task[None]] = set()
_active_vision_tasks: dict[str, asyncio.Task[None]] = {}


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _mode_state_message(
    snap: dict[str, object],
    *,
    is_controller: bool | None = None,
    control_token: str | None = None,
) -> dict[str, object]:
    # Never include raw private chat text in broadcast or general mode.state snapshots
    clean_snap = dict(snap)
    clean_snap["suspended_preview"] = None
    msg: dict[str, object] = {
        "type": "mode.state",
        "provider_mode": settings.provider_mode,
        "endpoints": settings.endpoint_summary(),
        **clean_snap,
    }
    if is_controller is not None:
        msg["is_controller"] = is_controller
    if control_token is not None:
        msg["control_token"] = control_token
    return msg


def _is_allowed_origin(origin: str | None) -> bool:
    """Allow non-browser local clients (no Origin header) or explicitly configured local origins."""
    if not origin or not origin.strip():
        return True
    normalized = origin.strip().rstrip("/")
    allowed = {o.strip().rstrip("/") for o in settings.cors_origins if o.strip()}
    return normalized in allowed


def _is_loopback_client(request: Request) -> bool:
    host = (request.client.host if request.client else "").strip().lower()
    return host in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost", "testclient")


def _is_controller_conn(conn_id: str) -> bool:
    return session.is_controller(conn_id)


async def _broadcast_mode_state(snap: dict[str, object], fallback_ws: WebSocket | None = None) -> None:
    sent_to_fallback = False
    for cid, client in list(_connected_clients.items()):
        if client is fallback_ws:
            sent_to_fallback = True
        try:
            await client.send_json(_mode_state_message(snap, is_controller=session.is_controller(cid)))
        except Exception:
            pass
    if fallback_ws is not None and not sent_to_fallback:
        try:
            await fallback_ws.send_json(_mode_state_message(snap))
        except Exception:
            pass


def _cancel_reply_tasks() -> None:
    for task in list(_active_reply_tasks):
        task.cancel()
    _active_reply_tasks.clear()


def _cancel_all_inflight_tasks() -> None:
    _cancel_reply_tasks()
    for task in list(_active_vision_tasks.values()):
        task.cancel()
    _active_vision_tasks.clear()


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "ok": True,
        "mode": session.mode,
        "mode_epoch": session.mode_epoch,
        **settings.endpoint_summary(),
    }


@app.get("/api/health/providers")
async def provider_health(request: Request) -> dict[str, object]:
    if not _is_loopback_client(request):
        raise HTTPException(status_code=403, detail="Localhost access required")
    return await probe_providers(settings)


@app.get("/api/inspect")
async def inspect_state() -> dict[str, object]:
    # Never expose raw private memory rows, control tokens, exception details, or suspended_preview over HTTP
    snap = dict(session.state_snapshot())
    snap["suspended_preview"] = None
    snap["recent_events"] = [
        sanitize_event_record(e)
        for e in snap.get("recent_events", [])
        if isinstance(e, dict)
    ]
    snap["provider_mode"] = settings.provider_mode
    snap["endpoints"] = settings.endpoint_summary()
    snap["public_memories"] = public_memory.list_recent(5)
    return snap


@app.post("/api/control/reset")
async def reset_controller(request: Request) -> dict[str, object]:
    """Admin-secret-gated local-only controller reset (disabled by default; ordinary browser tabs cannot self-authorize)."""
    if not _is_loopback_client(request):
        raise HTTPException(status_code=403, detail="Localhost access required")
    if not _is_allowed_origin(request.headers.get("origin")):
        session.log_event("control.reset_origin_rejected")
        raise HTTPException(status_code=403, detail="Origin not allowed")

    expected_admin = settings.admin_reset_token.strip()
    provided_admin = request.headers.get("x-presence-admin-token", "").strip()
    if not expected_admin or not provided_admin or not hmac.compare_digest(provided_admin, expected_admin):
        session.log_event("control.reset_denied", reason="admin_token_required")
        raise HTTPException(
            status_code=403,
            detail="Admin reset token required; otherwise use offline CLI: python scripts/reset_controller.py --confirm",
        )

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict) or body.get("confirm") is not True:
        raise HTTPException(status_code=400, detail="Explicit confirm=true required")

    # Stop all active private tasks & observations of any revoked controller before broadcasting demotion
    prev_ctrl = session.active_controller_conn_id
    _cancel_all_inflight_tasks()
    if prev_ctrl:
        session.end_observations_for_connection(prev_ctrl)

    issue_token = bool(body.get("issue_token", False))
    new_token = session.reset_controller_pairing(issue_token=issue_token)
    await _broadcast_mode_state(session.state_snapshot())
    result: dict[str, object] = {
        "ok": True,
        "controller_paired": session.has_paired_controller(),
    }
    if new_token is not None:
        result["control_token"] = new_token
    return result


async def _voice_chunks_with_rate(
    sentence: str,
) -> AsyncIterator[tuple[int, str, int, int]]:
    # If tests monkeypatched stream_voice_pcm on the instance, honor that override cleanly
    if "stream_voice_pcm" in adapters.__dict__:
        async with aclosing(adapters.stream_voice_pcm(sentence)) as audio:
            async for offset, pcm_b64, total in audio:
                yield offset, pcm_b64, total, getattr(adapters, "last_sample_rate", SAMPLE_RATE)
        return
    async with aclosing(adapters.stream_voice_pcm_with_rate(sentence)) as audio:
        async for chunk in audio:
            yield chunk


_TIMING_FIELDS = frozenset({
    "llm_first_token_ms", "first_phrase_ms", "tts_request_ms", "tts_first_pcm_ms", "first_ws_chunk_ms",
})


async def _prefetch_phrases(sentences, current, mark, first_phrase_ready):
    """Look ahead one phrase. Only independent audio providers also prime its first PCM block."""
    opened = set()
    pending = None

    async def next_phrase(prime, *, first=False):
        if not current():
            return None
        sentence = await anext(sentences, None)
        if sentence is None or not current():
            return None
        mark("first_phrase_ms")
        if first:
            await first_phrase_ready()
            if not current():
                return None
        audio = _voice_chunks_with_rate(sentence)
        opened.add(audio)
        first_block = None
        if prime:
            first_block = await anext(audio, None)
            if first_block is None:
                raise RuntimeError("TTS returned no PCM")
        return sentence, first_block, audio

    async def chunks(first_block, audio):
        if first_block is not None:
            yield first_block
        async for chunk in audio:
            yield chunk

    async with aclosing(sentences):
        try:
            # Start SSE in the turn task immediately. Only the lookahead needs a worker.
            # Native Jingjing requests share one mutable GPU decoder. Prefetch the
            # next text, but let the current HTTP stream drain before opening another.
            prime_audio = not getattr(adapters, "uses_jingjing_chunks", False)
            item = await next_phrase(False, first=True) if current() else None
            while item is not None and current():
                sentence, first_block, audio = item
                pending = asyncio.create_task(next_phrase(prime_audio))
                async with aclosing(chunks(first_block, audio)) as stream:
                    yield sentence, stream
                await audio.aclose()
                opened.remove(audio)
                item = await pending
                pending = None
        finally:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            for audio in opened:
                await audio.aclose()


async def _stream_turn_reply(
    ws: WebSocket,
    turn_id: int,
    epoch: int,
    sentences: AsyncIterator[str],
    mode: str,
    obs_id: str | None = None,
    *,
    started_at: float | None = None,
) -> None:
    def current() -> bool:
        return (
            session.mode == mode
            and session.is_active_turn(turn_id, epoch)
            and (obs_id is None or session.can_accept_observation(obs_id, epoch))
        )

    started = perf_counter() if started_at is None else started_at
    timings = {}

    def mark(name):
        if name in _TIMING_FIELDS and name not in timings:
            timings[name] = round((perf_counter() - started) * 1000, 3)

    async def first_phrase_ready():
        if current():
            stage = {"type": "turn.stage", "mode": mode, "mode_epoch": epoch,
                     "turn_id": turn_id, "stage": "synthesizing"}
            if obs_id is not None:
                stage["obs_id"] = obs_id
            await ws.send_json(stage)

    timing_token = turn_timing.set(mark)
    try:
        async with aclosing(_prefetch_phrases(sentences, current, mark, first_phrase_ready)) as phrases:
            segment_id = 0
            async for sentence, stream in phrases:
                if not current():
                    return
                total_samples = 0
                begun = False
                tag: dict[str, object] = {}
                async with aclosing(stream) as audio:
                    async for offset, pcm_b64, total_samples, sample_rate in audio:
                        if not current():
                            return
                        mark("tts_first_pcm_ms")
                        if not begun:
                            begun = True
                            if not session.register_segments(turn_id, epoch, [sentence], stream_complete=False):
                                return
                            segment_id += 1
                            tag = {
                                "mode": mode,
                                "mode_epoch": epoch,
                                "turn_id": turn_id,
                                "segment_id": segment_id,
                            }
                            if obs_id is not None:
                                tag["obs_id"] = obs_id
                            await ws.send_json(
                                {"type": "segment.begin", **tag, "text": sentence, "sample_rate": sample_rate}
                            )
                        if not current():
                            return
                        await ws.send_json(
                            {
                                "type": "audio.chunk",
                                **tag,
                                "sample_offset": offset,
                                "pcm_b64": pcm_b64,
                                "sample_rate": sample_rate,
                            }
                        )
                        mark("first_ws_chunk_ms")
                if not total_samples:
                    raise RuntimeError("TTS returned no PCM")
                if current():
                    # Only mark stream_complete AFTER segment.end actually finishes sending without error
                    await ws.send_json({"type": "segment.end", **tag, "total_samples": total_samples})
                    if current():
                        session.mark_segment_stream_complete(turn_id, epoch, segment_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Never log raw exception message strings (may echo private prompt snippets)
        session.log_event("provider.failed", error=type(exc).__name__)
        if current():
            try:
                await ws.send_json(
                    {
                        "type": "turn.error",
                        "mode": mode,
                        "mode_epoch": epoch,
                        "turn_id": turn_id,
                        "error": type(exc).__name__,
                    }
                )
            except Exception:
                pass
    finally:
        turn_timing.reset(timing_token)
        # Explicit numeric-only allowlist, separate from the session event schema.
        logging.getLogger("uvicorn.error.presence.timing").info(
            "turn.timing epoch=%d turn=%d %s", epoch, turn_id, json.dumps(timings)
        )


async def _inspect_frame(
    ws: WebSocket, conn_id: str, obs_id: str, epoch: int, label: str, crop: str
) -> None:
    try:
        result = await adapters.inspect_object(label, crop)
        if not session.store_observation_candidate(obs_id, epoch, result.summary, result.suggested_reply):
            return
        if session.can_accept_observation(obs_id, epoch, owner_conn_id=conn_id):
            await ws.send_json(
                {
                    "type": "obs.candidate",
                    "obs_id": obs_id,
                    "mode_epoch": epoch,
                    "summary": result.summary,
                    "suggested_reply": result.suggested_reply,
                }
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        session.log_event("vision.failed", obs_id=obs_id, error=type(exc).__name__)
    finally:
        _active_vision_tasks.pop(obs_id, None)


def _track_reply_task(task: asyncio.Task[None]) -> None:
    _active_reply_tasks.add(task)

    def _done(t: asyncio.Task[None]) -> None:
        _active_reply_tasks.discard(t)
        if not t.cancelled() and (error := t.exception()):
            session.log_event("provider.failed", error=type(error).__name__)

    task.add_done_callback(_done)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    ws_headers = getattr(ws, "headers", None)
    origin = ws_headers.get("origin") if ws_headers else None
    if not _is_allowed_origin(origin):
        session.log_event("ws.origin_rejected")
        await ws.close(code=1008)
        return

    await ws.accept()
    conn_id = f"ws-{uuid4().hex[:10]}"
    _connected_clients[conn_id] = ws

    # Persisted controller claim: never read control_token from URL query string (prevents URL/log leaks).
    # First-ever connection auto-pairs when unclaimed; returning controllers authenticate via in-band control.auth.
    issued_token: str | None = None
    if not session.has_paired_controller():
        issued_token = session.claim_initial_controller(conn_id)

    is_ctrl = _is_controller_conn(conn_id)
    local_active_task: asyncio.Task[None] | None = None
    speaking_obs: str | None = None
    local_vision_tasks: dict[str, asyncio.Task[None]] = {}

    await ws.send_json(
        _mode_state_message(
            session.state_snapshot(),
            is_controller=is_ctrl,
            control_token=issued_token if is_ctrl else None,
        )
    )

    try:
        while True:
            msg = await ws.receive_json()
            received_at = perf_counter()
            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type")
            epoch = _safe_int(msg.get("mode_epoch"), 0)
            obs_id = str(msg.get("obs_id", "")).strip()

            if msg_type == "control.auth":
                provided_token = str(msg.get("control_token", "")).strip()
                if session.authenticate_controller(
                    conn_id,
                    provided_token,
                    active_connections=set(_connected_clients.keys()),
                ):
                    await _broadcast_mode_state(session.state_snapshot(), fallback_ws=ws)
                else:
                    reason = (
                        "controller_online"
                        if session.active_controller_conn_id in _connected_clients
                        and session.active_controller_conn_id != conn_id
                        else "invalid_token"
                    )
                    await ws.send_json(
                        {
                            "type": "control.denied",
                            "action": "control.auth",
                            "reason": reason,
                            "mode_epoch": session.mode_epoch,
                        }
                    )
                continue

            if msg_type == "privacy.cut":
                # Fail-safe: ANY connected client may trigger an emergency cut to public mode
                if epoch != session.mode_epoch or session.mode == "public":
                    continue
                _cancel_all_inflight_tasks()
                local_active_task = None
                local_vision_tasks.clear()
                speaking_obs = None
                reported_turn = _safe_int(msg.get("turn_id"), session.turn_id)
                # Only trust last_full_segment_id reported by the active private controller
                last_full = (
                    _safe_int(msg.get("last_full_segment_id"), 0)
                    if _is_controller_conn(conn_id) and reported_turn == session.turn_id
                    else 0
                )
                raw_cut_ms = msg.get("local_cut_ms")
                local_cut_ms = float(raw_cut_ms) if isinstance(raw_cut_ms, (int, float)) else None
                snap = session.cut_to_public(
                    last_full_segment_id=last_full,
                    local_cut_ms=local_cut_ms,
                )
                await _broadcast_mode_state(snap, fallback_ws=ws)

            elif msg_type == "resume.private":
                if not _is_controller_conn(conn_id):
                    session.log_event("control.denied", action="resume.private", conn_id=conn_id)
                    await ws.send_json({"type": "control.denied", "action": "resume.private", "mode_epoch": session.mode_epoch})
                    continue
                if session.mode != "public" or epoch != session.mode_epoch:
                    continue
                _cancel_all_inflight_tasks()
                local_active_task = None
                local_vision_tasks.clear()
                speaking_obs = None
                snap = session.resume_private(epoch)
                await _broadcast_mode_state(snap, fallback_ws=ws)

            elif msg_type == "turn.interrupt":
                if not _is_controller_conn(conn_id):
                    await ws.send_json({"type": "control.denied", "action": msg_type, "mode_epoch": session.mode_epoch})
                    continue
                interrupted = _safe_int(msg.get("turn_id"), 0)
                if not session.is_active_turn(interrupted, epoch):
                    continue
                # Retire the old tag before yielding. start_reply_turn clears only pending
                # segments; the acknowledged prefix is already committed by playback.ack.
                session.start_reply_turn()
                _cancel_reply_tasks()
                local_active_task = None
                speaking_obs = None
                await ws.send_json({"type": "turn.interrupted", "turn_id": interrupted, "mode_epoch": epoch})

            elif msg_type == "playback.ack":
                if session.mode == "private" and not _is_controller_conn(conn_id):
                    continue
                status = msg.get("status")
                if status not in ("spoken", "aborted_partial"):
                    continue
                accepted = session.record_playback_ack(
                    epoch=epoch,
                    turn_id=_safe_int(msg.get("turn_id"), 0),
                    segment_id=_safe_int(msg.get("segment_id"), 0),
                    status=status,
                )
                if accepted:
                    session.schedule_summary(adapters.summarize_private)

            elif msg_type == "user.message":
                if session.mode == "private" and not _is_controller_conn(conn_id):
                    session.log_event("control.denied", action="user.message", conn_id=conn_id)
                    await ws.send_json({"type": "control.denied", "action": "user.message", "mode_epoch": session.mode_epoch})
                    continue
                text = str(msg.get("text", "")).strip()
                if not text:
                    continue
                turn_id = session.start_user_turn(text, epoch)
                if turn_id is None:
                    continue
                _cancel_reply_tasks()
                for task in local_vision_tasks.values():
                    task.cancel()
                local_vision_tasks.clear()
                speaking_obs = None

                # Snapshot mode, epoch, and messages atomically BEFORE any await
                turn_mode = session.mode
                turn_epoch = session.mode_epoch
                messages = session.build_chat_messages(text)
                session.schedule_summary(adapters.summarize_private)

                def _can_send(tid: int = turn_id, ep: int = turn_epoch, dm: str = turn_mode) -> bool:
                    return session.mode == dm and session.is_active_turn(tid, ep)

                async def _on_http(
                    url: str,
                    payload: dict[str, object],
                    sent: bool,
                    stage: str = "prepared",
                    http_status: int | None = None,
                    error: str | None = None,
                    dm: str = turn_mode,
                    ep: int = turn_epoch,
                    tid: int = turn_id,
                ) -> None:
                    if dm == "public" and session.mode == "public" and session.is_active_turn(tid, ep):
                        session.record_public_http_request(
                            provider_mode=settings.provider_mode,
                            url=url,
                            payload=payload,
                            sent=sent,
                            stage=stage,
                            http_status=http_status,
                            error=error,
                        )
                        try:
                            await ws.send_json(
                                _mode_state_message(session.state_snapshot(), is_controller=_is_controller_conn(conn_id))
                            )
                        except Exception:
                            pass

                local_active_task = asyncio.create_task(
                    _stream_turn_reply(
                        ws,
                        turn_id=turn_id,
                        epoch=turn_epoch,
                        sentences=adapters.generate_reply(
                            messages,
                            mode=turn_mode,
                            should_send=_can_send,
                            on_http_request=_on_http,
                        ),
                        mode=turn_mode,
                        started_at=received_at,
                    )
                )
                _track_reply_task(local_active_task)
                await ws.send_json(_mode_state_message(session.state_snapshot(), is_controller=_is_controller_conn(conn_id)))

            elif msg_type == "obs.begin":
                if not _is_controller_conn(conn_id):
                    continue
                session.begin_observation(
                    obs_id=obs_id,
                    label=str(msg.get("label", "物品")),
                    epoch=epoch,
                    owner_conn_id=conn_id,
                )

            elif msg_type == "obs.end":
                if not _is_controller_conn(conn_id) or epoch != session.mode_epoch:
                    continue
                session.end_observation(obs_id)
                if task := local_vision_tasks.pop(obs_id, None):
                    task.cancel()
                if task := _active_vision_tasks.pop(obs_id, None):
                    task.cancel()
                if speaking_obs == obs_id and local_active_task:
                    local_active_task.cancel()
                    speaking_obs = None

            elif msg_type == "obs.frame":
                if not _is_controller_conn(conn_id):
                    continue
                label = str(msg.get("label", "物品"))
                crop_b64 = str(msg.get("crop_b64", ""))
                if (
                    not session.can_accept_observation(obs_id, epoch, owner_conn_id=conn_id)
                    or obs_id in _active_vision_tasks
                ):
                    continue
                task = asyncio.create_task(_inspect_frame(ws, conn_id, obs_id, epoch, label, crop_b64))
                local_vision_tasks[obs_id] = task
                _active_vision_tasks[obs_id] = task

            elif msg_type == "obs.accept":
                if not _is_controller_conn(conn_id):
                    continue
                # Ignore client-supplied summary/reply; commit only authoritative server-generated candidate
                obs = session.get_observation(obs_id)
                if not obs or not session.commit_observation(
                    obs_id,
                    epoch=epoch,
                    owner_conn_id=conn_id,
                    require_server_candidate=True,
                ):
                    continue
                if local_active_task:
                    local_active_task.cancel()
                speaking_obs = obs_id
                turn_id = session.start_reply_turn()
                obs.origin_turn_id = turn_id

                obs_messages = session.build_observation_reply_messages(obs.label, obs.summary)
                sentences_iter: AsyncIterator[str] = adapters.generate_reply(
                    obs_messages,
                    mode="private",
                    should_send=lambda tid=turn_id, ep=epoch, oid=obs_id: (
                        session.is_active_turn(tid, ep) and session.can_accept_observation(oid, ep)
                    ),
                )
                local_active_task = asyncio.create_task(
                    _stream_turn_reply(ws, turn_id, epoch, sentences_iter, "private", obs_id, started_at=received_at)
                )
                _track_reply_task(local_active_task)
    except WebSocketDisconnect:
        pass
    finally:
        _connected_clients.pop(conn_id, None)
        # Release active conn binding while keeping persisted controller_token_hash in SQLite
        session.release_controller_connection(conn_id)
        session.end_observations_for_connection(conn_id)
        tasks: list[asyncio.Task[None]] = []
        for oid, task in list(local_vision_tasks.items()):
            _active_vision_tasks.pop(oid, None)
            tasks.append(task)
        if local_active_task and local_active_task in _active_reply_tasks:
            _active_reply_tasks.discard(local_active_task)
            tasks.append(local_active_task)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
