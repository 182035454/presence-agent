from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, asynccontextmanager
import hmac
import json
import logging
import math
import secrets
import httpx
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import is_loopback_url, settings
from .emotion import infer_emotion
from .local_stt import handle_local_stt
from .provider_probe import probe_providers
from .memory import DomainMemoryStore
from .providers import ModelAdapters, SAMPLE_RATE, turn_timing
from .state import OBSERVATION_TTL_SECONDS, PresenceSession, sanitize_event_record

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        _cancel_all_inflight_tasks()
        session.cancel_private_compaction()
        if session.public_summary_task is not None:
            session.public_summary_task.cancel()
            session.public_summary_task = None


app = FastAPI(title="Presence Agent Backend", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Presence-Admin-Token", "X-Control-Token"],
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
_ws_send_locks: dict[int, asyncio.Lock] = {}
# Per-tab public listening credentials never enter storage or shared snapshots.
_public_stt_grants: dict[str, tuple[int, bool, str]] = {}
_active_reply_tasks: set[asyncio.Task[None]] = set()
_reply_speakers: dict[asyncio.Task, asyncio.Task] = {}
_active_vision_tasks: dict[str, asyncio.Task[None]] = {}
_active_public_reply: tuple[str, int, int] | None = None
_MAX_USER_TEXT_CHARS = 8000
_MAX_OBS_ID_CHARS = 64
_MAX_CROP_B64_CHARS = 4 * 1024 * 1024
_MAX_CONCURRENT_VISION_PER_CONN = 2


def _safe_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    if value < -(2**62) or value > 2**62:
        return default
    return value


def _safe_str(value: object, *, max_len: int = _MAX_USER_TEXT_CHARS) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:max_len]


def _safe_cut_ms(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) and 0.0 <= val <= 600_000.0 else None


def _can_claim_local_ws(ws: WebSocket, origin: str | None) -> bool:
    if isinstance(ws, WebSocket) and not _is_loopback_client(ws):
        return False
    peer = getattr(ws, "client", None)
    if peer is not None and not _is_loopback_client(ws):
        return False
    if origin and not is_loopback_url(origin):
        return False
    return True


def _redact_private_metadata(snap: dict[str, object]) -> None:
    snap["private_memory_count"] = None
    snap["has_suspended"] = False
    snap["context_budget"] = None
    snap["recent_events"] = []


async def _ws_send_json(
    ws: WebSocket, payload: dict[str, object], *, should_send: Callable[[], bool] | None = None,
) -> bool:
    lock = _ws_send_locks.setdefault(id(ws), asyncio.Lock())
    try:
        async with lock:
            if should_send is not None and not should_send():
                return False
            await ws.send_json(payload)
        return True
    except (WebSocketDisconnect, RuntimeError, ConnectionError):
        return False


def _mode_state_message(
    snap: dict[str, object],
    *,
    is_controller: bool | None = None,
    control_token: str | None = None,
    connection_id: str | None = None,
) -> dict[str, object]:
    # Never include raw private chat text in broadcast or general mode.state snapshots
    clean_snap = dict(snap)
    clean_snap["suspended_preview"] = None
    if clean_snap.get("mode") == "private" and is_controller is False:
        _redact_private_metadata(clean_snap)
    msg: dict[str, object] = {
        "type": "mode.state",
        "provider_mode": settings.provider_mode,
        "endpoints": settings.endpoint_summary(),
        **clean_snap,
        "controller_online": session.active_controller_conn_id in _connected_clients,
    }
    if is_controller is not None:
        msg["is_controller"] = is_controller
    if control_token is not None:
        msg["control_token"] = control_token
    if connection_id is not None:
        client = _connected_clients.get(connection_id)
        snap_epoch = snap.get("mode_epoch")
        if (snap.get("mode") == "public" and isinstance(snap_epoch, int)
                and snap_epoch == session.mode_epoch and client is not None and _is_loopback_client(client)):
            scope = (snap_epoch, session.is_controller(connection_id))
            grant = _public_stt_grants.get(connection_id)
            if grant is None or grant[:2] != scope:
                grant = (*scope, connection_id + "." + secrets.token_urlsafe(32))
                _public_stt_grants[connection_id] = grant
            msg["public_stt_token"] = grant[2]
        elif snap.get("mode") != "public":
            _public_stt_grants.pop(connection_id, None)
    return msg


def _is_allowed_origin(origin: str | None) -> bool:
    """Allow non-browser local clients (no Origin header) or explicitly configured local origins."""
    if not origin or not origin.strip():
        return True
    normalized = origin.strip().rstrip("/")
    allowed = {o.strip().rstrip("/") for o in settings.cors_origins if o.strip()}
    return normalized in allowed


def _is_loopback_client(request: Request | WebSocket) -> bool:
    peer = getattr(request, "client", None)
    host = (peer.host if peer else "").strip().lower()
    return host in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost", "testclient")


def _is_controller_conn(conn_id: str) -> bool:
    return session.is_controller(conn_id)


async def _broadcast_mode_state(snap: dict[str, object], fallback_ws: WebSocket | None = None) -> None:
    sent_to_fallback = False
    snap_epoch = snap.get("mode_epoch")

    def current() -> bool:
        return not isinstance(snap_epoch, int) or session.mode_epoch == snap_epoch

    for cid, client in list(_connected_clients.items()):
        if not current():
            return
        if client is fallback_ws:
            sent_to_fallback = True
        await _ws_send_json(client, _mode_state_message(snap, is_controller=session.is_controller(cid), connection_id=cid),
                            should_send=current)
    if fallback_ws is not None and not sent_to_fallback and current():
        await _ws_send_json(fallback_ws, _mode_state_message(snap, is_controller=False), should_send=current)


def _cancel_reply_task(task: asyncio.Task) -> None:
    # Cancel both transports in the same event-loop tick. Waiting for the
    # model's generator to close first can leave the previous TTS request open.
    if (speaker := _reply_speakers.pop(task, None)) is not None:
        speaker.cancel()
    task.cancel()


def _cancel_reply_tasks() -> None:
    for task in list(_active_reply_tasks):
        _cancel_reply_task(task)
    _active_reply_tasks.clear()


def _reply_busy() -> bool:
    return session.awaiting_playback() or any(not task.done() for task in _active_reply_tasks)


async def _single_sentence(text: str) -> AsyncIterator[str]:
    yield text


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


@app.post("/api/stt/transcribe")
async def transcribe(request: Request):
    origin = request.headers.get("origin")
    if not _is_loopback_client(request) or not _is_allowed_origin(origin) or (origin and not is_loopback_url(origin)):
        raise HTTPException(status_code=403, detail="Local controller required")
    conn_id = session.active_controller_conn_id
    epoch = session.mode_epoch
    modes = request.query_params.getlist("mode")
    public = modes == ["public"]

    def authorized(token: str, requested_epoch: int) -> bool:
        if session.mode_epoch != epoch or requested_epoch != epoch:
            return False
        if public and session.mode == "public":
            sender = token.partition(".")[0]
            grant = _public_stt_grants.get(sender)
            return (grant is not None and sender in _connected_clients
                    and grant[:2] == (epoch, session.is_controller(sender))
                    and hmac.compare_digest(token, grant[2]))
        return (modes in ([], ["private"]) and session.mode == "private"
                and conn_id in _connected_clients and session.controller_token_matches(conn_id, token))

    return await handle_local_stt(request, settings, authorize=authorized, default_epoch=None if public else epoch)


@app.get("/api/inspect")
async def inspect_state(request: Request) -> dict[str, object]:
    if not _is_loopback_client(request):
        raise HTTPException(status_code=403, detail="Localhost access required")
    # Never expose raw private memory rows, control tokens, exception details, or suspended_preview over HTTP
    snap = dict(session.state_snapshot())
    snap["suspended_preview"] = None
    snap["controller_online"] = session.active_controller_conn_id in _connected_clients
    provided_token = request.headers.get("x-control-token", "").strip()
    if snap.get("mode") == "private" and session.has_paired_controller() and not session.has_valid_controller_token(provided_token):
        _redact_private_metadata(snap)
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


async def _prefetch_phrases(sentences, current, voice_for_phrase, prime_audio):
    """Look ahead one phrase. Only independent audio providers also prime its first PCM block."""
    opened = set()
    pending = None

    async def next_phrase(prime):
        if not current():
            return None
        sentence = await anext(sentences, None)
        if sentence is None or not current():
            return None
        audio = voice_for_phrase(sentence)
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
            item = await next_phrase(False) if current() else None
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
                try:
                    await audio.aclose()
                except Exception:
                    pass


def _provider_error(exc: Exception, source: str) -> dict[str, str]:
    service = "语音服务" if source == "tts" else "对话模型"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        detail = {
            401: "密钥无效，请检查服务配置", 403: "没有访问权限，请检查服务配置",
            429: "请求过于频繁或额度已用完，请稍后再试",
            500: "服务内部出错，请稍后再试", 502: "上游服务连接失败，请稍后再试",
            503: "服务暂时不可用，请稍后再试", 504: "上游服务响应超时，请稍后再试",
        }.get(status, "服务未能完成请求，请检查配置或稍后再试")
        code, message = f"http_{status}", f"{service}返回 HTTP {status}，{detail}。"
    elif isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        code, message = "timeout", f"{service}响应超时，请稍后再试。"
    elif isinstance(exc, (httpx.NetworkError, ConnectionError)):
        code, message = "connection_failed", f"连接不上{service}，请检查服务是否已启动及地址是否正确。"
    else:
        code, message = "unavailable", f"{service}暂时无法完成请求，请稍后再试。"
    if source == "tts":
        message = f"语音合成失败，已保留文字回复。{message}"
    return {"source": source, "error_code": f"{source}_{code}", "error": type(exc).__name__, "message": message}


async def _stream_turn_reply(
    ws: WebSocket,
    turn_id: int,
    epoch: int,
    sentences: AsyncIterator[str],
    mode: str,
    obs_id: str | None = None,
    *,
    started_at: float | None = None,
    owner_conn_id: str | None = None,
    client_req_id: str | None = None,
) -> None:
    def current() -> bool:
        return (
            session.mode == mode
            and session.is_active_turn(turn_id, epoch)
            and (mode != "private" or owner_conn_id is None or session.is_controller(owner_conn_id))
            and (obs_id is None or session.can_accept_observation(obs_id, epoch))
        )

    started = perf_counter() if started_at is None else started_at
    timings = {}

    def mark(name):
        if name in _TIMING_FIELDS and name not in timings:
            timings[name] = round((perf_counter() - started) * 1000, 3)

    scope = {"mode": mode, "mode_epoch": epoch, "turn_id": turn_id}
    if obs_id is not None:
        scope["obs_id"] = obs_id
    if client_req_id is not None:
        scope["client_req_id"] = client_req_id
    # The model has a bounded reply length. Queue text only; the separate audio
    # consumer holds at most one additional PCM block and never opens two Jingjing streams.
    ready: asyncio.Queue[str | None] = asyncio.Queue()
    text_count = 0
    audio_count = 0
    chat_failed = False
    tts_failed = False
    client_gone = False

    async def send_frame(payload: dict[str, object]) -> bool:
        nonlocal client_gone
        ok = await _ws_send_json(ws, payload, should_send=current)
        if not ok:
            client_gone = True
        return ok

    async def report(exc, source):
        if client_gone:
            return
        session.log_event("provider.failed", error=type(exc).__name__)
        if current():
            await send_frame({"type": "turn.error", **scope, **_provider_error(exc, source)})

    async def publish_text():
        nonlocal text_count, chat_failed
        try:
            async with aclosing(sentences):
                if not current() or client_gone:
                    return
                async for sentence in sentences:
                    if not current() or client_gone:
                        break
                    if text_count == 0:
                        mark("first_phrase_ms")
                        if not await send_frame({"type": "turn.stage", **scope, "stage": "synthesizing"}):
                            break
                        if not current():
                            break
                    text_count += 1
                    if not await send_frame({"type": "segment.text", **scope, "segment_id": text_count, "text": sentence,
                                             "emotion": infer_emotion(sentence)}):
                        break
                    if not current():
                        break
                    ready.put_nowait(sentence)
        except Exception as exc:
            chat_failed = True
            if current():
                session.playback_stopped()
            await report(exc, "chat")
        finally:
            ready.put_nowait(None)

    async def queued_phrases():
        while (sentence := await ready.get()) is not None:
            yield sentence

    async def play_audio():
        nonlocal audio_count
        prime_audio = not getattr(adapters, "uses_jingjing_chunks", False)
        async with aclosing(_prefetch_phrases(queued_phrases(), current, _voice_chunks_with_rate, prime_audio)) as phrases:
            segment_id = 0
            async for sentence, stream in phrases:
                if not current() or client_gone or chat_failed:
                    return
                total_samples = 0
                begun = False
                tag: dict[str, object] = {}
                async with aclosing(stream) as audio:
                    async for offset, pcm_b64, total_samples, sample_rate in audio:
                        if not current() or client_gone or chat_failed:
                            return
                        mark("tts_first_pcm_ms")
                        if not begun:
                            begun = True
                            if not session.register_segments(turn_id, epoch, [sentence], stream_complete=False):
                                return
                            segment_id += 1
                            tag = {**scope, "segment_id": segment_id}
                            if not await send_frame(
                                {"type": "segment.begin", **tag, "text": sentence, "sample_rate": sample_rate,
                                 "emotion": infer_emotion(sentence)}
                            ):
                                return
                        if not current() or client_gone or chat_failed:
                            return
                        if not await send_frame(
                            {
                                "type": "audio.chunk",
                                **tag,
                                "sample_offset": offset,
                                "pcm_b64": pcm_b64,
                                "sample_rate": sample_rate,
                            }
                        ):
                            return
                        mark("first_ws_chunk_ms")
                if not total_samples:
                    raise RuntimeError("TTS returned no PCM")
                if current() and not client_gone and not chat_failed:
                    # Only mark stream_complete AFTER segment.end actually finishes sending without error
                    if await send_frame({"type": "segment.end", **tag, "total_samples": total_samples}) and current():
                        audio_count = segment_id
                        session.mark_segment_stream_complete(turn_id, epoch, segment_id)

    async def deliver_audio():
        nonlocal tts_failed
        try:
            await play_audio()
        except Exception as exc:
            tts_failed = True
            if session.is_active_turn(turn_id, epoch):
                session.playback_stopped()
            await report(exc, "tts")

    timing_token = turn_timing.set(mark)
    owner = asyncio.current_task()
    speaker = asyncio.create_task(deliver_audio())
    _reply_speakers[owner] = speaker
    try:
        await publish_text()  # Dispatch the model immediately in this turn.
        if chat_failed or client_gone:
            speaker.cancel()
            await asyncio.gather(speaker, return_exceptions=True)
        else:
            await asyncio.shield(speaker)
        if current() and not client_gone and not chat_failed:
            done_payload: dict[str, object] = {
                "type": "turn.done",
                **scope,
                "segment_count": text_count,
            }
            if tts_failed:
                # The text stream still completes after the voice error.
                done_payload["failed"] = True
                done_payload["audio_segments"] = audio_count
            await send_frame(done_payload)
    finally:
        if _reply_speakers.pop(owner, None) is not None:
            speaker.cancel()
        await asyncio.gather(speaker, return_exceptions=True)
        turn_timing.reset(timing_token)
        # Explicit numeric-only allowlist, separate from the session event schema.
        logging.getLogger("uvicorn.error.presence.timing").info(
            "turn.timing epoch=%d turn=%d %s", epoch, turn_id, json.dumps(timings)
        )


async def _inspect_frame(
    ws: WebSocket, conn_id: str, obs_id: str, epoch: int, label: str, crop: str
) -> None:
    def current() -> bool:
        return session.is_controller(conn_id) and session.can_accept_observation(obs_id, epoch, owner_conn_id=conn_id)

    try:
        try:
            result = await adapters.inspect_object(label, crop)
        except Exception as exc:
            session.log_event("vision.failed", obs_id=obs_id, error=type(exc).__name__)
            await _ws_send_json(ws, {"type": "obs.error", "obs_id": obs_id, "mode_epoch": epoch},
                                should_send=current)
            return
        if current() and session.store_observation_candidate(obs_id, epoch, result.summary, result.suggested_reply):
            await _ws_send_json(
                ws,
                {
                    "type": "obs.candidate",
                    "obs_id": obs_id,
                    "mode_epoch": epoch,
                    "summary": result.summary,
                    "suggested_reply": result.suggested_reply,
                },
                should_send=current,
            )
    except OSError:
        # Transport failure while delivering a vision result is a disconnect.
        pass
    finally:
        if _active_vision_tasks.get(obs_id) is asyncio.current_task():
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
    # First-ever connection auto-pairs ONLY from loopback; returning controllers authenticate via in-band control.auth.
    issued_token: str | None = None
    local_peer = _can_claim_local_ws(ws, origin)
    if not session.has_paired_controller() and local_peer:
        issued_token = session.claim_initial_controller(conn_id)

    is_ctrl = _is_controller_conn(conn_id)
    local_active_task: asyncio.Task[None] | None = None
    public_reply: tuple[int, int] | None = None
    speaking_obs: str | None = None
    local_vision_tasks: dict[str, asyncio.Task[None]] = {}

    try:
        if not await _ws_send_json(
            ws,
            _mode_state_message(session.state_snapshot(), is_controller=is_ctrl,
                                control_token=issued_token if is_ctrl else None, connection_id=conn_id)
        ):
            return
        while True:
            try:
                msg = await ws.receive_json()
            except WebSocketDisconnect:
                break
            except (json.JSONDecodeError, KeyError, ValueError, RecursionError, UnicodeDecodeError):
                session.log_event("ws.invalid_frame", conn_id=conn_id)
                try:
                    await ws.close(code=1003)
                except Exception:
                    pass
                break
            received_at = perf_counter()
            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type")
            if not isinstance(msg_type, str):
                continue
            epoch = _safe_int(msg.get("mode_epoch"), 0)
            obs_id = _safe_str(msg.get("obs_id"), max_len=_MAX_OBS_ID_CHARS)

            if msg_type == "control.reclaim":
                if not local_peer:
                    reason = "loopback_required"
                else:
                    token = session.reclaim_controller(conn_id, set(_connected_clients))
                    if token is not None:
                        await _ws_send_json(ws, {"type": "control.granted", "control_token": token,
                                            "mode_epoch": session.mode_epoch})
                        await _broadcast_mode_state(session.state_snapshot())
                        continue
                    reason = "controller_online"
                await _ws_send_json(ws, {"type": "control.denied", "action": msg_type, "reason": reason,
                                    "controller_online": session.active_controller_conn_id in _connected_clients,
                                    "mode_epoch": session.mode_epoch})
                continue

            if msg_type == "control.auth":
                provided_token = _safe_str(msg.get("control_token"), max_len=256)
                if local_peer and session.authenticate_controller(
                    conn_id,
                    provided_token,
                    active_connections=set(_connected_clients.keys()),
                ):
                    await _broadcast_mode_state(session.state_snapshot(), fallback_ws=ws)
                else:
                    reason = (
                        "loopback_required" if not local_peer else
                        "controller_online" if session.active_controller_conn_id in _connected_clients
                        and session.active_controller_conn_id != conn_id
                        else "invalid_token"
                    )
                    await _ws_send_json(
                        ws,
                        {
                            "type": "control.denied",
                            "action": "control.auth",
                            "reason": reason,
                            "mode_epoch": session.mode_epoch,
                        }
                    )
                continue

            if msg_type == "privacy.cut":
                # Any loopback tab may trigger an emergency cut to public mode.
                if not local_peer:
                    session.log_event("control.denied", action=msg_type, reason="loopback_required", conn_id=conn_id)
                    await _ws_send_json(ws, {"type": "control.denied", "action": msg_type,
                                             "reason": "loopback_required", "mode_epoch": session.mode_epoch})
                    continue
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
                local_cut_ms = _safe_cut_ms(msg.get("local_cut_ms"))
                snap = session.cut_to_public(
                    last_full_segment_id=last_full,
                    local_cut_ms=local_cut_ms,
                )
                await _broadcast_mode_state(snap, fallback_ws=ws)

            elif msg_type == "resume.private":
                if not _is_controller_conn(conn_id):
                    session.log_event("control.denied", action="resume.private", conn_id=conn_id)
                    await _ws_send_json(ws, {"type": "control.denied", "action": "resume.private", "mode_epoch": session.mode_epoch})
                    continue
                if session.mode != "public" or epoch != session.mode_epoch:
                    continue
                _cancel_all_inflight_tasks()
                local_active_task = None
                local_vision_tasks.clear()
                speaking_obs = None
                snap = session.resume_private(epoch)
                await _broadcast_mode_state(snap, fallback_ws=ws)

            elif msg_type in ("memory.list", "memory.delete"):
                if session.mode != "private" or epoch != session.mode_epoch or not _is_controller_conn(conn_id):
                    await _ws_send_json(ws, {"type": "control.denied", "action": msg_type, "mode_epoch": session.mode_epoch})
                    continue
                if msg_type == "memory.delete":
                    key = msg.get("slot_key")
                    if not isinstance(key, str) or not key.strip():
                        await _ws_send_json(ws, {"type": "control.denied", "action": msg_type, "mode_epoch": epoch})
                        continue
                    if key.startswith("pref:"):
                        key = "private_chat:slot:" + key
                    elif key.startswith("object:"):
                        key = "visual_observation:slot:" + key
                    if session.private_memory.delete_private_memory(key):
                        session.cancel_private_compaction()
                        if _reply_busy():
                            previous = session.turn_id
                            _cancel_reply_tasks()
                            session.start_reply_turn()
                            await _ws_send_json(ws, {"type": "turn.interrupted", "turn_id": previous, "mode_epoch": epoch})
                if session.mode != "private" or epoch != session.mode_epoch or not _is_controller_conn(conn_id):
                    continue
                await _ws_send_json(ws, {"type": "memory.items", "mode": "private", "mode_epoch": epoch,
                                         "items": session.private_memory.list_private_memories()},
                                    should_send=lambda: session.mode == "private" and epoch == session.mode_epoch
                                    and _is_controller_conn(conn_id))
                if msg_type == "memory.delete":
                    await _ws_send_json(ws, _mode_state_message(
                        session.state_snapshot(), is_controller=_is_controller_conn(conn_id), connection_id=conn_id,
                    ))

            elif msg_type == "turn.interrupt":
                interrupted = _safe_int(msg.get("turn_id"), 0)
                own_public_reply = session.mode == "public" and public_reply == (epoch, interrupted)
                if not _is_controller_conn(conn_id) and not own_public_reply:
                    await _ws_send_json(ws, {"type": "control.denied", "action": msg_type, "mode_epoch": session.mode_epoch})
                    continue
                if not session.is_active_turn(interrupted, epoch):
                    continue
                # Retire the old tag before yielding. start_reply_turn clears only pending
                # segments; the acknowledged prefix is already committed by playback.ack.
                session.start_reply_turn()
                _cancel_reply_tasks()
                local_active_task = None
                speaking_obs = None
                await _ws_send_json(ws, {"type": "turn.interrupted", "turn_id": interrupted, "mode_epoch": epoch})

            elif msg_type == "playback.ack":
                ack_turn = _safe_int(msg.get("turn_id"), 0)
                if session.mode == "private" and not _is_controller_conn(conn_id):
                    continue
                if session.mode == "public" and not _is_controller_conn(conn_id) and public_reply != (epoch, ack_turn):
                    continue
                status = msg.get("status")
                if status not in ("spoken", "aborted_partial"):
                    continue
                accepted = session.record_playback_ack(
                    epoch=epoch,
                    turn_id=ack_turn,
                    segment_id=_safe_int(msg.get("segment_id"), 0),
                    status=status,
                )
                if accepted:
                    session.schedule_summary(adapters.summarize_private)

            elif msg_type == "user.message":
                global _active_public_reply
                if session.mode == "private" and not _is_controller_conn(conn_id):
                    session.log_event("control.denied", action="user.message", conn_id=conn_id)
                    await _ws_send_json(ws, {"type": "control.denied", "action": "user.message", "mode_epoch": session.mode_epoch})
                    continue
                text = _safe_str(msg.get("text"), max_len=_MAX_USER_TEXT_CHARS)
                if not text:
                    continue
                req_id = msg.get("client_req_id")
                client_req_id = req_id if isinstance(req_id, str) and 0 < len(req_id) <= 128 else None
                prev_public = _active_public_reply if session.mode == "public" and _reply_busy() else None
                turn_id = session.start_user_turn(text, epoch)
                if turn_id is None:
                    continue
                _cancel_reply_tasks()
                for oid, task in list(local_vision_tasks.items()):
                    task.cancel()
                    if _active_vision_tasks.get(oid) is task:
                        _active_vision_tasks.pop(oid, None)
                local_vision_tasks.clear()
                speaking_obs = None

                # Snapshot mode, epoch, and messages atomically BEFORE any await
                turn_mode = session.mode
                turn_epoch = session.mode_epoch
                public_reply = (turn_epoch, turn_id) if turn_mode == "public" else None
                _active_public_reply = (conn_id, turn_epoch, turn_id) if turn_mode == "public" else None
                forget_reply = session.last_forget_reply
                messages = [] if forget_reply else session.build_chat_messages(text)
                session.schedule_summary(adapters.summarize_private)

                def _can_send(tid: int = turn_id, ep: int = turn_epoch, dm: str = turn_mode) -> bool:
                    return (session.mode == dm and session.is_active_turn(tid, ep)
                            and (dm != "private" or session.is_controller(conn_id)))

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
                        await _ws_send_json(
                            ws,
                            _mode_state_message(
                                session.state_snapshot(),
                                is_controller=_is_controller_conn(conn_id),
                                connection_id=conn_id,
                            ),
                        )

                local_active_task = asyncio.create_task(
                    _stream_turn_reply(
                        ws,
                        turn_id=turn_id,
                        epoch=turn_epoch,
                        sentences=_single_sentence(forget_reply) if forget_reply else adapters.generate_reply(
                            messages,
                            mode=turn_mode,
                            should_send=_can_send,
                            on_http_request=_on_http,
                        ),
                        mode=turn_mode,
                        started_at=received_at,
                        owner_conn_id=conn_id,
                        client_req_id=client_req_id,
                    )
                )
                _track_reply_task(local_active_task)
                snap = _mode_state_message(
                    session.state_snapshot(), is_controller=_is_controller_conn(conn_id), connection_id=conn_id
                )
                if client_req_id is not None:
                    snap["client_req_id"] = client_req_id
                if prev_public and prev_public[0] != conn_id and prev_public[1] == epoch:
                    displaced_ws = _connected_clients.get(prev_public[0])
                    if displaced_ws is not None:
                        await _ws_send_json(
                            displaced_ws,
                            {"type": "turn.interrupted", "turn_id": prev_public[2], "mode_epoch": epoch},
                        )
                await _ws_send_json(ws, snap, should_send=_can_send)

            elif msg_type == "obs.begin":
                if not _is_controller_conn(conn_id) or not obs_id:
                    continue
                if len(local_vision_tasks) >= _MAX_CONCURRENT_VISION_PER_CONN:
                    continue
                manual = msg.get("manual") is True
                started = session.begin_observation(
                    obs_id=obs_id,
                    label=_safe_str(msg.get("label"), max_len=48) or "物品",
                    epoch=epoch,
                    owner_conn_id=conn_id,
                    manual=manual,
                    ttl_seconds=45 if manual else OBSERVATION_TTL_SECONDS,
                )
                if started and manual and _reply_busy():
                    previous = session.turn_id
                    _cancel_reply_tasks()
                    obs = session.get_observation(obs_id)
                    obs.origin_turn_id = session.start_reply_turn()
                    speaking_obs = None
                    await _ws_send_json(ws, {"type": "turn.interrupted", "turn_id": previous, "mode_epoch": epoch})

            elif msg_type == "obs.end":
                if not _is_controller_conn(conn_id) or epoch != session.mode_epoch:
                    continue
                session.end_observation(obs_id)
                if task := local_vision_tasks.pop(obs_id, None):
                    task.cancel()
                if task := _active_vision_tasks.pop(obs_id, None):
                    task.cancel()
                if speaking_obs == obs_id and local_active_task:
                    _cancel_reply_task(local_active_task)
                    session.playback_stopped()
                    speaking_obs = None

            elif msg_type == "obs.frame":
                if not _is_controller_conn(conn_id) or not obs_id:
                    continue
                raw_crop = msg.get("crop_b64")
                if not isinstance(raw_crop, str) or len(raw_crop) > _MAX_CROP_B64_CHARS:
                    continue
                crop_b64 = raw_crop
                obs = session.get_observation(obs_id)
                if (
                    not obs or not session.can_accept_observation(obs_id, epoch, owner_conn_id=conn_id)
                    or obs.candidate_ready or obs_id in _active_vision_tasks
                    or len(local_vision_tasks) >= _MAX_CONCURRENT_VISION_PER_CONN
                ):
                    continue
                task = asyncio.create_task(_inspect_frame(ws, conn_id, obs_id, epoch, obs.label, crop_b64))
                local_vision_tasks[obs_id] = task
                _active_vision_tasks[obs_id] = task
                task.add_done_callback(lambda t, oid=obs_id: local_vision_tasks.pop(oid, None)
                                       if local_vision_tasks.get(oid) is t else None)

            elif msg_type == "obs.accept":
                if not _is_controller_conn(conn_id):
                    continue
                # Ignore client-supplied summary/reply; commit only authoritative server-generated candidate
                obs = session.get_observation(obs_id)
                if obs and not obs.manual and _reply_busy():
                    continue
                if not obs or not session.commit_observation(
                    obs_id,
                    epoch=epoch,
                    owner_conn_id=conn_id,
                    require_server_candidate=True,
                ):
                    continue
                if local_active_task:
                    _cancel_reply_task(local_active_task)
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
                    _stream_turn_reply(ws, turn_id, epoch, sentences_iter, "private", obs_id,
                                       started_at=received_at, owner_conn_id=conn_id)
                )
                _track_reply_task(local_active_task)
    except WebSocketDisconnect:
        pass
    finally:
        was_controller = session.is_controller(conn_id)
        if was_controller:
            session.playback_stopped()
        _connected_clients.pop(conn_id, None)
        _ws_send_locks.pop(id(ws), None)
        _public_stt_grants.pop(conn_id, None)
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
            _cancel_reply_task(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if was_controller and _connected_clients:
            await _broadcast_mode_state(session.state_snapshot())
