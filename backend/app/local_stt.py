"""In-memory WAV transcription via a configured loopback gate."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from io import BytesIO
import json
import logging
import struct
from urllib.parse import SplitResult

from fastapi import Request
from fastapi.responses import JSONResponse
import httpx
from httpx import AsyncClient
from starlette.requests import ClientDisconnect

from .config import Settings


MAX_WAV_BYTES = 10 * 1024 * 1024
_MAX_RESULT_BYTES = 64 * 1024
_UPSTREAM_SECONDS = 45.0
_NO_STORE = {"Cache-Control": "no-store"}
_PCM_FORMAT = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
_ZEROS = bytes(8192)
_STT_SEMAPHORE = asyncio.Semaphore(2)
_private_upload = ContextVar("private_stt_upload", default=False)


def _other_http_traffic(_record: logging.LogRecord) -> bool:
    # httpx logs upstream reason phrases; httpcore debug logs include raw response headers.
    return not _private_upload.get()


for _logger_name in ("httpx", "httpcore.connection", "httpcore.http11"):
    logging.getLogger(_logger_name).addFilter(_other_http_traffic)


def _reject(status: int, code: str) -> JSONResponse:
    return JSONResponse({"detail": code}, status_code=status, headers=_NO_STORE)


def _wipe(view: memoryview) -> None:
    for offset in range(0, len(view), len(_ZEROS)):
        size = min(len(view) - offset, len(_ZEROS))
        view[offset:offset + size] = _ZEROS[:size]


@contextmanager
def _wipe_on_close(audio: BytesIO):
    try:
        yield
    finally:
        with audio.getbuffer() as view:
            _wipe(view)


def _has_voice_energy(audio: BytesIO) -> bool:
    # Inspect 20 ms windows. A quiet word surrounded by a long pause must keep
    # its own RMS. PCM16 values here are ADC counts, not normalized floats.
    with audio.getbuffer() as wav:
        for offset in range(44, len(wav), 640):
            block = wav[offset:offset + 640]
            if not any(block):
                continue
            energy = total = 0
            low, high = 32767, -32768
            for (sample,) in struct.iter_unpack("<h", block):
                if sample < low:
                    low = sample
                if sample > high:
                    high = sample
                total += sample
                energy += sample * sample
            count = len(block) // 2
            # Remove microphone DC offset. Work in squared counts to avoid
            # losing very quiet speech or averaging it with the surrounding pause.
            ac = count * energy - total**2
            peak = max(abs(count * low - total), abs(count * high - total))
            if ac >= (count * 25)**2 and (peak >= count * 120 or ac >= (count * 40)**2):
                return True
    return False


def _canonical_wav(raw: bytearray) -> BytesIO | None:
    """Check chunk boundaries and sample layout, dropping ancillary RIFF metadata."""
    if (len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE"
            or struct.unpack_from("<I", raw, 4)[0] != len(raw) - 8):
        return None
    pos = 12
    have_format = False
    samples = None
    while pos + 8 <= len(raw):
        tag, size = struct.unpack_from("<4sI", raw, pos)
        start = pos + 8
        pos = start + size + (size % 2)
        if pos > len(raw):
            return None
        if tag == b"fmt ":
            if (have_format or size not in (16, 18) or raw[start:start + 16] != _PCM_FORMAT
                    or (size == 18 and raw[start + 16:start + 18] != b"\x00\x00")):
                return None
            have_format = True
        elif tag == b"data":
            if not have_format or samples is not None or not size or size % 2:
                return None
            samples = (start, size)
    if pos != len(raw) or samples is None:
        return None
    start, size = samples
    audio = BytesIO()
    audio.write(struct.pack("<4sI8sI", b"RIFF", 36 + size, b"WAVEfmt ", 16))
    audio.write(_PCM_FORMAT)
    audio.write(struct.pack("<4sI", b"data", size))
    audio.write(memoryview(raw)[start:start + size])
    audio.seek(0)
    return audio


async def _transcribe(base: SplitResult, cfg: Settings, audio: BytesIO) -> str:
    url = base._replace(path=base.path.rstrip("/") + "/audio/transcriptions").geturl()
    with audio.getbuffer() as buf:
        content_length = len(buf)
    headers = {
        "Content-Type": "audio/wav",
        "Accept-Encoding": "identity",
        "Content-Length": str(content_length),
    }
    if cfg.stt_api_key:
        headers["Authorization"] = "Bearer " + cfg.stt_api_key

    async def _stream_audio():
        audio.seek(0)
        while True:
            chunk = audio.read(32768)
            if not chunk:
                break
            yield chunk

    async with AsyncClient(trust_env=False, follow_redirects=False, timeout=_UPSTREAM_SECONDS) as upstream:
        async with upstream.stream("POST", url, headers=headers, content=_stream_audio()) as response:
            if response.status_code != 200 or response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError("stt response rejected")
            body = bytearray()
            try:
                async for chunk in response.aiter_bytes(chunk_size=8192):
                    if len(body) + len(chunk) > _MAX_RESULT_BYTES:
                        raise ValueError("stt result too large")
                    body.extend(chunk)
                result = json.loads(body)
            finally:
                with memoryview(body) as view:
                    _wipe(view)
                body.clear()
    text = result.get("text") if isinstance(result, dict) and "error" not in result else None
    if not isinstance(text, str) or len(text) > 8192:
        raise ValueError("invalid stt result")
    text = text.strip()  # A successful empty transcript means no speech; keep the microphone listening.
    text.encode("utf-8")  # Reject unpaired JSON surrogates before rendering a response.
    return text


async def handle_local_stt(
    request: Request, cfg: Settings, *, authorize: Callable[[str, int], bool], default_epoch: int | None = None,
) -> JSONResponse:
    """Caller checks peer/origin. Recheck the same authorized connection, role and mode epoch until delivery."""
    tokens = request.headers.getlist("x-control-token")
    if (len(tokens) != 1 or not 0 < len(tokens[0]) <= 256 or not tokens[0].isascii()
            or not all(32 < ord(c) < 127 for c in tokens[0])):
        return _reject(403, "controller_required")
    epochs = request.query_params.getlist("mode_epoch")
    if not epochs and type(default_epoch) is int and default_epoch > 0:
        epoch = default_epoch
    elif (len(epochs) == 1 and 0 < len(epochs[0]) <= 19 and epochs[0].isascii()
            and epochs[0].isdecimal() and int(epochs[0]) > 0):
        epoch = int(epochs[0])
    else:
        return _reject(400, "invalid_epoch")
    token = tokens[0]
    if not authorize(token, epoch):
        return _reject(403, "private_controller_required")
    base = cfg.local_stt_endpoint()
    if base is None:
        return _reject(503, "local_stt_unavailable")
    if (request.headers.get("content-type", "").partition(";")[0].strip().lower() != "audio/wav"
            or request.headers.get("content-encoding", "identity").lower() != "identity"):
        return _reject(415, "wav_required")
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal():
            return _reject(400, "invalid_length")
        if len(length) > 12 or int(length) > MAX_WAV_BYTES:
            return _reject(413, "audio_too_large")

    body_received = False

    async def process_audio() -> JSONResponse:
        nonlocal body_received
        async with _STT_SEMAPHORE:
            raw = bytearray()
            try:
                async for chunk in request.stream():
                    if not authorize(token, epoch):
                        return _reject(409, "private_scope_changed")
                    if len(raw) + len(chunk) > MAX_WAV_BYTES:
                        return _reject(413, "audio_too_large")
                    raw.extend(chunk)
                if length is not None and int(length) != len(raw):
                    return _reject(400, "invalid_length")
                audio = await asyncio.to_thread(_canonical_wav, raw)
            except ClientDisconnect:
                return _reject(409, "private_scope_changed")
            finally:
                with memoryview(raw) as view:
                    _wipe(view)
                raw.clear()
            if audio is None:
                return _reject(400, "invalid_wav")
            with audio, _wipe_on_close(audio):
                if await request.is_disconnected() or not authorize(token, epoch):
                    return _reject(409, "private_scope_changed")
                body_received = True
                if not await asyncio.to_thread(_has_voice_energy, audio):
                    return JSONResponse({"text": "", "mode_epoch": epoch}, headers=_NO_STORE)
                mark = _private_upload.set(True)
                try:
                    text = await asyncio.wait_for(_transcribe(base, cfg, audio), _UPSTREAM_SECONDS)
                    if not authorize(token, epoch):
                        return _reject(409, "private_scope_changed")
                    return JSONResponse({"text": text, "mode_epoch": epoch}, headers=_NO_STORE)
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    return _reject(504, "local_stt_timeout")
                except Exception:
                    return _reject(502, "local_stt_failed")
                finally:
                    _private_upload.reset(mark)

    pending = asyncio.create_task(process_audio())
    try:
        while not pending.done():
            await asyncio.wait((pending,), timeout=0.1)
            # Poll disconnect only once the body reader has relinquished ASGI receive.
            if (body_received and await request.is_disconnected()) or not authorize(token, epoch):
                return _reject(409, "private_scope_changed")
        return pending.result()
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        elif not pending.cancelled():
            pending.exception()
