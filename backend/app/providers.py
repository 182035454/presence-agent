from __future__ import annotations

from array import array
from collections.abc import Callable
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass
import asyncio
import base64
import io
from inspect import signature
import json
import math
import re
import struct
import sys
from typing import AsyncIterator
from urllib.parse import urlsplit
from uuid import uuid4
import wave

import httpx
from PIL import Image
from websockets.asyncio.client import connect

from .config import Settings, is_loopback_url
from .facts import is_question_text, topic_query_slots
from .state import SUMMARY_SYSTEM_PROMPT, UNCERTAIN_VISION

SAMPLE_RATE = 24000


def _visible_crop_type(encoded: str) -> str | None:
    """A bounded in-memory check for empty frames before paying for object recognition."""
    if len(encoded) > 4 * 1024 * 1024:
        return None
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 2048**2:
                return None
            mime = Image.MIME[image.format]
            image.draft("RGB", (96, 96))
            with image.convert("RGB").resize((32, 32), Image.Resampling.BOX) as sample:
                ranges = sample.getextrema()
                if max(hi for _, hi in ranges) < 12 or max(hi - lo for lo, hi in ranges) < 8:
                    return None
                pixels = sample.load()
                # A defocused wash may span the whole brightness range. Require
                # a short visible edge, ignoring both frame borders and lone bad pixels.
                edges = 0
                for y in range(1, 31):
                    for x in range(1, 31):
                        for a, b in ((pixels[x-1, y], pixels[x+1, y]), (pixels[x, y-1], pixels[x, y+1])):
                            if any(abs(l - 2 * m + r) >= 6 for l, m, r in zip(a, pixels[x, y], b)):
                                edges += 1
                                if edges >= 8:
                                    return mime
                                break
            return None
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


SENTENCE_END = re.compile(
    r'''(?:[。！？!?；;\n]+|…+|\.{2,}(?!\.)|(?<![\d.])\.(?=\s|[\u4e00-\u9fff]|$)|(?<=\d)\.(?=\s|[\u4e00-\u9fff]))[”’」』"']*'''
)
_ABBREV_END_RE = re.compile(r"(?:^|[\s(（])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|St|No|e\.g|i\.e)\.$", re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^\s*\d+\.$")
_URL_PARTIAL_RE = re.compile(r"(?:https?://|www\.)\S+\.$", re.IGNORECASE)
_HAS_SPEAKABLE_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
FIRST_COMMA = re.compile(r"[，、]|(?<![0-9]),(?![0-9])")
MIN_OPENING_CHARS = 5


def take_sentences(text: str) -> tuple[list[str], str]:
    start = 0
    sentences: list[str] = []
    for end in SENTENCE_END.finditer(text):
        candidate = text[start:end.end()].strip()
        if not candidate:
            start = end.end()
            continue
        if candidate.endswith(".") and (
            _ABBREV_END_RE.search(candidate)
            or _LIST_ITEM_RE.fullmatch(candidate)
            or _URL_PARTIAL_RE.search(candidate)
        ):
            continue
        if not _HAS_SPEAKABLE_RE.search(candidate):
            if sentences:
                sentences[-1] = sentences[-1] + candidate
            start = end.end()
            continue
        sentences.append(candidate)
        start = end.end()
    return sentences, text[start:]


# Per-turn timing hook inherited by the bounded workers. No prompt or PCM crosses it.
turn_timing: ContextVar[Callable[[str], None] | None] = ContextVar("turn_timing", default=None)


def _mark(name: str) -> None:
    if callback := turn_timing.get():
        callback(name)


def take_phrases(text: str, first: bool) -> tuple[list[str], str]:
    """Only the opening phrase uses an early comma, leaving subsequent cadence intact."""
    if first:
        end = SENTENCE_END.search(text)
        for comma in FIRST_COMMA.finditer(text, 0, end.start() if end else len(text)):
            # Spaces, quotes and Markdown around a short interjection aren't spoken.
            if sum(ch.isalnum() for ch in text[:comma.start()]) >= MIN_OPENING_CHARS:
                rest, tail = take_sentences(text[comma.end():])
                return [text[:comma.end()].strip(), *rest], tail
    return take_sentences(text)


async def text_sentences(text: str, *, early: bool = False) -> AsyncIterator[str]:
    sentences, tail = take_phrases(text, early)
    for sentence in sentences:
        if _HAS_SPEAKABLE_RE.search(sentence):
            yield sentence
    if tail.strip() and _HAS_SPEAKABLE_RE.search(tail):
        yield tail.strip()


def synthesize_synthetic_pcm(text: str, sample_rate: int = SAMPLE_RATE) -> bytes:
    """
    Generate audible, gentle speech-cadence 24kHz 16-bit mono PCM for zero-key replay/testing.
    """
    char_count = max(4, min(len(text), 48))
    samples: list[int] = []
    syllable_samples = int(sample_rate * 0.14)
    gap_samples = int(sample_rate * 0.03)
    base_freqs = [293.66, 329.63, 349.23, 392.00, 440.00]

    for idx in range(char_count):
        freq = base_freqs[(ord(text[idx % len(text)]) + idx) % len(base_freqs)]
        for i in range(syllable_samples):
            t = i / sample_rate
            env = math.sin(math.pi * i / syllable_samples) ** 0.7
            wave_val = 0.65 * math.sin(2 * math.pi * freq * t) + 0.25 * math.sin(
                2 * math.pi * (freq * 2.0) * t
            )
            samples.append(int(wave_val * env * 9000))
        samples.extend([0] * gap_samples)

    return struct.pack(f"<{len(samples)}h", *samples)


def wav_bytes_to_mono_pcm(wav_bytes: bytes) -> tuple[bytes, int]:
    """Decode a 16-bit WAV buffer to little-endian mono PCM16 at its native sample rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit (expected 16-bit PCM)")
    return _downmix(raw, channels), src_rate


def _downmix(raw: bytes, channels: int) -> bytes:
    if channels == 1:
        return raw
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()

    mono = array("h", (sum(samples[i:i + channels]) // channels for i in range(0, len(samples), channels)))

    if sys.byteorder != "little":
        mono.byteswap()
    return mono.tobytes()


async def _read_wav_pcm(parts: AsyncIterator[bytes], chunk_samples: int, *, native_chunks: bool = False) -> AsyncIterator[tuple[bytes, int]]:
    """Read exactly one header or output block, even when HTTP splits a sample or pads a chunk."""
    pending = memoryview(b"")

    async def read(size: int, frame: int = 0) -> bytes:
        nonlocal pending
        result = bytearray()
        while len(result) < size:
            if not pending:
                part = await anext(parts, None)
                if part is None:
                    break
                pending = memoryview(part)
            n = min(size - len(result), len(pending))
            # A native packet can be smaller than the output block limit. Deliver all
            # its complete frames now, retaining any partial sample for the next read.
            if frame and len(result) + n >= frame:
                n -= (len(result) + n) % frame
            result.extend(pending[:n])
            pending = pending[n:]
            if frame and len(result) >= frame:
                break
        return bytes(result)

    async def exact(size: int) -> bytes:
        block = await read(size)
        if len(block) != size:
            raise ValueError("Truncated WAV")
        return block

    riff = await exact(12)
    if riff[:4] != b"RIFF" or riff[8:] != b"WAVE":
        raise ValueError("Expected RIFF/WAVE")
    channels = rate = 0
    while True:
        kind, size = struct.unpack("<4sI", await exact(8))
        if kind == b"data":
            if not channels:
                raise ValueError("WAV data before fmt")
            width = channels * 2
            unknown = size in (0, 0x7fffffff, 0xffffffff)
            while unknown or size:
                n = chunk_samples * width if unknown else min(size, chunk_samples * width)
                block = await read(n, width if unknown and native_chunks else 0)
                if len(block) % width or (not unknown and len(block) != n):
                    raise ValueError("Incomplete WAV frames")
                if block:
                    yield _downmix(block, channels), rate
                if not block or (len(block) < n and not (unknown and native_chunks)):
                    break
                if not unknown:
                    size -= n
            return
        remaining = size + (size % 2)
        if kind == b"fmt ":
            if size < 16:
                raise ValueError("Short WAV format")
            codec, channels, rate, _, align, bits = struct.unpack("<HHIIHH", await exact(16))
            remaining -= 16
            if codec == 0xfffe and size >= 40:
                extension = await exact(24)
                remaining -= 24
                if extension[8:] == bytes.fromhex("0100000000001000800000aa00389b71"):
                    codec = 1
            if codec != 1 or bits != 16 or not 1 <= channels <= 64 or not rate or align != 2 * channels:
                raise ValueError("Expected 16-bit PCM WAV")
        while remaining:
            n = min(65536, remaining)
            await exact(n)
            remaining -= n


def wav_bytes_to_pcm24k(wav_bytes: bytes, target_rate: int = SAMPLE_RATE) -> bytes:
    """Decode a 16-bit WAV buffer and convert to target_rate mono PCM16 (little-endian)."""
    raw_mono, src_rate = wav_bytes_to_mono_pcm(wav_bytes)
    if not raw_mono or src_rate == target_rate:
        return raw_mono

    mono = array("h")
    mono.frombytes(raw_mono)
    if sys.byteorder != "little":
        mono.byteswap()

    if len(mono) <= 1:
        out = mono
    else:
        src_len = len(mono)
        dst_len = max(1, round(src_len * target_rate / src_rate))
        ratio = src_rate / target_rate
        out = array("h", [0] * dst_len)
        last = src_len - 1
        for i in range(dst_len):
            pos = i * ratio
            idx = int(pos)
            if idx >= last:
                val = mono[last]
            else:
                frac = pos - idx
                val = int(round(mono[idx] * (1.0 - frac) + mono[idx + 1] * frac))
            out[i] = max(-32768, min(32767, val))

    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


@dataclass
class VisionResult:
    summary: str
    suggested_reply: str


class ModelAdapters:
    """Stateless adapters for Chat, Vision, and Voice. Never touch SQLite directly."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.last_sample_rate: int = SAMPLE_RATE

    def _assert_target_allowed(self, url: str, channel: str) -> None:
        if self.cfg.provider_mode == "local" and not is_loopback_url(url):
            raise RuntimeError(
                f"PROVIDER_MODE=local blocks non-loopback {channel} endpoint: {url}"
            )

    @property
    def uses_jingjing_chunks(self) -> bool:
        return self.cfg.tts_provider == "jingjing" and is_loopback_url(self.cfg.tts_base_url)

    def _assert_voice_target_allowed(self, url: str, provider_name: str) -> None:
        # Both local and replay modes prohibit sending speech text to non-loopback cloud TTS endpoints
        if self.cfg.provider_mode in ("local", "replay") and not is_loopback_url(url):
            raise RuntimeError(
                f"PROVIDER_MODE={self.cfg.provider_mode} blocks non-loopback {provider_name} tts endpoint: {url}"
            )

    async def generate_reply(
        self,
        messages: list[dict[str, str]],
        mode: str,
        *,
        should_send: Callable[[], bool] | None = None,
        on_http_request: Callable[..., object] | None = None,
    ) -> AsyncIterator[str]:
        if should_send and not should_send():
            return

        if self.cfg.provider_mode == "replay":
            if on_http_request:
                res = on_http_request(
                    "offline:replay",
                    {"model": "replay-scripted", "messages": messages, "stream": False},
                    False,
                    "replay_simulated",
                    None,
                    None,
                )
                if asyncio.iscoroutine(res):
                    await res
            _mark("llm_first_token_ms")
            async for sentence in text_sentences(self._replay_reply(messages, mode), early=True):
                yield sentence
            return

        pending = ""
        first = True
        async with aclosing(self._chat_tokens(
            messages, should_send=should_send, on_http_request=on_http_request
        )) as tokens:
            async for token in tokens:
                _mark("llm_first_token_ms")
                sentences, pending = take_phrases(pending + token, first)
                for sentence in sentences:
                    if not _HAS_SPEAKABLE_RE.search(sentence):
                        continue
                    first = False
                    yield sentence
        if pending.strip() and _HAS_SPEAKABLE_RE.search(pending):
            yield pending.strip()

    async def _chat_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 180,
        should_send: Callable[[], bool] | None = None,
        on_http_request: Callable[..., object] | None = None,
    ) -> AsyncIterator[str]:
        if should_send and not should_send():
            return
        base_url = self.cfg.effective_chat_base_url()
        url = f"{base_url.rstrip('/')}/chat/completions"
        self._assert_target_allowed(url, "chat")
        headers = {"Content-Type": "application/json"}
        if self.cfg.chat_api_key:
            headers["Authorization"] = f"Bearer {self.cfg.chat_api_key}"

        payload: dict[str, object] = {
            "model": self.cfg.chat_model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if should_send and not should_send():
            return

        async def _notify(sent: bool, stage: str, status: int | None = None, err: str | None = None) -> None:
            if not on_http_request:
                return
            res = on_http_request(url, payload, sent, stage, status, err)
            if asyncio.iscoroutine(res):
                await res

        http_accepted = False
        last_status: int | None = None
        completed = has_content = False
        try:
            async with httpx.AsyncClient(timeout=30.0, trust_env=not is_loopback_url(url)) as client:
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    last_status = resp.status_code
                    resp.raise_for_status()
                    http_accepted = True
                    # Only mark sent=True AFTER the HTTP endpoint actually accepted the request (2xx)
                    await _notify(True, "accepted", resp.status_code, None)
                    async for line in resp.aiter_lines():
                        if should_send and not should_send():
                            return
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            completed = True
                            break
                        if not data:
                            continue
                        try:
                            frame = json.loads(data)
                        except json.JSONDecodeError:
                            # Some gateways send plain-text heartbeats as SSE data.
                            # A malformed structured frame still indicates a broken stream.
                            if data.startswith(("{", "[")):
                                raise
                            continue
                        choices = frame.get("choices") if isinstance(frame, dict) else None
                        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                            continue
                        choice = choices[0]
                        if isinstance(choice.get("finish_reason"), str) and choice["finish_reason"]:
                            completed = True
                        delta = choice.get("delta")
                        token = delta.get("content") if isinstance(delta, dict) else None
                        if isinstance(token, str) and token:
                            has_content |= bool(token.strip())
                            yield token
                    if not has_content:
                        raise ValueError("Chat stream had no content")
                    if not completed:
                        raise ValueError("Chat stream ended before completion")
        except Exception as exc:
            if http_accepted:
                # HTTP 2xx was received, then streaming/SSE decoding failed mid-body
                await _notify(True, "stream_failed", last_status, type(exc).__name__)
            elif isinstance(exc, httpx.HTTPStatusError):
                # Endpoint received the request and returned an HTTP error status (e.g. 429 / 500)
                await _notify(True, "http_error", exc.response.status_code, type(exc).__name__)
            else:
                # Transport / timeout failure before any HTTP response could be confirmed
                await _notify(False, "unconfirmed", None, type(exc).__name__)
            raise

    async def summarize_private(self, previous: str, transcript: str) -> str:
        if self.cfg.provider_mode == "replay":
            lines = [line.strip()[:80] for line in transcript.splitlines() if line.strip()]
            combined = "；".join(filter(None, [previous.strip(), *lines]))
            return combined[-480:] if combined else ""
        messages = [
            {
                "role": "system",
                "content": SUMMARY_SYSTEM_PROMPT,
            },
            {"role": "user", "content": f"旧摘要：{previous or '（无）'}\n新增对话：\n{transcript}"},
        ]
        return "".join([token async for token in self._chat_tokens(messages, max_tokens=420)]).strip()

    async def inspect_object(self, label: str, crop_b64: str) -> VisionResult:
        if self.cfg.provider_mode == "replay":
            if "杯" in label or "cup" in label.lower():
                return VisionResult(
                    summary="一只带猫咪图案的浅色陶瓷杯。",
                    suggested_reply="我看到你手里的浅色猫猫杯啦，图案很可爱。",
                )
            if "书" in label or label.lower() == "book":
                return VisionResult(summary="一本书，能看到封面。", suggested_reply="你手里的书我看到了，最近在读它吗？")
            return VisionResult(summary="不确定（离线演示没有识别这张照片）。", suggested_reply="接入视觉模型后，我就能看看你手里的东西。")

        mime = await asyncio.to_thread(_visible_crop_type, crop_b64)
        if not mime:
            return VisionResult(
                summary="不确定（未收到可辨认的画面）",
                suggested_reply="我刚才没看清你拿的东西，能再靠近镜头一点给我看看吗？",
            )

        base_url = self.cfg.effective_vision_base_url()
        url = f"{base_url.rstrip('/')}/chat/completions"
        self._assert_target_allowed(url, "vision")
        headers = {"Content-Type": "application/json"}
        if self.cfg.vision_api_key:
            headers["Authorization"] = f"Bearer {self.cfg.vision_api_key}"

        payload = {
            "model": self.cfg.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"请辨认用户手里展示的物品（类别提示：{label}）。忽略人物和背景，用一句中文说出物品名称和确实看清的外观细节"
                                "（颜色、材质、图案等）。如果画面全黑、过暗、空白或模糊看不清具体物体，"
                                "只回复“不确定”，绝不猜测或编造。类别提示不能作为识别依据。"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{crop_b64}"},
                        },
                    ],
                }
            ],
            "max_tokens": 100,
        }
        async with httpx.AsyncClient(timeout=30.0, trust_env=not is_loopback_url(url)) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            choices = body.get("choices") if isinstance(body, dict) else None
            first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            message = first.get("message") if isinstance(first.get("message"), dict) else {}
            raw_content = message.get("content")
            detail = raw_content.strip() if isinstance(raw_content, str) else ""
            if not detail or UNCERTAIN_VISION.search(detail):
                return VisionResult(
                    summary="不确定",
                    suggested_reply="画面有点模糊我没太看清，能再拿近一点吗？",
                )
            return VisionResult(summary=detail, suggested_reply=f"我凑近看清了，{detail}")

    async def stream_voice_pcm_with_rate(
        self, sentence: str, chunk_samples: int = 2400
    ) -> AsyncIterator[tuple[int, str, int, int]]:
        """Yield (sample_offset, pcm_b64, total_samples, sample_rate) per chunk without shared rate races."""
        if chunk_samples < 1:
            raise ValueError("chunk_samples must be positive")
        offset = 0
        if self.cfg.tts_provider == "dashscope" and self.cfg.dashscope_api_key:
            self.last_sample_rate = SAMPLE_RATE
            async with aclosing(self._cosyvoice_pcm(sentence)) as stream:
                async for piece in stream:
                    end = offset + len(piece) // 2
                    yield offset, base64.b64encode(piece).decode("ascii"), end, SAMPLE_RATE
                    offset = end
            return

        if self.cfg.tts_provider in ("openai", "jingjing") and self.cfg.tts_base_url:
            async with aclosing(self._openai_speech_pcm(sentence, chunk_samples)) as stream:
                async for piece, rate in stream:
                    self.last_sample_rate = rate
                    end = offset + len(piece) // 2
                    yield offset, base64.b64encode(piece).decode("ascii"), end, rate
                    offset = end
            return

        self.last_sample_rate = SAMPLE_RATE
        _mark("tts_request_ms")
        pcm = await asyncio.to_thread(synthesize_synthetic_pcm, sentence, SAMPLE_RATE)
        for start in range(0, len(pcm), chunk_samples * 2):
            piece = pcm[start:start + chunk_samples * 2]
            end = offset + len(piece) // 2
            yield offset, base64.b64encode(piece).decode("ascii"), end, SAMPLE_RATE
            offset = end

    async def stream_voice_pcm(
        self, sentence: str, chunk_samples: int = 2400
    ) -> AsyncIterator[tuple[int, str, int]]:
        """Backward-compatible 3-tuple PCM stream (sample_offset, pcm_b64, total_samples)."""
        async with aclosing(self.stream_voice_pcm_with_rate(sentence, chunk_samples)) as stream:
            async for offset, pcm_b64, total, _rate in stream:
                yield offset, pcm_b64, total

    async def _openai_speech_pcm(self, sentence: str, chunk_samples: int) -> AsyncIterator[tuple[bytes, int]]:
        url = f"{self.cfg.tts_base_url.rstrip('/')}/audio/speech"
        self._assert_voice_target_allowed(url, "openai")
        headers = {"Content-Type": "application/json"}
        if self.cfg.tts_api_key:
            headers["Authorization"] = f"Bearer {self.cfg.tts_api_key}"
        payload: dict[str, object] = {
            "model": self.cfg.tts_model,
            "input": sentence,
            "voice": self.cfg.tts_voice or "auto",
            "response_format": "wav",
            "speed": self.cfg.tts_speed,
        }
        if self.uses_jingjing_chunks:
            payload.update(stream=True, stream_mode="chunks")
        async with httpx.AsyncClient(timeout=180.0, trust_env=not is_loopback_url(url), follow_redirects=False) as client:
            _mark("tts_request_ms")
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                native_chunks = self.uses_jingjing_chunks and resp.headers.get("X-Stream-Mode") == "chunks"
                async with aclosing(resp.aiter_bytes()) as body:
                    async with aclosing(_read_wav_pcm(body, chunk_samples, native_chunks=native_chunks)) as pcm:
                        async for block in pcm:
                            yield block

    async def _cosyvoice_pcm(self, sentence: str) -> AsyncIterator[bytes]:
        self._assert_voice_target_allowed(self.cfg.tts_ws_url, "dashscope")
        task_id = str(uuid4())
        voice = self.cfg.effective_dashscope_voice()

        def command(action: str, payload: dict) -> str:
            return json.dumps({"header": {"action": action, "task_id": task_id, "streaming": "duplex"}, "payload": payload})

        headers = {"Authorization": f"Bearer {self.cfg.dashscope_api_key}"}
        options = {}
        if self.cfg.provider_mode in ("local", "replay"):
            # An explicit host pins the connection and forbids cross-origin WS redirects.
            options["host"] = urlsplit(self.cfg.tts_ws_url).hostname
            if "proxy" in signature(connect).parameters:  # proxy discovery was added in websockets 15
                options["proxy"] = None
        _mark("tts_request_ms")
        pending_pcm = bytearray()
        async with connect(self.cfg.tts_ws_url, additional_headers=headers, open_timeout=15, close_timeout=2, **options) as ws:
            await ws.send(command("run-task", {
                "task_group": "audio", "task": "tts", "function": "SpeechSynthesizer",
                "model": self.cfg.tts_model, "input": {},
                "parameters": {"text_type": "PlainText", "voice": voice,
                               "format": "pcm", "sample_rate": SAMPLE_RATE},
            }))
            while True:
                try:
                    frame = await asyncio.wait_for(ws.recv(), timeout=30.0)
                except asyncio.TimeoutError as exc:
                    raise TimeoutError("CosyVoice timed out waiting for audio") from exc
                if isinstance(frame, bytes):
                    pending_pcm.extend(frame)
                    even = len(pending_pcm) - (len(pending_pcm) % 2)
                    if even:
                        yield bytes(pending_pcm[:even])
                        del pending_pcm[:even]
                    continue
                header = json.loads(frame)["header"]
                if header["event"] == "task-started":
                    await ws.send(command("continue-task", {"input": {"text": sentence}}))
                    await ws.send(command("finish-task", {"input": {}}))
                elif header["event"] == "task-finished":
                    return
                elif header["event"] == "task-failed":
                    raise RuntimeError(f"CosyVoice: {header.get('error_code', 'task-failed')}")

    @staticmethod
    def _extract_active_budget(messages: list[dict[str, str]], *, active_facts_only: bool = False) -> str | None:
        """Read ONLY the active budget from L1 active facts or newest user message (never stale summaries)."""
        sys_text = messages[0]["content"] if messages else ""
        if "你记住的私密记忆与共同经历：" in sys_text:
            facts_block = sys_text.split("你记住的私密记忆与共同经历：", 1)[1]
            for stop in ("\n\n更早对话摘要：", "\n\n刚才旁人短暂来过"):
                if stop in facts_block:
                    facts_block = facts_block.split(stop, 1)[0]
            m = re.search(r"(?:预算|价位)[^。，\n]*?(\d+)", facts_block)
            if m:
                return m.group(1)
        if active_facts_only:
            return None
        # Fallback: walk recent user turns newest-first so updated budgets always beat earlier turns
        for msg in reversed(messages[1:]):
            if msg.get("role") != "user":
                continue
            m = re.search(r"(?:预算|价位)[^。，\n]*?(\d+)", msg.get("content", ""))
            if m:
                return m.group(1)
        return None

    @staticmethod
    def _replay_reply(messages: list[dict[str, str]], mode: str) -> str:
        last_user = ""
        for m in reversed(messages):
            if m["role"] == "user":
                last_user = m["content"]
                break

        if mode == "public":
            if "聊什么" in last_user or "干嘛" in last_user:
                return "嗨，你好呀！我们刚才在随便聊点日常，顺便看看桌面安排。你今天忙完啦？"
            return "哈喽，我在呢！你们要聊点什么轻松的都可以叫我。"

        sys_text = messages[0]["content"] if messages else ""
        budget_question = "预算" in last_user and is_question_text(last_user)
        active_budget = ModelAdapters._extract_active_budget(
            messages, active_facts_only=budget_question and bool(topic_query_slots(last_user))
        )
        if "视觉模型只看到了客观外观" in last_user:
            if "离线演示没有识别" in last_user:
                return "我现在用的是离线演示，接入视觉模型后才能辨认你拿的东西。"
            budget_hint = f"正好贴合你最新的 {active_budget} 元预算。" if active_budget else ""
            if "猫" in last_user or "杯" in last_user:
                roommate_hint = "送给喜欢猫的室友很合适。" if ("室友" in sys_text or "猫" in sys_text) else "造型看着挺顺眼的。"
                return f"我凑近看清你手里的猫猫杯啦，浅色陶瓷配小猫图案挺可爱的。{budget_hint}{roommate_hint}"
            return "我看到你举起来的物品了，你想聊聊它的哪一点？"
        if "刚才旁人短暂来过" in sys_text:
            if active_budget:
                return f"人走啦，那我们接着刚才的话题继续聊吧！按你最新的 {active_budget} 元预算，我们接着往下看？"
            return "人走啦，那我们接着刚才被打断的话题继续聊吧，你想先从哪部分接着说？"
        if budget_question:
            return f"你之前说的预算是 {active_budget} 元。" if active_budget else "这项预算我还没记下来。"
        if "杯" in last_user or "礼物" in last_user or "猫" in last_user:
            return (
                "好呀，我记住你说的需求了。待会儿你把杯子举到镜头旁边，我凑近帮你看看花纹细节。"
                "如果价格合适，咱们就能把这份惊喜先定下来。"
            )
        return "我听着呢，有我在旁边陪你。你想聊什么或者想给我看什么，直接说或者举起来就行。"
