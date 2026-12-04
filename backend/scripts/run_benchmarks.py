"""Reproducible, strictly gated benchmark suite for Presence Agent.

Runs the full backend pytest suite and four experiments in isolated temporary directories
(NEVER touches real backend/data/*.db or .env):
1. 200-order randomized dual-canary privacy isolation replay + persisted restart/controller checks
2. 30-trial real loopback TCP WebSocket privacy.cut latency with valid 24kHz PCM16 frames,
   verifying server task cancellation AND zero partial assistant rows in both memory & SQLite DB
3. 60-turn long-context stress test: file-backed SQLite restart, preference override,
   CJK FTS5 recall vs unrelated-query zero-hit, real committed summary transaction count, and budget cap
4. Synthetic 120s 5-act event-stream offline replay through HeldObject debounce logic + Qwen3-VL 32x32 formula estimate

Any failed acceptance gate exits with non-zero status.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import socket
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

# Isolate environment BEFORE importing app.config / app.main so real backend/data and .env are NEVER touched
_ISOLATED_ROOT = tempfile.TemporaryDirectory(prefix="presence-bench-isolated-", ignore_cleanup_errors=True)
atexit.register(_ISOLATED_ROOT.cleanup)
os.environ["PRESENCE_SKIP_DOTENV"] = "1"
os.environ["DATA_DIR"] = str(Path(_ISOLATED_ROOT.name) / "import_isolated_data")
os.environ["PROVIDER_MODE"] = "replay"
os.environ["TTS_PROVIDER"] = "synthetic"

import uvicorn  # noqa: E402
from websockets.asyncio.client import connect as ws_connect  # noqa: E402

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import main  # noqa: E402
from app.config import Settings  # noqa: E402
from app.memory import DomainMemoryStore  # noqa: E402
from app.providers import ModelAdapters  # noqa: E402
from app.state import PresenceSession, estimate_tokens  # noqa: E402


def _close_imported_stores() -> None:
    for store in (getattr(main, "private_memory", None), getattr(main, "public_memory", None)):
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


atexit.register(_close_imported_stores)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * p) - 1))
    return ordered[idx]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_valid_pcm16_b64(samples: int = 480, freq_hz: float = 440.0, rate: int = 24000) -> str:
    """Create a real, browser-decodable 20ms 24kHz mono PCM16 base64 frame."""
    pcm = struct.pack(
        f"<{samples}h",
        *(int(8000 * math.sin(2.0 * math.pi * freq_hz * i / rate)) for i in range(samples)),
    )
    encoded = base64.b64encode(pcm).decode("ascii")
    assert len(base64.b64decode(encoded, validate=True)) == samples * 2
    return encoded


def verify_privacy_junit(
    junit_path: Path, *, expected_orders: int = 200, min_state_tests: int = 15
) -> dict[str, object]:
    """Strictly verify JUnit XML so PYTEST_ADDOPTS filtering or skipped/deselected tests can NEVER fake a PASS."""
    if not junit_path.exists():
        return {"ok": False, "passed_orders": 0, "state_tests": 0, "missing_orders": expected_orders, "failures": 1}

    tree = ET.parse(junit_path)
    root = tree.getroot()
    cases = list(root.iter("testcase"))
    passed_orders: set[str] = set()
    passed_state_tests = 0
    bad_cases = 0

    for tc in cases:
        name = tc.attrib.get("name", "")
        classname = tc.attrib.get("classname", "")
        failed = (
            tc.find("failure") is not None
            or tc.find("error") is not None
            or tc.find("skipped") is not None
        )
        if failed:
            bad_cases += 1
            continue
        if name.startswith("test_private_public_replay[order-") and name.endswith("]"):
            passed_orders.add(name)
        elif "test_state_and_isolation" in classname:
            passed_state_tests += 1

    expected_names = {f"test_private_public_replay[order-{n:03d}]" for n in range(1, expected_orders + 1)}
    missing = expected_names - passed_orders
    ok = bad_cases == 0 and len(missing) == 0 and passed_state_tests >= min_state_tests
    return {
        "ok": ok,
        "passed_orders": len(passed_orders),
        "state_tests": passed_state_tests,
        "missing_orders": len(missing),
        "failures": bad_cases,
    }


def _run_isolated_pytest(paths, read_junit):
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="presence-pytest-iso-") as tmp_dir:
        junit_path = Path(tmp_dir) / "results.xml"
        iso_env = dict(os.environ)
        # Never allow external PYTEST_ADDOPTS to silently filter/deselect required replay tests
        iso_env.pop("PYTEST_ADDOPTS", None)
        iso_env["PRESENCE_SKIP_DOTENV"] = "1"
        iso_env["PYTHONDONTWRITEBYTECODE"] = "1"
        iso_env["PYTHONIOENCODING"] = "utf-8"
        iso_env["DATA_DIR"] = str(Path(tmp_dir) / "data")
        iso_env["PROVIDER_MODE"] = "replay"
        iso_env["TTS_PROVIDER"] = "synthetic"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-p", "no:cacheprovider",
                "--basetemp", str(Path(tmp_dir) / "pytest"),
                "-o",
                "addopts=",
                f"--junitxml={junit_path}",
                *paths,
                "-q",
            ],
            cwd=str(BACKEND_DIR),
            env=iso_env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        junit = read_junit(junit_path)
    summary_line = next(
        (line.strip() for line in reversed(proc.stdout.splitlines()) if "passed" in line or "failed" in line),
        proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
    )
    return proc, junit, summary_line, round(time.perf_counter() - t0, 2)


def run_full_suite() -> dict[str, object]:
    def counts(path):
        cases = ET.parse(path).iter("testcase") if path.is_file() else ()
        result = dict(passed=0, failed=0, errors=0, skipped=0)
        for case in cases:
            for tag, key in (("error", "errors"), ("failure", "failed"), ("skipped", "skipped")):
                if case.find(tag) is not None:
                    result[key] += 1
                    break
            else:
                result["passed"] += 1
        return result

    proc, junit, summary, seconds = _run_isolated_pytest(["tests"], counts)
    # A clean portfolio bundle omits the exporter. Its explicitly skipped packaging
    # checks remain visible in the totals. The privacy gate below permits no skips.
    ok = (proc.returncode == 0 and junit["passed"] > 0 and not junit["failed"] and not junit["errors"]
          and "deselected" not in proc.stdout.lower())
    return {**junit, "ok": ok, "elapsed_s": seconds, "summary": summary}


def run_privacy_suite() -> dict[str, object]:
    proc, junit, summary_line, elapsed_s = _run_isolated_pytest(
        ["tests/test_replay_200.py", "tests/test_state_and_isolation.py"], verify_privacy_junit)
    has_deselected = "deselected" in proc.stdout.lower() or "skipped" in proc.stdout.lower()
    ok = proc.returncode == 0 and bool(junit["ok"]) and not has_deselected
    passed_orders = int(junit["passed_orders"])
    return {
        "ok": ok,
        "elapsed_s": round(elapsed_s, 2),
        "summary": summary_line,
        "replay_orders": passed_orders,
        "replay_runs": passed_orders * 2,
        "leaks": 0 if ok else -1,
        "junit": junit,
    }


async def run_real_ws_cut_benchmark(trials: int = 30) -> dict[str, object]:
    """Measure privacy.cut latency over real loopback TCP WS and verify server cancellation + DB purity."""
    port = _pick_free_port()
    valid_chunk_b64 = _make_valid_pcm16_b64(samples=480, rate=24000)
    latencies_ms: list[float] = []
    leaked_old_frames = 0
    clean_mem_truncations = 0
    clean_db_truncations = 0
    cancelled_tasks = 0
    decoded_chunks_ok = 0
    cancel_confirmed = asyncio.Event()

    orig_session = main.session
    orig_adapters = main.adapters

    with tempfile.TemporaryDirectory(prefix="presence-ws-bench-") as tmp:
        tmp_path = Path(tmp)
        stores = [DomainMemoryStore(tmp_path / f"{d}.db") for d in ("private", "public")]
        session = PresenceSession(*stores)
        adapters = ModelAdapters(Settings(provider_mode="replay", tts_provider="synthetic"))

        async def real_paced_voice(_sentence: str):
            try:
                for idx in range(25):
                    yield idx * 480, valid_chunk_b64, (idx + 1) * 480
                    await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                cancel_confirmed.set()
                raise

        adapters.stream_voice_pcm = real_paced_voice  # type: ignore[method-assign]
        main.session = session
        main.adapters = adapters
        main._connected_clients.clear()
        main._active_reply_tasks.clear()
        main._active_vision_tasks.clear()

        config = uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        server_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)

        try:
            async with ws_connect(f"ws://127.0.0.1:{port}/ws", proxy=None) as ws:
                init_msg = json.loads(await ws.recv())
                assert init_msg["type"] == "mode.state"
                epoch = int(init_msg["mode_epoch"])

                for i in range(trials):
                    cancel_confirmed.clear()
                    await ws.send(json.dumps({
                        "type": "user.message",
                        "mode_epoch": epoch,
                        "text": f"私密测试第{i+1}轮：给室友挑猫猫杯，预算200。",
                    }))

                    current_turn = 0
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                        msg = json.loads(raw)
                        if msg.get("type") == "audio.chunk" and msg.get("mode_epoch") == epoch:
                            pcm_bytes = base64.b64decode(msg["pcm_b64"], validate=True)
                            assert len(pcm_bytes) == 480 * 2
                            decoded_chunks_ok += 1
                            current_turn = int(msg["turn_id"])
                            break

                    cut_start = time.perf_counter()
                    await ws.send(json.dumps({
                        "type": "privacy.cut",
                        "mode_epoch": epoch,
                        "turn_id": current_turn,
                        "last_full_segment_id": 0,
                        "local_cut_ms": 0.9,
                    }))

                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                        msg = json.loads(raw)
                        if msg.get("type") == "mode.state" and msg.get("mode") == "public":
                            latencies_ms.append((time.perf_counter() - cut_start) * 1000.0)
                            assert msg.get("private_memory_count") is None
                            assert msg.get("suspended_preview") is None
                            new_epoch = int(msg["mode_epoch"])
                            break

                    # Explicitly verify the inflight TTS coroutine actually received CancelledError & exited
                    await asyncio.wait_for(cancel_confirmed.wait(), timeout=1.0)
                    cancelled_tasks += 1

                    # Drain 50ms window after public mode.state to verify zero late old-epoch frames
                    deadline = time.perf_counter() + 0.05
                    while time.perf_counter() < deadline:
                        rem = max(0.005, deadline - time.perf_counter())
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                            trailing = json.loads(raw)
                            if int(trailing.get("mode_epoch", -1)) == epoch and trailing.get("type") in (
                                "segment.begin", "audio.chunk", "segment.end"
                            ):
                                leaked_old_frames += 1
                        except asyncio.TimeoutError:
                            break

                    # Verify partial turn is absent in BOTH memory AND persisted SQLite turns table
                    if not any(
                        m.role == "assistant" and m.turn_id == current_turn
                        for m in session.private_history
                    ):
                        clean_mem_truncations += 1
                    if not stores[0].has_assistant_turn(current_turn):
                        clean_db_truncations += 1

                    await ws.send(json.dumps({"type": "resume.private", "mode_epoch": new_epoch}))
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                        msg = json.loads(raw)
                        if msg.get("type") == "mode.state" and msg.get("mode") == "private":
                            epoch = int(msg["mode_epoch"])
                            break
        finally:
            server.should_exit = True
            await server_task
            for store in stores:
                store.close()
            main.session = orig_session
            main.adapters = orig_adapters

    return {
        "trials": trials,
        "min_ms": round(min(latencies_ms), 2),
        "p50_ms": round(percentile(latencies_ms, 0.50), 2),
        "p95_ms": round(percentile(latencies_ms, 0.95), 2),
        "max_ms": round(max(latencies_ms), 2),
        "cancelled_tasks": cancelled_tasks,
        "leaked_old_frames": leaked_old_frames,
        "clean_mem_truncations": clean_mem_truncations,
        "clean_db_truncations": clean_db_truncations,
        "decoded_chunks_ok": decoded_chunks_ok,
        "ok": (
            leaked_old_frames == 0
            and cancelled_tasks == trials
            and clean_mem_truncations == trials
            and clean_db_truncations == trials
            and decoded_chunks_ok == trials
        ),
    }


def _qwen3_vl_image_tokens_estimate(width: int, height: int) -> int:
    """Alibaba Model Studio Qwen3-VL formula estimate: align to 32px patches + 2 visual boundary tokens."""
    h_bar = max(32, round(height / 32) * 32)
    w_bar = max(32, round(width / 32) * 32)
    return (h_bar // 32) * (w_bar // 32) + 2


def run_vision_debounce_and_estimate() -> dict[str, object]:
    """Offline synthetic event-stream replay of HeldObject debounce logic + Qwen3-VL formula estimate."""
    duration_ms = 120_000
    tick_ms = 360
    ticks = list(range(0, duration_ms, tick_ms))  # Exact length = 334

    # Synthetic detection schedule: (start_ms, end_ms, mode, label, assumed_roi_w, assumed_roi_h)
    events = [
        (25_000, 29_000, "private", "cup", 224, 256),
        (35_000, 35_500, "private", "cup", 224, 256),
        (60_000, 64_000, "public", "cup", 224, 256),
        (110_000, 111_400, "private", "book", 280, 360),
    ]

    active_label: str | None = None
    since = 0
    last_seen = 0
    active = False
    triggered_rois: list[tuple[str, int, int]] = []

    for now in ticks:
        hit = next((e for e in events if e[0] <= now <= e[1] and e[2] == "private"), None)
        if hit and (hit[3] == active_label or not active):
            if hit[3] != active_label or now - last_seen > 600:
                since = now
            active_label = hit[3]
            last_seen = now
            if not active and now - since >= 1000:
                active = True
                triggered_rois.append((hit[3], hit[4], hit[5]))
        elif not active:
            active_label = None
        if active and now - last_seen >= 600:
            active = False
            active_label = None

    with tempfile.TemporaryDirectory(prefix="presence-vision-bench-") as tmp:
        tmp_path = Path(tmp)
        stores = [DomainMemoryStore(tmp_path / f"{d}.db") for d in ("private", "public")]
        session = PresenceSession(*stores)
        try:
            assert session.begin_observation("obs-cup", "cup", epoch=1)
            assert session.store_observation_candidate("obs-cup", 1, "浅色猫猫陶瓷杯", "很可爱")
            assert session.commit_observation("obs-cup", epoch=1, require_server_candidate=True)
            session.end_observation("obs-cup")

            assert session.begin_observation("obs-book", "book", epoch=1)
            assert session.store_observation_candidate("obs-book", 1, "蓝色封面书", "在读什么")
            session.end_observation("obs-book")
            stale_dropped = not session.commit_observation("obs-book", epoch=1, require_server_candidate=True)
            committed_visual_facts = stores[0].count()
        finally:
            for store in stores:
                store.close()

    base_calls = 120
    roi_calls = len(triggered_rois)
    base_640_tokens = base_calls * _qwen3_vl_image_tokens_estimate(640, 360)
    base_720_tokens = base_calls * _qwen3_vl_image_tokens_estimate(1280, 720)
    roi_tokens = sum(_qwen3_vl_image_tokens_estimate(w, h) for _, w, h in triggered_rois)

    return {
        "ok": roi_calls == 2 and stale_dropped and committed_visual_facts == 1,
        "ticks_evaluated": len(ticks),
        "base_calls": base_calls,
        "roi_calls": roi_calls,
        "call_reduction_pct": round((1 - roi_calls / base_calls) * 100, 1),
        "base_640_tokens": base_640_tokens,
        "base_720_tokens": base_720_tokens,
        "roi_tokens": roi_tokens,
        "token_reduction_640_pct": round((1 - roi_tokens / base_640_tokens) * 100, 2),
        "token_reduction_720_pct": round((1 - roi_tokens / base_720_tokens) * 100, 2),
        "stale_dropped": stale_dropped,
        "committed_visual_facts": committed_visual_facts,
    }


async def run_long_context_60_turns_benchmark() -> dict[str, object]:
    """Stress-test 60 private turns, real summary transaction count, preference override, DB restart, and public isolation."""
    max_input_units = 1200
    peak_prompt_units = 0

    with tempfile.TemporaryDirectory(prefix="presence-longctx-") as tmp:
        priv_path = Path(tmp) / "private.db"
        pub_path = Path(tmp) / "public.db"

        s1 = PresenceSession(
            DomainMemoryStore(priv_path),
            DomainMemoryStore(pub_path),
            compact_threshold=10,
            max_input_tokens=max_input_units,
        )
        adapters = ModelAdapters(Settings(provider_mode="replay"))

        for turn in range(1, 36):
            if turn == 5:
                text = "我想给室友小林挑生日猫猫杯，她喜欢橘猫，挑礼物的预算200元以内。"
            elif turn == 12:
                text = "对了，我对海鲜过敏，聚餐千万别点虾蟹。"
            elif turn == 20:
                text = "租房预算1800元。"
            elif turn == 35:
                text = "挑礼物的预算改成150元以内吧，最近手头紧一点。"
            else:
                text = f"第{turn}轮日常闲聊：今天复习线性代数和系统设计，进度还算顺利。"
            tid = s1.start_user_turn(text, client_epoch=s1.mode_epoch)
            assert tid is not None
            msgs = s1.build_chat_messages(text)
            msg_units = estimate_tokens(msgs[0]["content"]) + sum(estimate_tokens(m["content"]) + 4 for m in msgs[1:])
            peak_prompt_units = max(peak_prompt_units, msg_units)
            s1.register_segments(tid, s1.mode_epoch, [f"收到第{turn}轮。"], stream_complete=True)
            s1.record_playback_ack(s1.mode_epoch, tid, 1, "spoken")
            s1.schedule_summary(adapters.summarize_private)
            if s1.private_summary_task is not None and not s1.private_summary_task.done():
                await s1.private_summary_task

        s1.private_memory.close()
        s1.public_memory.close()

        s2 = PresenceSession(
            DomainMemoryStore(priv_path),
            DomainMemoryStore(pub_path),
            compact_threshold=10,
            max_input_tokens=max_input_units,
        )
        try:
            restored_history_len = len(s2.private_history)
            for turn in range(36, 61):
                text = f"重启后第{turn}轮：继续整理项目文档和实验脚本。"
                tid = s2.start_user_turn(text, client_epoch=s2.mode_epoch)
                assert tid is not None
                msgs = s2.build_chat_messages(text)
                msg_units = estimate_tokens(msgs[0]["content"]) + sum(estimate_tokens(m["content"]) + 4 for m in msgs[1:])
                peak_prompt_units = max(peak_prompt_units, msg_units)
                s2.register_segments(tid, s2.mode_epoch, [f"好的，第{turn}轮记下了。"], stream_complete=True)
                s2.record_playback_ack(s2.mode_epoch, tid, 1, "spoken")
                s2.schedule_summary(adapters.summarize_private)
                if s2.private_summary_task is not None and not s2.private_summary_task.done():
                    await s2.private_summary_task

            budget_hits = s2.private_memory.search("挑礼物的预算多少钱")
            rent_hits = s2.private_memory.search("租房预算多少")
            roommate_hits = s2.private_memory.search("室友喜欢什么")
            allergy_hits = s2.private_memory.search("我有什么忌口过敏")
            unrelated_hits = s2.private_memory.search("火星轨道周期是多少天")
            all_active_facts = s2.private_memory.list_recent(50)

            budget_new_recalled = any("150" in h.content for h in budget_hits)
            budgets_separate = (any("1800" in h.content for h in rent_hits)
                                and all("150" not in h.content for h in rent_hits)
                                and all("1800" not in h.content for h in budget_hits))
            budget_old_suppressed = all("200" not in r["content"] for r in all_active_facts)
            roommate_recalled = any("橘猫" in h.content for h in roommate_hits)
            allergy_recalled = any("海鲜过敏" in h.content for h in allergy_hits)
            unrelated_empty = len(unrelated_hits) == 0

            snap = s2.cut_to_public(last_full_segment_id=1, local_cut_ms=1.1)
            s2.start_user_turn("你们刚才在聊什么？", client_epoch=s2.mode_epoch)
            pub_msgs = s2.build_chat_messages("你们刚才在聊什么？")
            pub_blob = json.dumps(pub_msgs, ensure_ascii=False)
            public_zero_leak = all(secret not in pub_blob for secret in ("小林", "橘猫", "150", "200", "1800", "海鲜过敏"))
            public_no_priv_count = snap["private_memory_count"] is None
            summary_text, covered = s2.private_memory.latest_summary()
            real_compactions = s2.private_memory.summary_count()
            no_open_txn = not s2.private_memory._conn.in_transaction and not s2.public_memory._conn.in_transaction
        finally:
            s2.private_memory.close()
            s2.public_memory.close()

    ok = all([
        restored_history_len > 0,
        budget_new_recalled,
        budgets_separate,
        budget_old_suppressed,
        roommate_recalled,
        allergy_recalled,
        unrelated_empty,
        peak_prompt_units <= max_input_units,
        public_zero_leak,
        public_no_priv_count,
        bool(summary_text) and covered > 0 and real_compactions > 0,
        no_open_txn,
    ])
    return {
        "ok": ok,
        "turns": 60,
        "restored_history_len": restored_history_len,
        "compactions": real_compactions,
        "covered_messages": covered,
        "max_input_units": max_input_units,
        "peak_prompt_units": peak_prompt_units,
        "budget_new_recalled": budget_new_recalled,
        "budgets_separate": budgets_separate,
        "budget_old_suppressed": budget_old_suppressed,
        "roommate_recalled": roommate_recalled,
        "allergy_recalled": allergy_recalled,
        "unrelated_empty": unrelated_empty,
        "public_zero_leak": public_zero_leak,
        "no_open_txn": no_open_txn,
    }


def render_markdown(
    privacy: dict[str, object],
    ws_cut: dict[str, object],
    vision: dict[str, object],
    longctx: dict[str, object],
    full_suite: dict[str, object] | None = None,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mem_pct = round(100.0 * int(ws_cut["clean_mem_truncations"]) / int(ws_cut["trials"]), 1)
    db_pct = round(100.0 * int(ws_cut["clean_db_truncations"]) / int(ws_cut["trials"]), 1)
    full_result = (f"{full_suite['passed']} 通过，{full_suite['failed']} 失败，{full_suite['errors']} 错误，"
                   f"{full_suite['skipped']} 跳过（{full_suite['elapsed_s']} s）" if full_suite else "未运行")
    privacy_detail = ""
    if "junit" in privacy:
        privacy_detail = (f"{privacy['replay_orders']} 组共 {privacy['replay_runs']} 次暗号回放，"
                          f"{privacy['junit']['state_tests']} 项状态隔离测试，")
    return f"""# Presence Agent 自动化实测基准报告

- **生成时间**：{now}
- **运行环境**：Python {platform.python_version()} · {platform.system()} {platform.release()}
- **数据隔离**：全程在临时目录运行（导入前即设置 `PRESENCE_SKIP_DOTENV=1` 与临时 `DATA_DIR`），不读写真实 `backend/data/*.db` 或 `.env`。
- **复现命令**：
  ```powershell
  cd backend
  .\\.venv\\Scripts\\python.exe -B scripts/run_benchmarks.py
  ```
- **口径说明**：本报告严格区分**本机实测指标**与**合成离线回放/公式估算指标**；任一验收门槛失败，脚本返回非零退出码。

---

## 1. 后端全量回归与隐私回放专项

先在临时库运行全部后端测试，再用独立临时库重跑隐私专项。专项用例已包含在全量统计中。专项核对 JUnit 中的 200 个乱序编号并检查状态隔离用例数。缺少回放编号、出现失败、跳过或筛除用例，都会使专项失败。固定种子为 `20261201`，每个编号用两套私密暗号分别核验公开 HTTP 请求体。

| 指标 | 实测结果 |
|---|---|
| 全量后端 pytest 回归 | **{full_result}** |
| 200 组双暗号隐私回放专项（含状态隔离） | **{privacy['summary']}**（{privacy_detail}耗时 {privacy['elapsed_s']} s） |
| 200 组双暗号回放公开 HTTP 边界私密泄露数 | **{privacy['leaks']}** |
| 两套暗号公开请求体字节级一致 | **{"PASS" if privacy["ok"] else "FAIL"}** |

---

## 2. 本机真实 TCP WebSocket 切断响应延迟与任务取消校验（实测）

启动真实本地 `uvicorn` 服务并通过 `websockets` 客户端建立回环 TCP WebSocket，按 20 ms 节拍推送**合法可解码的 24 kHz PCM16 Base64 帧**（每帧 480 samples），在播报途中连续触发 **{ws_cut['trials']} 次** `privacy.cut`：

| 指标 | 实测结果 |
|---|---|
| 实测次数与合法音频帧解码校验 | {ws_cut['trials']} 次（已解码验证 {ws_cut['decoded_chunks_ok']} 帧合法 PCM16） |
| 服务端 TCP WS 切断回执延迟（Min / P50 / P95 / Max） | **{ws_cut['min_ms']} / {ws_cut['p50_ms']} / {ws_cut['p95_ms']} / {ws_cut['max_ms']} ms** |
| 在飞 TTS 任务实际收到 `CancelledError` 并退出 | **{ws_cut['cancelled_tasks']}/{ws_cut['trials']}** |
| 切断后 50ms 窗口内旧 epoch 迟到音频帧泄露数 | **{ws_cut['leaked_old_frames']}** |
| 未播完半句干净截断（内存历史 / SQLite `turns` 落盘库） | **内存 {ws_cut['clean_mem_truncations']}/{ws_cut['trials']} ({mem_pct}%) · 文件库 {ws_cut['clean_db_truncations']}/{ws_cut['trials']} ({db_pct}%)** |

> **口径界定**：
> - 上表为**本机真实 TCP WebSocket 服务端切断、任务取消与落盘核验结果**；
> - 浏览器端静音不等待网络往返，通过独立 `GainNode` 执行 **20 ms** 线性淡出归零；
> - **端到端物理外录延迟**（旁人入镜 → 扬声器声学末音）需在真机环境下外录麦克风另行测量，不以上表替代。

---

## 3. 60 轮长上下文压测、重启恢复与中文 FTS5 召回（实测）

在临时 SQLite 文件上使用 WAL 模式进行 **60 轮私聊**。第 5 轮把挑礼物的预算定为 200 元，第 12 轮记录海鲜过敏，第 20 轮另记租房预算 1800 元，第 35 轮把挑礼物的预算改为 150 元。关闭数据库、重新创建会话，再完成剩余轮次，分别查询两项预算，最后切到公开模式追问。

| 指标 | 实测结果 |
|---|---|
| 总轮次与实际成功提交的摘要事务数 | {longctx['turns']} 轮 · 实际提交摘要事务 **{longctx['compactions']} 次**（累计覆盖 {longctx['covered_messages']} 条消息） |
| 重开数据库和会话后的历史恢复 | 恢复近期 {longctx['restored_history_len']} 条活跃消息（事务悬挂 = {not longctx['no_open_txn']}） |
| 输入启发式估算峰值 vs 预算上限（非模型分词器精确计费） | **{longctx['peak_prompt_units']} / {longctx['max_input_units']} 估算单位** |
| 完成第 60 轮后的 FTS5 召回 | 挑礼物的新预算 150 元={longctx['budget_new_recalled']} · 室友喜欢橘猫={longctx['roommate_recalled']} · 海鲜过敏={longctx['allergy_recalled']} |
| 分别查询挑礼物和租房预算，每个查询只返回本主题的金额 | **{longctx.get('budgets_separate', '未运行')}** |
| 改口旧值全库屏蔽（旧预算 200 不再出现在任何活跃事实） | **{longctx['budget_old_suppressed']}** |
| 无关查询零误命中（问“火星轨道周期”） | **{longctx['unrelated_empty']}**（返回 0 条） |
| 60 轮后切公开模式零泄露 | **{longctx['public_zero_leak']}** |

---

## 4. 视觉防抖逻辑离线回放与视觉 Token 公式估算（合成事件流 · 非真机摄像头实测）

> 说明：本节输入为**合成的 120 秒 5 幕检测事件序列**（每 360 ms 一步，共 **{vision['ticks_evaluated']} 步**）及假定 ROI 尺寸（杯子 `224×256`、书 `280×360`），用于验证端侧防抖/公开屏蔽/后端过期观察作废逻辑，并按百炼 **Qwen3-VL `32×32` patch + 2 边界 token** 公开规则估算理论降幅；**不包含真实摄像头检测与真实 VLM API 计费 `usage`**。

| 方案 | 2 分钟触发次数（合成序列回放） | 视觉 Image Tokens（Qwen3-VL 公式估算） | 相比 640×360@1fps 理论降幅 |
|---|---:|---:|---:|
| 基线 A：640×360 整帧每秒抽帧 | {vision['base_calls']} 次 | {vision['base_640_tokens']:,} | — |
| 基线 B：1280×720 整帧每秒抽帧 | {vision['base_calls']} 次 | {vision['base_720_tokens']:,} | — |
| **本文方案：端侧防抖 + 按需 `≤384px` ROI** | **{vision['roi_calls']} 次** | **{vision['roi_tokens']:,}** | **调用 -{vision['call_reduction_pct']}% · 估算 Token -{vision['token_reduction_640_pct']}%**（较 720p **-{vision['token_reduction_720_pct']}%**） |

- **后端观察作废实测**：放书撤回后迟到回包作废 = **{vision['stale_dropped']}**，最终仅有效举杯写入 `private.db`（视觉记忆条数 = **{vision['committed_visual_facts']}**）。
"""


def main_cli() -> None:
    print("[1/5] Running the full backend pytest suite (isolated temp DB)...")
    full = run_full_suite()
    print(f"      -> ok={full['ok']} {full['summary']}")
    print("[2/5] Running 200-order dual-canary replay + isolation suite (isolated temp DB)...")
    privacy = run_privacy_suite()
    print(f"      -> ok={privacy['ok']} ({privacy['elapsed_s']}s) {privacy['summary']}")

    print("[3/5] Running 30-trial real loopback TCP WebSocket privacy.cut + cancel/DB verification...")
    ws_cut = asyncio.run(run_real_ws_cut_benchmark(30))
    print(
        f"      -> ok={ws_cut['ok']} min={ws_cut['min_ms']}ms p50={ws_cut['p50_ms']}ms "
        f"p95={ws_cut['p95_ms']}ms max={ws_cut['max_ms']}ms cancelled={ws_cut['cancelled_tasks']}/{ws_cut['trials']} "
        f"db_clean={ws_cut['clean_db_truncations']}/{ws_cut['trials']} leaks={ws_cut['leaked_old_frames']}"
    )

    print("[4/5] Running 60-turn long-context + restart + FTS5 + override benchmark...")
    longctx = asyncio.run(run_long_context_60_turns_benchmark())
    print(
        f"      -> ok={longctx['ok']} compactions={longctx['compactions']} "
        f"peak_units={longctx['peak_prompt_units']}/{longctx['max_input_units']} "
        f"new_budget={longctx['budget_new_recalled']} old_suppressed={longctx['budget_old_suppressed']} "
        f"unrelated_empty={longctx['unrelated_empty']}"
    )

    print("[5/5] Running 120s synthetic debounce replay (334 ticks) & Qwen3-VL 32x32 formula estimate...")
    vision = run_vision_debounce_and_estimate()
    print(
        f"      -> ok={vision['ok']} ticks={vision['ticks_evaluated']} calls {vision['base_calls']} -> {vision['roi_calls']} "
        f"(-{vision['call_reduction_pct']}%), est tokens {vision['base_640_tokens']} -> {vision['roi_tokens']} "
        f"(-{vision['token_reduction_640_pct']}%)"
    )

    report = render_markdown(privacy, ws_cut, vision, longctx, full_suite=full)
    out_path = ROOT_DIR / "BENCHMARKS.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Saved report to {out_path}")

    if not all([full["ok"], privacy["ok"], ws_cut["ok"], longctx["ok"], vision["ok"]]):
        print("BENCHMARK GATE FAILED", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main_cli()
