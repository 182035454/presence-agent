"""Offline release and measurement regressions. All file fixtures live under tmp_path."""
from array import array
import asyncio
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch
import wave
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The portfolio whitelist excludes the repository's top-level scripts directory.
bundle = load("presence_bundle", "scripts/export_clean_bundle.py") if (ROOT / "scripts").is_dir() else None
needs_exporter = pytest.mark.skipif(bundle is None, reason="packaging checks run in the full source tree")
analysis = load("presence_eval", "backend/scripts/eval_external_recording.py")

DOCS = """README.md DESIGN.md BENCHMARKS.md .env.example .gitignore start.bat"""
SOURCE_ASSETS = """
backend/app/main.py backend/scripts/tool.py backend/tests/test_tool.py
backend/requirements.txt backend/pyproject.toml frontend/src/App.tsx frontend/scripts/smoke.mjs
frontend/index.html frontend/package.json frontend/package-lock.json frontend/tsconfig.json frontend/vite.config.ts
frontend/public/avatar.vrm frontend/public/ASSETS_CREDITS.md frontend/public/mmd/README.md
frontend/public/animations/wait.vrma frontend/public/libs/ammo.wasm.js frontend/public/vision/face.tflite
"""
GOOD = set((DOCS + " " + SOURCE_ASSETS).split())
PRIVATE = """
.env backend/data/private.db backend/app/private.DB backend/app/private.db-wal backend/scripts/private.DB-SHM
frontend/public/mmd/model.pmx frontend/public/mmd/tex/skin.png frontend/public/animations/nested/hidden.PMX
frontend/public/animations/.env frontend/src/.env.local frontend/scripts/node_modules/p/file.js
backend/tests/.pytest_cache/dummy backend/app/__pycache__/bad.pyc backend/scripts/.venv/key.py
frontend/dist/index.html unlisted.txt
""".split()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.mark.parametrize("outcome,code,expected", [
    ("", 0, (2, 0, 0, 0, True)), ("<skipped/>", 0, (1, 0, 0, 1, True)),
    ("<failure/>", 1, (1, 1, 0, 0, False)), ("<error/>", 1, (1, 0, 1, 0, False)),
])
def test_full_benchmark_counts_junit_and_ignores_inherited_filters(monkeypatch, outcome, code, expected):
    with patch.dict(os.environ):
        from scripts import run_benchmarks as bench
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k just_one")

    def fake_run(command, *, env, **kwargs):
        assert "tests" in command and "no:cacheprovider" in command and "-B" in command
        assert "PYTEST_ADDOPTS" not in env and env["PRESENCE_SKIP_DOTENV"] == env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert Path(env["DATA_DIR"]).is_absolute() and not Path(env["DATA_DIR"]).is_relative_to(ROOT)
        path = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--junitxml=")))
        path.write_text(f"<testsuites><testsuite><testcase name='a'/><testcase name='b'>{outcome}</testcase>"
                        "</testsuite></testsuites>", encoding="utf-8")
        return subprocess.CompletedProcess(command, code, stdout="fixture output", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = bench.run_full_suite()
    assert tuple(result[key] for key in ("passed", "failed", "errors", "skipped", "ok")) == expected


def test_long_context_benchmark_recalls_the_correct_budget_after_restart():
    with patch.dict(os.environ):
        from scripts import run_benchmarks as bench
        result = asyncio.run(bench.run_long_context_60_turns_benchmark())
    assert result["budget_new_recalled"] and result["budget_old_suppressed"]
    assert result["budgets_separate"] and result["public_zero_leak"] and result["ok"]


@needs_exporter
@pytest.mark.parametrize("zipped", [False, True], ids=["directory", "zip"])
def test_export_filters_and_checks_tampering(tmp_path, zipped):
    repo = tmp_path / "src"
    for name in GOOD:
        put(repo / name, name.encode())
    for name in PRIVATE:
        put(repo / name, b"PRIVATE-FIXTURE")
    out = tmp_path / ("portfolio.zip" if zipped else "portfolio")
    assert bundle.main(["--src", str(repo), "--out", str(out)]) == 0
    check = ["--src", str(repo), "--verify-only", str(out)]
    assert bundle.main(check) == 0
    if zipped:
        with zipfile.ZipFile(out) as archive:
            assert set(archive.namelist()) == GOOD
            assert all(archive.read(n) == n.encode() for n in GOOD)
        with zipfile.ZipFile(out, "a") as archive:
            archive.writestr("frontend/public/animations/nested/evil.PMX", b"x")
    else:
        actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        assert actual == GOOD
        assert all((out / n).read_bytes() == n.encode() for n in GOOD)
        put(out / "frontend/public/mmd/new-texture.png", b"x")
    assert bundle.main(check) != 0
    assert not (repo / "portfolio.zip").exists()


@needs_exporter
@pytest.mark.parametrize("zipped", [False, True], ids=["directory", "zip"])
def test_gate_detects_allowed_file_changes_and_refuses_in_tree_output(tmp_path, zipped):
    repo = tmp_path / "repo"
    for name in GOOD:
        put(repo / name, b"original")
    assert bundle.main(["--src", str(repo), "--out", str(repo / "nested" / "bundle.zip")]) != 0
    assert not (repo / "nested").exists()
    out = tmp_path / ("tampered.zip" if zipped else "tampered")
    if zipped:
        with zipfile.ZipFile(out, "w") as archive:
            for name in GOOD:
                archive.writestr(name, b"changed" if name == "README.md" else b"original")
    else:
        for name in GOOD:
            put(out / name, b"changed" if name == "README.md" else b"original")
    assert bundle.main(["--verify-only", str(out), "--src", str(repo)]) != 0


@needs_exporter
def test_zip_seal_and_required_assets(tmp_path):
    repo, out = tmp_path / "src", tmp_path / "bundle.zip"
    for name in GOOD - {"frontend/public/avatar.vrm"}:
        put(repo / name, b"fixture")
    assert bundle.main(["--src", str(repo), "--out", str(out)]) != 0
    assert not out.exists()
    put(repo / "frontend/public/avatar.vrm", b"vrm")
    assert bundle.main(["--src", str(repo), "--out", str(out)]) == 0
    pristine = out.read_bytes()
    pin = hashlib.sha256(pristine).hexdigest()
    check = ["--verify-only", str(out), "--expect-sha256", pin]
    assert bundle.main(check) == 0
    out.write_bytes(pristine + b"unexpected payload")
    assert bundle.main(check) != 0
    assert bundle.main(["--src", str(repo), "--verify-only", str(out)]) != 0


def fixture_wav(channels):
    rng = random.Random(29)
    rate, trial_ms, lead = 16000, 650, 175
    delays = [74 + 4 * i for i in range(30)]
    times = [lead + i * trial_ms for i in range(len(delays))]
    samples = array("h")
    for delay in delays:
        for k in range(rate * trial_ms // 1000):
            t = k * 1000 / rate - lead
            pause = 21 < t < 44 or (delay >= 174 and 8 < t < 134)
            gain = min(1, max(0, (delay - t) / 5)) if t >= -120 and not pause else 0
            voice = gain * (3600 * math.sin(math.tau * 280 * k / rate) + 850 * math.sin(math.tau * 730 * k / rate))
            beep = 11000 * math.sin(math.tau * 4000 * k / rate) if 0 <= t < 14 else 0
            samples.append(int(voice + (beep if channels == 1 else 0)) + rng.randint(-18, 18))
            if channels == 2:
                samples.append(int(beep) + rng.randint(-18, 18))
    if sys.byteorder == "big":
        samples.byteswap()
    file = io.BytesIO()
    with wave.open(file, "wb") as writer:
        writer.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(samples.tobytes())
    return file.getvalue(), times, delays


@pytest.mark.parametrize("channels,stamps", [(1, "auto"), (2, "auto"), (1, "json"), (2, "csv")])
def test_acoustic_latency_against_30_known_endings(tmp_path, channels, stamps):
    data, triggers, truth = fixture_wav(channels)
    wav, report, md = (tmp_path / name for name in ("recording.wav", "report.json", "report.md"))
    wav.write_bytes(data)
    args = ["audio-cut", str(wav), "--expected-count", "30", "--synthetic", "--json", str(report), "--markdown", str(md)]
    if channels == 2:
        args += ["--marker-channel", "2"]
    if stamps != "auto":
        path = tmp_path / ("trigger." + stamps)
        path.write_text(json.dumps({"triggers_ms": triggers}) if stamps == "json" else
                        "ts_ms\n" + "\n".join(map(str, triggers)), encoding="utf-8")
        args += ["--triggers", str(path)]
    assert analysis.main(args) == 0
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["gate"] == "PASS" and result["stats_ms"]["count"] == 30
    for row, trigger, delay in zip(result["trials"], triggers, truth):
        assert row["trigger_ms"] == pytest.approx(trigger, abs=2)
        assert row["latency_ms"] == pytest.approx(delay, abs=5)
    for field, expected in (("min", 74), ("p50", 132), ("p95", 184.2), ("max", 190)):
        assert result["stats_ms"][field] == pytest.approx(expected, abs=5)
    assert "合成 WAV" in md.read_text(encoding="utf-8")


def test_silence_or_truncated_tails_do_not_pass():
    data, triggers, _ = fixture_wav(1)
    for stamps, window in (([15], 1200), ([triggers[0]], 60)):
        r = analysis.audio_cut(io.BytesIO(data), stamps, window_ms=window, hold_ms=45)
        assert r["gate"] == "FAIL" and r["stats_ms"]["count"] == 0
    bad = analysis.audio_cut(io.BytesIO(data), triggers, limit_ms=100)
    assert bad["stats_ms"]["count"] == 30 and bad["gate"] == "FAIL"
    assert bad["scope"] == "真实声学外录（含采集与声卡缓冲）"


def test_vision_usage_uses_reported_totals(tmp_path):
    def log(path, count, mode, prompt, image, total):
        rows = [dict(ts_ms=i * 1000, mode=mode, prompt_tokens=prompt, image_tokens=image, total_tokens=total)
                for i in range(count)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    base, roi, out, md = (tmp_path / name for name in ("full.jsonl", "roi.jsonl", "out.json", "out.md"))
    log(base, 10, "full", 100, 60, 110)
    log(roi, 2, "roi", 80, 30, 99)
    assert analysis.main(["vision-usage", "--baseline", str(base), "--roi", str(roi),
                          "--json", str(out), "--markdown", str(md)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["baseline"]["total_tokens"] == 1100 and r["roi"]["total_tokens"] == 198
    assert r["reduction_pct"] == {"calls": 80, "prompt_tokens": 84, "image_tokens": 90, "total_tokens": 82}
    assert "公式估算未纳入" in md.read_text(encoding="utf-8")
    assert analysis.vision_usage(base.read_text(encoding="utf-8").splitlines(), [])["reduction_pct"]["calls"] == 100
    for invalid in ({"usage_source": "estimated"}, {"image_tokens": None}, {"total_tokens": -4}):
        row = {"ts_ms": 1, "mode": "roi", "prompt_tokens": 8, "image_tokens": 2, "total_tokens": 9, **invalid}
        with pytest.raises(ValueError):
            analysis.usage([json.dumps(row)])
