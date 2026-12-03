"""Analyze externally recorded PCM16 WAVs or two sets of actual provider usage logs.

audio-cut capture.wav [--triggers times.json | --beep-hz 4000]
Stereo channels are 1-based. With a separate marker, specify --marker-channel 2.
Trigger times are milliseconds on the WAV timeline. CSV accepts ts_ms or trigger_ms.
vision-usage --baseline full-frame.jsonl --roi roi.jsonl
Each line is one API response from the same video interval. Missing usage is an error.
Both modes support --json FILE, --markdown FILE, --format markdown and --synthetic.
"""
import argparse
from array import array
import csv
import json
import math
from pathlib import Path
import sys
import wave


def quantile(values, fraction):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * fraction
    lo = int(pos)
    return ordered[lo] + (ordered[math.ceil(pos)] - ordered[lo]) * (pos - lo)


def read_stamps(path):
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = data["triggers_ms"] if isinstance(data, dict) else data
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [r for r in csv.reader(handle) if r and any(c.strip() for c in r)]
        if rows and any(k in rows[0] for k in ("ts_ms", "trigger_ms")):
            rows = [dict(zip(rows[0], r)) for r in rows[1:]]
        else:
            rows = [r[0] for r in rows]
    if not isinstance(rows, list):
        raise ValueError("expected a list of millisecond timestamps")
    return [float(r.get("trigger_ms", r.get("ts_ms")) if isinstance(r, dict) else r) for r in rows]


def envelope(track, rate, hz, detect):
    """RMS in centered 5 ms windows. A three-tap FIR removes the calibration frequency."""
    lag = max(1, round(rate / (3 * hz))) if hz else 0
    side = 1 / (2 - 2 * math.cos(math.tau * hz * lag / rate)) if hz else 0
    middle = 1 - 2 * side
    if detect:
        period = rate // math.gcd(rate, hz)
        cos = [math.cos(math.tau * hz * k / rate) for k in range(period)]
        sin = [math.sin(math.tau * hz * k / rate) for k in range(period)]
    # Prefix sums of 1 ms blocks avoid rescanning samples for each overlapping window.
    blocks = []
    raw, real, imag = ([0.0] for _ in range(3))
    edges = [round(i * rate / 1000) for i in range(len(track) * 1000 // rate + 1)]
    for start, stop in zip(edges, edges[1:]):
        p = q = x = y = 0.0
        for k in range(start, stop):
            v = track[k]
            filtered = (side * (v + track[k - 2 * lag]) + middle * track[k - lag]
                        if hz and k >= 2 * lag else v)
            p += filtered * filtered
            if detect:
                q += v * v
                x += v * cos[k % period]
                y += v * sin[k % period]
        blocks.append(p)
        if detect:
            raw.append(raw[-1] + q)
            real.append(real[-1] + x)
            imag.append(imag[-1] + y)
    # A marker edge can leave a sub-millisecond click even after the notch.
    power = [0.0]
    for i, p in enumerate(blocks):
        if hz and 2 <= i < len(blocks) - 2:
            p = sorted(blocks[i - 2:i + 3])[2]
        power.append(power[-1] + p)
    rms, tones, purity = [], [], []
    for i in range(len(edges) - 5):
        j = i + 5
        n = edges[j] - edges[i]
        rms.append(math.sqrt(max(0, power[j] - power[i]) / n))
        if detect:
            tone2 = 2 * ((real[j] - real[i]) ** 2 + (imag[j] - imag[i]) ** 2) / n
            tones.append(math.sqrt(tone2 / n))
            purity.append(tone2 / max(1, raw[j] - raw[i]))
    flags = []
    if tones:
        gate = max(3, 5 * quantile(tones, 0.20))
        flags = [level > gate and share >= 0.40 for level, share in zip(tones, purity)]
    return rms, flags


def beep_onsets(flags):
    triggers, start = [], None
    for i, high in enumerate([*flags, False]):
        if high and start is None:
            start = i
        elif not high and start is not None:
            if 5 <= i - start <= 150:
                triggers.append(start + 2.5)
            start = None
    return triggers


def measure(rms, stamps, hold_ms, window_ms):
    noise = quantile(rms, 0.15)
    trials = []
    for i, stamp in enumerate(stamps):
        # Window index 0 is centered 2.5 ms after the start of the file.
        first = max(0, math.ceil(stamp - 2.5))
        until = min(stamp + window_ms, stamps[i + 1] if i + 1 < len(stamps) else math.inf)
        stop = min(len(rms), math.ceil(until - 2.5))
        before = rms[max(0, first - 150):max(0, first - 3)]
        segment = rms[first:stop]
        # Limit the local estimate when ongoing speech occupies most of the observation window.
        local_noise = min(quantile(segment, 0.15), max(1, noise) * 3) if segment else noise
        threshold = max(2.0, 3.0 * max(noise, local_noise))
        trial = {"trigger_ms": stamp, "latency_ms": None}
        if not before or quantile(before, 0.8) <= threshold:
            trial["error"] = "no audible speech before trigger"
        else:
            quiet = 0
            last_silence = None
            for j, level in enumerate(segment):
                quiet = quiet + 1 if level <= threshold else 0
                if quiet == hold_ms:
                    last_silence = first + j - quiet + 1 + 2.5
            # Count later syllables after an internal pause. The next trigger may have its own speech pre-roll.
            next_trial = i + 1 < len(stamps) and until == stamps[i + 1]
            if last_silence is not None and (quiet >= hold_ms or next_trial):
                trial["latency_ms"] = round(max(0, last_silence - stamp), 3)
            else:
                trial["error"] = "no confirmed silence before next trigger or recording/window end"
        trials.append(trial)
    return trials


def audio_cut(wav, stamps=None, *, hz=4000, audio_channel=None, marker_channel=None,
              hold_ms=100, window_ms=1200, limit_ms=250, expected=None, synthetic=False):
    with wave.open(str(wav) if isinstance(wav, Path) else wav, "rb") as source:
        channels, rate = source.getnchannels(), source.getframerate()
        if channels not in (1, 2) or source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError("expected uncompressed mono/stereo 16-bit PCM WAV")
        frames = source.getnframes()
        samples = array("h")
        samples.frombytes(source.readframes(frames))
        if len(samples) != frames * channels:
            raise ValueError("truncated WAV")
    if sys.byteorder == "big":
        samples.byteswap()
    if not (1000 <= rate and 0 < hold_ms <= window_ms and math.isfinite(limit_ms) and limit_ms >= 0):
        raise ValueError("invalid sample rate, analysis window, silence hold or latency limit")
    if any(c is not None and c not in range(1, channels + 1) for c in (audio_channel, marker_channel)):
        raise ValueError("channel does not exist in WAV")
    if not 0 < hz < rate / 2:
        if stamps is None:
            raise ValueError("choose a marker frequency below Nyquist or supply timestamps")
        hz = 0
    if expected is not None and expected < 1:
        raise ValueError("expected trial count must be positive")
    speech, markers = [], []
    for ch in range(1, channels + 1):
        listen = (ch == audio_channel if audio_channel else channels == 1 or ch != marker_channel)
        detect = stamps is None and (marker_channel is None or ch == marker_channel)
        if not (listen or detect):
            continue
        levels, flags = envelope(samples[ch - 1::channels], rate, hz, detect)
        if listen:
            speech.append(levels)
        if detect:
            markers.append(flags)
    rms = [max(s) for s in zip(*speech)]  # never cancel opposite-phase stereo
    if not rms:
        raise ValueError("recording is too short")
    trigger_source = "beep" if stamps is None else "timestamps"
    if stamps is None:
        stamps = beep_onsets([any(s) for s in zip(*markers)])
    if (not stamps or any(not math.isfinite(t) or not 0 <= t < frames * 1000 / rate for t in stamps)
            or any(b <= a for a, b in zip(stamps, stamps[1:]))):
        raise ValueError("no triggers or timestamps not strictly increasing within WAV")
    trials = measure(rms, stamps, hold_ms, window_ms)
    values = [t["latency_ms"] for t in trials if t["latency_ms"] is not None]
    stats = {"count": len(values), "min": None, "p50": None, "p95": None, "max": None}
    if values:
        stats.update(min=min(values), p50=quantile(values, 0.50), p95=quantile(values, 0.95), max=max(values))
    passed = len(values) == len(stamps) and (expected is None or len(values) == expected) and stats["p95"] <= limit_ms
    return {"scope": "合成 WAV 算法验证" if synthetic else "真实声学外录（含采集与声卡缓冲）",
            "trigger_source": trigger_source, "sample_rate_hz": rate, "hold_ms": hold_ms, "window_ms": window_ms,
            "triggers": len(stamps), "expected": expected, "stats_ms": stats, "limit_ms": limit_ms,
            "gate": "PASS" if passed else "FAIL", "trials": trials}


TOKEN_FIELDS = ("prompt_tokens", "image_tokens", "total_tokens")


def usage(lines):
    result = dict.fromkeys(("calls", *TOKEN_FIELDS), 0)
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if (not isinstance(row, dict) or type(row["ts_ms"]) not in (int, float)
                    or not math.isfinite(row["ts_ms"]) or row["ts_ms"] < 0
                    or not isinstance(row["mode"], str) or not row["mode"].strip()
                    or any(type(row[k]) is not int or row[k] < 0 for k in TOKEN_FIELDS)
                    or row["total_tokens"] < max(row["prompt_tokens"], row["image_tokens"])
                    or row.get("estimated") or row.get("is_estimate")
                    or row.get("usage_source", "api") not in ("api", "actual", "provider", "measured")):
                raise ValueError
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"line {i}: missing/invalid provider usage or estimated tokens") from exc
        result["calls"] += 1
        for k in TOKEN_FIELDS:
            result[k] += row[k]
    return result


def vision_usage(baseline, roi, synthetic=False):
    full, crop = usage(baseline), usage(roi)
    if not full["calls"]:
        raise ValueError("baseline has no API calls")
    reduction = {k: 100 * (full[k] - crop[k]) / full[k] if full[k] else None for k in full}
    return {"scope": "合成 API 日志验证" if synthetic else "API 调用日志实测（供应商 usage）",
            "baseline": full, "roi": crop, "reduction_pct": reduction}


def markdown(report):
    def number(value):
        return "—" if value is None else f"{value:.2f}"
    lines = ["### " + report["scope"], ""]
    if "trials" in report:
        s = report["stats_ms"]
        lines += ["| 可测 / 触发 | Min (ms) | P50 (ms) | P95 (ms) | Max (ms) | 门禁 |",
                  "|---:|---:|---:|---:|---:|---|",
                  f"| {s['count']} / {report['triggers']} | " + " | ".join(number(s[k]) for k in ("min", "p50", "p95", "max"))
                  + f" | {report['gate']} (P95 ≤ {report['limit_ms']:g} ms) |", "",
                  "起点为 WAV 时间轴的外部触发。终点为末音降到底噪阈值并保持静音的起始时刻。分位数采用线性插值。"]
    else:
        lines += ["| 指标 | 基线 1 fps 整帧 | 端侧防抖 ROI | 降幅 |", "|---|---:|---:|---:|"]
        for k in report["baseline"]:
            pct = report["reduction_pct"][k]
            lines.append(f"| {k} | {report['baseline'][k]} | {report['roi'][k]} | " +
                         ("—" if pct is None else f"{pct:.2f}%") + " |")
        lines += ["", "按同一视频时段每行一次调用汇总。总量直接取 total_tokens，图像 Token 可能已计入 prompt_tokens。公式估算未纳入。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audio = commands.add_parser("audio-cut")
    audio.add_argument("wav", type=Path)
    audio.add_argument("--triggers", type=Path)
    audio.add_argument("--beep-hz", type=int, default=4000)
    audio.add_argument("--audio-channel", type=int)
    audio.add_argument("--marker-channel", type=int)
    audio.add_argument("--hold-ms", type=int, default=100)
    audio.add_argument("--window-ms", type=int, default=1200)
    audio.add_argument("--limit-ms", type=float, default=250)
    audio.add_argument("--expected-count", type=int)
    vision = commands.add_parser("vision-usage")
    vision.add_argument("--baseline", type=Path, required=True)
    vision.add_argument("--roi", type=Path, required=True)
    for cmd in (audio, vision):
        cmd.add_argument("--format", choices=("json", "markdown"), default="json")
        cmd.add_argument("--json", type=Path)
        cmd.add_argument("--markdown", type=Path)
        cmd.add_argument("--synthetic", action="store_true", help="label fixtures as synthetic evidence")
    args = parser.parse_args(argv)
    try:
        if args.command == "audio-cut":
            inputs = [args.wav, args.triggers]
            stamps = read_stamps(args.triggers) if args.triggers else None
            report = audio_cut(args.wav, stamps, hz=args.beep_hz, audio_channel=args.audio_channel,
                               marker_channel=args.marker_channel, hold_ms=args.hold_ms, window_ms=args.window_ms,
                               limit_ms=args.limit_ms, expected=args.expected_count, synthetic=args.synthetic)
        else:
            inputs = [args.baseline, args.roi]
            with args.baseline.open(encoding="utf-8-sig") as baseline, args.roi.open(encoding="utf-8-sig") as roi:
                report = vision_usage(baseline, roi, args.synthetic)
        outputs = [p.resolve() for p in (args.json, args.markdown) if p]
        if len(outputs) != len(set(outputs)) or set(outputs) & {p.resolve() for p in inputs if p}:
            raise ValueError("choose distinct input and output files")
        data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        md = markdown(report)
        for path, content in ((args.json, data), (args.markdown, md)):
            if path:
                path.write_text(content, encoding="utf-8")
        print(md if args.format == "markdown" else data, end="")
        return int(report.get("gate") == "FAIL")
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error, csv.Error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
