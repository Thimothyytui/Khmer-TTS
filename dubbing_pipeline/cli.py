"""Command-line interface for the local 8-step Edge TTS dubbing pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .pipeline import DubbingConfig, run_dubbing_pipeline
from .voice_lock import VOICE_CATALOG


def _parse_speaker_map(items: list[str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    if not items:
        return result
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --speaker mapping {item!r}. Expected speaker=voice")
        speaker, voice = item.split("=", 1)
        result[speaker.strip()] = voice.strip()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edge-dub",
        description="Local 8-step Edge TTS SRT dubbing pipeline with voice lock, batching, silence split, tempo fit, retry gate, and BGM auto-ducking.",
    )
    parser.add_argument("srt", nargs="?", help="Path to input .srt subtitle file")
    parser.add_argument("-o", "--output", default="output", help="Output directory (default: ./output)")
    parser.add_argument(
        "-v",
        "--voice",
        default="km_male",
        help="Voice alias or ID (default: km_male). Use --list-voices to see presets.",
    )
    parser.add_argument(
        "--speaker",
        action="append",
        metavar="NAME=VOICE",
        help="Dual-voice mapping for [NAME]: tags in SRT (repeatable).",
    )
    parser.add_argument("--allow-custom-voice", action="store_true", help="Allow any Edge TTS voice ID outside the preset catalog.")
    parser.add_argument("--speed", type=float, default=1.10, help="Base narration speed 0.5–2.0 (default: 1.10 for Khmer storytelling)")
    parser.add_argument("--pitch", default="+0Hz", help="SSML pitch adjustment (default: +0Hz)")
    parser.add_argument("--backend", choices=["edge-tts", "direct-ws"], default="edge-tts", help="TTS client backend (default: edge-tts)")
    parser.add_argument("--proxy", default=None, help="Optional HTTP/SOCKS proxy URL")
    parser.add_argument("--batch-size", type=int, default=4, help="Lines per batch 1–5 (default: 4)")
    parser.add_argument("--max-chars", type=int, default=350, help="Max characters per batch (default: 350)")
    parser.add_argument("--break-ms", type=int, default=600, help="SSML break duration in ms (default: 600)")
    parser.add_argument("--concurrency", type=int, default=12, help="Max concurrent requests (default: 12)")
    parser.add_argument("--max-tempo", type=float, default=1.8, help="Max FFmpeg atempo speedup (default: 1.8)")
    parser.add_argument("--bgm", default=None, help="Optional background music audio file for auto-ducking")
    parser.add_argument("--bgm-volume", type=float, default=0.25, help="BGM volume before ducking (default: 0.25)")
    parser.add_argument("--video", default=None, help="Optional source video to mux dubbed audio into MP4")
    parser.add_argument("--gate", type=float, default=0.95, help="Minimum success rate gate (default: 0.95)")
    parser.add_argument("--force-output", action="store_true", help="Write audio/MP4 even if success gate is below threshold")
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate _work/ clips for debugging")
    parser.add_argument("--list-voices", action="store_true", help="List built-in voice catalog presets and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_voices:
        print("Built-in Voice Catalog:")
        for alias, profile in VOICE_CATALOG.items():
            print(f"  {alias:10s} -> {profile.voice_id:34s} ({profile.label}, default speed {profile.default_speed}x)")
        return 0

    if not args.srt:
        parser.error("srt path is required unless --list-voices is specified")

    srt_path = Path(args.srt)
    if not srt_path.exists():
        print(f"Error: SRT file not found: {srt_path}", file=sys.stderr)
        return 2

    cfg = DubbingConfig(
        srt_path=srt_path,
        output_dir=Path(args.output),
        voice=args.voice,
        speed=args.speed,
        pitch=args.pitch,
        speaker_map=_parse_speaker_map(args.speaker),
        allow_custom_voice=args.allow_custom_voice,
        backend=args.backend,
        proxy=args.proxy,
        batch_size=args.batch_size,
        max_chars=args.max_chars,
        break_ms=args.break_ms,
        concurrency=args.concurrency,
        max_tempo=args.max_tempo,
        bgm_path=Path(args.bgm) if args.bgm else None,
        bgm_volume=args.bgm_volume,
        video_path=Path(args.video) if args.video else None,
        gate_threshold=args.gate,
        force_output=args.force_output,
        keep_temp=args.keep_temp,
    )

    report = run_dubbing_pipeline(cfg)
    print(f"Completed in {report.elapsed_sec:.2f}s | {report.succeeded_lines}/{report.total_lines} lines ({report.gate.success_rate * 100:.1f}%)")
    print(f"Batches: {report.total_batches} | Fallbacks to 1-line: {report.batch_fallbacks}")
    print(f"Gate (>= {report.gate.threshold * 100:.0f}%): {'PASS' if report.gate.passed else 'FAIL'}")
    if report.final_audio:
        print(f"Audio: {report.final_audio}")
    if report.final_mp4:
        print(f"Video: {report.final_mp4}")
    if report.failures:
        print(f"Failed lines: {len(report.failures)} (see report JSON in {args.output})", file=sys.stderr)

    return 0 if report.gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
