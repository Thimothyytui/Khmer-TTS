# Edge TTS Local Dubbing Pipeline (8-Step Blueprint)

A local, modular Python CLI built from the 8-step production blueprint:

1. **Voice Lock** ([`voice_lock.py`](dubbing_pipeline/voice_lock.py)) — Preset catalog (`km_male`, `km_female`, `en_andrew`, `en_brian`, `en_jenny`, `en_aria`) + immutable `StrictVoiceLock` so voices never drift mid-story.
2. **Direct WS & Swappable Client** ([`ws_client.py`](dubbing_pipeline/ws_client.py)) — `TTSEngine` interface with `EdgeTTSClient` (default, powered by `edge-tts` DRM handling) and `EdgeDirectWSClient` (raw `aiohttp` WebSocket sending `Path:speech.config` + `Path:ssml`), enforcing `len(audio) > 100` bytes.
3. **3-Layer SSML & XML Escaping** ([`ssml_builder.py`](dubbing_pipeline/ssml_builder.py)) — `<speak>` → `<voice>` → `<prosody>` with `(speed - 1) * 100` rate conversion and XML control-char stripping.
4. **Batch Planner** ([`batch_planner.py`](dubbing_pipeline/batch_planner.py)) — Groups 3–5 lines (default 4) per request, splits on `>350` chars or speaker change (Dual Voice), throttles with `Semaphore(12)` + `20ms` pacing.
5. **Silence Split & Mismatch Safety Guard** ([`silence_split.py`](dubbing_pipeline/silence_split.py)) — Converts MP3 → 44.1 kHz mono PCM WAV, splits at `-42 dB` / `>= 0.40s` with `25ms` pad and `peak >= 100`. If clip count doesn't match line count, discards the batch and retries line-by-line so sync never drifts.
6. **Rhythm & Tempo Fit** ([`rhythm_tempo.py`](dubbing_pipeline/rhythm_tempo.py)) — Keeps normal/short clips at `1.00x`, speeds up long clips via FFmpeg `atempo` capped at `<= 1.8x` to fit the SRT slot with breathing room. Defaults to `1.10x` base speed for Khmer storytelling.
7. **Error Classifier, Retries & 95% Gate** ([`retry_gate.py`](dubbing_pipeline/retry_gate.py)) — Classifies `rate_limit` (429/503), `handshake` (401/403), `connection`, and `incomplete_audio`; applies 8s timeout, 2 jittered retries, single-line fallback, and a `>= 95%` gate before mixing/muxing.
8. **SRT Alignment, BGM Auto-Ducking & MP4 Mux** ([`mix_ducking.py`](dubbing_pipeline/mix_ducking.py)) — Sample-accurate timeline placement at SRT `start_ms` (plus `build_ffmpeg_adelay_amix_cmd` helper), FFmpeg `sidechaincompress=threshold=0.04:ratio=6:attack=25:release=260`, `loudnorm=I=-16:TP=-1.5:LRA=11`, and MP4 `-movflags +faststart`.

---

## Prerequisites
- **Python 3.10+**
- **FFmpeg** installed and available on `PATH`
  - **Windows:** `winget install Gyan.FFmpeg`
  - **macOS:** `brew install ffmpeg`
  - **Ubuntu/Debian:** `sudo apt-get install -y ffmpeg`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # Optional: installs the `edge-dub` command
```

Or just use the included launchers (`./run_dub.sh` on macOS/Linux, `run_dub.bat` on Windows).

## Quick Usage

List built-in voices:
```bash
python -m dubbing_pipeline --list-voices
```

Dub a Khmer SRT (default `km_male`, speed `1.10x`):
```bash
python -m dubbing_pipeline examples/EP001_km.srt -o output
```

Dub with Dual Voice (`[narrator]:` / `[hero]:` tags in SRT):
```bash
python -m dubbing_pipeline examples/EP001_en.srt \
  -v en_andrew \
  --speaker hero=en_aria \
  --speed 1.0 \
  -o output
```

Dub with background music auto-ducking and mux into MP4:
```bash
python -m dubbing_pipeline examples/EP001_km.srt \
  -v km_female \
  --speed 1.10 \
  --bgm music.mp3 \
  --bgm-volume 0.25 \
  --video input.mp4 \
  -o output
```

Switch to the raw WebSocket SSML backend:
```bash
python -m dubbing_pipeline examples/EP001_km.srt --backend direct-ws -o output
```

## Outputs
Inside `--output` (default `./output`):
- `<stem>_voice.wav` — aligned 44.1 kHz mono voiceover track
- `<stem>_dubbed.mp3` — normalized (and BGM-ducked if `--bgm` provided) final audio
- `<stem>_dubbed.mp4` — muxed video with `-movflags +faststart` (if `--video` provided)
- `<stem>_report.json` — full run stats, batch fallback count, gate status, and per-line errors

## Running Tests (offline)

```bash
pytest -v
```

## Tip
Test on a single episode (`EP001.srt`) before batch-running many episodes. Use `--keep-temp` if you want to inspect the intermediate `_work/` batch and split WAV clips.
