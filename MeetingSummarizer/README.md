# Meeting Summarizer

Upload a meeting recording, get a transcript and a summary. Everything runs
locally by default -- the audio never leaves the machine. ChatGPT is optional and
only used if you supply a key.

Runs the same way on Linux and Windows: `pip install`, then launch. No system
ffmpeg, no conda, no Docker.

## Install

Needs **Python 3.12** (3.13 also works). Not 3.14+ yet -- some of the pinned
wheels aren't built for it.

**Linux / macOS**

```bash
./run.sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Both scripts create `venv/`, install the pinned dependencies, and launch the app
in your browser. Re-run them any time; they're idempotent.

Prefer doing it by hand:

```bash
python3 -m venv venv                 # Windows: py -3.12 -m venv venv
venv/bin/python -m pip install -r requirements.txt   # Windows: venv\Scripts\python.exe
venv/bin/python app.py
```

## First run is slow, and that's normal

Models download themselves on first use -- there is **no separate pull step**.
Depending on which models you pick that's roughly 1-4 GB into
`~/.cache/huggingface` (same path on Windows, under your user folder).

The download progress bars print in the **terminal**, not in the browser. The
web UI just shows a spinner, so the first run looks frozen for a few minutes. It
isn't.

## Speaker amt

If you know how many people are in the recording, type it into the **Speaker
amt** field (or pass `--speakers N` on the command line). It's the cheapest
accuracy win the app has:

- **Acoustic speaker ID** stops estimating the number of voices and clusters to
  exactly that many -- guessing the count wrong is where diarization usually
  goes wrong.
- **AI speaker ID** (the ChatGPT / local-model fallback) is told the exact
  number of `[Speaker N]` labels it is allowed to use, instead of being asked to
  work it out from the text.
- `1` means a monologue: speaker ID is skipped entirely, which also skips a
  model load.

Leave it at `0` (or blank) to auto-detect, which is the previous behavior.

## Optional extras

| What | Why | How |
| --- | --- | --- |
| Hugging Face token | Acoustic speaker ID (most accurate) | Set `HF_READ_TOKEN`, or paste it in the UI. Also accept the terms at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) -- the token alone isn't enough for that gated model. |
| OpenAI API key | ChatGPT summarizer, and the ChatGPT speaker-ID fallback | Set `OPENAI_API_KEY`, or paste it in the UI. |

Neither is required. Without them the app runs fully offline, falling back to a
local model for speaker ID and summarization, and telling you in the UI what it
fell back to.

The app prints a masked environment check at startup, so if you set a variable
and it says `not set`, it wasn't exported in the terminal you launched from.

## GPU

Optional. Transcription is deliberately pinned to CPU (faster-whisper's
CTranslate2 backend wants CUDA 12 libraries while torch ships CUDA 13 -- mixing
them fails with `Library libcublas.so.12 ... cannot be loaded`). CPU is fast
enough for meeting-length audio.

A GPU only accelerates speaker diarization and the local summarizer. On Linux
the pinned torch wheel already includes CUDA. On Windows, PyPI's torch is
CPU-only; install torch and torchaudio from the CUDA index on
[pytorch.org](https://pytorch.org) at the pinned versions first, then run
`pip install -r requirements.txt`.

## Command line

The pipeline also runs headless:

```bash
venv/bin/python meeting_summarizer.py recording.mp4 --output-dir out --diarize --speakers 3
```

`--asr-model auto` (the default) picks a Whisper size from detected VRAM.
See `--help` for the rest.

## Windows notes

- **Symlink warning from Hugging Face** on first download is harmless -- the
  cache copies files instead of linking, which roughly doubles its disk use.
  To silence it, enable Settings → System → For developers → Developer Mode.
- **You do not need ffmpeg.** Audio is decoded through PyAV, which bundles its
  own FFmpeg libraries. A system ffmpeg is only used as a fallback for exotic
  containers PyAV can't open.
- If you install ffmpeg anyway and want acoustic speaker ID to use it, it must
  be a **"shared"** build (with `avcodec-*.dll` next to `ffmpeg.exe`). The
  default static builds from winget/chocolatey have no DLLs. This app avoids
  the issue entirely by handing pyannote an in-memory waveform instead of a
  file path -- but that's why other projects break there.

## Why there's no Docker setup

It would cost more than it saves here. The install is already a single
`pip install` with zero system dependencies on both platforms, whereas Docker on
Windows means Docker Desktop plus a WSL2 backend, an 8-12 GB CUDA image, the
NVIDIA Container Toolkit for GPU passthrough, a mounted volume so the model
cache survives rebuilds, and losing `inbrowser=True` in favour of port mapping.

Docker earns its keep the day you deploy this to a server for other people to
use. For "develop on Linux, also run on Windows", the venv is the lighter tool.
