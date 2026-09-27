import argparse
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Callable, List, Optional, Tuple


# Default local model used both as the "llm" provider and as the fallback when
# the OpenAI path is unavailable.
DEFAULT_LLM_MODEL = "qwen3:8b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
# Pulled in by the pipeline above rather than loaded directly, but gated on its
# own, so it needs its own terms acceptance -- named here for the error message.
SEGMENTATION_MODEL = "pyannote/segmentation-3.0"
# Contextual (text-only) speaker guessing can over-split on rapid back-and-forth
# dialogue -- if it reports more speakers than this, treat the guess as broken
# rather than shipping something like "[Speaker 47]".
MAX_PLAUSIBLE_SPEAKERS = 12


# --------------------------------------------------------------------------- #
# Audio extraction
# --------------------------------------------------------------------------- #
def _decode_audio_pyav(input_path: str, output_path: str, sample_rate: int) -> str:
    """Decode any container to mono PCM WAV using PyAV.

    PyAV bundles its own FFmpeg libraries, so this path needs nothing installed
    on the system -- which is the point: a bare `ffmpeg` subprocess works on a
    typical Linux box and dies with "[WinError 2] The system cannot find the
    file specified" on a clean Windows one.
    """
    import av
    import numpy as np
    import soundfile as sf

    with av.open(input_path) as container:
        if not container.streams.audio:
            raise RuntimeError("the file has no audio stream")
        stream = container.streams.audio[0]
        stream.thread_type = "AUTO"

        # Down to the mono 16 kHz PCM that both Whisper and pyannote expect.
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        blocks = []
        for frame in container.decode(stream):
            for chunk in resampler.resample(frame):
                blocks.append(chunk.to_ndarray().reshape(-1))
        for chunk in resampler.resample(None):  # flush the resampler's tail
            blocks.append(chunk.to_ndarray().reshape(-1))

    if not blocks:
        raise RuntimeError("decoded 0 audio frames")

    sf.write(output_path, np.concatenate(blocks), sample_rate, subtype="PCM_16")
    return output_path


def _decode_audio_ffmpeg(input_path: str, output_path: str, sample_rate: int) -> str:
    """Decode via a system `ffmpeg` binary -- the fallback for the rare container
    PyAV's bundled FFmpeg build can't open."""
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", str(sample_rate),
        "-vn",
        output_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(
            "PyAV could not decode this file and no system ffmpeg was found on PATH. "
            "Install ffmpeg -- Windows: 'winget install Gyan.FFmpeg', Debian/Ubuntu: "
            "'sudo apt install ffmpeg', macOS: 'brew install ffmpeg' -- then retry."
        ) from None
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")
    return output_path


def convert_to_wav(input_path: str, output_path: str, sample_rate: int = 16000) -> str:
    print(f"[1/3] Extracting audio -> {output_path}")
    if not os.path.exists(input_path):
        raise RuntimeError(f"File not found: {input_path}")

    try:
        return _decode_audio_pyav(input_path, output_path, sample_rate)
    except Exception as e:
        print(f"    PyAV could not decode this file ({type(e).__name__}: {e}) "
              "-- falling back to a system ffmpeg.")
        return _decode_audio_ffmpeg(input_path, output_path, sample_rate)


# --------------------------------------------------------------------------- #
# ASR model recommendation
# --------------------------------------------------------------------------- #
def get_gpu_memory_gb() -> float:
    import torch
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return props.total_memory / (1024 ** 3)


def recommend_asr_model() -> Tuple[str, str]:
    vram = get_gpu_memory_gb()

    if vram == 0.0:
        model = "small"
        reason = "No GPU detected -- using whisper-small (best accuracy/speed tradeoff on CPU)."
    elif vram >= 10:
        model = "large-v3"
        reason = f"{vram:.1f}GB VRAM detected -- using whisper-large-v3 for maximum accuracy."
    elif vram >= 6:
        model = "distil-large-v3"
        reason = f"{vram:.1f}GB VRAM detected -- using distil-large-v3 (near large-v3 accuracy, much lower memory)."
    elif vram >= 4:
        model = "medium"
        reason = f"{vram:.1f}GB VRAM detected -- using whisper-medium to fit available memory."
    else:
        model = "small"
        reason = f"{vram:.1f}GB VRAM detected -- using whisper-small, your GPU is too small for larger models."

    print(f"[auto] {reason}")
    return model, reason


# --------------------------------------------------------------------------- #
# Transcription (faster-whisper)
# --------------------------------------------------------------------------- #
def _whisper_run(wav_path: str, model_name: str, device: str, compute_type: str):
    """Run faster-whisper and return its raw segment list (with timestamps)."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments, _info = model.transcribe(
        wav_path,
        vad_filter=True,                    # skip music/silence instead of hallucinating over it
        condition_on_previous_text=False,    # stop bad segments from poisoning later ones
        compression_ratio_threshold=2.4,     # flag/drop repetitive, looped output
        log_prob_threshold=-1.0,             # flag/drop low-confidence guesses
        no_speech_threshold=0.6,             # flag/drop segments that are probably not speech
    )
    return list(segments)


def transcribe(wav_path: str, model_name: str = "large-v3", force_cpu: bool = False) -> str:
    """Transcribe to a single joined string (no timestamps). Used when speaker
    labels aren't needed."""
    print(f"[2/3] Transcribing with {model_name}...")
    import torch

    use_gpu = torch.cuda.is_available() and not force_cpu
    device = "cuda" if use_gpu else "cpu"
    compute_type = "float16" if use_gpu else "int8"

    try:
        segments = _whisper_run(wav_path, model_name, device, compute_type)
    except RuntimeError as e:
        if device == "cpu" or "out of memory" not in str(e).lower():
            raise
        print(f"    GPU ran out of memory for {model_name} -- retrying on CPU (slower).")
        torch.cuda.empty_cache()
        segments = _whisper_run(wav_path, model_name, "cpu", "int8")

    return " ".join(seg.text.strip() for seg in segments).strip()


def transcribe_segments(wav_path: str, model_name: str = "large-v3", force_cpu: bool = False) -> List[dict]:
    """Transcribe and return per-segment timestamps, needed to align with
    speaker diarization. Each item: {"start": float, "end": float, "text": str}."""
    print(f"[2/3] Transcribing with {model_name} (with timestamps)...")
    import torch

    use_gpu = torch.cuda.is_available() and not force_cpu
    device = "cuda" if use_gpu else "cpu"
    compute_type = "float16" if use_gpu else "int8"

    try:
        segments = _whisper_run(wav_path, model_name, device, compute_type)
    except RuntimeError as e:
        if device == "cpu" or "out of memory" not in str(e).lower():
            raise
        print(f"    GPU ran out of memory for {model_name} -- retrying on CPU (slower).")
        torch.cuda.empty_cache()
        segments = _whisper_run(wav_path, model_name, "cpu", "int8")

    return [
        {"start": seg.start, "end": seg.end, "text": seg.text.strip()}
        for seg in segments
        if seg.text.strip()
    ]


# --------------------------------------------------------------------------- #
# Speaker diarization (pyannote.audio, optional)
# --------------------------------------------------------------------------- #
def _read_waveform(wav_path: str):
    """Read a WAV off disk into the in-memory form pyannote accepts:
    (waveform tensor shaped [channel, time], sample_rate).

    Handing the pipeline a waveform instead of a path keeps pyannote 4.x off
    torchcodec, which decodes through FFmpeg *shared libraries* -- on Windows it
    only finds those if avcodec-*.dll and friends sit next to ffmpeg.exe, so the
    usual static ffmpeg build (winget, chocolatey) fails the DLL probe even
    though `ffmpeg -version` works. We already have the WAV, so we just read it.
    """
    import numpy as np
    import soundfile as sf
    import torch

    data, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
    # soundfile returns (time, channel); pyannote wants (channel, time).
    return torch.from_numpy(np.ascontiguousarray(data.T)), sample_rate


def diarize(wav_path: str, hf_token: str, num_speakers: Optional[int] = None) -> List[dict]:
    """Run speaker diarization and return raw segments:
    [{"start": float, "end": float, "speaker": "SPEAKER_00"}, ...]

    `num_speakers`, when the user knows it, is passed to pyannote as a hard
    constraint on the clustering step -- which is exactly where diarization
    usually goes wrong. Telling it "there are 3 people" is far more reliable
    than letting it estimate the count from the audio.

    Requires a Hugging Face token whose account has accepted the terms on BOTH
    gated repos this needs (free, one click each):
      https://huggingface.co/pyannote/speaker-diarization-3.1
      https://huggingface.co/pyannote/segmentation-3.0
    Accepting only the first still fails, on the second.
    """
    # The `token=` argument below only authenticates the pipeline repo itself.
    # speaker-diarization-3.1 is a recipe that then pulls segmentation-3.0 and
    # an embedding model through their own from_pretrained calls, and pyannote
    # does not thread the token down into those -- they go out unauthenticated
    # and a gated sub-model answers 401. huggingface_hub falls back to the
    # ambient HF_TOKEN for those calls, so publish it into the environment for
    # the duration of the load.
    prev_hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    try:
        return _diarize_inner(wav_path, hf_token, num_speakers=num_speakers)
    finally:
        if prev_hf_token is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = prev_hf_token


def _diarize_inner(wav_path: str, hf_token: str, num_speakers: Optional[int] = None) -> List[dict]:
    from pyannote.audio import Pipeline

    # pyannote/huggingface_hub renamed this kwarg: newer versions want `token=`,
    # older ones want `use_auth_token=`. Try the current name, fall back.
    try:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=hf_token)

    if pipeline is None:
        # from_pretrained returns None (instead of raising) when access is denied
        # -- almost always the gated-model terms haven't been accepted yet.
        raise RuntimeError(
            f"Could not load '{DIARIZATION_MODEL}'. The token is likely valid but "
            "the model's terms haven't been accepted for this account yet -- visit "
            f"https://huggingface.co/{DIARIZATION_MODEL} and click 'Agree and access "
            "repository', then try again."
        )

    try:
        import torch
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass  # fine to run diarization on CPU too, just slower

    waveform, sample_rate = _read_waveform(wav_path)
    # Only pass num_speakers when we actually have one -- pyannote estimates the
    # count itself when the kwarg is absent, and passing None is not the same.
    constraint = {"num_speakers": num_speakers} if num_speakers else {}
    diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate}, **constraint)
    return [
        {"start": turn.start, "end": turn.end, "speaker": speaker}
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]


def _assign_speaker_labels(whisper_segments: List[dict], diar_segments: List[dict]) -> List[dict]:
    """Label each whisper segment with the diarization speaker it overlaps most.

    ASR and diarization segment boundaries rarely line up exactly, so this
    picks the diarization speaker with the greatest time overlap per segment,
    rather than requiring exact timestamp matches.
    """
    def overlap(a_start, a_end, b_start, b_end):
        return max(0.0, min(a_end, b_end) - max(a_start, b_start))

    raw_label_order: List[str] = []
    labeled = []
    for w in whisper_segments:
        best_label, best_ov = None, 0.0
        for d in diar_segments:
            ov = overlap(w["start"], w["end"], d["start"], d["end"])
            if ov > best_ov:
                best_ov, best_label = ov, d["speaker"]
        if best_label is None:
            best_label = raw_label_order[-1] if raw_label_order else "UNKNOWN"
        if best_label not in raw_label_order:
            raw_label_order.append(best_label)
        friendly = f"Speaker {raw_label_order.index(best_label) + 1}"
        labeled.append({**w, "speaker": friendly})
    return labeled


def _merge_speaker_turns(labeled_segments: List[dict]) -> str:
    """Merge consecutive same-speaker segments into one labeled turn per line:
    '[Speaker 1] ...text...'"""
    if not labeled_segments:
        return ""
    turns = []
    current_speaker = labeled_segments[0]["speaker"]
    current_text = [labeled_segments[0]["text"]]
    for seg in labeled_segments[1:]:
        if seg["speaker"] == current_speaker:
            current_text.append(seg["text"])
        else:
            turns.append(f"[{current_speaker}] {' '.join(current_text)}")
            current_speaker = seg["speaker"]
            current_text = [seg["text"]]
    turns.append(f"[{current_speaker}] {' '.join(current_text)}")
    return "\n".join(turns)


_DIARIZE_SYSTEM = (
    "You are a transcript diarization assistant. You receive a raw transcript with no "
    "speaker labels and rewrite it so each speaker's turn is prefixed with [Speaker 1], "
    "[Speaker 2], etc.\n\n"
    "CRITICAL RULE: most conversations have only 2-6 distinct speakers, even when there "
    "are dozens of short lines. A new line does NOT mean a new speaker -- rapid "
    "back-and-forth banter, one-word replies ('Yeah.', 'Exactly.', 'Right.'), and "
    "overlapping chatter are normal and usually alternate between the SAME small set of "
    "people. You MUST reuse a speaker's number every time they talk again. Only assign a "
    "brand-new number when the content clearly introduces a genuinely new voice (e.g. a "
    "new person is addressed by name for the first time, or the topic/register shifts in "
    "a way only a new person would produce). If you are unsure whether a line is a new "
    "speaker or a continuation of the previous one, DO NOT create a new number -- reuse "
    "the most recent one. Producing a new speaker number for nearly every line is WRONG "
    "and is the most common mistake to avoid.\n\n"
    "If the text is clearly one person (a monologue, lecture, solo narration, or ad "
    "read), label every turn [Speaker 1].\n\n"
    "Preserve the original wording exactly; only add the [Speaker N] labels and split "
    "into one turn per line. Output ONLY the labeled transcript, with no preamble, "
    "commentary, or trailing notes."
)


def _diarize_system(num_speakers: Optional[int] = None) -> str:
    """The diarization prompt, tightened when the user told us how many people
    are in the recording.

    The base prompt has to hedge ("most conversations have 2-6 speakers")
    because it is guessing. A known count replaces that guesswork with a hard
    number, which is the single biggest accuracy win available on this path.
    """
    if not num_speakers:
        return _DIARIZE_SYSTEM
    if num_speakers == 1:
        return (
            "You are a transcript diarization assistant. This recording has exactly ONE "
            "speaker -- it is a monologue, lecture, solo narration, or ad read. Label "
            "every turn [Speaker 1] and never introduce [Speaker 2] or higher, no matter "
            "how much the topic or tone shifts.\n\n"
            "Preserve the original wording exactly; only add the [Speaker 1] labels and "
            "split into one turn per line. Output ONLY the labeled transcript, with no "
            "preamble, commentary, or trailing notes."
        )
    return (
        _DIARIZE_SYSTEM
        + f"\n\nKNOWN SPEAKER COUNT: this recording has exactly {num_speakers} distinct "
        f"speakers. This overrides your own estimate. Use ONLY the labels [Speaker 1] "
        f"through [Speaker {num_speakers}] -- never [Speaker {num_speakers + 1}] or higher -- "
        f"and try to use all {num_speakers} of them, since every one of those people does "
        "speak at some point."
    )


def label_speakers_openai(transcript: str, model_name: str = DEFAULT_OPENAI_MODEL,
                          api_key: Optional[str] = None,
                          num_speakers: Optional[int] = None) -> Tuple[str, int]:
    """Guess speakers from context using the OpenAI API and return
    (labeled_transcript, num_speakers).

    This is a text-only heuristic -- it can't hear voices, so it infers turns
    from conversational cues. It's less reliable than acoustic diarization
    (pyannote), especially across long gaps or when speakers agree in a row,
    but needs no audio model or Hugging Face setup. Raises on failure so the
    caller can fall back.
    """
    print(f"[2b/3] Guessing speakers from context with OpenAI '{model_name}'...")
    from openai import OpenAI  # lazy import: only needed on this path

    client = OpenAI(api_key=api_key) if api_key else OpenAI()

    # Rewriting the whole transcript in one call keeps speaker numbering
    # consistent. Chunk only if it's long enough to risk truncating the output,
    # carrying a short roster forward so numbering stays stable across chunks.
    chunks = chunk_text(transcript, max_words=2500)

    def call(system: str, user: str) -> str:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
            max_tokens=8192,
        )
        return resp.choices[0].message.content.strip()

    labeled_parts = []
    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            print(f"    - labeling portion {i}/{len(chunks)}")
        if not labeled_parts:
            user = chunk
        else:
            seen = sorted(set(re.findall(r"\[Speaker (\d+)\]", "\n".join(labeled_parts))), key=int)
            roster = ", ".join(f"Speaker {n}" for n in seen) or "none yet"
            user = (
                f"Speakers already identified earlier in this transcript: {roster}. "
                "Reuse those same numbers for the same people, and only add new numbers "
                "for genuinely new voices. Continue labeling this next portion:\n\n" + chunk
            )
        labeled_parts.append(call(_diarize_system(num_speakers), user))

    labeled = "\n".join(labeled_parts).strip()
    found = len(set(re.findall(r"\[Speaker (\d+)\]", labeled)))
    return labeled, max(found, 1)


def label_speakers_llm(transcript: str, model_name: str = DEFAULT_LLM_MODEL,
                       num_speakers: Optional[int] = None) -> Tuple[str, int]:
    """Guess speakers from context using a local Ollama model."""
    print(f"[2c/3] Guessing speakers from context with Ollama model '{model_name}'...")

    # Ollama keeps the model loaded locally; no Hugging Face model is loaded here.
    chunks = chunk_text(transcript, max_words=500)

    labeled_parts = []
    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            print(f"    - labeling portion {i}/{len(chunks)}")
        if not labeled_parts:
            user = chunk
        else:
            seen = sorted(set(re.findall(r"\[Speaker (\d+)\]", "\n".join(labeled_parts))), key=int)
            roster = ", ".join(f"Speaker {n}" for n in seen) or "none yet"
            user = (
                f"Speakers already identified earlier in this transcript: {roster}. "
                "Reuse those same numbers for the same people, and only add new numbers "
                "for genuinely new voices. Continue labeling this next portion:\n\n" + chunk
            )

        max_new = min(1536, int(len(chunk.split()) * 2) + 128)
        labeled_parts.append(
            _ollama_generate(_diarize_system(num_speakers), user,
                             max_new_tokens=max_new, model_name=model_name)
        )

    labeled = "\n".join(labeled_parts).strip()
    found = len(set(re.findall(r"\[Speaker (\d+)\]", labeled)))
    return labeled, max(found, 1)

def build_transcript(
    wav_path: str,
    asr_model: str,
    diarize_speakers: bool = False,
    hf_token: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openai_model: str = DEFAULT_OPENAI_MODEL,
    llm_model: str = DEFAULT_LLM_MODEL,
    num_speakers: Optional[int] = None,
    warn: Optional[Callable[[str], None]] = None,
) -> Tuple[str, bool]:
    """Produce the transcript text, optionally with [Speaker N] labels.

    `num_speakers` is how many people are in the recording, if the user knows.
    It improves every method below -- it constrains pyannote's clustering and
    replaces the "how many voices are there?" guess in the text-only prompts --
    so it is threaded through all three. Leave it None to auto-detect.

    Speaker identification cascades through three methods, best-first, using
    whichever can actually run:

      1. Acoustic (pyannote)      -- most accurate; needs an HF token + terms.
      2. Contextual via OpenAI    -- needs an OpenAI key.
      3. Contextual via local LLM -- fully offline; least reliable but always
                                     available (transformers is installed).

    If a method can't run or fails, it falls through to the next; if all fail,
    it returns a plain single-speaker transcript. Returns (transcript_text,
    has_speaker_labels) and never raises -- every fall-through is reported via
    `warn`.
    """
    warn = warn or (lambda msg: print(f"[warn] {msg}"))
    # 0, None and anything nonsensical all mean "auto-detect" -- normalize here
    # so none of the three methods below has to re-check it.
    num_speakers = int(num_speakers) if num_speakers and int(num_speakers) > 0 else None

    if not diarize_speakers:
        return transcribe(wav_path, model_name=asr_model, force_cpu=True), False

    if num_speakers == 1:
        # The user told us it's a monologue, so there is nothing to separate.
        # Skip straight to a plain transcript: it avoids loading the diarization
        # model at all, and keeps the summarizer on its monologue prompts rather
        # than the dialogue ones a uniform "[Speaker 1]" labelling would trigger.
        print("[2b/3] Speaker amt is 1 -- single speaker, skipping speaker identification.")
        return transcribe(wav_path, model_name=asr_model, force_cpu=True), False

    # A stated count is also the plausibility ceiling for the text-only methods,
    # replacing the generic guard. One extra label is tolerated: a transcript
    # with a single stray "[Speaker 4]" in a 3-person meeting is still far more
    # useful than one with no speaker labels at all, which is what rejecting it
    # would leave us with.
    speaker_ceiling = num_speakers + 1 if num_speakers else MAX_PLAUSIBLE_SPEAKERS

    # Transcribe once (with timestamps). Acoustic alignment needs the segments;
    # the contextual methods and the plain fallback use the joined text -- so we
    # never transcribe the audio twice.
    whisper_segments = transcribe_segments(wav_path, model_name=asr_model, force_cpu=True)
    plain_text = " ".join(s["text"] for s in whisper_segments).strip()

    def contextual(plain_transcript: str):
        """Try OpenAI then the local LLM. Returns (text, has_speakers) or None
        if no contextual method could run (or produced an unusable result)."""
        key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if key:
            try:
                print("[2c/3] Falling back to contextual speaker ID (OpenAI)...")
                labeled, n = label_speakers_openai(plain_transcript, model_name=openai_model,
                                                   api_key=key, num_speakers=num_speakers)
                if n > speaker_ceiling:
                    expected = (f" (you said there are {num_speakers})" if num_speakers else
                                " (likely over-splitting on short back-and-forth lines)")
                    warn(f"OpenAI's speaker guess produced an implausible {n} distinct "
                         f"speakers{expected} -- trying the local LLM instead.")
                elif n <= 1:
                    return plain_transcript, False
                else:
                    return labeled, True
            except Exception as e:
                warn(f"Contextual speaker ID via OpenAI failed ({type(e).__name__}: {e}) "
                     "-- trying the local LLM instead.")
        # No key, OpenAI failed, or OpenAI's guess was implausible -> local LLM.
        try:
            labeled, n = label_speakers_llm(plain_transcript, model_name=llm_model,
                                            num_speakers=num_speakers)
            if n > speaker_ceiling:
                warn(f"The local model's speaker guess also produced an implausible "
                     f"{n} distinct speakers -- continuing without speaker labels.")
                return None
            return (plain_transcript, False) if n <= 1 else (labeled, True)
        except Exception as e:
            warn(f"Contextual speaker ID via the local LLM also failed "
                 f"({type(e).__name__}: {e}) -- continuing without speaker labels.")
            return None

    # --- 1. Acoustic (pyannote) ---
    if hf_token:
        try:
            hint = f" (expecting {num_speakers})" if num_speakers else ""
            print(f"[2b/3] Identifying speakers (acoustic){hint}...")
            diar_segments = diarize(wav_path, hf_token=hf_token, num_speakers=num_speakers)
            labeled = _assign_speaker_labels(whisper_segments, diar_segments)
            return _merge_speaker_turns(labeled), True
        except Exception as e:
            warn(f"Acoustic speaker identification failed ({type(e).__name__}: {e}) -- "
                 "falling back to guessing speakers from the transcript. (To enable "
                 f"acoustic ID, accept the terms at huggingface.co/{DIARIZATION_MODEL} "
                 f"AND huggingface.co/{SEGMENTATION_MODEL} -- both are gated separately.)")
    else:
        warn("No Hugging Face token for acoustic speaker identification -- "
             "guessing speakers from the transcript instead.")

    # --- 2 & 3. Contextual (OpenAI, then local LLM) ---
    result = contextual(plain_text)
    if result is not None:
        return result

    return plain_text, False


# --------------------------------------------------------------------------- #
# Chunking (unit-aware: sentences for monologue, speaker turns for dialogue)
# --------------------------------------------------------------------------- #
def split_sentences(text: str) -> List[str]:
    """Split text into sentences on ., ! or ? boundaries."""
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def split_turns(text: str) -> List[str]:
    """Split a speaker-labeled transcript into one unit per turn (one per
    line, since _merge_speaker_turns writes one '[Speaker N] ...' per line)."""
    return [line.strip() for line in text.split("\n") if line.strip()]


def _chunk_units(units: List[str], max_words: int, overlap_units: int) -> List[str]:
    """Group text units (sentences or turns) into chunks under a word budget,
    never splitting a unit apart, with `overlap_units` carried into the next
    chunk for continuity across the boundary."""
    if not units:
        return []

    chunks: List[str] = []
    current: List[str] = []
    current_words = 0
    sep = "\n" if any("\n" not in u and u.startswith("[") for u in units[:1]) else " "

    for unit in units:
        w = len(unit.split())
        if current and current_words + w > max_words:
            chunks.append(sep.join(current))
            current = current[-overlap_units:] if overlap_units else []
            current_words = sum(len(u.split()) for u in current)
        current.append(unit)
        current_words += w

    if current:
        chunks.append(sep.join(current))
    return chunks


def chunk_text(text: str, max_words: int = 700, overlap_sentences: int = 1) -> List[str]:
    """Sentence-aware chunking for plain (non-diarized) transcripts."""
    return _chunk_units(split_sentences(text), max_words, overlap_sentences)


def chunk_dialogue(text: str, max_words: int = 700, overlap_turns: int = 1) -> List[str]:
    """Turn-aware chunking for speaker-labeled transcripts: a chunk boundary
    always falls between speaker turns, never inside one."""
    return _chunk_units(split_turns(text), max_words, overlap_turns)


def _chunk_for(text: str, has_speakers: bool, max_words: int) -> List[str]:
    return chunk_dialogue(text, max_words=max_words) if has_speakers else chunk_text(text, max_words=max_words)


# --------------------------------------------------------------------------- #
# Shared summarization prompts (monologue vs. multi-speaker dialogue)
# --------------------------------------------------------------------------- #
_MAP_SYSTEM_MONO = (
    "You are a precise meeting and talk summarizer. You capture the speaker's "
    "actual argument -- their claims, reasoning, and conclusions -- in clear, "
    "neutral prose. You never invent information that isn't in the text, and you "
    "ignore filler, profanity, and verbal tics."
)
_MAP_PROMPT_MONO = (
    "Summarize the following portion of a transcript. Focus on the argument being "
    "made: what the speaker claims, the reasons they give, and any conclusions. "
    "Write 2-4 sentences of plain prose.\n\n"
    "TRANSCRIPT PORTION:\n{chunk}"
)
_REDUCE_PROMPT_MONO = (
    "Below are summaries of consecutive portions of a single talk. Combine them "
    "into ONE coherent summary of the whole thing. Capture the overall argument, "
    "the main supporting points, and the conclusion. Remove redundancy and keep it "
    "to 4-8 sentences of clear prose. Do not add anything not present in the "
    "summaries.\n\nSECTION SUMMARIES:\n{combined}"
)

_MAP_SYSTEM_DIALOGUE = (
    "You are a precise meeting summarizer. The transcript is a multi-speaker "
    "conversation with turns labeled [Speaker 1], [Speaker 2], etc. You track who "
    "said what, note decisions or agreements reached, and any action items with "
    "their owner if one is stated. You never invent information that isn't in the "
    "text, and you ignore filler and verbal tics."
)
_MAP_PROMPT_DIALOGUE = (
    "Summarize the following portion of a multi-speaker meeting transcript. Note "
    "what each speaker contributed, any decisions or agreements reached, and any "
    "action items with their owner if stated. Refer to speakers by their label "
    "(e.g. Speaker 1). Write 3-5 sentences of plain prose.\n\n"
    "TRANSCRIPT PORTION:\n{chunk}"
)
_REDUCE_PROMPT_DIALOGUE = (
    "Below are summaries of consecutive portions of a single multi-speaker "
    "meeting. Combine them into ONE coherent meeting summary covering: the main "
    "topics discussed, key points made by each speaker, and decisions reached. "
    "If any action items were mentioned, list them at the end as short bullets "
    "with their owner (e.g. 'Speaker 2: follow up with legal'). Remove redundancy. "
    "Do not add anything not present in the summaries.\n\n"
    "SECTION SUMMARIES:\n{combined}"
)


def _prompts_for(has_speakers: bool):
    if has_speakers:
        return _MAP_SYSTEM_DIALOGUE, _MAP_PROMPT_DIALOGUE, _REDUCE_PROMPT_DIALOGUE
    return _MAP_SYSTEM_MONO, _MAP_PROMPT_MONO, _REDUCE_PROMPT_MONO


# --------------------------------------------------------------------------- #
# LLM summarizer (Ollama / Qwen3 8B, local)
# --------------------------------------------------------------------------- #
def _ollama_generate(system: str, user: str, max_new_tokens: int, model_name: str = DEFAULT_LLM_MODEL) -> str:
    """Generate text through the local Ollama HTTP API."""
    import json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0,
            "num_predict": max_new_tokens,
        },
    }

    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=600) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {e.code}: {body}") from e
    except URLError as e:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running and "
            f"'{model_name}' has been pulled with: ollama pull {model_name}"
        ) from e

    content = result.get("message", {}).get("content", "").strip()
    if not content:
        raise RuntimeError(f"Ollama returned no text for model '{model_name}'.")
    return content


def summarize_llm(transcript: str, model_name: str = DEFAULT_LLM_MODEL, has_speakers: bool = False) -> str:
    """Map-reduce summarization using a local Ollama model."""
    print(f"[3/3] Summarizing with Ollama model '{model_name}'...")

    map_system, map_prompt, reduce_prompt = _prompts_for(has_speakers)
    chunks = _chunk_for(transcript, has_speakers, max_words=700)
    if not chunks:
        return ""

    def gen(system: str, user: str, max_new_tokens: int) -> str:
        return _ollama_generate(
            system, user, max_new_tokens=max_new_tokens, model_name=model_name
        )

    partials = []
    for i, chunk in enumerate(chunks, 1):
        print(f"    - summarizing chunk {i}/{len(chunks)}")
        partials.append(gen(map_system, map_prompt.format(chunk=chunk), max_new_tokens=260))

    if len(partials) == 1:
        return partials[0]

    print("    - combining section summaries")
    combined = "\n\n".join(partials)
    return gen(map_system, reduce_prompt.format(combined=combined), max_new_tokens=450)


# --------------------------------------------------------------------------- #
# OpenAI (ChatGPT) summarizer -- optional, requires an API key + `openai` pkg
# --------------------------------------------------------------------------- #
def summarize_openai(transcript: str, model_name: str = DEFAULT_OPENAI_MODEL,
                     api_key: Optional[str] = None, has_speakers: bool = False) -> str:
    """Map-reduce summarization using the OpenAI Chat Completions API.

    Raises on any failure (missing package, bad key, network error) so the
    caller can decide whether to fall back to a local model.
    """
    print(f"[3/3] Summarizing with OpenAI model '{model_name}'...")
    from openai import OpenAI  # lazy import: only needed on this path

    client = OpenAI(api_key=api_key) if api_key else OpenAI()

    map_system, map_prompt, reduce_prompt = _prompts_for(has_speakers)
    # API models have large context windows, so use bigger chunks -> fewer calls.
    chunks = _chunk_for(transcript, has_speakers, max_words=3000)
    if not chunks:
        return ""

    def call(system: str, user: str, max_tokens: int) -> str:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()

    partials = []
    for i, chunk in enumerate(chunks, 1):
        print(f"    - summarizing chunk {i}/{len(chunks)}")
        partials.append(call(map_system, map_prompt.format(chunk=chunk), max_tokens=350))

    if len(partials) == 1:
        return partials[0]

    print("    - combining section summaries")
    combined = "\n\n".join(partials)
    return call(map_system, reduce_prompt.format(combined=combined), max_tokens=550)


# --------------------------------------------------------------------------- #
# BART summarizer (extractive-leaning, kept as a lightweight fallback)
# --------------------------------------------------------------------------- #
def _load_summary_model(model_name: str, force_cpu: bool = False):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    use_gpu = torch.cuda.is_available() and not force_cpu
    device = "cuda" if use_gpu else "cpu"
    model = model.to(device)
    model.eval()

    return tokenizer, model, device


def _run_summary_model(tokenizer, model, device, text: str, max_length: int, min_length: int) -> str:
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
        )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def summarize_bart(transcript: str, model_name: str = "facebook/bart-large-cnn",
                   has_speakers: bool = False) -> str:
    # Note: BART is extractive-leaning and doesn't reason about turn-taking or
    # ownership the way the LLM prompts do -- it will summarize dialogue as
    # flat prose. Kept mainly as a dependency-light fallback, not recommended
    # for multi-speaker meetings.
    print(f"[3/3] Summarizing with {model_name} (BART)...")
    import torch

    tokenizer, model, device = _load_summary_model(model_name)

    def summarize_text(text, max_length, min_length):
        try:
            return _run_summary_model(tokenizer, model, device, text, max_length, min_length)
        except torch.OutOfMemoryError:
            if device == "cpu":
                raise
            print("    GPU ran out of memory for summarization -- retrying on CPU (slower).")
            torch.cuda.empty_cache()
            cpu_tokenizer, cpu_model, cpu_device = _load_summary_model(model_name, force_cpu=True)
            return _run_summary_model(cpu_tokenizer, cpu_model, cpu_device, text, max_length, min_length)

    chunks = _chunk_for(transcript, has_speakers, max_words=700)
    partial_summaries = []
    for i, chunk in enumerate(chunks, 1):
        print(f"    - summarizing chunk {i}/{len(chunks)}")
        partial_summaries.append(summarize_text(chunk, max_length=180, min_length=60))

    if len(partial_summaries) == 1:
        return partial_summaries[0]

    combined = " ".join(partial_summaries)
    return summarize_text(combined, max_length=220, min_length=80)


# --------------------------------------------------------------------------- #
# Dispatch (with graceful OpenAI -> local fallback)
# --------------------------------------------------------------------------- #
def summarize(
    transcript: str,
    model_name: Optional[str] = None,
    provider: str = "llm",
    api_key: Optional[str] = None,
    has_speakers: bool = False,
    warn: Optional[Callable[[str], None]] = None,
) -> str:
    """Summarize a transcript.

    provider="llm"    -> local Ollama Qwen3 8B (abstractive, recommended)
    provider="openai" -> ChatGPT via the OpenAI API (optional; needs a key)
    provider="bart"   -> HF BART (extractive-leaning, lighter fallback)

    `has_speakers` should be True if `transcript` contains [Speaker N] turn
    labels (from build_transcript with diarization) -- this switches to
    prompts that track who said what and pull out decisions/action items.

    If the OpenAI path can't run (no key, package missing, or the request
    fails), this falls back to local Ollama Qwen3 8B and reports it via `warn`.
    """
    warn = warn or (lambda msg: print(f"[warn] {msg}"))

    if provider == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            warn("No OpenAI API key provided -- falling back to the local Hugging Face "
                 f"model ({DEFAULT_LLM_MODEL}).")
            return summarize_llm(transcript, model_name=DEFAULT_LLM_MODEL, has_speakers=has_speakers)
        try:
            return summarize_openai(transcript, model_name=model_name or DEFAULT_OPENAI_MODEL,
                                    api_key=key, has_speakers=has_speakers)
        except Exception as e:  # missing `openai` pkg, auth error, network, etc.
            warn(f"OpenAI summarization failed ({type(e).__name__}: {e}) -- falling back "
                 f"to the local Ollama Qwen3 8B ({DEFAULT_LLM_MODEL}).")
            return summarize_llm(transcript, model_name=DEFAULT_LLM_MODEL, has_speakers=has_speakers)

    if provider == "llm":
        return summarize_llm(transcript, model_name=model_name or DEFAULT_LLM_MODEL, has_speakers=has_speakers)

    if provider == "bart":
        return summarize_bart(transcript, model_name=model_name or "facebook/bart-large-cnn",
                              has_speakers=has_speakers)

    raise ValueError(f"Unknown summary provider: {provider!r} (expected 'llm', 'openai', or 'bart').")


# --------------------------------------------------------------------------- #
# Pipeline + CLI
# --------------------------------------------------------------------------- #
def run_pipeline(input_file: str, output_dir: str, asr_model: str, sum_model: str,
                 sum_provider: str, api_key: Optional[str] = None,
                 diarize_speakers: bool = False, hf_token: Optional[str] = None,
                 num_speakers: Optional[int] = None):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(input_file).stem

    if asr_model == "auto":
        asr_model, _ = recommend_asr_model()

    wav_path = os.path.join(output_dir, f"{stem}.wav")
    transcript_path = os.path.join(output_dir, f"{stem}_transcript.txt")
    summary_path = os.path.join(output_dir, f"{stem}_summary.txt")

    convert_to_wav(input_file, wav_path)
    transcript, has_speakers = build_transcript(
        wav_path, asr_model, diarize_speakers=diarize_speakers,
        hf_token=hf_token, openai_api_key=api_key, num_speakers=num_speakers,
    )
    Path(transcript_path).write_text(transcript, encoding="utf-8")
    print(f"    -> transcript saved: {transcript_path}"
          f"{' (with speaker labels)' if has_speakers else ''}")

    summary = summarize(transcript, model_name=sum_model, provider=sum_provider,
                        api_key=api_key, has_speakers=has_speakers)
    Path(summary_path).write_text(summary, encoding="utf-8")
    print(f"    -> summary saved: {summary_path}")

    print("\n" + "=" * 60)
    print("MEETING SUMMARY")
    print("=" * 60)
    print(textwrap.fill(summary, width=90))
    print("=" * 60)

    return transcript_path, summary_path


def main():
    parser = argparse.ArgumentParser(description="Transcribe and summarize a meeting recording.")
    parser.add_argument("input_file", help="Path to mp4/audio meeting recording")
    parser.add_argument("--output-dir", default="./meeting_output", help="Where to save results")
    parser.add_argument(
        "--asr-model",
        default="auto",
        help="HF ASR model, or 'auto' (default) to pick based on detected GPU memory.",
    )
    parser.add_argument(
        "--summary-provider",
        default="llm",
        choices=["llm", "openai", "bart"],
        help="'llm' (local Ollama/Qwen), 'openai' (ChatGPT API), or 'bart' (light fallback).",
    )
    parser.add_argument(
        "--summary-model",
        default=None,
        help="Model name. LLM: Ollama model such as 'qwen3:8b'. OpenAI: 'gpt-4o-mini'. BART: 'facebook/bart-large-cnn'.",
    )
    parser.add_argument(
        "--openai-api-key",
        default=None,
        help="OpenAI API key (or set the OPENAI_API_KEY env var). Only used with --summary-provider openai.",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Identify speakers in multi-person recordings. Tries acoustic (pyannote, "
             "needs --hf-token) first, then falls back to a ChatGPT guess if an OpenAI "
             "key is available, then to a plain transcript.",
    )
    parser.add_argument(
        "--speakers",
        type=int,
        default=None,
        metavar="N",
        help="How many people are in the recording, if you know. Constrains acoustic "
             "diarization and is given to the contextual guesser as a hard count -- the "
             "cheapest way to improve speaker accuracy. Omit to auto-detect. Used with --diarize.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face token (or set the HF_READ_TOKEN env var) for acoustic speaker "
             f"identification; also requires accepting the terms for '{DIARIZATION_MODEL}' "
             "on huggingface.co.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: file not found: {args.input_file}", file=sys.stderr)
        sys.exit(1)

    sum_model = args.summary_model
    if sum_model is None:
        sum_model = {
            "llm": DEFAULT_LLM_MODEL,
            "openai": DEFAULT_OPENAI_MODEL,
            "bart": "facebook/bart-large-cnn",
        }[args.summary_provider]

    hf_token = args.hf_token or os.environ.get("HF_READ_TOKEN")

    if args.speakers is not None and args.speakers < 1:
        print("Error: --speakers must be 1 or more (omit it to auto-detect).", file=sys.stderr)
        sys.exit(1)

    run_pipeline(args.input_file, args.output_dir, args.asr_model, sum_model,
                 args.summary_provider, api_key=args.openai_api_key,
                 diarize_speakers=args.diarize, hf_token=hf_token,
                 num_speakers=args.speakers)


if __name__ == "__main__":
    main()
