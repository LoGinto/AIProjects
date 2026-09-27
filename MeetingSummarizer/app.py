import os
import platform
import tempfile
from pathlib import Path

import gradio as gr

from meeting_summarizer import convert_to_wav, build_transcript, summarize, recommend_asr_model

AUTO_LABEL = "Auto (recommended for your GPU)"

ASR_MODEL_CHOICES = [
    AUTO_LABEL,
    "large-v3",
    "distil-large-v3",
    "medium",
    "small",
]

# Friendly label -> (provider, model_id).
#   "llm"    = local Ollama Qwen3 8B (reasons about the argument; recommended)
#   "openai" = ChatGPT via the OpenAI API (optional; needs a key -> falls back
#              to local Ollama Qwen3 8B with a warning if the key is missing/fails)
#   "bart"   = older extractive-leaning summarizer, lighter fallback
SUMMARY_MODEL_CHOICES = {
    "LLM · Qwen3-8B (recommended, local Ollama)": ("llm", "qwen3:8b"),
    "ChatGPT · gpt-4o-mini (API, needs key)": ("openai", "gpt-4o-mini"),
    "ChatGPT · gpt-4o (API, needs key, higher quality)": ("openai", "gpt-4o"),
    "BART · facebook/bart-large-cnn (light fallback)": ("bart", "facebook/bart-large-cnn"),
    "BART · SAMSum dialogue-tuned (light fallback)": ("bart", "philschmid/bart-large-cnn-samsum"),
}
SUMMARY_LABELS = list(SUMMARY_MODEL_CHOICES.keys())


def _is_openai(label: str) -> bool:
    return SUMMARY_MODEL_CHOICES[label][0] == "openai"


def _openai_key_useful(summary_label: str, diarize_on: bool) -> bool:
    # An OpenAI key helps in two independent places:
    #   - the ChatGPT summarizer, and
    #   - the ChatGPT *fallback* for speaker ID (used only if acoustic fails).
    # Show the field whenever either could use it.
    return _is_openai(summary_label) or diarize_on


def _clean_speaker_amt(value):
    """Normalize the 'Speaker amt' field to a positive int, or None for auto.

    gr.Number hands back None for an empty box and a float otherwise; 0 is the
    documented 'I don't know' value, so both collapse to auto-detect.
    """
    if value in (None, ""):
        return None
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        raise gr.Error("Speaker amt must be a whole number (leave it blank or 0 to auto-detect).")
    if n < 0:
        raise gr.Error("Speaker amt can't be negative -- leave it blank or 0 to auto-detect.")
    return n or None


def process_meeting(file_path, asr_model, summary_label, api_key,
                    diarize_speakers, speaker_amt, hf_token, progress=gr.Progress()):
    if file_path is None:
        raise gr.Error("Please select a file first.")

    provider, summary_model = SUMMARY_MODEL_CHOICES[summary_label]
    api_key = (api_key or "").strip() or None
    hf_token = (hf_token or "").strip() or (os.environ.get("HF_READ_TOKEN") or "").strip() or None
    num_speakers = _clean_speaker_amt(speaker_amt) if diarize_speakers else None

    work_dir = tempfile.mkdtemp(prefix="meeting_")
    stem = Path(file_path).stem
    wav_path = os.path.join(work_dir, f"{stem}.wav")

    if asr_model == AUTO_LABEL:
        resolved_asr_model, reason = recommend_asr_model()
        progress(0.05, desc=reason)
    else:
        resolved_asr_model = asr_model
        progress(0.05, desc="Extracting audio...")

    convert_to_wav(file_path, wav_path)

    # Any fallback (acoustic -> ChatGPT -> plain for speaker ID, or the OpenAI
    # summarizer falling back to local) is surfaced as a toast AND kept as a
    # note in the saved summary -- the app should never silently degrade.
    fallback_notes = []

    def warn(msg):
        fallback_notes.append(msg)
        gr.Warning(msg)

    progress(0.15, desc=f"Transcribing with {resolved_asr_model} -- first run downloads the model; progress prints in the console")
    # build_transcript handles ASR + (optionally) speaker identification. It
    # tries acoustic diarization first, then falls back to a ChatGPT guess if an
    # OpenAI key is available, then to a plain transcript -- reporting via warn.
    # force_cpu is applied internally: faster-whisper's ctranslate2 backend needs
    # CUDA 12 libs (libcublas.so.12) while torch is often built for CUDA 13, so
    # GPU transcription can fail with "Library libcublas.so.12 ... cannot be
    # loaded". CPU sidesteps that and is plenty fast for meeting-length audio.
    transcript, has_speakers = build_transcript(
        wav_path, resolved_asr_model,
        diarize_speakers=diarize_speakers,
        hf_token=hf_token, openai_api_key=api_key, num_speakers=num_speakers,
        warn=warn,
    )

    progress(0.75, desc=f"Summarizing with {summary_model} -- first run downloads the model; progress prints in the console")
    summary = summarize(transcript, model_name=summary_model, provider=provider,
                        api_key=api_key, has_speakers=has_speakers, warn=warn)

    progress(1.0, desc="Done")

    transcript_path = os.path.join(work_dir, f"{stem}_transcript.txt")
    summary_path = os.path.join(work_dir, f"{stem}_summary.txt")
    Path(transcript_path).write_text(transcript, encoding="utf-8")
    Path(summary_path).write_text(summary, encoding="utf-8")

    prefix_lines = []
    if asr_model == AUTO_LABEL:
        prefix_lines.append(f"[Transcribed with: {resolved_asr_model}]")
    prefix_lines.append(f"[Speaker labels: {'yes' if has_speakers else 'no'}]")
    if num_speakers:
        prefix_lines.append(f"[Speaker amt: {num_speakers} (as specified)]")
    for note in fallback_notes:
        prefix_lines.append(f"[⚠ {note}]")
    summary = "\n".join(prefix_lines) + "\n\n" + summary

    return summary, transcript, transcript_path, summary_path


def build_app():
    with gr.Blocks(title="Meeting Summarizer") as demo:
        gr.Markdown(
            "# 🎙️ Meeting Summarizer\n"
            "Upload a meeting recording (mp4, mp3, wav, m4a, etc.) and get a "
            "transcript + summary. Local models run entirely on your machine — "
            "nothing leaves it. The optional ChatGPT features (summarizer, and the "
            "speaker-ID fallback) send the transcript to the OpenAI API and need a key.\n\n"
            "*Speaker identification tries an acoustic model first (accurate, needs a "
            "free Hugging Face token). If that can't run, it guesses speakers from the "
            "transcript — via ChatGPT if you provide an OpenAI key, otherwise via the "
            "local model, fully offline. If none of that works it just skips speaker "
            "labels. The app never breaks; it tells you what it did.*\n\n"
            "*If you know how many people are in the recording, fill in **Speaker amt** — "
            "every speaker-ID method gets noticeably more accurate when it doesn't have to "
            "guess the number of voices.*"
        )

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Select meeting recording",
                    file_types=[".mp4", ".mov", ".mp3", ".wav", ".m4a", ".mkv", ".webm"],
                    type="filepath",
                )
                asr_dropdown = gr.Dropdown(
                    choices=ASR_MODEL_CHOICES,
                    value=AUTO_LABEL,
                    label="Transcription model",
                )

                diarize_checkbox = gr.Checkbox(
                    label="Identify speakers (multi-person meetings)",
                    value=True,
                    info="Labels the transcript by speaker so the summary can track who "
                         "said what and who owns each action item. Leave off for a "
                         "single-speaker recording.",
                )

                # Grouped with the HF token so everything speaker-related hides
                # together when speaker ID is turned off.
                with gr.Group(visible=True) as speaker_group:
                    speaker_amt_input = gr.Number(
                        label="Speaker amt",
                        value=0,
                        precision=0,
                        minimum=0,
                        step=1,
                        info="How many people are in the recording, if you know. This is the "
                             "single biggest accuracy win: it pins the acoustic model's "
                             "clustering to that many voices, and tells the AI guesser exactly "
                             "how many [Speaker N] labels it may use. Leave 0 to auto-detect.",
                    )

                # HF token drives the (preferred) acoustic method. Grouped with its
                # help so both hide together when speaker ID is turned off.
                with gr.Group(visible=True) as hf_token_group:
                    hf_token_input = gr.Textbox(
                        label="Hugging Face token (for acoustic speaker ID)",
                        placeholder="hf_...  (or set the HF_READ_TOKEN environment variable)",
                        type="password",
                        info="Preferred method. If left blank, speaker ID falls back to "
                             "ChatGPT (if an OpenAI key is set) or local Ollama Qwen3 8B (offline).",
                    )
                    with gr.Accordion("How do I get a Hugging Face token? (one-time setup)", open=False):
                        gr.Markdown(
                            "1. Go to **huggingface.co** and create a free account (or sign in).\n"
                            "2. Go to **huggingface.co/settings/tokens** → click **New token** → "
                            "any name, role **Read** is enough → **Create token**.\n"
                            "3. Click the **copy icon** next to the token (don't select the text by hand — "
                            "it's easy to miss a character). Paste it into the *Hugging Face token* field above.\n"
                            "4. **One extra step, easy to miss:** open "
                            "**huggingface.co/pyannote/speaker-diarization-3.1**, log in with the same "
                            "account, and click **Agree and access repository**. This model is free but "
                            "gated — the token alone isn't enough without this step.\n\n"
                            "No token? That's fine — speaker ID automatically falls back to ChatGPT "
                            "(if you provide an OpenAI key), or is skipped."
                        )

                summary_dropdown = gr.Dropdown(
                    choices=SUMMARY_LABELS,
                    value="LLM · Qwen3-8B (recommended, local Ollama)",
                    label="Summarization model",
                )
                # Used by the ChatGPT summarizer AND as the speaker-ID fallback.
                api_key_input = gr.Textbox(
                    label="OpenAI API key",
                    placeholder="sk-...  (or set the OPENAI_API_KEY environment variable)",
                    type="password",
                    visible=_openai_key_useful(SUMMARY_LABELS[0], True),
                    info="Needed for the ChatGPT summarizer, and for the ChatGPT speaker-ID "
                         "fallback when no Hugging Face token is set.",
                )
                run_btn = gr.Button("Process meeting", variant="primary")

            with gr.Column(scale=2):
                summary_output = gr.Textbox(label="Summary", lines=8, max_lines=8)
                transcript_output = gr.Textbox(label="Full transcript", lines=16, max_lines=16)
                with gr.Row():
                    transcript_file = gr.File(label="Download transcript (.txt)")
                    summary_file = gr.File(label="Download summary (.txt)")

        # Speaker amt + HF token groups show only while speaker ID is on.
        diarize_checkbox.change(
            fn=lambda d, s: (gr.update(visible=d),
                             gr.update(visible=d),
                             gr.update(visible=_openai_key_useful(s, d))),
            inputs=[diarize_checkbox, summary_dropdown],
            outputs=[speaker_group, hf_token_group, api_key_input],
        )
        # OpenAI key shows for the ChatGPT summarizer or as the speaker-ID fallback.
        summary_dropdown.change(
            fn=lambda s, d: gr.update(visible=_openai_key_useful(s, d)),
            inputs=[summary_dropdown, diarize_checkbox],
            outputs=api_key_input,
        )

        run_btn.click(
            fn=process_meeting,
            inputs=[file_input, asr_dropdown, summary_dropdown, api_key_input,
                    diarize_checkbox, speaker_amt_input, hf_token_input],
            outputs=[summary_output, transcript_output, transcript_file, summary_file],
        )

    return demo


def _model_cache_dir() -> str:
    """Where Hugging Face puts downloaded weights (same layout on every OS)."""
    return os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")


def _print_env_var_status():
    """Prints, at startup, whether each optional env var was picked up (masked),
    plus the first-run notes people otherwise mistake for a hang. Purely a
    diagnostic so 'I set it but it's not working' has an immediate answer instead
    of a guessing game."""
    def status(name):
        val = (os.environ.get(name) or "").strip()
        return f"{val[:7]}..." if val else "not set"

    print("--- Meeting Summarizer: environment check ---")
    print(f"  Python          : {platform.python_version()} on {platform.system()}")
    print(f"  HF_READ_TOKEN   : {status('HF_READ_TOKEN')}")
    print(f"  OPENAI_API_KEY  : {status('OPENAI_API_KEY')}")
    print("  (Both are optional -- the app still works without them. If you expect")
    print("   one to be set here and it says 'not set', it wasn't exported in THIS")
    print("   terminal session before launching, or a new terminal was opened since.)")
    print()
    print("  The ASR/BART Hugging Face models download themselves on first use (~1-4 GB depending on your")
    print(f"  picks), into {_model_cache_dir()}")
    print("  There is no separate 'pull' step -- but the FIRST run can look frozen")
    print("  while it downloads. Download progress prints HERE, not in the browser.")
    if platform.system() == "Windows":
        print()
        print("  Windows note: a Hugging Face warning about symlinks is harmless --")
        print("  the cache just copies files instead (roughly 2x disk). To silence it,")
        print("  enable Settings > System > For developers > Developer Mode.")
    print("----------------------------------------------")


if __name__ == "__main__":
    _print_env_var_status()
    app = build_app()
    app.launch(inbrowser=True)
