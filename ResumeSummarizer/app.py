from pathlib import Path
import os
import re

import gradio as gr
from docx import Document
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
JOB_DESC_PATH = BASE_DIR / "fake_job_description.txt"
MODEL = os.environ.get("MODEL", "qwen2.5:3b-instruct")
PORT = int(os.environ.get("PORT", "8080"))

try:
    import ollama
except ImportError:
    ollama = None


def load_job_description():
    if JOB_DESC_PATH.exists():
        return JOB_DESC_PATH.read_text(encoding="utf-8").strip()
    return ""


def chat(prompt: str) -> str:
    if ollama is not None:
        try:
            return ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
            )["message"]["content"]
        except Exception:
            pass

    api_key = os.environ.get("XAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Ollama is not running. Start it with model "
            f"{MODEL}, or set XAI_API_KEY."
        )

    import httpx

    r = httpx.post(
        "https://api.x.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": os.environ.get("XAI_MODEL", "grok-4.5"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 700,
        },
        timeout=90.0,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def as_path(file_obj) -> Path:
    """Full on-disk path. Never use Path.name — that is only the filename."""
    if file_obj is None:
        raise FileNotFoundError("no file")
    if isinstance(file_obj, dict):
        raw = file_obj.get("path") or file_obj.get("name")
        return Path(str(raw))
    raw = getattr(file_obj, "path", None)
    if raw:
        return Path(str(raw))
    return Path(str(file_obj))


def display_name(file_obj) -> str:
    if isinstance(file_obj, dict):
        raw = file_obj.get("orig_name") or file_obj.get("name") or file_obj.get("path")
        return Path(str(raw)).name
    raw = getattr(file_obj, "orig_name", None)
    if raw:
        return Path(str(raw)).name
    return as_path(file_obj).name


def read_file_text(file_obj) -> str:
    path = file_obj if isinstance(file_obj, Path) else as_path(file_obj)
    ext = path.suffix.lower()

    if ext in {".txt", ".md", ".text"}:
        text = path.read_text(encoding="utf-8", errors="replace")
    elif ext == ".docx":
        doc = Document(str(path))
        text = "\n".join(p.text for p in doc.paragraphs)
    elif ext == ".pdf":
        reader = PdfReader(str(path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".doc":
        raise ValueError(f"{path.name}: save as .docx or .txt")
    else:
        raise ValueError(f"{path.name}: use .txt, .docx, or .pdf")

    return (
        text.replace("(cid:127)", "•")
        .replace("(cid:160)", " ")
        .strip()
    )


def load_job_from_file(job_file):
    if not job_file:
        return gr.update()
    try:
        return read_file_text(job_file)
    except Exception as e:
        return f"(Could not read file: {e})"


def summarize(resume_text: str) -> str:
    prompt = f"""You are an expert technical recruiter. Summarize this resume clearly and concisely.

Structure your answer exactly like this:

Name: 
Current/Most recent role: 
Key technical skills: 
Relevant experience & projects: 
Education: 
Seniority level: 

Rules:
- Maximum 150 words total
- Be factual only
- No introductions or conclusions

RESUME:
{resume_text}
"""
    return chat(prompt)


def evaluate(job_description: str, summary: str) -> str:
    prompt = f"""You are a senior technical recruiter evaluating a candidate for this position.

JOB DESCRIPTION:
{job_description}

CANDIDATE SUMMARY:
{summary}

Task:
Evaluate how well this candidate fits the job described above.

Reply in this exact structure:

Fit Score: X/10
Strengths:
- ...
- ...
Gaps:
- ...
- ...
Overall verdict: (Strong match / Moderate match / Weak match)
Short explanation: (2-3 sentences)
"""
    return chat(prompt)


def rank_candidates(job_description, job_file, files, progress=gr.Progress()):
    if job_file:
        try:
            job_description = read_file_text(job_file)
        except Exception as e:
            return f"Could not read job description file: {e}"

    job_description = (job_description or "").strip()
    if len(job_description) < 20:
        return "Paste a job description or upload a job file first."

    if not files:
        return "Upload at least one resume (.txt, .docx, or .pdf)."

    if not isinstance(files, list):
        files = [files]

    results = []
    total = len(files)

    for i, f in enumerate(files, 1):
        filename = display_name(f)
        progress((i - 1) / total, desc=filename)

        try:
            resume_text = read_file_text(f)
        except Exception as e:
            results.append({
                "file": filename,
                "evaluation": f"Skipped (error: {e})",
                "score": 0.0,
            })
            continue

        if len(resume_text) < 100:
            results.append({
                "file": filename,
                "evaluation": "Skipped (almost empty)",
                "score": 0.0,
            })
            continue

        try:
            summary = summarize(resume_text)
            evaluation = evaluate(job_description, summary)
        except Exception as e:
            results.append({
                "file": filename,
                "evaluation": f"Skipped (error: {e})",
                "score": 0.0,
            })
            continue

        match = re.search(r"Fit Score:\s*(\d+(?:\.\d+)?)/10", evaluation)
        score = float(match.group(1)) if match else 0.0
        results.append({
            "file": filename,
            "evaluation": evaluation,
            "score": score,
        })

    if not results:
        return "No resumes could be read."

    results.sort(key=lambda x: x["score"], reverse=True)

    lines = ["=" * 60, "TOP 5 CANDIDATES", "=" * 60]
    for rank, r in enumerate(results[:5], 1):
        lines.append("")
        lines.append(f"#{rank}  {r['file']}  —  Score: {r['score']}/10")
        lines.append("-" * 50)
        lines.append(r["evaluation"])
        lines.append("")
    return "\n".join(lines)


with gr.Blocks(title="Resume Ranker") as demo:
    gr.Markdown(
        "## Resume Ranker\n"
        "Upload text or Word resumes and rank them against a job description."
    )
    job_box = gr.Textbox(
        label="Job description",
        value=load_job_description(),
        lines=12,
    )
    job_file = gr.File(
        label="Or upload job description (.txt, .docx, .pdf)",
        file_count="single",
        file_types=[".txt", ".md", ".docx", ".pdf"],
        type="filepath",
    )
    resume_files = gr.File(
        label="Resumes (.txt, .docx, .pdf)",
        file_count="multiple",
        file_types=[".txt", ".md", ".docx", ".pdf"],
        type="filepath",
    )
    rank_btn = gr.Button("Rank candidates", variant="primary")
    output = gr.Textbox(label="Top 5 candidates", lines=28)

    job_file.upload(load_job_from_file, inputs=[job_file], outputs=[job_box])
    rank_btn.click(
        rank_candidates,
        inputs=[job_box, job_file, resume_files],
        outputs=[output],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        ssr_mode=False,
        inbrowser=True,
        share=False,
    )
