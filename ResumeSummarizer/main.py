from pathlib import Path
import pdfplumber
import ollama
import re
# from openai import OpenAI

BASE_DIR = Path(".")
JOB_DESC_PATH = BASE_DIR / "fake_job_description.txt"
MODEL = "qwen2.5:3b-instruct"
# CHATGPT_MODEL = "gpt-4o-mini"
# client = OpenAI()

with open(JOB_DESC_PATH, "r", encoding="utf-8") as f:
    job_description = f.read().strip()

print("Job description loaded.\n")

pdfs = list(BASE_DIR.glob("*.pdf"))

def get_number(path):
    match = re.search(r"(\d+)", path.name)
    return int(match.group(1)) if match else 9999

pdfs.sort(key=get_number)
print(f"Found {len(pdfs)} PDFs\n")

results = []

for i, pdf in enumerate(pdfs, 1):
    print(f"[{i}/{len(pdfs)}] {pdf.name}")

    try:
        text_parts = []
        with pdfplumber.open(pdf) as doc:
            for page in doc.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)

        resume_text = "\n".join(text_parts)
        resume_text = resume_text.replace("(cid:127)", "•").replace("(cid:160)", " ").strip()

        if len(resume_text) < 100:
            print("  → Skipped (almost empty)\n")
            continue

    except Exception as e:
        print(f"  → Skipped (error: {e})\n")
        continue

    print("  → Summarizing...")
    summary_prompt = f"""You are an expert technical recruiter. Summarize this resume clearly and concisely.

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
    summary = ollama.chat(model=MODEL, messages=[{"role": "user", "content": summary_prompt}])["message"]["content"]
    # summary = client.chat.completions.create(
    #     model=CHATGPT_MODEL,
    #     messages=[{"role": "user", "content": summary_prompt}]
    # ).choices[0].message.content

    print("  → Evaluating fit...")
    eval_prompt = f"""You are a senior technical recruiter evaluating a candidate for this position.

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
    evaluation = ollama.chat(model=MODEL, messages=[{"role": "user", "content": eval_prompt}])["message"]["content"]
    # evaluation = client.chat.completions.create(
    #     model=CHATGPT_MODEL,
    #     messages=[{"role": "user", "content": eval_prompt}]
    # ).choices[0].message.content

    match = re.search(r"Fit Score:\s*(\d+(?:\.\d+)?)/10", evaluation)
    score = float(match.group(1)) if match else 0.0
    print(f"  → Score: {score}/10\n")

    results.append({
        "file": pdf.name,
        "evaluation": evaluation,
        "score": score
    })

results.sort(key=lambda x: x["score"], reverse=True)

print("=" * 60)
print("TOP 5 CANDIDATES")
print("=" * 60)

for rank, r in enumerate(results[:5], 1):
    print(f"\n#{rank}  {r['file']}  —  Score: {r['score']}/10")
    print("-" * 50)
    print(r["evaluation"])
    print()
