from pathlib import Path
import ollama
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
# from openai import OpenAI

BASE_DIR = Path(".")
JOB_DESC_PATH = BASE_DIR / "fake_job_description.txt"
MODEL = "qwen2.5:3b-instruct"
# CHATGPT_MODEL = "gpt-4o-mini"
OUTPUT_DIR = BASE_DIR / "candidates"
OUTPUT_DIR.mkdir(exist_ok=True)
# client = OpenAI()

with open(JOB_DESC_PATH, "r", encoding="utf-8") as f:
    job_description = f.read().strip()

print("Job description loaded.\n")

def generate_candidate(index: int) -> str:
    prompt = f"""You are creating a realistic fake resume for the job below.

JOB DESCRIPTION:
{job_description}

Create candidate number {index}.

Vary the quality:
- Some strong matches
- Some medium matches
- Some weak matches

Write a complete resume in plain text with these sections:

Name: (realistic name)
Email: 
Phone: 
Location: 

PROFESSIONAL SUMMARY
(3-4 sentences)

EDUCATION
(degree, university, years)

EXPERIENCE
(1-2 jobs or internships with bullet points)

PROJECTS
(2-3 projects)

SKILLS
(list of skills)

Only output the resume text, nothing else.
"""
    response = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]

    # response = client.chat.completions.create(
    #     model=CHATGPT_MODEL,
    #     messages=[{"role": "user", "content": prompt}]
    # )
    # return response.choices[0].message.content

def create_pdf(text: str, filename: str):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="MyNormal", fontSize=10, leading=14, spaceAfter=4))

    doc = SimpleDocTemplate(
        str(OUTPUT_DIR / filename),
        pagesize=A4,
        rightMargin=20*mm,
        leftMargin=20*mm,
        topMargin=15*mm,
        bottomMargin=15*mm
    )

    story = []
    for line in text.split("\n"):
        line = line.strip()
        if line:
            story.append(Paragraph(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["MyNormal"]))
        else:
            story.append(Spacer(1, 4))

    doc.build(story)

print("Generating 12 fake candidates...\n")

for i in range(1, 13):
    print(f"[{i}/12] Generating candidate {i}...")
    resume_text = generate_candidate(i)

    filename = f"candidate_{i:02d}.pdf"
    create_pdf(resume_text, filename)
    print(f"  → Saved {filename}\n")

print("Done! Check the 'candidates' folder.")
