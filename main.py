import os
import base64
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
import json

app = FastAPI(title="Resume Analyzer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You are an expert resume analyst and career coach. Analyze the resume and return ONLY valid JSON, no markdown fences, no extra text.

JSON structure:
{
  "overallScore": <0-100 integer>,
  "scores": {"experience":<0-100>,"skills":<0-100>,"education":<0-100>,"presentation":<0-100>},
  "summary": "<2-3 sentence overview in Thai>",
  "strengths": ["<Thai>","<Thai>","<Thai>"],
  "weaknesses": ["<Thai>","<Thai>","<Thai>"],
  "recommendations": ["<Thai>","<Thai>","<Thai>"],
  "existingSkills": ["skill1","skill2",...],
  "suggestedSkills": ["skill1","skill2",...],
  "skillRatings": [{"name":"SkillName","level":<0-100>},...],
  "recommendedCareers": [
    {"title":"<Thai job title>","fit":"สูง|ปานกลาง|ต่ำ","reason":"<Thai 1-2 sentences>","skills":["matched skill1","matched skill2"]},
    ... 3-5 careers total
  ]
}"""

MIME_MAP = {
    "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
    "webp": "image/webp", "gif": "image/gif",
    "pdf": "application/pdf",
}

@app.post("/analyze")
async def analyze_resume(file: UploadFile = File(...)):
    content = await file.read()
    ext = file.filename.rsplit(".", 1)[-1].lower()
    mime = MIME_MAP.get(ext)

    if mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
        b64 = base64.standard_b64encode(content).decode()
        user_content = [
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
            {"type": "text", "text": "Analyze this resume image. Return JSON only."},
        ]
    elif mime == "application/pdf":
        b64 = base64.standard_b64encode(content).decode()
        user_content = [
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": b64}},
            {"type": "text", "text": "Analyze this resume PDF. Return JSON only."},
        ]
    else:
        # Plain text / docx fallback: read as utf-8
        try:
            text = content.decode("utf-8", errors="ignore")
        except Exception:
            raise HTTPException(400, "Cannot read file as text")
        user_content = [{"type": "text", "text": f"Analyze this resume. Return JSON only.\n\n{text[:6000]}"}]

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )

    raw = message.content[0].text
    clean = raw.replace("```json", "").replace("```", "").strip()
    try:
        result = json.loads(clean)
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"AI returned invalid JSON: {e}")

    return result


@app.get("/health")
def health():
    return {"status": "ok"}
