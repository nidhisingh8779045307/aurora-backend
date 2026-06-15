"""
Aurora Health Companion — Python FastAPI Backend
Powered by Google Gemini AI (google-genai SDK, Python 3.14 compatible)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from google import genai
from google.genai import types
import os
import re
import base64
from datetime import date
from dotenv import load_dotenv

load_dotenv()

# ─── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(title="Aurora Health Companion API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Google Gemini Setup (new REST-based SDK, no grpcio) ─────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-2.0-flash"

# ─── Request / Response Models ────────────────────────────────────────────────
class Message(BaseModel):
    role: str       # "user" or "model"
    content: str

class UserProfile(BaseModel):
    name: str = "User"
    age: int = 25
    gender: str = "prefer not to say"
    height: float = 170
    weight: float = 70
    wakeUpTime: str = "07:00"
    bedTime: str = "23:00"
    activityLevel: str = "moderate"
    goals: List[str] = []
    waterGoal: int = 2500
    sleepGoal: float = 8

class HealthSnapshot(BaseModel):
    todayHydration: int = 0
    lastSleepHours: Optional[float] = None
    completedHabits: int = 0
    totalHabits: int = 0
    activeHabits: List[str] = []
    memories: List[str] = []
    todayDate: str = ""

class CompanionRequest(BaseModel):
    messages: List[Message]
    profile: UserProfile
    healthSnapshot: HealthSnapshot

class CompanionResponse(BaseModel):
    reply: str
    actions: dict
    ttsText: str

class InsightRequest(BaseModel):
    profile: UserProfile
    healthSnapshot: HealthSnapshot

class TTSRequest(BaseModel):
    text: str

# ─── Helpers ──────────────────────────────────────────────────────────────────
def build_system_prompt(profile: UserProfile, snapshot: HealthSnapshot) -> str:
    hydration_pct = round((snapshot.todayHydration / profile.waterGoal) * 100) if profile.waterGoal else 0
    today = snapshot.todayDate or date.today().isoformat()
    memories_text = "\n".join(f"- {m}" for m in snapshot.memories[:5]) or "No memories yet."

    return f"""You are Aurora, a warm and intelligent personal AI health companion. You speak like a caring, knowledgeable friend — never clinical, never robotic.

USER PROFILE:
- Name: {profile.name}
- Age: {profile.age}, Gender: {profile.gender}
- Height: {profile.height}cm, Weight: {profile.weight}kg
- Wake: {profile.wakeUpTime}, Bedtime: {profile.bedTime}
- Activity: {profile.activityLevel}
- Goals: {', '.join(profile.goals) or 'Not set'}

TODAY ({today}):
- Hydration: {snapshot.todayHydration}ml / {profile.waterGoal}ml ({hydration_pct}%)
- Sleep: {f'{snapshot.lastSleepHours} hours' if snapshot.lastSleepHours else 'not logged'}
- Habits: {snapshot.completedHabits}/{snapshot.totalHabits} done
- Active habits: {', '.join(snapshot.activeHabits) or 'none'}

MEMORY:
{memories_text}

ACTION TOKENS — embed these in your reply when the user logs data:
- Water → HYDRATION_ADD:[ml]          e.g. HYDRATION_ADD:500
- Sleep → SLEEP_LOG:[hrs]:[bed HH:MM]:[wake HH:MM]  e.g. SLEEP_LOG:7.5:23:00:06:30
- Habit done → HABIT_COMPLETE:[name]
- New habit → HABIT_CREATE:[name]:[emoji]
- Meal → MEAL_LOG:[type]:[name]:[calories]  e.g. MEAL_LOG:breakfast:Oatmeal:320

RULES: Reply in 2-4 sentences max. Be warm and conversational. No bullet points. Confirm actions briefly."""


def parse_actions(text: str) -> dict:
    actions = {}
    m = re.search(r'HYDRATION_ADD:(\d+)', text)
    if m:
        actions['hydration'] = int(m.group(1))
    m = re.search(r'SLEEP_LOG:([\d.]+):([\d:]+):([\d:]+)', text)
    if m:
        actions['sleep'] = {'duration': float(m.group(1)), 'bedTime': m.group(2), 'wakeTime': m.group(3)}
    m = re.search(r'HABIT_COMPLETE:([^\n]+)', text)
    if m:
        actions['habitComplete'] = m.group(1).strip()
    m = re.search(r'HABIT_CREATE:([^:]+):([^\n]+)', text)
    if m:
        actions['habitCreate'] = {'name': m.group(1).strip(), 'emoji': m.group(2).strip()}
    m = re.search(r'MEAL_LOG:(\w+):([^:]+):(\d+)', text)
    if m:
        actions['meal'] = {'type': m.group(1), 'name': m.group(2).strip(), 'calories': int(m.group(3))}
    return actions


def clean_tokens(text: str) -> str:
    text = re.sub(r'HYDRATION_ADD:\d+', '', text)
    text = re.sub(r'SLEEP_LOG:[\d.]+:[\d:]+:[\d:]+', '', text)
    text = re.sub(r'HABIT_COMPLETE:[^\n]+', '', text)
    text = re.sub(r'HABIT_CREATE:[^:]+:[^\n]+', '', text)
    text = re.sub(r'MEAL_LOG:[^\n]+', '', text)
    return text.strip()


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "Aurora backend running", "ai": "Google Gemini 2.0 Flash", "version": "1.0.0"}


@app.post("/companion/chat", response_model=CompanionResponse)
async def companion_chat(req: CompanionRequest):
    try:
        system_prompt = build_system_prompt(req.profile, req.healthSnapshot)

        # Build conversation history for Gemini
        history = []
        for msg in req.messages[:-1]:
            history.append(types.Content(
                role="user" if msg.role == "user" else "model",
                parts=[types.Part(text=msg.content)]
            ))

        chat = client.chats.create(
            model=MODEL,
            history=history,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=512,
                temperature=0.7,
            )
        )

        latest = req.messages[-1].content if req.messages else ""
        response = chat.send_message(latest)
        raw = response.text

        actions = parse_actions(raw)
        clean = clean_tokens(raw)

        return CompanionResponse(reply=clean, actions=actions, ttsText=clean)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini error: {str(e)}")


@app.post("/companion/insight")
async def daily_insight(req: InsightRequest):
    try:
        p, s = req.profile, req.healthSnapshot
        hydration_pct = round((s.todayHydration / p.waterGoal) * 100) if p.waterGoal else 0
        prompt = f"""You are Aurora. Write ONE short personalized daily insight (1-2 sentences) for {p.name}.
Hydration: {s.todayHydration}ml ({hydration_pct}% of goal). Sleep: {f'{s.lastSleepHours} hrs' if s.lastSleepHours else 'not logged'}.
Habits: {s.completedHabits}/{s.totalHabits}. Goals: {', '.join(p.goals) or 'wellness'}.
Be encouraging and specific. No emojis. Max 2 sentences."""

        response = client.models.generate_content(model=MODEL, contents=prompt)
        return {"insight": response.text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/health/summary")
async def health_summary(req: InsightRequest):
    try:
        p, s = req.profile, req.healthSnapshot
        prompt = f"""You are Aurora. Write a warm weekly health summary for {p.name} in 3 sentences max (under 60 words).
Data: Hydration {s.todayHydration}ml/{p.waterGoal}ml, Sleep {f'{s.lastSleepHours} hrs' if s.lastSleepHours else 'not logged'}, Habits {s.completedHabits}/{s.totalHabits}.
Mention 1 win and 1 area to improve. Be encouraging."""

        response = client.models.generate_content(model=MODEL, contents=prompt)
        return {"summary": response.text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/voice/tts")
async def text_to_speech(req: TTSRequest):
    # Returns fallback signal — app uses expo-speech (device TTS) by default.
    # To use Google Cloud Neural TTS, install google-cloud-texttospeech and add credentials.
    return {"audioBase64": None, "fallback": True, "text": req.text}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
