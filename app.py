from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Customer feedback intelligence")


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/plotly.js")
def plotly():
    return Response(get_plotlyjs(), media_type="application/javascript")


@app.get("/report")
def report():
    path = ROOT / "report.json"
    if not path.exists():
        raise HTTPException(503, "Run python pipeline.py")
    return FileResponse(path)


from functools import lru_cache

import joblib
import langid
from pydantic import BaseModel, Field

from engine import clean, diagnose, embed
from source import CACHE


class Feedback(BaseModel):
    text: str = Field(min_length=2, max_length=3000)


@lru_cache
def model():
    p = CACHE / "models.joblib"
    if not p.exists():
        raise HTTPException(503, "Build local models with pipeline.py")
    return joblib.load(p)


def valid(row):
    text = clean(row.text)
    if not text or not any(c.isalpha() for c in text):
        raise HTTPException(422, "Include words")
    if len(text) > 35 and langid.classify(text)[0] != "en":
        raise HTTPException(422, "Only English feedback is supported")
    return text


@app.post("/analyze")
def analyze(row: Feedback):
    text = valid(row)
    bundle = model()
    result = diagnose(text, bundle)
    actions = {
        "Packaging": "Check packaging seals and impact damage.",
        "Delivery": "Review delays by carrier.",
        "Value": "Check unit pricing and pack sizes.",
        "Taste": "Investigate recipe consistency.",
        "Freshness": "Check expiry dates and storage.",
    }
    advice = " ".join(actions[a] for a in result["complaints"])
    return dict(
        **result,
        transformer=float(bundle["modern"].predict_proba(embed([text]))[0, 1]),
        action=advice or "No tagged complaint. Read the original before acting.",
    )


@app.post("/search")
def search(row: Feedback):
    text = valid(row)
    bundle = model()
    scores = bundle["vectors"] @ embed([text])[0]
    return [
        dict(similarity=float(scores[i]), excerpt=bundle["reviews"][i][:170])
        for i in scores.argsort()[-3:][::-1]
    ]
