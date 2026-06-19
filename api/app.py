"""
Minimal demo server — the lightest clean UI for recording the portfolio video.
NOT a production/public frontend: one FastAPI process serving one static page +
a /chat endpoint over the RAG. Run locally for the screen recording or a live call.

  uvicorn api.app:app --reload     # then open http://localhost:8000
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.router import answer_routed

app = FastAPI(title="SoHo Co-op RAG")
INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


class Query(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse(INDEX)


@app.post("/chat")
def chat(q: Query):
    res = answer_routed(q.question)
    return {"answer": res["answer"], "sources": res["sources"], "mode": res.get("mode")}
