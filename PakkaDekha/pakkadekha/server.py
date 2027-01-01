"""The web API. Run it with: python -m pakkadekha serve

POST /api/ask            photo + question -> decision
GET  /api/examples       practice photos to try
GET  /api/results        the evaluation table, if you ran `evaluate`
GET  /api/stats          how often the guard answered, asked for a retake or refused
GET  /api/health

Privacy: photos stay in memory and are dropped after the reply. The log keeps the outcome and
the signal scores. It never keeps the photo, the question or the answer.
"""

import io
import json
import mimetypes
import os
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.staticfiles import StaticFiles

from . import __version__, vision
from .guard import BUILT, Assistant, SmolVLM

app = FastAPI(title="PakkaDekha", version=__version__)
LOG = BUILT / "log.db"
PAGE = Path(__file__).resolve().parent.parent / "frontend" / "dist"

EXAMPLES = [
    ("Clear photo", vision.Scene("box", "blue", "MILK"), "What is this?"),
    ("Blurry photo", vision.Scene("can", "red", "SALT", "blur", 1.0), "What does the label on the can say?"),
    ("Dark photo", vision.Scene("bag", "green", "RICE", "dark", 1.0), "What does the label on the bag say?"),
    ("Trick question: there is no cup", vision.Scene("bottle", "red", "SOAP"), "What colour is the cup?"),
    ("Strong glare", vision.Scene("cup", "yellow", "TEA", "glare", 0.8), "What is this?"),
]


@lru_cache
def assistant() -> Assistant:
    """Loaded once, on first use. Set PAKKADEKHA_MODEL=smolvlm to use the real model."""
    return Assistant(SmolVLM() if os.getenv("PAKKADEKHA_MODEL") == "smolvlm" else None)


def log_db() -> sqlite3.Connection:
    BUILT.mkdir(exist_ok=True)
    db = sqlite3.connect(LOG)
    db.execute(
        "CREATE TABLE IF NOT EXISTS decisions (id INTEGER PRIMARY KEY, at TEXT DEFAULT CURRENT_TIMESTAMP,"
        " model TEXT, outcome TEXT, main_doubt TEXT, risk REAL, signals TEXT)"
    )
    return db


@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__, "built": (BUILT / "guard_mini.joblib").exists()}


@app.post("/api/ask")
def ask(photo: UploadFile = File(), question: str = Form("What is this?", max_length=300), retakes: int = Form(0, ge=0)):
    try:
        picture = vision.load_photo(photo.file.read(vision.MAX_BYTES + 1))
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    try:
        helper = assistant()
    except FileNotFoundError as error:
        raise HTTPException(503, "The models are not built yet. Run: python -m pakkadekha build") from error
    decision = helper.ask(picture, question, retakes)
    with closing(log_db()) as db, db:
        db.execute(
            "INSERT INTO decisions (model, outcome, main_doubt, risk, signals) VALUES (?, ?, ?, ?, ?)",
            (decision.model, decision.outcome, decision.main_doubt, decision.risk, json.dumps(decision.signals)),
        )
    return decision.as_dict()


@app.get("/api/examples")
def examples():
    return [{"id": i, "title": title, "question": q} for i, (title, _, q) in enumerate(EXAMPLES)]


@app.get("/api/examples/{number}.jpg")
def example_photo(number: int):
    if not 0 <= number < len(EXAMPLES):
        raise HTTPException(404, "No such example")
    scene = EXAMPLES[number][1]
    rng = np.random.default_rng(100 + number)
    picture = vision.damage(vision.draw(scene, rng), scene.damage, scene.strength, rng)
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=92)
    return Response(out.getvalue(), media_type="image/jpeg")


@app.get("/api/results")
def results():
    file = BUILT / "results.json"
    if not file.exists():
        raise HTTPException(404, "No results yet. Run: python -m pakkadekha evaluate")
    return json.loads(file.read_text(encoding="utf-8"))


@app.get("/api/stats")
def stats():
    with closing(log_db()) as db:
        return dict(db.execute("SELECT outcome, COUNT(*) FROM decisions GROUP BY outcome").fetchall())


mimetypes.add_type("text/javascript", ".js")  # some Windows computers get this wrong
if PAGE.exists():  # after `npm run build`, this server shows the page too
    app.mount("/", StaticFiles(directory=PAGE, html=True))
