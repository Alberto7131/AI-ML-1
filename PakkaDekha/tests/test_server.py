import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from pakkadekha import server


@pytest.fixture
def web(helper):
    return TestClient(server.app)


def test_every_example_gets_a_decision(web):
    for example in web.get("/api/examples").json():
        picture = web.get(f"/api/examples/{example['id']}.jpg").content
        reply = web.post("/api/ask", files={"photo": picture}, data={"question": example["question"]})
        assert reply.status_code == 200
        assert reply.json()["outcome"] in {"answer", "retake", "refuse"}
    assert web.get("/api/examples/99.jpg").status_code == 404


def test_bad_file_is_explained(web):
    reply = web.post("/api/ask", files={"photo": b"not a photo"})
    assert reply.status_code == 400
    assert "not a photo" in reply.json()["detail"]


def test_log_never_keeps_the_question_or_answer(web):
    picture = web.get("/api/examples/0.jpg").content
    web.post("/api/ask", files={"photo": picture}, data={"question": "Is this my secret box?"})
    with closing(sqlite3.connect(server.LOG)) as db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(decisions)")]
        rows = json.dumps(db.execute("SELECT * FROM decisions").fetchall())
    assert columns == ["id", "at", "model", "outcome", "main_doubt", "risk", "signals"]
    assert "secret" not in rows and "It looks like" not in rows
    assert sum(web.get("/api/stats").json().values()) >= 1
