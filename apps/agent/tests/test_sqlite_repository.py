"""SqliteRepository: same semantics as MemoryRepository, but persistent."""

from __future__ import annotations

import asyncio

import pytest

from deepinterview_agent.core.persistence.sqlite_repository import SqliteRepository
from deepinterview_agent.shared_models import PrepRequest


def _req() -> PrepRequest:
    return PrepRequest.model_validate(
        {
            "cv_url": "https://example.com/cv.pdf",
            "jd_text": "Senior backend engineer, Python, distributed systems.",
            "company": "Acme",
            "language_mode": {"primary": "en", "mixed": False},
        }
    )


def test_persists_across_instances(tmp_path) -> None:
    asyncio.run(_persists(tmp_path))


async def _persists(tmp_path) -> None:
    db = tmp_path / "s.db"
    repo = SqliteRepository(db)
    sid = await repo.create_session(_req())
    await repo.mark_progress(sid, "cv_analysis")
    await repo.mark_progress(sid, "cv_analysis")
    await repo.add_warnings(sid, ["thin cv"])
    await repo.update_status(sid, "ready")
    await repo.save_coach_transcript(sid, [{"role": "coach", "text": "hi"}])

    reopened = SqliteRepository(db)
    view = await reopened.get_session_view(sid)
    assert view is not None
    assert view.status == "ready"
    assert view.progress == ["cv_analysis"]
    assert view.prep_warnings == ["thin cv"]

    listed = await reopened.list_sessions()
    assert [s["session_id"] for s in listed] == [sid]
    assert listed[0]["company"] == "Acme"
    assert listed[0]["has_coach_transcript"] is True
    assert "jd_text" not in listed[0]


def test_unknown_session(tmp_path) -> None:
    asyncio.run(_unknown(tmp_path))


async def _unknown(tmp_path) -> None:
    repo = SqliteRepository(tmp_path / "s.db")
    assert await repo.get_session_view("nope") is None
    assert await repo.load_context("nope") is None
    with pytest.raises(KeyError):
        await repo.update_status("nope", "ready")


def test_resume_state_persists_across_instances(tmp_path) -> None:
    """The API and the worker are separate processes sharing one SQLite file:
    per-turn checkpoints (context cursor + transcript) written by one must be
    what the other reads to resume, and begin_resume must stick."""
    asyncio.run(_resume_state(tmp_path))


async def _resume_state(tmp_path) -> None:
    from deepinterview_agent.core.adapters.mock import build_mock
    from deepinterview_agent.shared_models import AnswerRecord, InterviewContext, ScoreCard

    db = tmp_path / "s.db"
    api = SqliteRepository(db)
    sid = await api.create_session(_req())
    ctx = build_mock(InterviewContext)

    # Two per-turn checkpoints from the worker (the live-result write path).
    worker = SqliteRepository(db)
    turns = [{"role": "assistant", "text": "Q1?", "question_id": "q1"}]
    await worker.save_transcript(sid, turns)
    turns = turns + [{"role": "user", "text": "My answer.", "question_id": "q1"}]
    ctx.cursor = 1
    ctx.answers = [
        AnswerRecord(question_id="q1", transcript="My answer.", started_at="", ended_at="")
    ]
    await worker.save_context(sid, ctx)
    await worker.save_transcript(sid, turns)
    await worker.save_scorecard(sid, build_mock(ScoreCard))
    await worker.update_status(sid, "complete")

    assert await api.load_transcript(sid) == turns
    loaded = await api.load_context(sid)
    assert loaded is not None and loaded.cursor == 1
    assert [a.question_id for a in loaded.answers] == ["q1"]

    assert await api.begin_resume(sid) == 1
    view = await SqliteRepository(db).get_session_view(sid)
    assert view is not None
    assert (view.status, view.resume_count, view.scorecard) == ("ready", 1, None)
    # The transcript survives the resume for the next leg to extend.
    assert await worker.load_transcript(sid) == turns
    assert await worker.begin_resume(sid) == 2
    assert await api.load_transcript("nope") == []
    with pytest.raises(KeyError):
        await api.begin_resume("nope")


def test_rows_written_before_resume_existed_still_load(tmp_path) -> None:
    """Keanu's live DB holds rows serialized without ``resume_count``."""
    asyncio.run(_legacy_row(tmp_path))


async def _legacy_row(tmp_path) -> None:
    import json
    import sqlite3

    db = tmp_path / "s.db"
    repo = SqliteRepository(db)
    sid = await repo.create_session(_req())
    await repo.update_status(sid, "complete")
    with sqlite3.connect(db) as conn:
        (raw,) = conn.execute("SELECT data FROM sessions WHERE id = ?", (sid,)).fetchone()
        data = json.loads(raw)
        data.pop("resume_count")
        conn.execute("UPDATE sessions SET data = ? WHERE id = ?", (json.dumps(data), sid))

    view = await repo.get_session_view(sid)
    assert view is not None and view.resume_count == 0
    assert await repo.begin_resume(sid) == 1


def test_resume_api_on_sqlite_store(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The self-hosted path (SQLITE_PATH): /resume reopens the stored row and
    /resume-state serves the worker the saved cursor + transcript."""
    from fastapi.testclient import TestClient

    from deepinterview_agent.app import create_app
    from deepinterview_agent.core.adapters.mock import build_mock
    from deepinterview_agent.core.deps import build_deps
    from deepinterview_agent.shared_models import AnswerRecord, InterviewContext

    repo = SqliteRepository(tmp_path / "s.db")
    monkeypatch.setattr(build_deps(), "repo", repo)

    async def seed() -> str:
        sid = await repo.create_session(_req())
        ctx = build_mock(InterviewContext)
        first = ctx.plan.questions[0]
        ctx.plan.questions = [first.model_copy(update={"id": f"q{i}"}) for i in range(3)]
        ctx.answers = [
            AnswerRecord(question_id="q0", transcript="An answer.", started_at="", ended_at="")
        ]
        ctx.cursor = 1
        await repo.save_context(sid, ctx)
        await repo.save_transcript(sid, [{"role": "user", "text": "An answer.", "question_id": "q0"}])
        await repo.update_status(sid, "complete")
        return sid

    sid = asyncio.run(seed())
    client = TestClient(create_app())

    resp = client.post(f"/api/session/{sid}/resume")
    assert resp.status_code == 200
    assert resp.json()["room"] == f"{sid}-r1"
    assert client.post(f"/api/session/{sid}/resume").json()["resume_count"] == 1

    state = client.get(f"/api/session/{sid}/resume-state").json()
    assert state["context"]["cursor"] == 1
    assert state["transcript"] == [{"role": "user", "text": "An answer.", "question_id": "q0"}]
    view = asyncio.run(SqliteRepository(tmp_path / "s.db").get_session_view(sid))
    assert view is not None and (view.status, view.resume_count) == ("ready", 1)
