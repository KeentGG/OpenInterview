"""Offline tests for resuming an ended live interview.

Covers the pure helpers in ``live/resume.py`` (dispatch parsing, cursor
restore, answer dedupe), per-turn checkpointing in the flusher, the memory
repo's resume state, the ``/resume`` + ``/resume-state`` API, and that scoring
sees one answer per question across legs. No livekit, no network.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from deepinterview_agent.app import create_app
from deepinterview_agent.core.deps import build_deps
from deepinterview_agent.live import resume
from deepinterview_agent.live.flusher import TranscriptFlusher
from deepinterview_agent.live.state import InterviewUserdata
from deepinterview_agent.post import run_score
from deepinterview_agent.prep import run_prep
from deepinterview_agent.shared_models import (
    AnswerRecord,
    InterviewContext,
    LanguageMode,
    PrepRequest,
    ScoreRequest,
)

_LONG = (
    "I would start by clarifying the requirements, then design a service that "
    "handles retries and idempotency on every write to the ledger."
)


def _answer(qid: str, text: str = _LONG) -> AnswerRecord:
    return AnswerRecord(question_id=qid, transcript=text, started_at="", ended_at="")


def _prepped(deps, n_questions: int = 4) -> tuple[str, InterviewContext]:
    """A real prepped session whose plan has ``n_questions`` questions."""
    req = PrepRequest(
        cv_url="https://example.com/cv.pdf",
        jd_text="Senior Backend Engineer building distributed payment systems in Python.",
        company="ExampleCorp",
        language_mode=LanguageMode(primary="en", mixed=False),
    )
    sid = asyncio.run(run_prep(req, deps))
    ctx = asyncio.run(deps.repo.load_context(sid))
    assert ctx is not None
    first = ctx.plan.questions[0]
    ctx.plan.questions = [
        first.model_copy(update={"id": f"q{i}"}) for i in range(n_questions)
    ]
    asyncio.run(deps.repo.save_context(sid, ctx))
    return sid, ctx


def _end_mid_way(deps, sid: str, ctx: InterviewContext, status: str = "complete") -> None:
    """Leg one ended while asking q1, with q0 answered."""
    ctx.answers = [_answer("q0")]
    ctx.cursor = 1
    asyncio.run(deps.repo.save_context(sid, ctx))
    asyncio.run(
        deps.repo.save_transcript(
            sid,
            [
                {"role": "assistant", "text": "First question?", "question_id": "q0"},
                {"role": "user", "text": _LONG, "question_id": "q0"},
                {"role": "assistant", "text": "Second question?", "question_id": "q1"},
            ],
        )
    )
    asyncio.run(deps.repo.update_status(sid, status))


# --- dispatch metadata --------------------------------------------------------


def test_parse_dispatch_reads_resume_flag_from_job_metadata() -> None:
    d = resume.parse_dispatch('{"session_id": "sess_a", "resume": true}', None, "sess_a-r2")
    assert d == resume.Dispatch(session_id="sess_a", resume=True)


def test_parse_dispatch_fresh_interview_is_not_a_resume() -> None:
    assert resume.parse_dispatch('{"session_id": "sess_a"}', None, "sess_a") == resume.Dispatch(
        "sess_a", False
    )
    # Only a real boolean counts; a stringly "true" must not flip a fresh leg.
    assert not resume.parse_dispatch(
        '{"session_id": "sess_a", "resume": "true"}', None, "sess_a"
    ).resume


def test_parse_dispatch_never_uses_resume_room_name_as_session_id() -> None:
    # Malformed job metadata, no room metadata: the -r<n> suffix is stripped.
    d = resume.parse_dispatch("not-json", None, "sess_a-r3")
    assert d == resume.Dispatch(session_id="sess_a", resume=True)
    # Room metadata is still honoured when job metadata is absent.
    d = resume.parse_dispatch(None, '{"session_id": "sess_m"}', "sess_a-r3")
    assert d == resume.Dispatch(session_id="sess_m", resume=False)
    # A plain room name is the session id.
    assert resume.parse_dispatch(None, None, "sess_a") == resume.Dispatch("sess_a", False)


# --- cursor restore -----------------------------------------------------------


def test_restore_starts_at_next_unanswered_question() -> None:
    deps = build_deps()
    _, ctx = _prepped(deps)
    # Ended while on q1, but q1 was already answered (recovered at shutdown).
    ctx.answers = [_answer("q0"), _answer("q1")]
    ctx.cursor = 1
    ud = InterviewUserdata(ctx=ctx, session_id=ctx.session_id)
    saved = [{"role": "user", "text": _LONG, "question_id": "q1"}]

    resume.restore(ud, saved)

    assert ud.ctx.cursor == 2
    assert ud.resumed is True
    assert ud.transcript == saved
    assert ud.transcript is not saved  # new turns must not mutate the caller's list


def test_restore_reasks_a_question_with_only_a_blank_answer() -> None:
    deps = build_deps()
    _, ctx = _prepped(deps)
    ctx.answers = [_answer("q0"), _answer("q1", "  ")]
    ctx.cursor = 1
    assert resume.next_unanswered_index(ctx) == 1


def test_can_resume_false_once_every_remaining_question_is_answered() -> None:
    deps = build_deps()
    _, ctx = _prepped(deps, n_questions=2)
    ctx.answers = [_answer("q0"), _answer("q1")]
    ctx.cursor = 1
    assert not resume.can_resume(ctx)
    assert not resume.can_resume(None)


def test_history_turns_keeps_recent_spoken_turns_only() -> None:
    transcript = [
        {"role": "assistant", "text": "Q?"},
        {"role": "system", "text": "noise"},
        {"role": "user", "text": "   "},
        {"role": "user", "text": "answer"},
    ]
    assert resume.history_turns(transcript) == [("assistant", "Q?"), ("user", "answer")]
    assert resume.history_turns(transcript, limit=1) == [("user", "answer")]


# --- per-turn persistence -----------------------------------------------------


def test_flusher_checkpoints_on_turn_without_waiting_for_the_interval() -> None:
    deps = build_deps()
    _, ctx = _prepped(deps)
    ud = InterviewUserdata(ctx=ctx, session_id=ctx.session_id)
    flushed: list[tuple[int, int]] = []

    async def flush(context, transcript: list[dict]) -> None:
        flushed.append((len(transcript), context.cursor))

    async def run() -> None:
        flusher = TranscriptFlusher(ud, flush, interval_sec=3600.0)
        flusher.start()
        ud.transcript.append({"role": "user", "text": "hi", "question_id": "q0"})
        ud.ctx.cursor = 1
        flusher.notify()
        for _ in range(5):
            await asyncio.sleep(0)
        ud.transcript.append({"role": "assistant", "text": "next", "question_id": "q1"})
        flusher.notify()
        for _ in range(5):
            await asyncio.sleep(0)
        await flusher.aclose()

    asyncio.run(run())
    # Each turn was persisted with the cursor at that moment, long before the
    # one-hour backstop interval.
    assert flushed == [(1, 1), (2, 1)]


# --- repository ---------------------------------------------------------------


def test_memory_repo_begin_resume_reopens_and_counts() -> None:
    deps = build_deps()
    sid, ctx = _prepped(deps)
    _end_mid_way(deps, sid, ctx)

    assert asyncio.run(deps.repo.begin_resume(sid)) == 1
    view = asyncio.run(deps.repo.get_session_view(sid))
    assert view is not None
    assert (view.status, view.resume_count, view.scorecard) == ("ready", 1, None)
    assert len(asyncio.run(deps.repo.load_transcript(sid))) == 3
    assert asyncio.run(deps.repo.load_transcript("sess_unknown")) == []


# --- API ----------------------------------------------------------------------


def test_resume_endpoint_opens_a_fresh_room_once() -> None:
    deps = build_deps()
    sid, ctx = _prepped(deps)
    _end_mid_way(deps, sid, ctx)
    client = TestClient(create_app())

    resp = client.post(f"/api/session/{sid}/resume")
    assert resp.status_code == 200
    assert resp.json() == {"session_id": sid, "room": f"{sid}-r1", "resume_count": 1}
    # A second click while that leg is open returns the same room.
    again = client.post(f"/api/session/{sid}/resume")
    assert again.json()["room"] == f"{sid}-r1"

    state = client.get(f"/api/session/{sid}/resume-state").json()
    assert state["context"]["cursor"] == 1
    assert [t["question_id"] for t in state["transcript"]] == ["q0", "q0", "q1"]

    # The resumed leg can checkpoint again (no longer a terminal status).
    assert client.post(
        f"/api/session/{sid}/live-result", json={"context": ctx.model_dump()}
    ).status_code == 200


def test_resume_endpoint_rejects_sessions_that_have_not_ended() -> None:
    deps = build_deps()
    sid, _ = _prepped(deps)  # status "ready", never resumed
    client = TestClient(create_app())
    assert client.post(f"/api/session/{sid}/resume").status_code == 409
    assert client.post("/api/session/sess_nope/resume").status_code == 404


def test_resume_endpoint_rejects_a_finished_plan() -> None:
    deps = build_deps()
    sid, ctx = _prepped(deps, n_questions=2)
    ctx.answers = [_answer("q0"), _answer("q1")]
    ctx.cursor = 2
    asyncio.run(deps.repo.save_context(sid, ctx))
    asyncio.run(deps.repo.update_status(sid, "complete"))
    resp = TestClient(create_app()).post(f"/api/session/{sid}/resume")
    assert resp.status_code == 409


def test_resume_endpoint_caps_resumes(monkeypatch: pytest.MonkeyPatch) -> None:
    deps = build_deps()
    sid, ctx = _prepped(deps)
    _end_mid_way(deps, sid, ctx)
    monkeypatch.setattr(deps.settings, "max_interview_resumes", 1)
    client = TestClient(create_app())
    assert client.post(f"/api/session/{sid}/resume").status_code == 200
    asyncio.run(deps.repo.update_status(sid, "complete"))
    assert client.post(f"/api/session/{sid}/resume").status_code == 409


# --- scoring dedupe -----------------------------------------------------------


def test_dedupe_keeps_last_substantive_answer_per_question() -> None:
    leg1_q0 = _answer("q0", "first leg answer " * 5)
    leg1_q1 = _answer("q1", "recovered partial answer " * 5)
    leg2_q1 = _answer("q1", "full answer after resume " * 5)
    blank_q1 = _answer("q1", "")
    only_blank = _answer("q2", "")

    out = resume.dedupe_answers([leg1_q0, leg1_q1, leg2_q1, blank_q1, only_blank])

    assert out == [leg1_q0, leg2_q1, only_blank]


def test_run_score_scores_both_legs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepinterview_agent import post

    deps = build_deps()
    sid, ctx = _prepped(deps)
    ctx.answers = [_answer("q0"), _answer("q1"), _answer("q1", "second leg " * 10), _answer("q2")]
    asyncio.run(deps.repo.save_context(sid, ctx))
    seen: list[list[str]] = []
    real_evaluate = post.evaluate

    async def spy(c, d):
        seen.append([a.question_id for a in c.answers])
        return await real_evaluate(c, d)

    monkeypatch.setattr(post, "evaluate", spy)
    asyncio.run(run_score(ScoreRequest(session_id=sid), deps))

    assert seen == [["q0", "q1", "q2"]]
