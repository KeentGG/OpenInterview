"""Pure, livekit-free helpers for resuming an ended live interview.

A live interview can end before its plan is done (the session guard trips, the
call drops, the candidate hangs up). Its answers, transcript and plan cursor
survive in the session store, so a later leg can carry on in a FRESH LiveKit
room: LiveKit dispatches an agent once per room, so the resumed leg joins
``<session_id>-r<n>`` with explicit-dispatch metadata
``{"session_id": ..., "resume": true}``.

Everything here is deterministic and imports nothing from ``livekit`` so the
API, the worker and the scorer can share it and tests can drive it offline.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..shared_models import AnswerRecord, InterviewContext
    from .state import InterviewUserdata

# Statuses a live interview can end in. A resume is only offered from these:
# "prep"/"ready" sessions have not ended, "rejected" never had a plan.
ENDED_STATUSES = frozenset({"complete", "no_answers", "error"})

# How many recent transcript turns the resumed agent gets as chat history. The
# live prompt is kept lean (golden rule #2): enough for the model to know what
# was already said, not the whole call. 24 turns ≈ the last 12 exchanges.
RESUME_HISTORY_TURNS = 24

_RESUME_ROOM = re.compile(r"^(?P<sid>.+)-r(?P<n>\d+)$")


@dataclass(frozen=True)
class Dispatch:
    """Who this job is for: the real session id, and whether it is a resume."""

    session_id: str
    resume: bool = False


def resume_room_name(session_id: str, resume_count: int) -> str:
    """The fresh LiveKit room for the ``resume_count``-th resumed leg."""
    return f"{session_id}-r{resume_count}"


def _from_json(raw: str | None) -> Dispatch | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    sid = data.get("session_id")
    if not isinstance(sid, str) or not sid:
        return None
    return Dispatch(session_id=sid, resume=data.get("resume") is True)


def parse_dispatch(
    job_metadata: str | None, room_metadata: str | None, room_name: str
) -> Dispatch:
    """Resolve the session for a job. First hit wins:

    1. explicit-dispatch job metadata ``{"session_id", "resume"?}`` (what the
       web token's ``roomConfig.agents[0].metadata`` carries);
    2. room metadata JSON (legacy path);
    3. the room name — ``<sid>-r<n>`` is a resume room for ``<sid>``,
       anything else is the session id itself.
    """
    for raw in (job_metadata, room_metadata):
        found = _from_json(raw)
        if found is not None:
            return found
    m = _RESUME_ROOM.match(room_name)
    if m:
        return Dispatch(session_id=m.group("sid"), resume=True)
    return Dispatch(session_id=room_name)


def _substantive(a: AnswerRecord) -> bool:
    return bool((a.transcript or "").strip())


def answered_ids(answers: list[AnswerRecord]) -> set[str]:
    """Question ids that have at least one answer with real text."""
    return {a.question_id for a in answers if a.question_id and _substantive(a)}


def next_unanswered_index(ctx: InterviewContext) -> int:
    """Where a resumed leg starts: the first question at or after the saved
    cursor with no substantive answer. ``len(questions)`` means nothing is left.

    The saved cursor points at the question being asked when the call ended;
    if the candidate had already answered it (saved or recovered from the
    transcript at shutdown), the resume moves past it instead of asking again.
    Questions before the cursor that ``next_section`` skipped stay skipped.
    """
    questions = ctx.plan.questions
    done = answered_ids(ctx.answers)
    i = max(0, ctx.cursor)
    while i < len(questions) and questions[i].id in done:
        i += 1
    return i


def can_resume(ctx: InterviewContext | None) -> bool:
    """True when the plan still has an unanswered question to continue from."""
    return ctx is not None and next_unanswered_index(ctx) < len(ctx.plan.questions)


def restore(ud: InterviewUserdata, transcript: list[dict]) -> None:
    """Load a saved leg into fresh userdata: prior turns + cursor at the next
    unanswered question. New turns and answers then append to the same logs."""
    ud.transcript = [dict(t) for t in transcript]
    ud.ctx.cursor = next_unanswered_index(ud.ctx)
    ud.resumed = True


def history_turns(
    transcript: list[dict], limit: int = RESUME_HISTORY_TURNS
) -> list[tuple[str, str]]:
    """The last ``limit`` spoken turns as ``(role, text)`` for the chat context."""
    turns = [
        (t["role"], t["text"].strip())
        for t in transcript
        if t.get("role") in ("user", "assistant")
        and isinstance(t.get("text"), str)
        and t["text"].strip()
    ]
    return turns[-limit:] if limit > 0 else []


def dedupe_answers(answers: list[AnswerRecord]) -> list[AnswerRecord]:
    """One answer per question, so a two-leg interview scores as one.

    A question can collect several records across legs: a transcript-recovered
    answer from leg one plus a re-ask in leg two, or a trailing blank
    ``save_answer``. Keep the LAST substantive record per question (a blank one
    only if nothing better exists), in the order questions were first answered.
    """
    order: list[str] = []
    best: dict[str, AnswerRecord] = {}
    for a in answers:
        qid = a.question_id
        if qid not in best:
            order.append(qid)
            best[qid] = a
        elif _substantive(a) or not _substantive(best[qid]):
            best[qid] = a
    return [best[qid] for qid in order]
