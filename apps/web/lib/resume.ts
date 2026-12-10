import type { SessionView } from "@/lib/session";

/**
 * Resuming an ended live interview. Mirrors the agent's `live/resume.py`:
 * LiveKit dispatches the interviewer once per room, so each resumed leg joins
 * a fresh room `<sessionId>-r<n>` and the dispatch metadata carries the real
 * session id with `resume: true`.
 */

/** Statuses a live interview can end in (the agent only resumes these). */
const ENDED = new Set<SessionView["status"]>(["complete", "no_answers", "error"]);

/** The fresh LiveKit room for the n-th resumed leg. */
export function resumeRoomName(sessionId: string, resumeCount: number): string {
  return `${sessionId}-r${resumeCount}`;
}

/**
 * Whether to offer "Resume interview": the interview ended and its plan still
 * has a question at or after the saved cursor with no real answer. The agent
 * re-checks this (and its resume cap) on POST, so this only decides whether
 * the button shows.
 */
export function canResume(
  view: Pick<SessionView, "status" | "context">,
): boolean {
  if (!ENDED.has(view.status) || !view.context) return false;
  const { plan, answers, cursor } = view.context;
  const answered = new Set(
    answers
      .filter((a) => a.question_id && a.transcript.trim())
      .map((a) => a.question_id),
  );
  return plan.questions
    .slice(Math.max(0, cursor))
    .some((q) => !answered.has(q.id));
}

/**
 * Where the interview page puts the candidate: the session's own room for a
 * first leg, or the open resumed leg's room once the agent has reopened it.
 */
export function liveRoomFor(
  view: Pick<SessionView, "session_id" | "status" | "resume_count">,
): { room: string; resume: boolean } {
  if (view.status === "ready" && view.resume_count > 0) {
    return {
      room: resumeRoomName(view.session_id, view.resume_count),
      resume: true,
    };
  }
  return { room: view.session_id, resume: false };
}
