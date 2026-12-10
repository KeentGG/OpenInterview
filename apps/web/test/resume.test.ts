import { describe, expect, it } from "vitest";
import { canResume, liveRoomFor, resumeRoomName } from "../lib/resume";
import type { SessionView } from "../lib/session";

type Ctx = NonNullable<SessionView["context"]>;

/** Just the context fields resume reads: plan ids, answers, cursor. */
function ctx(cursor: number, answered: Record<string, string>): Ctx {
  return {
    cursor,
    plan: { questions: ["q0", "q1", "q2"].map((id) => ({ id })) },
    answers: Object.entries(answered).map(([question_id, transcript]) => ({
      question_id,
      transcript,
    })),
  } as unknown as Ctx;
}

describe("canResume", () => {
  it("offers resume for an ended interview with questions left", () => {
    for (const status of ["complete", "no_answers", "error"] as const) {
      expect(canResume({ status, context: ctx(1, { q0: "an answer" }) })).toBe(
        true,
      );
    }
  });

  it("skips past an answered current question, but re-offers a blank one", () => {
    expect(
      canResume({
        status: "complete",
        context: ctx(1, { q0: "a", q1: "b", q2: "c" }),
      }),
    ).toBe(false);
    expect(
      canResume({
        status: "complete",
        context: ctx(1, { q0: "a", q1: "b", q2: "   " }),
      }),
    ).toBe(true);
  });

  it("never offers resume for a live, prepping or rejected session", () => {
    for (const status of ["prep", "ready", "rejected"] as const) {
      expect(canResume({ status, context: ctx(0, {}) })).toBe(false);
    }
    expect(canResume({ status: "complete", context: null })).toBe(false);
  });
});

describe("liveRoomFor", () => {
  it("keeps a first leg in the session's own room", () => {
    expect(
      liveRoomFor({ session_id: "sess_a", status: "ready", resume_count: 0 }),
    ).toEqual({ room: "sess_a", resume: false });
  });

  it("sends an open resumed leg to a fresh room", () => {
    expect(
      liveRoomFor({ session_id: "sess_a", status: "ready", resume_count: 2 }),
    ).toEqual({ room: resumeRoomName("sess_a", 2), resume: true });
    expect(resumeRoomName("sess_a", 2)).toBe("sess_a-r2");
  });
});
