"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/button";

/**
 * "Resume interview": asks the agent to reopen this ended interview, then opens
 * the interview page, which joins the fresh room for the resumed leg. Disabled
 * while the request is in flight so a double click can't race (the agent is
 * also idempotent while a resumed leg is open).
 */
export function ResumeInterviewButton({
  sessionId,
  variant = "ink",
}: {
  sessionId: string;
  variant?: "ink" | "out";
}) {
  const router = useRouter();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function resume() {
    setPending(true);
    setError(null);
    try {
      const res = await fetch(
        `/api/session/${encodeURIComponent(sessionId)}/resume`,
        { method: "POST", cache: "no-store" },
      );
      if (!res.ok) {
        const body = (await res.json().catch(() => null)) as {
          detail?: unknown;
        } | null;
        setError(
          typeof body?.detail === "string"
            ? body.detail
            : "Couldn’t resume this interview. Try again.",
        );
        setPending(false);
        return;
      }
      router.push(`/interview/${encodeURIComponent(sessionId)}`);
    } catch {
      setError("Couldn’t reach the interview service. Try again.");
      setPending(false);
    }
  }

  return (
    <div className="flex shrink-0 flex-col items-start gap-1.5">
      <Button
        variant={variant}
        onClick={resume}
        disabled={pending}
        className="whitespace-nowrap"
      >
        {pending ? "Resuming…" : "Resume interview"}
      </Button>
      {error && (
        <p role="alert" className="text-[13px] text-muted">
          {error}
        </p>
      )}
    </div>
  );
}
