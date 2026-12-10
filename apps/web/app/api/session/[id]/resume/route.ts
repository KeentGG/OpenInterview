import { NextResponse } from "next/server";
import { serverEnv } from "@/lib/env";

// Proxies a live agent write; never prerender.
export const dynamic = "force-dynamic";

/**
 * POST /api/session/[id]/resume — reopen an ended interview for another leg.
 *
 * Server-side proxy to the agent's internal `POST /api/session/{id}/resume`
 * (which needs the internal secret, kept server-only). The agent checks the
 * session has ended, still has unanswered questions and is under its resume
 * cap; on success the interview page joins the fresh room it returns. The
 * agent's status + `detail` pass through so the button can say why it failed.
 */
export async function POST(
  _request: Request,
  { params }: { params: Promise<{ id: string }> },
) {
  const { id } = await params;
  const secret = serverEnv.internalApiSecret;
  try {
    const upstream = await fetch(
      `${serverEnv.agentApiUrl}/api/session/${encodeURIComponent(id)}/resume`,
      {
        method: "POST",
        headers: {
          accept: "application/json",
          ...(secret ? { "x-internal-secret": secret } : {}),
        },
        cache: "no-store",
        signal: AbortSignal.timeout(15_000),
      },
    );
    const json = await upstream.json().catch(() => null);
    if (json === null) {
      return NextResponse.json(
        { detail: "The interview service returned an unreadable reply." },
        { status: 502 },
      );
    }
    return NextResponse.json(json, { status: upstream.status });
  } catch {
    return NextResponse.json(
      { detail: "The interview service is unreachable. Try again shortly." },
      { status: 503 },
    );
  }
}
