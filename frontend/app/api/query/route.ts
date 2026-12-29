import { NextRequest, NextResponse } from "next/server";
import { getFastApiUrl, isAllowedTenant, mintServerJwt } from "@/lib/serverAuth";

export async function POST(req: NextRequest) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON request body." }, { status: 400 });
  }

  const { tenant, question, top_k } = (body || {}) as Record<string, unknown>;
  if (!isAllowedTenant(tenant)) {
    return NextResponse.json({ detail: "Disallowed demo tenant." }, { status: 400 });
  }
  if (typeof question !== "string" || question.trim().length < 3) {
    return NextResponse.json(
      { detail: "Enter a question with at least 3 characters." },
      { status: 422 }
    );
  }

  const safeTopK =
    typeof top_k === "number" && Number.isInteger(top_k) && top_k >= 1 && top_k <= 20
      ? top_k
      : 5;

  try {
    const token = await mintServerJwt(tenant);
    const upstream = await fetch(`${getFastApiUrl()}/query`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ question: question.trim(), top_k: safeTopK }),
      cache: "no-store",
    });

    const text = await upstream.text();
    let parsed: unknown = { detail: text || "Upstream error" };
    try {
      parsed = JSON.parse(text);
    } catch {
      // keep fallback
    }
    return NextResponse.json(parsed, { status: upstream.status });
  } catch {
    return NextResponse.json(
      { detail: "FastAPI backend is unreachable on port 8000." },
      { status: 503 }
    );
  }
}
