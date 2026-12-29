import { NextResponse } from "next/server";
import { getFastApiUrl } from "@/lib/serverAuth";

export async function GET() {
  try {
    const res = await fetch(`${getFastApiUrl()}/health`, { cache: "no-store" });
    if (!res.ok) return NextResponse.json({ status: "offline" }, { status: 503 });
    const data = await res.json();
    return NextResponse.json({ status: data.status === "ok" ? "ok" : "degraded" });
  } catch {
    return NextResponse.json({ status: "offline" }, { status: 503 });
  }
}
