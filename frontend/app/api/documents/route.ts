import { NextRequest, NextResponse } from "next/server";
import { getFastApiUrl, isAllowedTenant, mintServerJwt } from "@/lib/serverAuth";

export async function GET(req: NextRequest) {
  const tenant = req.nextUrl.searchParams.get("tenant");
  if (!isAllowedTenant(tenant)) {
    return NextResponse.json({ detail: "Disallowed demo tenant." }, { status: 400 });
  }
  try {
    const token = await mintServerJwt(tenant);
    const upstream = await fetch(`${getFastApiUrl()}/documents`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    const data = await upstream.json().catch(() => []);
    return NextResponse.json(data, { status: upstream.status });
  } catch {
    return NextResponse.json({ detail: "Backend offline." }, { status: 503 });
  }
}
