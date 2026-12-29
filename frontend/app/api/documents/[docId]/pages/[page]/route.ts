import { NextRequest, NextResponse } from "next/server";
import { getFastApiUrl, isAllowedTenant, mintServerJwt } from "@/lib/serverAuth";

export async function GET(
  req: NextRequest,
  context: { params: Promise<{ docId: string; page: string }> }
) {
  const tenant = req.nextUrl.searchParams.get("tenant");
  const hl = req.nextUrl.searchParams.get("hl") || "";
  if (!isAllowedTenant(tenant)) {
    return NextResponse.json({ detail: "Disallowed demo tenant." }, { status: 400 });
  }

  const { docId, page } = await context.params;
  const pageNum = Number(page);
  if (!/^[A-Za-z0-9][A-Za-z0-9_\-.]{1,120}$/.test(docId) || !Number.isInteger(pageNum) || pageNum < 0) {
    return NextResponse.json({ detail: "Invalid document or page." }, { status: 400 });
  }

  try {
    const token = await mintServerJwt(tenant);
    const upstream = await fetch(
      `${getFastApiUrl()}/documents/${encodeURIComponent(docId)}/pages/${pageNum}?hl=${encodeURIComponent(hl)}`,
      {
        headers: { Authorization: `Bearer ${token}` },
        cache: "no-store",
      }
    );

    if (!upstream.ok) {
      return NextResponse.json(
        { detail: "Page preview unavailable for this tenant or filing." },
        { status: upstream.status }
      );
    }

    const buf = await upstream.arrayBuffer();
    const totalPages = upstream.headers.get("x-total-pages") || "";
    return new NextResponse(buf, {
      status: 200,
      headers: {
        "Content-Type": "image/png",
        "X-Total-Pages": totalPages,
        "Cache-Control": "private, max-age=300",
      },
    });
  } catch {
    return NextResponse.json({ detail: "Backend offline." }, { status: 503 });
  }
}
