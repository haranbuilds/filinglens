"use client";

import React, { useEffect, useState } from "react";
import { DemoTenant } from "@/lib/types";

interface PageInspectorProps {
  tenant: DemoTenant;
  docId: string | null;
  pageZeroBased: number | null;
  isCitedPage: boolean;
  highlight?: string;
  onNavigatePage: (nextZeroBased: number) => void;
}

type ZoomLevel = "fit" | "100" | "125";

interface LoadedPage {
  key: string;
  docKey: string;
  pageNumber: number;
  url: string;
  total: number | null;
}

export default function PageInspector({
  tenant,
  docId,
  pageZeroBased,
  isCitedPage,
  highlight = "",
  onNavigatePage,
}: PageInspectorProps) {
  const [loaded, setLoaded] = useState<LoadedPage | null>(null);
  const [failure, setFailure] = useState<{ key: string; message: string } | null>(null);
  const [zoom, setZoom] = useState<ZoomLevel>("fit");

  const hasPage = docId !== null && pageZeroBased !== null && pageZeroBased >= 0;
  const docKey = `${tenant}/${docId}`;
  // The highlight changes the rendered image, so it is part of what identifies it.
  const hl = isCitedPage ? highlight : "";
  const key = hasPage ? `${docKey}/${pageZeroBased}?${hl}` : null;

  // While the next page of the same filing loads, the previous one stays on screen.
  const shown = hasPage && loaded?.docKey === docKey ? loaded : null;
  const errorMsg = failure && failure.key === key ? failure.message : null;
  const loading = key !== null && loaded?.key !== key && !errorMsg;
  const totalPages = shown?.total ?? null;

  useEffect(() => {
    if (!docId || pageZeroBased === null || pageZeroBased < 0) return;
    const docKey = `${tenant}/${docId}`;
    const key = `${docKey}/${pageZeroBased}?${hl}`;
    const controller = new AbortController();
    setFailure(null);

    const hlParam = hl ? `&hl=${encodeURIComponent(hl)}` : "";
    const url = `/api/documents/${encodeURIComponent(docId)}/pages/${pageZeroBased}?tenant=${encodeURIComponent(tenant)}${hlParam}`;

    fetch(url, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error(body.detail || `Page preview unavailable (HTTP ${res.status}).`);
        }
        const total = parseInt(res.headers.get("x-total-pages") ?? "", 10);
        const blob = await res.blob();
        if (controller.signal.aborted) return;
        setLoaded({
          key,
          docKey,
          pageNumber: pageZeroBased + 1,
          url: URL.createObjectURL(blob),
          total: total > 0 ? total : null,
        });
      })
      .catch((err: Error) => {
        if (controller.signal.aborted) return;
        setFailure({ key, message: err.message || "Page preview unavailable." });
      });

    return () => controller.abort();
  }, [tenant, docId, pageZeroBased, hl]);

  // Free each image once it has been replaced or the viewer closes.
  useEffect(() => {
    if (!loaded) return;
    return () => URL.revokeObjectURL(loaded.url);
  }, [loaded]);

  const canPrev = hasPage && pageZeroBased > 0;
  const canNext = hasPage && (totalPages === null || pageZeroBased + 1 < totalPages);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (pageZeroBased === null) return;
    if ((e.key === "[" || e.key === "ArrowLeft") && canPrev) {
      e.preventDefault();
      onNavigatePage(pageZeroBased - 1);
    } else if ((e.key === "]" || e.key === "ArrowRight") && canNext) {
      e.preventDefault();
      onNavigatePage(pageZeroBased + 1);
    }
  };

  const widthClass =
    zoom === "fit" ? "w-full max-w-[820px]" : zoom === "100" ? "w-[780px] max-w-none" : "w-[975px] max-w-none";

  const navButton =
    "rounded-[5px] border border-[#D1D5DB] bg-white px-2.5 py-1 text-xs font-medium text-[#111827] hover:bg-[#F9FAFB] focus-visible:outline-2 focus-visible:outline-[#166534] disabled:cursor-not-allowed disabled:opacity-40";

  return (
    <section
      tabIndex={0}
      onKeyDown={handleKeyDown}
      aria-label="Cited SEC filing page viewer"
      className="flex h-full min-w-0 flex-col bg-[#2F3D37] outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#CA8A04]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E7EB] bg-white px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          {hasPage ? (
            <>
              <span className="font-mono-tabular truncate text-xs font-medium text-[#111827]">{docId}</span>
              <span
                className={`font-mono-tabular whitespace-nowrap rounded-[4px] border px-2 py-0.5 text-xs font-medium ${
                  isCitedPage
                    ? "border-[#CA8A04] bg-[#FEF08A] text-[#111827]"
                    : "border-[#D1D5DB] bg-[#F9FAFB] text-[#374151]"
                }`}
              >
                Page {pageZeroBased + 1}
                {totalPages ? ` of ${totalPages}` : ""}
              </span>
              {isCitedPage && <span className="whitespace-nowrap text-xs text-[#6B7280]">Cited</span>}
            </>
          ) : (
            <span className="text-xs text-[#6B7280]">No filing page selected</span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div role="group" aria-label="Zoom" className="flex rounded-[5px] border border-[#D1D5DB] bg-white p-0.5 text-xs">
            {(["fit", "100", "125"] as ZoomLevel[]).map((z) => (
              <button
                key={z}
                type="button"
                disabled={!hasPage}
                aria-pressed={zoom === z}
                onClick={() => setZoom(z)}
                className={`font-mono-tabular rounded-[3px] px-2 py-0.5 transition-colors focus-visible:outline-2 focus-visible:outline-[#166534] disabled:opacity-40 ${
                  zoom === z ? "bg-[#166534] font-medium text-white" : "text-[#374151] hover:bg-[#F3F4F6]"
                }`}
              >
                {z === "fit" ? "Fit" : `${z}%`}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!canPrev || loading}
              onClick={() => pageZeroBased !== null && onNavigatePage(pageZeroBased - 1)}
              aria-label="Previous page"
              className={navButton}
            >
              Prev
            </button>
            <button
              type="button"
              disabled={!canNext || loading}
              onClick={() => pageZeroBased !== null && onNavigatePage(pageZeroBased + 1)}
              aria-label="Next page"
              className={navButton}
            >
              Next
            </button>
          </div>
        </div>
      </div>

      <div className="relative flex-1 overflow-auto p-4 sm:p-6">
        {loading && shown && (
          <p role="status" className="sticky top-0 z-10 mx-auto mb-2 w-fit rounded-[4px] bg-[#111827] px-2.5 py-1 text-xs text-white">
            Loading page {pageZeroBased! + 1}
          </p>
        )}
        {!hasPage ? (
          <div className="flex h-full min-h-[320px] items-center justify-center p-8 text-center">
            <p className="max-w-xs text-sm text-white/75">
              The filing page behind each answer opens here.
            </p>
          </div>
        ) : errorMsg ? (
          <div className="flex h-full min-h-[320px] flex-col items-center justify-center rounded-[6px] border border-dashed border-[#9CA3AF] bg-white p-8 text-center">
            <p className="text-sm font-medium text-[#111827]">Page preview unavailable</p>
            <p className="mt-1 max-w-md text-xs text-[#4B5563]">{errorMsg}</p>
            <p className="font-mono-tabular mt-3 text-xs text-[#6B7280]">
              {docId}, page {pageZeroBased + 1}
            </p>
          </div>
        ) : shown ? (
          // "safe" keeps the left edge reachable when a zoomed page is wider than the panel.
          <div className="flex [justify-content:safe_center]">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={shown.url}
              alt={`${docId} page ${shown.pageNumber}`}
              className={`${widthClass} self-start rounded-[2px] bg-white shadow-[0_18px_50px_-12px_rgba(0,0,0,0.6)] transition-opacity ${
                loading ? "opacity-50" : ""
              }`}
            />
          </div>
        ) : (
          <div className="flex h-full min-h-[320px] items-center justify-center p-8">
            <p role="status" className="text-sm text-white/75">
              Loading page {pageZeroBased + 1}
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
