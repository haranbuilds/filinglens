"use client";

import React, { useCallback, useEffect, useState } from "react";
import AnswerPanel from "@/components/AnswerPanel";
import PageInspector from "@/components/PageInspector";
import TenantFilingsBar from "@/components/TenantFilingsBar";
import {
  Citation,
  DemoTenant,
  QueryResult,
  SAMPLE_QUESTIONS,
  TENANT_OPTIONS,
} from "@/lib/types";

type HealthState = "checking" | "ok" | "offline";

export default function FilingLensWorkbench() {
  const [tenant, setTenant] = useState<DemoTenant>("eval_tenant");
  const [health, setHealth] = useState<HealthState>("checking");
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<QueryResult | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [httpError, setHttpError] = useState<{ status: number; message: string } | null>(null);
  const [copied, setCopied] = useState(false);

  const [selectedDoc, setSelectedDoc] = useState<string | null>(null);
  const [selectedPage, setSelectedPage] = useState<number | null>(null);
  const [activeCitationIdx, setActiveCitationIdx] = useState<number | null>(null);
  const [selectedHighlight, setSelectedHighlight] = useState<string>("");

  const checkHealth = useCallback(async () => {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      setHealth(res.ok ? "ok" : "offline");
    } catch {
      setHealth("offline");
    }
  }, []);

  useEffect(() => {
    checkHealth();
    const timer = setInterval(checkHealth, 20000);
    return () => clearInterval(timer);
  }, [checkHealth]);

  const handleTenantChange = (nextTenant: DemoTenant) => {
    setTenant(nextTenant);
    setQuestion("");
    setResult(null);
    setLatencyMs(null);
    setHttpError(null);
    setSelectedDoc(null);
    setSelectedPage(null);
    setActiveCitationIdx(null);
    setSelectedHighlight("");
    setCopied(false);
  };

  const runQuery = async (qText?: string) => {
    const finalQ = (qText ?? question).trim();
    if (!finalQ || loading) return;
    if (qText !== undefined) setQuestion(qText);

    setLoading(true);
    setHttpError(null);
    setResult(null);
    setCopied(false);
    setSelectedDoc(null);
    setSelectedPage(null);
    setActiveCitationIdx(null);
    setSelectedHighlight("");

    const t0 = performance.now();
    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tenant, question: finalQ, top_k: 5 }),
      });
      setLatencyMs(Math.round(performance.now() - t0));

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (res.status === 503) setHealth("offline");
        const detail =
          typeof data.detail === "string"
            ? data.detail
            : `Request failed (HTTP ${res.status}).`;
        setHttpError({ status: res.status, message: detail });
        return;
      }

      setHealth("ok");
      const typed = data as QueryResult;
      setResult(typed);
      if (!typed.abstained && typed.citations?.length > 0) {
        setActiveCitationIdx(0);
        setSelectedDoc(typed.citations[0].doc_id);
        setSelectedPage(typed.citations[0].page);
        setSelectedHighlight(typed.citations[0].highlight || "");
      }
    } catch {
      setHealth("offline");
      setHttpError({ status: 503, message: "Cannot reach Next.js proxy or FastAPI backend." });
    } finally {
      setLoading(false);
    }
  };

  const handleSelectCitation = (c: Citation, idx: number) => {
    setActiveCitationIdx(idx);
    setSelectedDoc(c.doc_id);
    setSelectedPage(c.page);
    setSelectedHighlight(c.highlight || "");
  };

  const handleManualPageStep = (nextZeroBased: number) => {
    setSelectedPage(nextZeroBased);
    if (result?.citations) {
      const idx = result.citations.findIndex(
        (c) => c.doc_id === selectedDoc && c.page === nextZeroBased
      );
      setActiveCitationIdx(idx >= 0 ? idx : null);
    }
  };

  const copyTraceId = async () => {
    if (!result?.trace_id) return;
    await navigator.clipboard.writeText(result.trace_id);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="flex min-h-screen flex-col min-[900px]:h-screen min-[900px]:overflow-hidden">
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-[#E5E7EB] bg-white px-4">
        <div className="flex items-center gap-3">
          <h1 className="text-base font-semibold tracking-tight text-[#111827]">FilingLens</h1>
          <span className="hidden text-xs text-[#6B7280] sm:inline">SEC Filing Analyst Desk</span>
        </div>
        <div className="flex items-center gap-4">
          <label className="flex items-center gap-2 text-xs text-[#4B5563]">
            <span className="font-medium">Client workspace</span>
            <select
              value={tenant}
              onChange={(e) => handleTenantChange(e.target.value as DemoTenant)}
              className="font-mono-tabular rounded-[5px] border border-[#D1D5DB] bg-white px-2.5 py-1 text-xs text-[#111827] focus:border-[#166534] focus:outline-none"
            >
              {TENANT_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
          <div className="flex items-center gap-1.5 text-xs text-[#4B5563]">
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                health === "ok" ? "bg-[#166534]" : health === "offline" ? "bg-[#B91C1C]" : "bg-[#9CA3AF]"
              }`}
            />
            <span className="font-mono-tabular text-[11px]">
              {health === "ok" ? "API online" : health === "offline" ? "API offline" : "Checking"}
            </span>
          </div>
        </div>
      </header>

      <main className="flex flex-1 flex-col min-[900px]:flex-row min-[900px]:overflow-hidden">
        <div className="flex w-full flex-col border-b border-[#E5E7EB] bg-white p-5 min-[900px]:w-[45%] min-[900px]:overflow-y-auto min-[900px]:border-r min-[900px]:border-b-0">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              runQuery();
            }}
            className="space-y-3"
          >
            <label htmlFor="analyst-question" className="block text-xs font-medium text-[#374151]">
              Filing Question
            </label>
            <textarea
              id="analyst-question"
              rows={3}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  runQuery();
                }
              }}
              placeholder="Ask a question grounded in this tenant's SEC filings..."
              className="w-full resize-y rounded-[6px] border border-[#D1D5DB] bg-white p-3 text-sm text-[#111827] placeholder:text-[#9CA3AF] focus:border-[#166534] focus:outline-none"
            />
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-[#6B7280]">
                Press <kbd className="font-mono-tabular">Ctrl/Cmd + Enter</kbd> to ask
              </span>
              <button
                type="submit"
                disabled={loading || question.trim().length < 3}
                className="rounded-[5px] bg-[#166534] px-4 py-1.5 text-xs font-medium text-white hover:bg-[#14532D] disabled:cursor-not-allowed disabled:opacity-45"
              >
                {loading ? "Checking filings..." : "Ask FilingLens"}
              </button>
            </div>
          </form>

          <TenantFilingsBar
            tenant={tenant}
            selectedDoc={selectedDoc}
            onSelectDoc={(docId) => {
              setActiveCitationIdx(null);
              setSelectedHighlight("");
              setSelectedDoc(docId);
              setSelectedPage(0);
            }}
          />

          <div className="mt-4 border-t border-[#F3F4F6] pt-3">
            <p className="mb-2 text-[11px] text-[#6B7280]">
              <span className="font-medium text-[#374151]">Tenant portfolio:</span>{" "}
              {TENANT_OPTIONS.find((t) => t.id === tenant)?.portfolio}
            </p>
            <p className="mb-2 mt-3 text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
              Sample questions
            </p>
            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_QUESTIONS[tenant].map((sq) => (
                <button
                  key={sq.label}
                  type="button"
                  disabled={loading}
                  onClick={() => runQuery(sq.question)}
                  className="rounded-[5px] border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-1 text-left text-xs text-[#374151] hover:border-[#166534] hover:bg-white disabled:opacity-50"
                >
                  {sq.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-6 flex-1">
            <AnswerPanel
              loading={loading}
              httpError={httpError}
              result={result}
              latencyMs={latencyMs}
              activeCitationIdx={activeCitationIdx}
              copied={copied}
              onSelectCitation={handleSelectCitation}
              onCopyTrace={copyTraceId}
            />
          </div>
        </div>

        <div className="flex flex-1 flex-col min-[900px]:w-[55%]">
          <PageInspector
            tenant={tenant}
            docId={selectedDoc}
            pageZeroBased={selectedPage}
            isCitedPage={activeCitationIdx !== null}
            highlight={selectedHighlight}
            onNavigatePage={handleManualPageStep}
          />
        </div>
      </main>
    </div>
  );
}
