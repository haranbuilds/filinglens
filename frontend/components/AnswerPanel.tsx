"use client";

import React, { useEffect, useState } from "react";
import { Citation, QueryResult } from "@/lib/types";

interface AnswerPanelProps {
  loading: boolean;
  httpError: { status: number; message: string } | null;
  result: QueryResult | null;
  latencyMs: number | null;
  activeCitationIdx: number | null;
  copied: boolean;
  onSelectCitation: (c: Citation, idx: number) => void;
  onCopyTrace: () => void;
}

/* ---------- presentation of the backend answer string ---------- */

// A short figure such as "$2784.00 million", "5.30%" or "1.25x".
const VALUE = /^-?\$?-?\s?[\d,]+(\.\d+)?(\s?(%|x|times|days|million|billion))?$/i;

function splitAnswer(answer: string): { value: string | null; detail: string } {
  const match = answer.match(/^\s*([^()]{1,48}?)\s*\(([\s\S]+)\)\s*\.?\s*$/);
  if (match && VALUE.test(match[1])) return { value: match[1], detail: match[2] };
  if (VALUE.test(answer.trim())) return { value: answer.trim(), detail: "" };
  return { value: null, detail: answer };
}

// Adds thousands separators to money amounts. Percentages and ratios are left as sent.
function formatValue(value: string): string {
  const money = value.match(/^(-?\$-?)(\d+)(\.\d+)?(\s(?:million|billion))$/i);
  if (!money) return value;
  const [, sign, whole, decimals = "", unit] = money;
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return `${sign}${grouped}${decimals === ".00" ? "" : decimals}${unit}`;
}

const numberFormat = new Intl.NumberFormat("en-US", { maximumFractionDigits: 6 });

function humanize(name: string): string {
  const words = name.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

interface Working {
  operands: { name: string; value: number }[];
  formula: string;
  // Set only for plain add/subtract formulas whose terms match the headline figure.
  terms: { name: string; value: number }[] | null;
}

function parseWorking(detail: string, headline: string): Working | null {
  const match = detail.match(/^Computed from ([^;]+);\s*([\s\S]+)$/);
  if (!match) return null;
  const formula = match[1].trim();
  const operands = Array.from(
    match[2].matchAll(/([A-Za-z_]\w*)\s*=\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)/g),
    (m) => ({ name: m[1], value: Number(m[2].replace(/,/g, "")) }),
  );
  if (operands.length === 0) return null;

  let terms: Working["terms"] = null;
  if (/^[A-Za-z_]\w*(\s*[+-]\s*[A-Za-z_]\w*)+$/.test(formula)) {
    const byName = new Map(operands.map((o) => [o.name, o.value]));
    const signed = Array.from(formula.matchAll(/([+-])?\s*([A-Za-z_]\w*)/g), (m) => ({
      name: m[2],
      value: (m[1] === "-" ? -1 : 1) * (byName.get(m[2]) ?? NaN),
    }));
    const total = signed.reduce((sum, t) => sum + t.value, 0);
    const shown = Number(headline.replace(/[^\d.-]/g, ""));
    if (Math.abs(total - shown) < 0.5) terms = signed;
  }

  const names = new Set(operands.map((o) => o.name));
  const readable = formula
    .replace(/[A-Za-z_]\w*/g, (w) => (names.has(w) ? humanize(w) : w))
    .replace(/\s-\s/g, " − ")
    .replace(/\*/g, "×")
    .replace(/\//g, "÷");

  return { operands, formula: readable, terms };
}

/* The calculation, set the way a financial statement sets one:
   single rule above the total, double rule below it. */
function Statement({ working, unit }: { working: Working; unit: string | null }) {
  const rows = working.terms ?? working.operands;
  return (
    <figure className="mt-5 max-w-md">
      <table className="w-full border-collapse text-sm tabular-nums text-[#111827]">
        <caption className="mb-1.5 text-left text-xs text-[#6B7280]">
          {working.terms ? "Calculation" : "Inputs"}
          {working.terms && unit ? `, in ${unit}s of US dollars` : ""}
        </caption>
        <tbody>
          {rows.map((row, i) => (
            <tr key={`${row.name}-${i}`} className="border-t border-[#F3F4F6]">
              <th scope="row" className="py-1.5 pr-4 text-left font-normal">
                {humanize(row.name)}
              </th>
              <td className="font-mono-tabular py-1.5 text-right">
                {row.value < 0 ? "−" : ""}
                {numberFormat.format(Math.abs(row.value))}
              </td>
            </tr>
          ))}
        </tbody>
        {working.terms && (
          <tfoot>
            <tr>
              <th scope="row" className="py-1.5 pr-4 text-left font-semibold">
                Result
              </th>
              <td className="py-1.5 text-right">
                <span className="font-mono-tabular inline-block min-w-[6ch] border-b-[3px] border-t border-double border-b-[#111827] border-t-[#111827] pl-3 font-semibold">
                  {numberFormat.format(working.terms.reduce((s, t) => s + t.value, 0))}
                </span>
              </td>
            </tr>
          </tfoot>
        )}
      </table>
      {!working.terms && (
        <figcaption className="mt-2 text-sm text-[#4B5563]">{working.formula}</figcaption>
      )}
    </figure>
  );
}

/* The figure gets the same highlighter as the cited page, so answer and source read as a pair. */
function Highlighted({ children }: { children: React.ReactNode }) {
  const [drawn, setDrawn] = useState(false);
  useEffect(() => {
    const id = window.setTimeout(() => setDrawn(true), 60);
    return () => window.clearTimeout(id);
  }, []);
  return (
    <span
      className={`box-decoration-clone bg-[linear-gradient(transparent_60%,#FEF08A_60%,#FEF08A_92%,transparent_92%)] bg-no-repeat px-1 motion-safe:transition-[background-size] motion-safe:duration-700 ${
        drawn ? "bg-[length:100%_100%]" : "bg-[length:0%_100%]"
      }`}
    >
      {children}
    </span>
  );
}

function LoadingState() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = performance.now();
    const id = window.setInterval(() => setSeconds((performance.now() - start) / 1000), 100);
    return () => window.clearInterval(id);
  }, []);

  return (
    <div className="rounded-[6px] border border-[#E5E7EB] bg-white p-5">
      <div className="flex items-baseline justify-between gap-3 text-sm text-[#374151]">
        <p role="status">Searching the filings and checking figures</p>
        <span aria-hidden="true" className="font-mono-tabular text-xs tabular-nums text-[#6B7280]">
          {seconds.toFixed(1)} s
        </span>
      </div>
      <div aria-hidden="true" className="mt-4 space-y-2.5 motion-safe:animate-pulse">
        <div className="h-8 w-44 rounded-[3px] bg-[#E5E7EB]" />
        <div className="h-3 w-full max-w-md rounded-[3px] bg-[#F3F4F6]" />
        <div className="h-3 w-4/5 max-w-sm rounded-[3px] bg-[#F3F4F6]" />
      </div>
    </div>
  );
}

export default function AnswerPanel({
  loading,
  httpError,
  result,
  latencyMs,
  activeCitationIdx,
  copied,
  onSelectCitation,
  onCopyTrace,
}: AnswerPanelProps) {
  if (loading) return <LoadingState />;

  if (httpError) {
    const heading =
      httpError.status === 401
        ? "Sign-in failed (401)"
        : httpError.status === 422
          ? "The question was not accepted (422)"
          : httpError.status === 503
            ? "Backend offline"
            : `Request failed (${httpError.status})`;
    return (
      <div role="alert" className="rounded-[6px] border border-[#FCA5A5] bg-[#FEF2F2] p-4 text-[#991B1B]">
        <p className="text-sm font-semibold">{heading}</p>
        <p className="mt-1 text-sm">{httpError.message}</p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="rounded-[6px] border border-dashed border-[#D1D5DB] p-6">
        <p className="text-sm text-[#4B5563]">
          Ask a question or pick a sample. The answer appears here, with the filing pages it cites.
        </p>
      </div>
    );
  }

  const traceFooter = (
    <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-[#E5E7EB] pt-3 text-xs text-[#6B7280]">
      <div className="flex min-w-0 items-center gap-2">
        <span className="font-mono-tabular truncate">{result.trace_id}</span>
        <button
          type="button"
          onClick={onCopyTrace}
          className="rounded-[4px] border border-[#D1D5DB] bg-white px-2 py-0.5 text-[#374151] hover:border-[#166534] focus-visible:outline-2 focus-visible:outline-[#166534]"
        >
          {copied ? "Copied" : "Copy trace ID"}
        </button>
      </div>
      {latencyMs !== null && (
        <span className="font-mono-tabular tabular-nums">
          {latencyMs >= 1000 ? `${(latencyMs / 1000).toFixed(1)} s` : `${latencyMs} ms`}
        </span>
      )}
    </div>
  );

  if (result.abstained) {
    return (
      <div className="rounded-[6px] border border-[#D1D5DB] border-l-4 border-l-[#6B7280] bg-[#F9FAFB] p-5">
        <p className="text-base font-semibold text-[#111827]">Not answered: not enough evidence in these filings</p>
        <p className="mt-2 max-w-[65ch] text-sm leading-relaxed text-[#374151]">{result.answer}</p>
        {traceFooter}
      </div>
    );
  }

  const { value, detail } = splitAnswer(result.answer);
  const working = value ? parseWorking(detail, value) : null;
  const unit = value?.match(/(million|billion)$/i)?.[1].toLowerCase() ?? null;

  // One button per page, even when several chunks came from it.
  const pages = result.citations
    .map((cit, idx) => ({ cit, idx }))
    .filter(
      ({ cit }, i, all) => all.findIndex((p) => p.cit.doc_id === cit.doc_id && p.cit.page === cit.page) === i,
    );
  const active = activeCitationIdx !== null ? result.citations[activeCitationIdx] : undefined;

  return (
    <div className="overflow-hidden rounded-[8px] border border-[#D1D5DB] bg-white shadow-[0_14px_32px_-18px_rgba(20,83,45,0.45)]">
      <p className="bg-[#14532D] px-5 py-2.5 text-sm font-medium text-white">
        Answered from {pages.length} {pages.length === 1 ? "page" : "pages"}
      </p>

      <div className="p-5">
        {value ? (
          <p className="-ml-1 text-4xl font-semibold leading-tight tracking-tight tabular-nums text-[#111827] sm:text-5xl">
            <Highlighted key={result.trace_id}>{formatValue(value)}</Highlighted>
          </p>
        ) : (
          <p className="max-w-[65ch] text-base leading-relaxed text-[#111827]">{detail}</p>
        )}

        {working ? (
          <Statement working={working} unit={unit} />
        ) : (
          value &&
          detail && <p className="mt-3 max-w-[65ch] text-sm leading-relaxed text-[#4B5563]">{detail}</p>
        )}

        {pages.length > 0 && (
          <div className="mt-6">
            <p className="mb-2 text-xs text-[#6B7280]">Cited pages</p>
            <div className="flex flex-wrap gap-2">
              {pages.map(({ cit, idx }) => {
                const isActive = active?.doc_id === cit.doc_id && active?.page === cit.page;
                return (
                  <button
                    key={`${cit.chunk_id}-${idx}`}
                    type="button"
                    aria-pressed={isActive}
                    onClick={() => onSelectCitation(cit, idx)}
                    // The clipped corner makes each button read as a page.
                    className={`flex flex-col items-start py-2 pl-3 pr-5 text-left transition-colors [clip-path:polygon(0_0,calc(100%_-_12px)_0,100%_12px,100%_100%,0_100%)] focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-[#166534] ${
                      isActive ? "bg-[#FEF08A] text-[#111827]" : "bg-[#F3F4F6] text-[#374151] hover:bg-[#DCFCE7]"
                    }`}
                  >
                    <span className="text-base font-semibold tabular-nums">Page {cit.page + 1}</span>
                    <span className="font-mono-tabular text-[11px]">{cit.doc_id}</span>
                  </button>
                );
              })}
            </div>
          </div>
        )}
        {traceFooter}
      </div>
    </div>
  );
}
