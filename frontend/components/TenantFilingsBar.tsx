"use client";

import React, { useEffect, useState } from "react";
import { DemoTenant, TenantDoc } from "@/lib/types";

interface Props {
  tenant: DemoTenant;
  selectedDoc: string | null;
  onSelectDoc: (docId: string) => void;
}

interface Loaded {
  tenant: DemoTenant;
  docs: TenantDoc[];
  failed: boolean;
}

// "KRAFTHEINZ_2019_10K" reads as "2019 10K" next to its company name.
function filingLabel(doc: TenantDoc): string {
  const parts = doc.doc_id.split("_");
  const yearAt = parts.findIndex((p) => /^(19|20)\d{2}/.test(p));
  return yearAt >= 0 ? parts.slice(yearAt).join(" ") : `${doc.fiscal_year} ${doc.doc_type}`;
}

const squash = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");

export default function TenantFilingsBar({ tenant, selectedDoc, onSelectDoc }: Props) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoaded(null);
    setQuery("");
    fetch(`/api/documents?tenant=${encodeURIComponent(tenant)}`, { cache: "no-store", signal: controller.signal })
      .then(async (res) => {
        const data: unknown = res.ok ? await res.json() : null;
        if (!Array.isArray(data)) throw new Error("Filing list unavailable");
        if (!controller.signal.aborted) setLoaded({ tenant, docs: data as TenantDoc[], failed: false });
      })
      .catch(() => {
        if (!controller.signal.aborted) setLoaded({ tenant, docs: [], failed: true });
      });
    return () => controller.abort();
  }, [tenant, attempt]);

  // Never show one tenant's filings under another tenant's name, even for one frame.
  const current = loaded?.tenant === tenant ? loaded : null;
  const docs = current?.docs ?? [];

  const byCompany = new Map<string, TenantDoc[]>();
  for (const doc of docs) byCompany.set(doc.company, [...(byCompany.get(doc.company) ?? []), doc]);
  const companies = Array.from(byCompany).sort(([a], [b]) => a.localeCompare(b));
  const needle = squash(query);
  const matches = companies.filter(
    ([name, list]) => squash(name).includes(needle) || list.some((d) => squash(d.doc_id).includes(needle)),
  );

  const preview = companies.slice(0, 3).map(([name]) => name).join(", ");
  const more = companies.length - 3;

  let summary: string;
  if (!current) summary = "Loading filings";
  else if (current.failed) summary = "Could not load the filing list. Check that the API is running.";
  else if (docs.length === 0) summary = "No filings in this tenant yet.";
  else summary = `${preview}${more > 0 ? ` and ${more} more` : ""}`;

  return (
    <div className="mt-4 rounded-[8px] border border-[#D1D5DB] bg-white">
      <div className="flex items-center justify-between gap-3 px-3.5 py-2.5">
        <div className="min-w-0">
          <p className="text-sm font-semibold text-[#111827]">
            {docs.length > 0
              ? `${docs.length} ${docs.length === 1 ? "filing" : "filings"} you can ask about`
              : "Filings"}
          </p>
          <p role="status" className="truncate text-xs text-[#6B7280]">
            {summary}
          </p>
        </div>
        {current?.failed ? (
          <button
            type="button"
            onClick={() => setAttempt((n) => n + 1)}
            className="shrink-0 rounded-[5px] border border-[#D1D5DB] px-3 py-1 text-xs font-medium text-[#166534] hover:border-[#166534]"
          >
            Try again
          </button>
        ) : (
          docs.length > 0 && (
            <button
              type="button"
              aria-expanded={open}
              onClick={() => setOpen((v) => !v)}
              className="shrink-0 rounded-[5px] border border-[#D1D5DB] px-3 py-1 text-xs font-medium text-[#166534] hover:border-[#166534] focus-visible:outline-2 focus-visible:outline-[#166534]"
            >
              {open ? "Close" : "Browse"}
            </button>
          )
        )}
      </div>

      {open && docs.length > 0 && (
        <div className="border-t border-[#E5E7EB] px-3.5 pb-3 pt-2.5">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Find a company"
            aria-label="Find a company"
            className="w-full rounded-[5px] border border-[#D1D5DB] px-2.5 py-1.5 text-sm text-[#111827] focus:border-[#166534] focus:outline-none"
          />
          <ul className="mt-2 max-h-52 divide-y divide-[#F3F4F6] overflow-y-auto">
            {matches.map(([name, list]) => (
              <li key={name} className="flex items-start justify-between gap-3 py-1.5">
                <span className="py-0.5 text-sm text-[#111827]">{name}</span>
                <span className="flex flex-wrap justify-end gap-1">
                  {list
                    .slice()
                    .sort((a, b) => a.doc_id.localeCompare(b.doc_id))
                    .map((doc) => (
                      <button
                        key={doc.doc_id}
                        type="button"
                        aria-pressed={selectedDoc === doc.doc_id}
                        title={`Preview page 1 of ${doc.doc_id}`}
                        onClick={() => onSelectDoc(doc.doc_id)}
                        className={`font-mono-tabular rounded-[4px] px-2 py-0.5 text-xs focus-visible:outline-2 focus-visible:outline-[#166534] ${
                          selectedDoc === doc.doc_id
                            ? "bg-[#FEF08A] font-medium text-[#111827]"
                            : "bg-[#F3F4F6] text-[#374151] hover:bg-[#DCFCE7]"
                        }`}
                      >
                        {filingLabel(doc)}
                      </button>
                    ))}
                </span>
              </li>
            ))}
          </ul>
          {matches.length === 0 && <p className="py-2 text-xs text-[#6B7280]">No company matches that name.</p>}
          <p className="mt-2 text-xs text-[#6B7280]">Only this tenant&apos;s filings, scoped by row-level security.</p>
        </div>
      )}
    </div>
  );
}
