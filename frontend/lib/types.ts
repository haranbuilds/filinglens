export type DemoTenant = "eval_tenant" | "sec_edgar_test_v2";

export interface Citation {
  doc_id: string;
  page: number; // 0-based from backend; always render as page + 1
  chunk_id: number;
  highlight?: string;
}

export interface QueryResult {
  answer: string;
  citations: Citation[];
  abstained: boolean;
  trace_id: string;
}

export interface SampleQuestion {
  label: string;
  question: string;
}

export const TENANT_OPTIONS: { id: DemoTenant; label: string; portfolio: string }[] = [
  {
    id: "eval_tenant",
    label: "Apex Capital Desk (32 Cos · FinanceBench)",
    portfolio: "Boeing, Costco, Walmart, Microsoft, Amazon, JPMorgan, J&J, Pfizer, PepsiCo, AMD, Best Buy, Nike +20 more",
  },
  {
    id: "sec_edgar_test_v2",
    label: "Meridian Equity Desk (15 Cos · SEC 10-K)",
    portfolio: "Apple, Alphabet, Meta, NVIDIA, Tesla, Visa, Mastercard, Home Depot, Disney, Cisco, Oracle, Intel, ExxonMobil, Chevron, P&G",
  },
];

// Real questions drawn from evals/dev_ids.json, evals/unanswerables.json, and test_v2
export const SAMPLE_QUESTIONS: Record<DemoTenant, SampleQuestion[]> = {
  eval_tenant: [
    {
      label: "Lookup · Costco Assets",
      question: "What was Costco's total assets at the end of FY2021 in USD millions?",
    },
    {
      label: "Calculation · Kraft Heinz FCF",
      question:
        "What is Kraft Heinz's FY2019 free cash flow (defined as cash flow from operations minus capital expenditures) in USD millions?",
    },
    {
      label: "Unanswerable · Boeing FY2025",
      question: "What was Boeing's total revenue in FY2025?",
    },
  ],
  sec_edgar_test_v2: [
    {
      label: "Lookup · Apple Net Sales",
      question: "What was Apple Inc.'s total net sales in FY2026?",
    },
    {
      label: "Calculation · NVIDIA Operating Margin",
      question:
        "What was NVIDIA Corporation's operating margin percentage in FY2026, rounded to two decimal places?",
    },
    {
      label: "Unanswerable · Apple FY2028",
      question: "What was Apple Inc.'s total net sales in FY2028?",
    },
  ],
};

export interface TenantDoc {
  doc_id: string;
  company: string;
  fiscal_year: number;
  doc_type: string;
}
