/** Typed client for authenticated Next.js finance proxy routes. */

export interface FilingCoverageRow {
  ticker: string;
  company_name: string;
  cik: string;
  fiscal_year_end: string | null;
  form: string;
  fiscal_period: string;
  period_start: string | null;
  period_end: string;
  filing_date: string;
  accession_number: string;
  source_url: string;
  table_count: number;
  prose_chunk_count: number;
  table_chunk_count: number;
  xbrl_fact_count: number;
  revenue_usd: string | null;
  revenue_concept: string | null;
  net_income_usd: string | null;
  net_income_concept: string | null;
  derived_q4_revenue_usd: string | null;
  derived_q4_net_income_usd: string | null;
  is_derived: boolean;
  status: string;
  missing_items: string[];
}

export interface FilingCoverageResponse {
  items: FilingCoverageRow[];
  total: number;
}

export interface FinanceCitation {
  id: number;
  chunk_key: string;
  chunk_type: string;
  ticker: string;
  company_name: string;
  form: string;
  accession_number: string;
  fiscal_period: string;
  period_end: string | null;
  filing_date: string | null;
  section: string;
  page_or_anchor: string | null;
  source_url: string;
  unverified_ocr: boolean;
  rrf_score: number | null;
  rerank_score: number | null;
  retrieval_sources: string[];
  excerpt: string;
}

export interface FinanceVerification {
  status: "verified" | "warning" | "refused";
  refused: boolean;
  threshold: number;
  faithfulness_score: number;
  numeric?: {
    total_claims: number;
    verified_count: number;
    issue_count: number;
    numeric_score: number;
    issues: Array<{ claim: string; reason: string; detail: string }>;
  };
  attribution?: {
    valid_citation_count: number;
    invalid_citation_ids: number[];
    invalid_urls: string[];
    attribution_score: number;
  };
  llm_judge?: {
    ran: boolean;
    score: number | null;
    unsupported_claims: string[];
    error: string | null;
    latency_ms: number;
  };
}

export interface FinanceChartData {
  chart_type: "bar" | "line";
  title: string;
  unit: string;
  x_key: string;
  series: Array<{ key: string; label: string }>;
  data: Array<Record<string, string | number>>;
}

export async function fetchFilingCoverage(ticker?: string): Promise<FilingCoverageResponse> {
  const qs = ticker ? `?ticker=${encodeURIComponent(ticker)}` : "";
  const res = await fetch(`/api/finance/coverage${qs}`, { cache: "no-store" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `HTTP ${res.status}`);
  }
  return (await res.json()) as FilingCoverageResponse;
}

export function formatUsdCompact(raw: string | null | undefined): string {
  if (!raw) return "—";
  const num = Number(raw);
  if (Number.isNaN(num)) return "—";
  const sign = num < 0 ? "-" : "";
  const abs = Math.abs(num);
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(1)}M`;
  return `${sign}$${abs.toLocaleString()}`;
}

export interface ExampleQuestion {
  label: string;
  prompt: string;
}

/** Generate example questions strictly from indexed 10-Q/10-K filings (never guessed periods). */
export function buildExampleQuestions(
  rows: FilingCoverageRow[],
  selectedTicker: string,
): ExampleQuestion[] {
  const indexed = rows.filter((r) => r.status === "indexed" && (r.form === "10-Q" || r.form === "10-K"));
  if (!indexed.length) return [];

  if (selectedTicker !== "ALL") {
    const companyRows = indexed
      .filter((r) => r.ticker === selectedTicker)
      .sort((a, b) => a.period_end.localeCompare(b.period_end));
    const latestQ = [...companyRows].reverse().find((r) => r.form === "10-Q");
    const latestK = [...companyRows].reverse().find((r) => r.form === "10-K");
    const name = companyRows[0]?.company_name.split(" ")[0] || selectedTicker;
    const out: ExampleQuestion[] = [];
    if (latestQ) {
      out.push({
        label: `${latestQ.fiscal_period} lookup`,
        prompt: `What was ${name}'s revenue and net income in ${latestQ.fiscal_period}?`,
      });
    }
    if (latestK?.derived_q4_revenue_usd) {
      out.push({
        label: `${latestK.fiscal_period} Q4 (derived)`,
        prompt: `What was ${name}'s ${latestK.fiscal_period} Q4 revenue and net income?`,
      });
    }
    if (latestK) {
      out.push({
        label: `${latestK.fiscal_period} risks`,
        prompt: `What are ${name}'s key risk factors in its ${latestK.fiscal_period} 10-K?`,
      });
    }
    if (companyRows.length >= 4) {
      out.push({
        label: "Last 4 quarters trend",
        prompt: `Show ${name}'s revenue trend over the last 4 quarters`,
      });
    }
    return out;
  }

  const tickers = Array.from(new Set(indexed.map((r) => r.ticker))).sort();
  const out: ExampleQuestion[] = [];
  const aaplQ = indexed.find((r) => r.ticker === "AAPL" && r.form === "10-Q" && r.fiscal_period === "FY2023 Q3");
  if (aaplQ) {
    out.push({
      label: "AAPL FY2023 Q3",
      prompt: "What was Apple's revenue and net income in FY2023 Q3?",
    });
  }
  const msftQ = indexed.find((r) => r.ticker === "MSFT" && r.form === "10-Q" && r.fiscal_period === "FY2023 Q1");
  if (msftQ) {
    out.push({
      label: "MSFT fiscal period",
      prompt: "What was Microsoft's revenue and net income in FY2023 Q1?",
    });
  }
  if (tickers.includes("AAPL") && tickers.includes("GOOGL")) {
    out.push({
      label: "Compare AAPL vs GOOGL",
      prompt: "Compare Apple and Google revenue and net income in FY2023",
    });
  }
  const metaK = indexed.find((r) => r.ticker === "META" && r.form === "10-K" && r.derived_q4_revenue_usd);
  if (metaK) {
    out.push({
      label: "META derived Q4",
      prompt: `What was Meta's ${metaK.fiscal_period} Q4 revenue and net income?`,
    });
  }
  return out;
}
