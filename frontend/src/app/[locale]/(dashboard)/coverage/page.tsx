"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { AlertTriangle, ArrowLeft, CheckCircle2, ExternalLink, RefreshCw } from "lucide-react";
import {
  fetchFilingCoverage,
  formatUsdCompact,
  type FilingCoverageRow,
} from "@/lib/finance-api";

export default function CoveragePage() {
  const [rows, setRows] = useState<FilingCoverageRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tickerFilter, setTickerFilter] = useState("ALL");
  const [formFilter, setFormFilter] = useState("ALL");

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchFilingCoverage();
      setRows(data.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load coverage.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const tickers = useMemo(
    () => Array.from(new Set(rows.map((r) => r.ticker))).sort(),
    [rows],
  );
  const forms = useMemo(
    () => Array.from(new Set(rows.map((r) => r.form))).sort(),
    [rows],
  );

  const filtered = useMemo(
    () =>
      rows.filter(
        (r) =>
          (tickerFilter === "ALL" || r.ticker === tickerFilter) &&
          (formFilter === "ALL" || r.form === formFilter),
      ),
    [rows, tickerFilter, formFilter],
  );

  const stats = useMemo(() => {
    const byForm = { "10-K": 0, "10-Q": 0, "8-K": 0 };
    let totalChunks = 0;
    let totalFacts = 0;
    let missingCount = 0;
    for (const r of filtered) {
      if (r.form === "10-K" || r.form === "10-Q" || r.form === "8-K") byForm[r.form] += 1;
      totalChunks += r.prose_chunk_count + r.table_chunk_count;
      totalFacts += r.xbrl_fact_count;
      missingCount += r.missing_items.length;
    }
    return { byForm, totalChunks, totalFacts, missingCount };
  }, [filtered]);

  return (
    <div className="mx-auto w-full max-w-7xl space-y-5 p-4 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link
            href="/chat"
            className="text-muted-foreground hover:text-foreground mb-1 inline-flex items-center gap-1 text-xs"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Research Chat
          </Link>
          <h1 className="text-xl font-semibold tracking-tight sm:text-2xl">
            SEC Filing Coverage
          </h1>
          <p className="text-muted-foreground text-sm">
            Verified indexed 10-K, 10-Q, and 8-K Exhibit 99.1 filings with XBRL headline figures and derived Q4 flow values.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          disabled={loading}
          className="border-border bg-background hover:bg-muted inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm font-medium disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {/* Summary cards */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="bg-card border-border rounded-xl border p-3">
          <p className="text-muted-foreground text-xs">Filings shown</p>
          <p className="mt-1 text-2xl font-semibold tabular-nums">{filtered.length}</p>
          <p className="text-muted-foreground text-[11px]">
            {stats.byForm["10-K"]} 10-K · {stats.byForm["10-Q"]} 10-Q · {stats.byForm["8-K"]} 8-K
          </p>
        </div>
        <div className="bg-card border-border rounded-xl border p-3">
          <p className="text-muted-foreground text-xs">Embedded chunks</p>
          <p className="mt-1 text-2xl font-semibold tabular-nums">
            {stats.totalChunks.toLocaleString()}
          </p>
          <p className="text-muted-foreground text-[11px]">all-MiniLM-L6-v2 (≤256 wp)</p>
        </div>
        <div className="bg-card border-border rounded-xl border p-3">
          <p className="text-muted-foreground text-xs">XBRL facts</p>
          <p className="mt-1 text-2xl font-semibold tabular-nums">
            {stats.totalFacts.toLocaleString()}
          </p>
          <p className="text-muted-foreground text-[11px]">Q4 EPS never derived</p>
        </div>
        <div className="bg-card border-border rounded-xl border p-3">
          <p className="text-muted-foreground text-xs">Missing items</p>
          <p className="mt-1 text-2xl font-semibold tabular-nums">{stats.missingCount}</p>
          <p className="text-muted-foreground text-[11px]">
            {stats.missingCount === 0 ? "All checks green" : "Review flagged rows"}
          </p>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-2">
        <select
          aria-label="Filter by ticker"
          value={tickerFilter}
          onChange={(e) => setTickerFilter(e.target.value)}
          className="border-border bg-background rounded-lg border px-3 py-1.5 text-sm"
        >
          <option value="ALL">All companies ({tickers.length})</option>
          {tickers.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>
        <select
          aria-label="Filter by form"
          value={formFilter}
          onChange={(e) => setFormFilter(e.target.value)}
          className="border-border bg-background rounded-lg border px-3 py-1.5 text-sm"
        >
          <option value="ALL">All forms</option>
          {forms.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </select>
      </div>

      {/* States */}
      {loading && (
        <div className="bg-card border-border rounded-xl border p-8 text-center text-sm">
          Loading indexed filings...
        </div>
      )}
      {!loading && error && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-700 dark:text-red-300">
          Could not load filing coverage: {error}
        </div>
      )}
      {!loading && !error && filtered.length === 0 && (
        <div className="bg-card border-border text-muted-foreground rounded-xl border p-8 text-center text-sm">
          No filings match your selected filters.
        </div>
      )}

      {/* Responsive table */}
      {!loading && !error && filtered.length > 0 && (
        <div className="bg-card border-border overflow-x-auto rounded-xl border">
          <table className="w-full min-w-[920px] text-left text-xs">
            <thead className="bg-muted/50 border-border border-b text-[11px] uppercase tracking-wider">
              <tr>
                <th className="px-3 py-2.5">Company</th>
                <th className="px-3 py-2.5">Form</th>
                <th className="px-3 py-2.5">Fiscal Period</th>
                <th className="px-3 py-2.5">Period End</th>
                <th className="px-3 py-2.5">Filed</th>
                <th className="px-3 py-2.5 text-right">Tables</th>
                <th className="px-3 py-2.5 text-right">Chunks (P/T)</th>
                <th className="px-3 py-2.5 text-right">Revenue</th>
                <th className="px-3 py-2.5 text-right">Net Income</th>
                <th className="px-3 py-2.5 text-right">Derived Q4</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5">SEC</th>
              </tr>
            </thead>
            <tbody className="divide-border divide-y">
              {filtered.map((r) => (
                <tr key={r.accession_number} className="hover:bg-muted/30">
                  <td className="px-3 py-2 font-semibold">{r.ticker}</td>
                  <td className="px-3 py-2 font-mono">{r.form}</td>
                  <td className="px-3 py-2">{r.fiscal_period}</td>
                  <td className="px-3 py-2 font-mono">{r.period_end}</td>
                  <td className="px-3 py-2 font-mono">{r.filing_date}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{r.table_count}</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">
                    {r.prose_chunk_count}/{r.table_chunk_count}
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">
                    {formatUsdCompact(r.revenue_usd)}
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">
                    {formatUsdCompact(r.net_income_usd)}
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">
                    {r.derived_q4_revenue_usd ? (
                      <span className="rounded bg-blue-500/10 px-1.5 py-0.5 text-[10px] text-blue-700 dark:text-blue-300">
                        {formatUsdCompact(r.derived_q4_revenue_usd)} derived
                      </span>
                    ) : (
                      "—"
                    )}
                  </td>
                  <td className="px-3 py-2">
                    {r.status === "indexed" && r.missing_items.length === 0 ? (
                      <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        indexed
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-300">
                        <AlertTriangle className="h-3.5 w-3.5" />
                        {r.status}
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2">
                    <a
                      href={r.source_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-primary inline-flex items-center gap-1 hover:underline"
                    >
                      Filing
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
