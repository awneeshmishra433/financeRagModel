"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { Building2, CalendarRange, Database, Upload } from "lucide-react";
import {
  buildExampleQuestions,
  fetchFilingCoverage,
  type FilingCoverageRow,
} from "@/lib/finance-api";
import { useFinanceChatStore } from "@/stores/finance-chat-store";

export function ResearchControlsBar({
  onPickPrompt,
  onOpenUpload,
}: {
  onPickPrompt: (prompt: string) => void;
  onOpenUpload: () => void;
}) {
  const { selectedTicker, dateFrom, dateTo, setSelectedTicker, setDateRange } =
    useFinanceChatStore();
  const [rows, setRows] = useState<FilingCoverageRow[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchFilingCoverage()
      .then((res) => {
        if (!active) return;
        setRows(res.items);
        setLoadError(null);
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Could not load coverage");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const tickers = useMemo(() => {
    const uniq = Array.from(new Set(rows.map((r) => r.ticker))).sort();
    return uniq;
  }, [rows]);

  const examples = useMemo(
    () => buildExampleQuestions(rows, selectedTicker),
    [rows, selectedTicker],
  );

  return (
    <div className="border-border bg-muted/20 border-b px-3 py-2 sm:px-4">
      <div className="flex flex-wrap items-center gap-2">
        {/* Company selector */}
        <label className="bg-background border-border inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-xs">
          <Building2 className="text-muted-foreground h-3.5 w-3.5 shrink-0" />
          <span className="sr-only">Company</span>
          <select
            aria-label="Company selector"
            value={selectedTicker}
            onChange={(e) => setSelectedTicker(e.target.value)}
            className="bg-transparent font-medium outline-none"
          >
            <option value="ALL">All companies</option>
            {tickers.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>

        {/* Date range picker */}
        <div className="bg-background border-border inline-flex flex-wrap items-center gap-1.5 rounded-lg border px-2 py-1 text-xs">
          <CalendarRange className="text-muted-foreground h-3.5 w-3.5 shrink-0" />
          <input
            type="date"
            aria-label="Start date"
            value={dateFrom}
            onChange={(e) => setDateRange(e.target.value, dateTo)}
            className="w-[7.2rem] bg-transparent outline-none"
          />
          <span className="text-muted-foreground">to</span>
          <input
            type="date"
            aria-label="End date"
            value={dateTo}
            onChange={(e) => setDateRange(dateFrom, e.target.value)}
            className="w-[7.2rem] bg-transparent outline-none"
          />
        </div>

        <div className="ml-auto flex items-center gap-2">
          <button
            type="button"
            onClick={onOpenUpload}
            className="bg-background border-border hover:bg-muted inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium"
          >
            <Upload className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Upload PDF</span>
          </button>
          <Link
            href="/coverage"
            className="bg-background border-border hover:bg-muted inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium"
          >
            <Database className="h-3.5 w-3.5" />
            <span>Coverage{rows.length > 0 ? ` (${rows.length})` : ""}</span>
          </Link>
        </div>
      </div>

      {/* Example questions strictly from indexed periods */}
      {loading && (
        <p className="text-muted-foreground mt-2 text-[11px]">Loading indexed filing periods...</p>
      )}
      {!loading && loadError && (
        <p className="mt-2 text-[11px] text-amber-700 dark:text-amber-300">
          Coverage unavailable ({loadError}).
        </p>
      )}
      {!loading && !loadError && examples.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          <span className="text-muted-foreground text-[11px]">Try:</span>
          {examples.map((ex) => (
            <button
              key={ex.label}
              type="button"
              onClick={() => onPickPrompt(ex.prompt)}
              className="border-border bg-background hover:bg-muted rounded-full border px-2.5 py-0.5 text-[11px] transition-colors"
              title={ex.prompt}
            >
              {ex.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
