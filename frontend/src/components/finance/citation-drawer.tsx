"use client";

import { AlertTriangle, ExternalLink, FileText, X } from "lucide-react";
import type { FinanceCitation } from "@/lib/finance-api";

function HighlightedExcerpt({ text }: { text: string }) {
  // Highlight dollar figures, percentages, and period labels directly inside the evidence passage.
  const pattern = /(\$[\d,]+(?:\.\d+)?\s*(?:billion|million|thousand|bn|m|b)?|\d+(?:\.\d+)?%|FY\d{4}(?:\s+Q[1-4])?)/gi;
  const parts = text.split(pattern);
  return (
    <p className="text-foreground/85 whitespace-pre-wrap text-xs leading-relaxed">
      {parts.map((part, i) =>
        i % 2 === 1 ? (
          <mark
            key={i}
            className="rounded bg-amber-300/45 px-0.5 font-medium text-inherit dark:bg-amber-400/25"
          >
            {part}
          </mark>
        ) : (
          <span key={i}>{part}</span>
        ),
      )}
    </p>
  );
}

export function CitationDrawer({
  citation,
  onClose,
}: {
  citation: FinanceCitation | null;
  onClose: () => void;
}) {
  if (!citation) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/40"
      role="dialog"
      aria-modal="true"
      aria-label={`Source citation ${citation.id}`}
      onClick={onClose}
    >
      <div
        className="bg-background border-border flex h-full w-full max-w-md flex-col border-l shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="border-border flex items-center justify-between border-b px-4 py-3">
          <div className="flex min-w-0 items-center gap-2">
            <span className="bg-primary text-primary-foreground inline-flex h-6 min-w-[1.75rem] items-center justify-center rounded px-1.5 font-mono text-xs font-semibold">
              [{citation.id}]
            </span>
            <h2 className="truncate text-sm font-semibold">
              {citation.ticker} · {citation.form} · {citation.fiscal_period}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close source citation"
            className="hover:bg-muted rounded-md p-1.5"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {citation.unverified_ocr && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-300">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                <strong>Unverified OCR source:</strong> Extracted via OCR from a scanned document.
                Never use for headline financial figures.
              </span>
            </div>
          )}

          <dl className="grid grid-cols-2 gap-2 text-xs">
            <div>
              <dt className="text-muted-foreground">Company</dt>
              <dd className="font-medium">{citation.company_name}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Period End</dt>
              <dd className="font-mono">{citation.period_end || "—"}</dd>
            </div>
            <div className="col-span-2">
              <dt className="text-muted-foreground">Section</dt>
              <dd className="font-medium">{citation.section || "—"}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Type</dt>
              <dd className="capitalize">{citation.chunk_type}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Accession</dt>
              <dd className="truncate font-mono text-[11px]">{citation.accession_number}</dd>
            </div>
            {citation.retrieval_sources?.length > 0 && (
              <div className="col-span-2">
                <dt className="text-muted-foreground">Retrieval</dt>
                <dd className="font-mono text-[11px]">
                  {citation.retrieval_sources.join(" + ")}
                  {citation.rerank_score !== null && ` · rerank ${citation.rerank_score.toFixed(2)}`}
                </dd>
              </div>
            )}
          </dl>

          <div className="bg-muted/40 border-border rounded-xl border p-3">
            <div className="text-muted-foreground mb-2 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider">
              <FileText className="h-3.5 w-3.5" />
              Source Passage (highlighted evidence)
            </div>
            <HighlightedExcerpt text={citation.excerpt} />
          </div>
        </div>

        <div className="border-border border-t p-4">
          <a
            href={citation.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="bg-primary text-primary-foreground hover:opacity-90 inline-flex w-full items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium"
          >
            Open official SEC filing
            <ExternalLink className="h-4 w-4" />
          </a>
        </div>
      </div>
    </div>
  );
}
