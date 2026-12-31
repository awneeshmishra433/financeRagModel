"use client";

import { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, ShieldX } from "lucide-react";
import type { FinanceVerification } from "@/lib/finance-api";
import { cn } from "@/lib/utils";

export function VerificationBadge({ verification }: { verification: FinanceVerification }) {
  const [expanded, setExpanded] = useState(false);

  const config =
    verification.status === "verified"
      ? {
          icon: CheckCircle2,
          label: "Verified",
          classes: "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
        }
      : verification.status === "warning"
        ? {
            icon: AlertTriangle,
            label: "Unverified warning",
            classes: "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300",
          }
        : {
            icon: ShieldX,
            label: "Refused (low faithfulness)",
            classes: "border-red-500/40 bg-red-500/10 text-red-700 dark:text-red-300",
          };

  const Icon = config.icon;
  const issues = verification.numeric?.issues ?? [];
  const unsupported = verification.llm_judge?.unsupported_claims ?? [];
  const hasDetails = issues.length > 0 || unsupported.length > 0;

  return (
    <div className={cn("rounded-lg border px-3 py-2 text-xs", config.classes)}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-medium">
          <Icon className="h-3.5 w-3.5 shrink-0" />
          <span>{config.label}</span>
          <span className="opacity-75 font-mono">
            (faithfulness {(verification.faithfulness_score * 100).toFixed(0)}% / min{" "}
            {(verification.threshold * 100).toFixed(0)}%)
          </span>
        </div>
        {hasDetails && (
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 underline-offset-2 hover:underline"
          >
            {expanded ? "Hide details" : `${issues.length + unsupported.length} issue(s)`}
            {expanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
          </button>
        )}
      </div>
      {expanded && hasDetails && (
        <ul className="mt-2 space-y-1 border-t border-current/20 pt-2 text-[11px]">
          {issues.map((it, idx) => (
            <li key={`num-${idx}`}>
              <span className="font-semibold uppercase">{it.reason}:</span> {it.detail}
            </li>
          ))}
          {unsupported.map((u, idx) => (
            <li key={`llm-${idx}`}>
              <span className="font-semibold">Unsupported:</span> {u}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
