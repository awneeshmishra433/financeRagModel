"use client";

import { create } from "zustand";
import type { FinanceChartData, FinanceCitation, FinanceVerification } from "@/lib/finance-api";

export interface FinanceProgressState {
  step: string;
  detail: string;
}

interface FinanceChatStoreState {
  selectedTicker: string;
  dateFrom: string;
  dateTo: string;
  progress: FinanceProgressState | null;
  latestCitations: FinanceCitation[];
  latestVerification: FinanceVerification | null;
  latestChartData: FinanceChartData | null;
  activeCitation: FinanceCitation | null;
  setSelectedTicker: (ticker: string) => void;
  setDateRange: (from: string, to: string) => void;
  setProgress: (progress: FinanceProgressState | null) => void;
  setLatestCitations: (citations: FinanceCitation[]) => void;
  setLatestVerification: (ver: FinanceVerification | null) => void;
  setLatestChartData: (chart: FinanceChartData | null) => void;
  setActiveCitation: (citation: FinanceCitation | null) => void;
  resetTurn: () => void;
}

export const useFinanceChatStore = create<FinanceChatStoreState>((set) => ({
  selectedTicker: "ALL",
  dateFrom: "",
  dateTo: "",
  progress: null,
  latestCitations: [],
  latestVerification: null,
  latestChartData: null,
  activeCitation: null,
  setSelectedTicker: (selectedTicker) => set({ selectedTicker }),
  setDateRange: (dateFrom, dateTo) => set({ dateFrom, dateTo }),
  setProgress: (progress) => set({ progress }),
  setLatestCitations: (latestCitations) => set({ latestCitations }),
  setLatestVerification: (latestVerification) => set({ latestVerification }),
  setLatestChartData: (latestChartData) => set({ latestChartData }),
  setActiveCitation: (activeCitation) => set({ activeCitation }),
  resetTurn: () =>
    set({
      progress: null,
      latestCitations: [],
      latestVerification: null,
      latestChartData: null,
    }),
}));
