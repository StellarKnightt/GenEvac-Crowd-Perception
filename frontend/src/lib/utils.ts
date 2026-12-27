import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import type { AssessmentStatus, RiskLevel } from "@/types/api";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export const RISK_COLORS: Record<string, string> = {
  Normal: "#22c55e",
  Moderate: "#eab308",
  Dense: "#f97316",
  Risky: "#ef4444",
  "Needs Review": "#64748b",
};

export function riskBadgeClasses(
  risk: RiskLevel | null | undefined,
  status?: AssessmentStatus
): string {
  if (status === "needs_review" || !risk) {
    return "bg-slate-500/15 text-slate-300 border-slate-500/30";
  }
  switch (risk) {
    case "Normal":
      return "bg-emerald-500/15 text-emerald-400 border-emerald-500/30";
    case "Moderate":
      return "bg-amber-500/15 text-amber-400 border-amber-500/30";
    case "Dense":
      return "bg-orange-500/15 text-orange-400 border-orange-500/30";
    case "Risky":
      return "bg-red-500/15 text-red-400 border-red-500/30";
  }
}

