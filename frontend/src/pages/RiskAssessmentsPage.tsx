import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { FileSearch, Search } from "lucide-react";
import { Button, Card, CardBody, CardHeader, EmptyState, RiskBadge, Skeleton } from "@/components/ui/primitives";
import { AssessmentDetailDrawer, formatHeadcountDisplay } from "@/components/assessments/AssessmentDetailDrawer";
import { api } from "@/services/api";
import type { AssessmentRecord } from "@/types/api";

export function RiskAssessmentsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [riskFilter, setRiskFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<AssessmentRecord | null>(null);

  const { data: assessments = [], isLoading } = useQuery({
    queryKey: ["assessments", riskFilter, sourceFilter, search],
    queryFn: () =>
      api.listAssessments({
        risk_level: riskFilter || undefined,
        source: sourceFilter || undefined,
        search: search || undefined,
      }),
  });

  useEffect(() => {
    const targetId = searchParams.get("id");
    if (targetId && assessments.length > 0) {
      const found = assessments.find((a) => a.assessment_id === targetId);
      if (found) setSelected(found);
    }
  }, [searchParams, assessments]);

  const handleClose = () => {
    setSelected(null);
    if (searchParams.has("id")) {
      searchParams.delete("id");
      setSearchParams(searchParams, { replace: true });
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Risk Assessments</h1>
        <p className="mt-0.5 text-sm text-slate-400">
          Searchable history of all Gemini Vision window-level crowd-risk assessments
        </p>
      </div>

      <Card>
        <CardBody className="flex flex-wrap items-center gap-3">
          <div className="relative min-w-[220px] flex-1">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
            <input
              placeholder="Search by assessment ID, source, or reason..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 py-2 pl-9 pr-3 text-xs text-slate-100"
            />
          </div>
          <select
            value={riskFilter}
            onChange={(e) => setRiskFilter(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100"
          >
            <option value="">All Risk Levels</option>
            <option value="Normal">Normal</option>
            <option value="Moderate">Moderate</option>
            <option value="Dense">Dense</option>
            <option value="Risky">Risky</option>
            <option value="needs_review">Needs Review</option>
          </select>
          <input
            placeholder="Filter by source..."
            value={sourceFilter}
            onChange={(e) => setSourceFilter(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100"
          />
        </CardBody>
      </Card>

      <Card>
        <CardHeader title={`Assessments (${assessments.length})`} />
        <CardBody className="overflow-x-auto p-0">
          {isLoading ? (
            <div className="space-y-2 p-4">
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-10 w-full" />
            </div>
          ) : assessments.length > 0 ? (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Assessment ID</th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3">Zone</th>
                  <th className="px-4 py-3">Window</th>
                  <th className="px-4 py-3">Risk Level</th>
                  <th className="px-4 py-3">Est. Headcount</th>
                  <th className="px-4 py-3">Latency</th>
                  <th className="px-4 py-3">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {assessments.map((a) => (
                  <tr key={a.assessment_id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-mono text-slate-300">{a.assessment_id.slice(0, 8)}…</td>
                    <td className="px-4 py-3 text-slate-200">{a.source_name}</td>
                    <td className="px-4 py-3 text-slate-300">{a.zone_id}</td>
                    <td className="px-4 py-3 font-mono text-slate-300">
                      {a.start_seconds}s–{a.end_seconds}s
                    </td>
                    <td className="px-4 py-3">
                      <RiskBadge riskLevel={a.risk_level} status={a.assessment_status} />
                    </td>
                    <td className="px-4 py-3 text-slate-300">{formatHeadcountDisplay(a)}</td>
                    <td className="px-4 py-3 text-slate-400">{a.processing_time_s}s</td>
                    <td className="px-4 py-3">
                      <Button variant="ghost" size="sm" onClick={() => setSelected(a)}>
                        Inspect
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="p-6">
              <EmptyState
                icon={<FileSearch className="h-5 w-5" />}
                title="No assessments found"
                description="Run a video analysis or adjust your filters to view assessments."
              />
            </div>
          )}
        </CardBody>
      </Card>

      {selected && <AssessmentDetailDrawer assessment={selected} onClose={handleClose} />}
    </div>
  );
}
