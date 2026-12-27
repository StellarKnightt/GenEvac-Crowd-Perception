import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Bell, Download, X } from "lucide-react";
import { Button, Card, CardBody, CardHeader, EmptyState, RiskBadge, Skeleton } from "@/components/ui/primitives";
import { api } from "@/services/api";
import { formatTimestamp } from "@/lib/utils";
import type { EventRecord } from "@/types/api";

export function EventHistoryPage() {
  const [riskFilter, setRiskFilter] = useState("");
  const [selected, setSelected] = useState<EventRecord | null>(null);

  const { data: events = [], isLoading } = useQuery({
    queryKey: ["events", riskFilter],
    queryFn: () => api.listEvents({ risk_level: riskFilter || undefined }),
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Event History</h1>
          <p className="mt-0.5 text-sm text-slate-400">
            Generated Module B-compatible crowd-risk events and actual delivery state
          </p>
        </div>
        <a href="/api/events/export">
          <Button variant="secondary">
            <Download className="h-4 w-4" /> Export Events JSON
          </Button>
        </a>
      </div>

      <Card>
        <CardBody className="flex flex-wrap items-center gap-3">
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
        </CardBody>
      </Card>

      <Card>
        <CardHeader title={`Generated Events (${events.length})`} />
        <CardBody className="overflow-x-auto p-0">
          {isLoading ? (
            <div className="space-y-2 p-4">
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-10 w-full" />
            </div>
          ) : events.length > 0 ? (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Event ID</th>
                  <th className="px-4 py-3">Event Type</th>
                  <th className="px-4 py-3">Risk Level</th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3">Zone</th>
                  <th className="px-4 py-3">Event Time</th>
                  <th className="px-4 py-3">Delivery Status</th>
                  <th className="px-4 py-3">Payload</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {events.map((ev) => (
                  <tr key={ev.event_id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-mono text-slate-300">{ev.event_id.slice(0, 8)}…</td>
                    <td className="px-4 py-3 text-slate-300">{ev.event_type}</td>
                    <td className="px-4 py-3">
                      <RiskBadge riskLevel={ev.risk_level} status={ev.risk_level ? "classified" : "needs_review"} />
                    </td>
                    <td className="px-4 py-3 text-slate-200">{ev.source_name}</td>
                    <td className="px-4 py-3 text-slate-300">{ev.zone_id}</td>
                    <td className="px-4 py-3 text-slate-400">{formatTimestamp(ev.created_at)}</td>
                    <td className="px-4 py-3 text-amber-300">{ev.delivery_status}</td>
                    <td className="flex items-center gap-2 px-4 py-3">
                      <Link to={`/assessments?id=${ev.assessment_id}`} className="text-blue-400 hover:underline">
                        Assessment
                      </Link>
                      <Button variant="ghost" size="sm" onClick={() => setSelected(ev)}>
                        View JSON
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="p-6">
              <EmptyState
                icon={<Bell className="h-5 w-5" />}
                title="No events recorded yet"
                description="Events are generated automatically for every analyzed window."
              />
            </div>
          )}
        </CardBody>
      </Card>

      {selected && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-2xl rounded-xl border border-slate-800 bg-[#0d1322] p-5">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="text-sm font-bold text-white">Event Payload • {selected.event_id}</div>
              <Button variant="ghost" size="sm" onClick={() => setSelected(null)}>
                <X className="h-4 w-4" />
              </Button>
            </div>
            <pre className="mt-3 max-h-[65vh] overflow-auto rounded-lg bg-[#070b14] p-4 font-mono text-xs text-slate-200">
              {JSON.stringify(selected.payload, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

