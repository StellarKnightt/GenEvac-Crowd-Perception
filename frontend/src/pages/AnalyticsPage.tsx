import { useQuery } from "@tanstack/react-query";
import { BarChart3, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card, CardBody, CardHeader, EmptyState } from "@/components/ui/primitives";
import { api } from "@/services/api";
import { RISK_COLORS } from "@/lib/utils";

export function AnalyticsPage() {
  const { data: overview } = useQuery({ queryKey: ["analytics-overview"], queryFn: api.getAnalyticsOverview });
  const { data: dist = [] } = useQuery({ queryKey: ["risk-distribution"], queryFn: api.getRiskDistribution });
  const { data: trends = [] } = useQuery({ queryKey: ["risk-trends"], queryFn: api.getRiskTrends });
  const { data: sources } = useQuery({ queryKey: ["analytics-sources"], queryFn: api.getAnalyticsSources });

  const hasData = (overview?.total_assessments ?? 0) > 0;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Exploratory Analytics</h1>
        <p className="mt-0.5 text-sm text-slate-400">
          Operational metrics computed strictly from stored Gemini Vision demonstration assessments
        </p>
      </div>

      <div className="flex items-start gap-3 rounded-xl border border-blue-500/30 bg-blue-500/10 p-4 text-xs text-blue-200">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-400" />
        <div>
          <strong>Exploratory Demonstration Metrics Only:</strong> Charts below reflect stored Gemini Vision
          demonstration outputs, not validated Phase 6 research accuracy or physical crowd-measurement ground truth.
        </div>
      </div>

      {!hasData ? (
        <EmptyState
          icon={<BarChart3 className="h-6 w-6" />}
          title="No analytics available yet"
          description="Complete at least one video analysis session to view distribution, source, zone, and latency charts."
        />
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader title="Risk-Level Distribution" subtitle="Classified vs. Needs Review windows" />
            <CardBody className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dist}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="risk_level" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b" }} />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {dist.map((d) => (
                      <Cell key={d.risk_level} fill={RISK_COLORS[d.risk_level] || "#3b82f6"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Processing Latency (s)" subtitle={`Average: ${overview?.average_latency_s ?? 0}s per window`} />
            <CardBody className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trends}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="index" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b" }} />
                  <Line type="monotone" dataKey="processing_time_s" stroke="#22c55e" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Source-wise Assessment Count" />
            <CardBody className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sources?.by_source ?? []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b" }} />
                  <Bar dataKey="count" fill="#3b82f6" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Zone-wise Assessment Count" />
            <CardBody className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sources?.by_zone ?? []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b" }} />
                  <Bar dataKey="count" fill="#6366f1" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </CardBody>
          </Card>
        </div>
      )}
    </div>
  );
}

