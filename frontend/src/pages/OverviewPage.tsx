import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Bell,
  CheckCircle2,
  Clock,
  FileSearch,
  Film,
  Layers,
} from "lucide-react";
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
import { Card, CardBody, CardHeader, EmptyState, RiskBadge, Button, Skeleton } from "@/components/ui/primitives";
import { api } from "@/services/api";
import { formatTimestamp, RISK_COLORS } from "@/lib/utils";

export function OverviewPage() {
  const { data: sys } = useQuery({ queryKey: ["system-status"], queryFn: api.getSystemStatus, refetchInterval: 10000 });
  const { data: overview, isLoading: overviewLoading } = useQuery({ queryKey: ["analytics-overview"], queryFn: api.getAnalyticsOverview, refetchInterval: 5000 });
  const { data: dist, isLoading: distLoading } = useQuery({ queryKey: ["risk-distribution"], queryFn: api.getRiskDistribution, refetchInterval: 5000 });
  const { data: trends, isLoading: trendsLoading } = useQuery({ queryKey: ["risk-trends"], queryFn: api.getRiskTrends, refetchInterval: 5000 });
  const { data: assessments, isLoading: assessmentsLoading } = useQuery({ queryKey: ["assessments-recent"], queryFn: () => api.listAssessments(), refetchInterval: 5000 });
  const { data: events, isLoading: eventsLoading } = useQuery({ queryKey: ["events-recent"], queryFn: () => api.listEvents(), refetchInterval: 5000 });

  const kpis = [
    { label: "Analysis Sessions", value: overview?.total_sessions ?? 0, icon: Layers, color: "text-blue-400" },
    { label: "Assessed Windows", value: overview?.total_assessments ?? 0, icon: Film, color: "text-slate-200" },
    { label: "Normal Windows", value: overview?.normal_count ?? 0, icon: CheckCircle2, color: "text-emerald-400" },
    { label: "Moderate Windows", value: overview?.moderate_count ?? 0, icon: Activity, color: "text-amber-400" },
    { label: "Dense Windows", value: overview?.dense_count ?? 0, icon: AlertTriangle, color: "text-orange-400" },
    { label: "Risky Windows", value: overview?.risky_count ?? 0, icon: AlertTriangle, color: "text-red-400" },
    { label: "Pending Review", value: overview?.needs_review_count ?? 0, icon: FileSearch, color: "text-slate-400" },
    { label: "Generated Events", value: overview?.total_events ?? 0, icon: Bell, color: "text-blue-400" },
  ];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">GenEvac Command Center</h1>
          <p className="mt-0.5 text-sm text-slate-400">
            Intelligent Crowd Monitoring &amp; Evacuation Behaviour Analysis
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <div className="rounded-lg border border-slate-800 bg-[#0d1322] px-3 py-2 text-slate-300">
            <span className="text-slate-500">Last Analysis: </span>
            <span className="font-medium">{formatTimestamp(sys?.last_successful_analysis)}</span>
          </div>
          <Link to="/analysis">
            <Button>
              New Video Analysis <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {overviewLoading
          ? Array.from({ length: 8 }).map((_, i) => <Skeleton key={i} className="h-20 w-full" />)
          : kpis.map((k) => {
              const Icon = k.icon;
              return (
                <Card key={k.label}>
                  <CardBody className="flex items-center justify-between p-4">
                    <div>
                      <div className="text-xs font-medium text-slate-400">{k.label}</div>
                      <div className="mt-1 text-2xl font-bold text-white">{k.value}</div>
                    </div>
                    <div className="rounded-lg bg-slate-900/90 p-2.5">
                      <Icon className={`h-5 w-5 ${k.color}`} />
                    </div>
                  </CardBody>
                </Card>
              );
            })}
      </div>

      {/* Charts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader title="Risk-Level Distribution" subtitle="Counts across stored Gemini Vision assessments" />
          <CardBody className="h-64">
            {distLoading ? (
              <Skeleton className="h-full w-full" />
            ) : overview && overview.total_assessments > 0 && dist ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dist}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="risk_level" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f8fafc" }} />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {dist.map((entry) => (
                      <Cell key={entry.risk_level} fill={RISK_COLORS[entry.risk_level] || "#3b82f6"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState
                icon={<Activity className="h-5 w-5" />}
                title="No assessment data yet"
                description="Upload a video and run a confirmed Gemini Vision analysis to populate risk distribution."
              />
            )}
          </CardBody>
        </Card>

        <Card>
          <CardHeader title="Risk Severity Trend" subtitle="Chronological sequence across assessed windows (1=Normal .. 4=Risky)" />
          <CardBody className="h-64">
            {trendsLoading ? (
              <Skeleton className="h-full w-full" />
            ) : trends && trends.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trends}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="window_label" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 4]} ticks={[0, 1, 2, 3, 4]} stroke="#94a3b8" fontSize={12} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#1e293b", color: "#f8fafc" }} />
                  <Line type="monotone" dataKey="severity_score" stroke="#3b82f6" strokeWidth={2} dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState
                icon={<Clock className="h-5 w-5" />}
                title="No trend history yet"
                description="Severity progression across analyzed 5-second windows will appear here."
              />
            )}
          </CardBody>
        </Card>
      </div>

      {/* Recent Assessments & Events */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="Recent Assessments"
            subtitle="Latest window-level crowd risk evaluations"
            action={
              <Link to="/assessments" className="text-xs font-medium text-blue-400 hover:underline">
                View all
              </Link>
            }
          />
          <CardBody>
            {assessmentsLoading ? (
              <div className="space-y-2">
                <Skeleton className="h-12 w-full" />
                <Skeleton className="h-12 w-full" />
              </div>
            ) : assessments && assessments.length > 0 ? (
              <div className="space-y-2.5">
                {assessments.slice(0, 5).map((a) => (
                  <div
                    key={a.assessment_id}
                    className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-[#090e1a] px-3.5 py-2.5 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium text-slate-200">{a.source_name}</div>
                      <div className="text-slate-400">
                        Zone: {a.zone_id} • {a.start_seconds}s–{a.end_seconds}s
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <RiskBadge riskLevel={a.risk_level} status={a.assessment_status} />
                      <Link to={`/assessments?id=${a.assessment_id}`} className="text-blue-400 hover:underline">
                        Details
                      </Link>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState
                icon={<FileSearch className="h-5 w-5" />}
                title="No assessments recorded"
                description="Completed window assessments will appear here."
              />
            )}
          </CardBody>
        </Card>

        <Card>
          <CardHeader
            title="Recent Module B Events"
            subtitle="Local event outbox (awaiting Module B integration)"
            action={
              <Link to="/events" className="text-xs font-medium text-blue-400 hover:underline">
                View all
              </Link>
            }
          />
          <CardBody>
            {eventsLoading ? (
              <div className="space-y-2">
                <Skeleton className="h-12 w-full" />
                <Skeleton className="h-12 w-full" />
              </div>
            ) : events && events.length > 0 ? (
              <div className="space-y-2.5">
                {events.slice(0, 5).map((e) => (
                  <div
                    key={e.event_id}
                    className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-[#090e1a] px-3.5 py-2.5 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium text-slate-200">
                        {e.source_name} • {e.zone_id}
                      </div>
                      <div className="text-slate-400">{e.delivery_status}</div>
                    </div>
                    <RiskBadge riskLevel={e.risk_level} status={e.risk_level ? "classified" : "needs_review"} />
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState
                icon={<Bell className="h-5 w-5" />}
                title="No events generated"
                description="Each assessed window emits a versioned Module B event to the local outbox."
              />
            )}
          </CardBody>
        </Card>
      </div>
    </div>
  );
}

