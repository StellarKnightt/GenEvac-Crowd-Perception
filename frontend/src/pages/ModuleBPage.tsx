import { useQuery } from "@tanstack/react-query";
import { Boxes, Download, ServerOff } from "lucide-react";
import { Button, Card, CardBody, CardHeader, EmptyState, RiskBadge } from "@/components/ui/primitives";
import { api } from "@/services/api";
import { formatTimestamp } from "@/lib/utils";

const SAMPLE_CONTRACT = {
  schema_version: "1.0",
  event_id: "uuid",
  event_type: "crowd_risk_assessment",
  created_at: "ISO-8601 timestamp",
  source: { source_type: "uploaded_video", source_id: "video_id", source_name: "filename.mp4" },
  zone: { zone_id: "throat_entry", roi_type: "polygon", roi_coordinates: [] },
  window: { start_seconds: 0, end_seconds: 5, sampled_timestamps: [] },
  assessment: {
    status: "classified",
    risk_level: "Dense",
    reason: "Explanation",
    observable_evidence: [],
    temporal_observations: [],
    unobserved_or_unverifiable: [],
    limitations: [],
  },
  provenance: { provider: "Google", model_id: "gemini-3.5-flash-lite", assessment_method: "vision_llm_demo" },
  signals: { person_count: null, crowd_density: null, mean_motion: null, motion_instability: null },
};

export function ModuleBPage() {
  const { data: outbox } = useQuery({
    queryKey: ["module-b-outbox"],
    queryFn: api.getOutbox,
    refetchInterval: 5000,
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Module B Integration Boundary</h1>
          <p className="mt-0.5 text-sm text-slate-400">
            Versioned 1.0 event contract &amp; persistent local outbox awaiting teammate&apos;s Module B API
          </p>
        </div>
        <div className="flex items-center gap-2">
          <a href="/api/module-b/outbox/export?fmt=json">
            <Button variant="secondary" size="sm">
              <Download className="h-3.5 w-3.5" /> Export JSON
            </Button>
          </a>
          <a href="/api/module-b/outbox/export?fmt=jsonl">
            <Button variant="secondary" size="sm">
              <Download className="h-3.5 w-3.5" /> Export JSONL
            </Button>
          </a>
        </div>
      </div>

      <div className="flex items-center gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-200">
        <ServerOff className="h-5 w-5 shrink-0 text-amber-400" />
        <div>
          <div className="font-semibold">{outbox?.status_message ?? "Local event generated | Awaiting Module B integration"}</div>
          <div className="mt-0.5 text-amber-200/80">
            Network delivery is intentionally disabled. Events are persisted to{" "}
            <code className="font-mono">runs/module_a/phase7_react_app/module_b_outbox/</code> for future replay.
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader title="Versioned Event Contract (schema_version = 1.0)" subtitle="Unavailable signals remain null (never 0)" />
          <CardBody>
            <pre className="max-h-96 overflow-auto rounded-lg bg-[#070b14] p-4 font-mono text-[11px] text-slate-300">
              {JSON.stringify(SAMPLE_CONTRACT, null, 2)}
            </pre>
          </CardBody>
        </Card>

        <Card>
          <CardHeader title={`Local Outbox Queue (${outbox?.total_events ?? 0})`} subtitle="Pending Module B delivery" />
          <CardBody>
            {outbox && outbox.events.length > 0 ? (
              <div className="max-h-96 space-y-2.5 overflow-y-auto text-xs">
                {outbox.events.map((e) => (
                  <div
                    key={e.event_id}
                    className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#090e1a] px-3.5 py-2.5"
                  >
                    <div>
                      <div className="font-mono text-slate-300">{e.event_id}</div>
                      <div className="text-slate-400">
                        {e.source_name} • {e.zone_id} • {formatTimestamp(e.created_at)}
                      </div>
                    </div>
                    <RiskBadge riskLevel={e.risk_level} status={e.risk_level ? "classified" : "needs_review"} />
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState
                icon={<Boxes className="h-5 w-5" />}
                title="Outbox is empty"
                description="Analyzed windows generate versioned Module B events here automatically."
              />
            )}
          </CardBody>
        </Card>
      </div>
    </div>
  );
}

