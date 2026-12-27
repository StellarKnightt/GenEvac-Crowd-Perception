import { useState } from "react";
import { ChevronDown, ChevronRight, Download, Users, X } from "lucide-react";
import { Button, RiskBadge } from "@/components/ui/primitives";
import { formatTimestamp } from "@/lib/utils";
import type { AssessmentRecord } from "@/types/api";

export function formatHeadcountDisplay(a: AssessmentRecord): string {
  if (a.estimated_headcount_range) {
    return `Approximately ${a.estimated_headcount_range.min}–${a.estimated_headcount_range.max} people`;
  }
  if (typeof a.estimated_headcount === "number") {
    return `Approximately ${a.estimated_headcount} people`;
  }
  return "Unavailable (insufficient visual evidence or legacy record)";
}

function SectionList({
  title,
  items,
  emptyMessage,
  accentClass = "text-slate-300",
}: {
  title: string;
  items?: string[];
  emptyMessage: string;
  accentClass?: string;
}) {
  const list = items ?? [];
  return (
    <div className="rounded-lg border border-slate-800/90 bg-[#090e1a] p-3.5">
      <div className={`text-xs font-semibold ${accentClass}`}>{title}</div>
      {list.length > 0 ? (
        <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-300">
          {list.map((item, i) => (
            <li key={i}>{item}</li>
          ))}
        </ul>
      ) : (
        <p className="mt-1 text-xs italic text-slate-500">{emptyMessage}</p>
      )}
    </div>
  );
}

export function AssessmentDetailDrawer({
  assessment,
  onClose,
}: {
  assessment: AssessmentRecord;
  onClose: () => void;
}) {
  const [showRawJson, setShowRawJson] = useState(false);

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-sm">
      <div className="h-full w-full max-w-3xl overflow-y-auto border-l border-slate-800 bg-[#0d1322] p-6 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between border-b border-slate-800 pb-4">
          <div>
            <div className="flex items-center gap-3">
              <h2 className="text-lg font-bold text-white">Assessment Detail</h2>
              <RiskBadge riskLevel={assessment.risk_level} status={assessment.assessment_status} />
            </div>
            <div className="mt-1 font-mono text-xs text-slate-400">{assessment.assessment_id}</div>
          </div>
          <div className="flex items-center gap-2">
            <a href={`/api/assessments/${assessment.assessment_id}/export`}>
              <Button variant="secondary" size="sm">
                <Download className="h-3.5 w-3.5" /> Export JSON
              </Button>
            </a>
            <Button variant="ghost" size="sm" onClick={onClose}>
              <X className="h-4 w-4" />
            </Button>
          </div>
        </div>

        <div className="mt-5 space-y-5">
          {/* 1. Assessment Overview */}
          <section className="rounded-xl border border-slate-800 bg-[#090e1a] p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Assessment Overview</h3>
            <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
              <div>
                <div className="text-slate-500">Status</div>
                <div className="mt-0.5 font-medium text-slate-200">{assessment.assessment_status}</div>
              </div>
              <div>
                <div className="text-slate-500">Source / Video</div>
                <div className="mt-0.5 truncate font-medium text-slate-200">{assessment.source_name}</div>
              </div>
              <div>
                <div className="text-slate-500">Zone</div>
                <div className="mt-0.5 font-medium text-slate-200">{assessment.zone_id}</div>
              </div>
              <div>
                <div className="text-slate-500">Video Window</div>
                <div className="mt-0.5 font-mono text-slate-200">
                  {assessment.start_seconds}s – {assessment.end_seconds}s
                </div>
              </div>
              <div>
                <div className="text-slate-500">Assessed At</div>
                <div className="mt-0.5 text-slate-200">{formatTimestamp(assessment.created_at)}</div>
              </div>
              <div>
                <div className="text-slate-500">Gemini Model</div>
                <div className="mt-0.5 font-mono text-slate-200">{assessment.model_id}</div>
              </div>
              <div>
                <div className="text-slate-500">Processing Duration</div>
                <div className="mt-0.5 font-mono text-slate-200">{assessment.processing_time_s}s</div>
              </div>
              <div>
                <div className="text-slate-500">ROI Mode</div>
                <div className="mt-0.5 text-slate-200">{assessment.roi_type ?? "Not recorded"}</div>
              </div>
            </div>
          </section>

          {/* 2. Crowd Information */}
          <section className="rounded-xl border border-slate-800 bg-[#090e1a] p-4">
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Users className="h-3.5 w-3.5 text-blue-400" /> Crowd Information
              </h3>
              <span className="rounded bg-blue-500/10 px-2 py-0.5 text-[10px] font-medium text-blue-300">
                AI Visual Estimate (Not a Person Detector Count)
              </span>
            </div>
            <div className="mt-2 text-base font-semibold text-white">{formatHeadcountDisplay(assessment)}</div>
            <p className="mt-1 text-xs text-slate-400">
              {assessment.headcount_estimation_note ||
                "AI visual estimate. Occlusion, perspective, and overlapping individuals may affect accuracy."}
            </p>
          </section>

          {/* 3. Assessment Explanation */}
          <section className="space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Assessment Explanation</h3>
            <div className="rounded-lg border border-slate-800 bg-[#090e1a] p-3.5 text-xs">
              <div className="font-semibold text-slate-200">Reason</div>
              <p className="mt-1 leading-relaxed text-slate-300">{assessment.reason}</p>
            </div>

            <div className="grid gap-3 md:grid-cols-2">
              <SectionList
                title="Observable Evidence"
                items={assessment.observable_evidence}
                emptyMessage="No specific observable indicators recorded."
                accentClass="text-emerald-400"
              />
              <SectionList
                title="Temporal Observations"
                items={assessment.temporal_observations}
                emptyMessage="No temporal progression observations recorded."
                accentClass="text-blue-400"
              />
              <SectionList
                title="Critical Congestion Indicators"
                items={assessment.critical_congestion_indicators}
                emptyMessage="No critical congestion indicators identified."
                accentClass="text-orange-400"
              />
              <SectionList
                title="Dangerous Instability Indicators"
                items={assessment.dangerous_instability_indicators}
                emptyMessage="No dangerous instability indicators identified."
                accentClass="text-red-400"
              />
              <SectionList
                title="Unobserved or Unverifiable Events"
                items={assessment.unobserved_or_unverifiable}
                emptyMessage="No additional unobserved events noted."
                accentClass="text-amber-300"
              />
              <SectionList
                title="Relevant Limitations"
                items={assessment.limitations}
                emptyMessage="No additional limitations identified from the sampled frames."
                accentClass="text-slate-300"
              />
            </div>
          </section>

          {/* 4. Sampled Frames */}
          <section className="space-y-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Sampled Frames ({assessment.sampled_frames.length}) • Zone: {assessment.zone_id}
            </h3>
            <div className="grid grid-cols-5 gap-2">
              {assessment.sampled_frames.map((sf) => (
                <div key={sf.frame_order} className="overflow-hidden rounded-lg border border-slate-800 bg-black">
                  <img src={sf.image_url} alt={`Frame ${sf.frame_order}`} className="w-full object-cover" />
                  <div className="px-1.5 py-1 font-mono text-[10px] text-slate-400">
                    #{sf.frame_index} • {sf.timestamp_s}s
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* 5. Module B Event Information */}
          <section className="rounded-xl border border-slate-800 bg-[#090e1a] p-4 text-xs">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Module B Event Information</h3>
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-slate-500">Event ID: </span>
                <span className="font-mono text-slate-200">{assessment.event_id ?? "Not linked"}</span>
              </div>
              <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[11px] text-amber-300">
                {assessment.event_delivery_status ?? "Local event generated | Awaiting Module B integration"}
              </span>
            </div>
          </section>

          {/* 6. Collapsible Raw JSON */}
          <section className="rounded-xl border border-slate-800 bg-[#090e1a]">
            <button
              type="button"
              onClick={() => setShowRawJson((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-3 text-xs font-medium text-slate-300 hover:bg-slate-800/40"
            >
              <span>View Raw JSON</span>
              {showRawJson ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
            </button>
            {showRawJson && (
              <pre className="max-h-80 overflow-auto border-t border-slate-800 p-4 font-mono text-[11px] text-slate-300">
                {JSON.stringify(assessment, null, 2)}
              </pre>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}

