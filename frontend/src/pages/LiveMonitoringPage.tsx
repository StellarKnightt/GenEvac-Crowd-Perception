import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertCircle, Pause, Play, Radio, Square } from "lucide-react";
import { Button, Card, CardBody, CardHeader, EmptyState, RiskBadge } from "@/components/ui/primitives";
import { api } from "@/services/api";
import type { AnalysisJob, AssessmentRecord } from "@/types/api";

export function LiveMonitoringPage() {
  const qc = useQueryClient();
  const videoRef = useRef<HTMLVideoElement>(null);
  const { data: videos = [] } = useQuery({ queryKey: ["videos"], queryFn: api.listVideos });
  const {
    data: settings,
    isLoading: settingsLoading,
    isError: settingsError,
  } = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });

  const [selectedVideoId, setSelectedVideoId] = useState<string>("");
  const [selectedRoiId, setSelectedRoiId] = useState<string>("");
  const [intervalS, setIntervalS] = useState<number>(5);
  const [maxRequests, setMaxRequests] = useState<number>(3);
  const [confirmedApi, setConfirmedApi] = useState<boolean>(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [liveAssessments, setLiveAssessments] = useState<AssessmentRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedVideoId && videos.length > 0) {
      setSelectedVideoId(videos[0].video_id);
    }
  }, [videos, selectedVideoId]);

  const { data: roiData } = useQuery({
    queryKey: ["video-rois", selectedVideoId],
    queryFn: () => api.getVideoRois(selectedVideoId),
    enabled: Boolean(selectedVideoId),
  });

  useEffect(() => {
    if (!settingsLoading && roiData?.rois?.length && !selectedRoiId) {
      const preferred = settings?.default_roi_mode
        ? roiData.rois.find((r) => r.roi_type === settings.default_roi_mode)
        : undefined;
      setSelectedRoiId((preferred ?? roiData.rois[0]).roi_id);
    }
  }, [roiData, selectedRoiId, settings, settingsLoading]);

  const { data: activeJob } = useQuery({
    queryKey: ["monitoring-job", activeJobId],
    queryFn: () => api.getAnalysis(activeJobId!),
    enabled: Boolean(activeJobId),
    refetchInterval: (q) => {
      const st = (q.state.data as AnalysisJob | undefined)?.status;
      return st === "completed" || st === "failed" || st === "cancelled" ? false : 1500;
    },
  });

  useEffect(() => {
    if (activeJob?.assessments) {
      setLiveAssessments(activeJob.assessments);
      qc.invalidateQueries({ queryKey: ["analytics-overview"] });
    }
  }, [activeJob, qc]);

  const selectedVideo = videos.find((v) => v.video_id === selectedVideoId);
  const selectedRoi = roiData?.rois.find((r) => r.roi_id === selectedRoiId);
  const latest = liveAssessments[0];

  const handleStart = async () => {
    if (!selectedVideoId) return;
    setError(null);
    try {
      const job = await api.startAnalysis({
        video_id: selectedVideoId,
        roi_id: selectedRoiId || undefined,
        window_duration_s: 5.0,
        stride_s: intervalS,
        frames_per_window: 5,
        max_windows: maxRequests,
        model_id: settings?.gemini_model ?? "gemini-3.5-flash-lite",
        mode: "live_monitoring_demo",
        confirmed_external_api: confirmedApi,
      });
      setActiveJobId(job.analysis_id);
      videoRef.current?.play().catch(() => undefined);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const handleStop = async () => {
    videoRef.current?.pause();
    if (activeJobId) {
      await api.cancelAnalysis(activeJobId);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Demo Video Monitoring</h1>
          <p className="mt-0.5 text-sm text-slate-400">
            Prerecorded uploaded video monitoring interface (RTSP / IP camera stream adapter ready for future integration)
          </p>
        </div>
        <span className="inline-flex items-center gap-2 rounded-full border border-blue-500/30 bg-blue-500/10 px-3 py-1 text-xs font-medium text-blue-300">
          <Radio className="h-3.5 w-3.5" /> Demo Video Playback Mode
        </span>
      </div>

      {videos.length === 0 ? (
        <EmptyState
          icon={<Radio className="h-6 w-6" />}
          title="No uploaded demo videos available"
          description="Upload a video on the Video Analysis page first to monitor it here."
        />
      ) : (
        <div className="grid gap-6 lg:grid-cols-3">
          {/* Camera Feed + Controls */}
          <Card className="lg:col-span-2">
            <CardHeader
              title={selectedVideo ? `Demo Source: ${selectedVideo.original_filename}` : "Select Source"}
              subtitle={
                selectedVideo
                  ? `${selectedVideo.width}×${selectedVideo.height} • ${selectedVideo.fps} FPS • ${selectedVideo.duration_s}s`
                  : undefined
              }
              action={
                <span className="rounded-md bg-emerald-500/15 px-2 py-1 text-xs font-medium text-emerald-400">
                  Local File Ready
                </span>
              }
            />
            <CardBody className="space-y-4">
              {selectedVideo && (
                <div
                  className="relative overflow-hidden rounded-lg border border-slate-800 bg-black"
                  style={{ aspectRatio: `${selectedVideo.width} / ${selectedVideo.height}` }}
                >
                  <video
                    ref={videoRef}
                    src={`/api/videos/${selectedVideo.video_id}/stream`}
                    controls
                    className="h-full w-full object-contain"
                  />
                  {selectedRoi && selectedRoi.roi_type !== "full_frame" && selectedRoi.coordinates.length >= 3 && (
                    <svg
                      viewBox={`0 0 ${selectedVideo.width} ${selectedVideo.height}`}
                      className="pointer-events-none absolute inset-0 h-full w-full"
                    >
                      <polygon
                        points={selectedRoi.coordinates.map((p) => `${p[0]},${p[1]}`).join(" ")}
                        fill="rgba(59, 130, 246, 0.15)"
                        stroke="#3b82f6"
                        strokeWidth={3}
                      />
                    </svg>
                  )}
                </div>
              )}

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div>
                  <label className="text-xs text-slate-400">Video Source</label>
                  <select
                    value={selectedVideoId}
                    onChange={(e) => {
                      setSelectedVideoId(e.target.value);
                      setSelectedRoiId("");
                    }}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  >
                    {videos.map((v) => (
                      <option key={v.video_id} value={v.video_id}>
                        {v.original_filename}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="text-xs text-slate-400">Target ROI</label>
                  <select
                    value={selectedRoiId}
                    onChange={(e) => setSelectedRoiId(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  >
                    {roiData?.rois.map((r) => (
                      <option key={r.roi_id} value={r.roi_id}>
                        {r.zone_id} ({r.roi_type})
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="text-xs text-slate-400">Analysis Interval (s)</label>
                  <input
                    type="number"
                    min={2}
                    max={30}
                    value={intervalS}
                    onChange={(e) => setIntervalS(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  />
                </div>

                <div>
                  <label className="text-xs text-slate-400">Max API Requests</label>
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={maxRequests}
                    onChange={(e) => setMaxRequests(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  />
                </div>
              </div>

              <label className="flex items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={confirmedApi}
                  onChange={(e) => setConfirmedApi(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-900"
                />
                Confirm transmitting up to {maxRequests} × 5 sampled frames to Google Gemini Vision API.
              </label>

              {settingsError && (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-300">
                  Could not load saved default settings; using fallback ROI selection.
                </div>
              )}
              {error && (
                <div className="flex items-center gap-2 rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-300">
                  <AlertCircle className="h-4 w-4 shrink-0" /> {error}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                <Button onClick={handleStart} disabled={!confirmedApi || activeJob?.status === "running"}>
                  <Play className="h-4 w-4" /> Start Monitoring
                </Button>
                <Button variant="secondary" onClick={() => videoRef.current?.pause()}>
                  <Pause className="h-4 w-4" /> Pause Playback
                </Button>
                <Button variant="danger" onClick={handleStop} disabled={activeJob?.status !== "running"}>
                  <Square className="h-4 w-4" /> Stop Monitoring
                </Button>
                {activeJob && (
                  <span className="ml-auto text-xs text-slate-400">
                    Status: <strong className="text-slate-200">{activeJob.status}</strong> ({activeJob.completed_windows}/
                    {activeJob.total_windows} windows)
                  </span>
                )}
              </div>
            </CardBody>
          </Card>

          {/* Current Assessment & Risk Timeline */}
          <div className="space-y-6">
            <Card>
              <CardHeader title="Current Assessment" subtitle="Most recent window output" />
              <CardBody className="space-y-3 text-xs">
                {latest ? (
                  <>
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">
                        Window {latest.start_seconds}s – {latest.end_seconds}s
                      </span>
                      <RiskBadge riskLevel={latest.risk_level} status={latest.assessment_status} />
                    </div>
                    <p className="text-slate-200">{latest.reason}</p>
                    <div>
                      <div className="font-semibold text-slate-300">Observable Evidence</div>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-400">
                        {latest.observable_evidence.map((ev, i) => (
                          <li key={i}>{ev}</li>
                        ))}
                      </ul>
                    </div>
                    <div>
                      <div className="font-semibold text-slate-300">Unobserved / Limitations</div>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-400">
                        {[...latest.unobserved_or_unverifiable, ...latest.limitations].map((l, i) => (
                          <li key={i}>{l}</li>
                        ))}
                      </ul>
                    </div>
                  </>
                ) : (
                  <p className="text-slate-400">Start monitoring to receive window-by-window assessments.</p>
                )}
              </CardBody>
            </Card>

            <Card>
              <CardHeader title="Risk History Timeline" subtitle="Window sequence" />
              <CardBody className="max-h-72 space-y-2 overflow-y-auto text-xs">
                {liveAssessments.length > 0 ? (
                  liveAssessments.map((a) => (
                    <div
                      key={a.assessment_id}
                      className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#090e1a] px-3 py-2"
                    >
                      <span className="font-mono text-slate-300">
                        {a.start_seconds}s–{a.end_seconds}s
                      </span>
                      <RiskBadge riskLevel={a.risk_level} status={a.assessment_status} />
                    </div>
                  ))
                ) : (
                  <p className="text-slate-400">No timeline entries yet.</p>
                )}
              </CardBody>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}

