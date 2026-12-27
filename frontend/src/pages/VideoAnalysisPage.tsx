import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Film, Play, ShieldCheck, Trash2, UploadCloud } from "lucide-react";
import { Button, Card, CardBody, CardHeader, RiskBadge, Skeleton, Spinner } from "@/components/ui/primitives";
import { formatHeadcountDisplay } from "@/components/assessments/AssessmentDetailDrawer";
import { RoiSelectorCanvas } from "@/components/video/RoiSelectorCanvas";
import { api } from "@/services/api";
import { formatBytes } from "@/lib/utils";
import type { AnalysisJob, RoiType, VideoMetadata } from "@/types/api";

export function VideoAnalysisPage() {
  const qc = useQueryClient();
  const { data: videos = [], isLoading: videosLoading } = useQuery({ queryKey: ["videos"], queryFn: api.listVideos });
  const { data: settings, isError: settingsError } = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });
  const defaultsAppliedRef = useRef(false);
  const [isStarting, setIsStarting] = useState(false);

  const [selectedVideo, setSelectedVideo] = useState<VideoMetadata | null>(null);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [roiType, setRoiType] = useState<RoiType>("full_frame");
  const [zoneId, setZoneId] = useState<string>("zone_main");
  const [coordinates, setCoordinates] = useState<number[][]>([]);
  const [selectedPhase6Ref, setSelectedPhase6Ref] = useState<string>("");
  const [activeRoiId, setActiveRoiId] = useState<string>("");

  const [windowDur, setWindowDur] = useState<number>(5);
  const [stride, setStride] = useState<number>(5);
  const [maxWindows, setMaxWindows] = useState<number>(5);
  const [confirmedApi, setConfirmedApi] = useState<boolean>(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);

  useEffect(() => {
    if (settings && !defaultsAppliedRef.current) {
      defaultsAppliedRef.current = true;
      setWindowDur(settings.default_window_duration_s);
      setStride(settings.default_stride_s);
      setMaxWindows(settings.default_max_windows);
      setRoiType(settings.default_roi_mode);
    }
  }, [settings]);

  useEffect(() => {
    if (!selectedVideo && videos.length > 0) {
      setSelectedVideo(videos[0]);
    }
  }, [videos, selectedVideo]);

  const { data: roiInfo, refetch: refetchRois } = useQuery({
    queryKey: ["video-rois", selectedVideo?.video_id],
    queryFn: () => api.getVideoRois(selectedVideo!.video_id),
    enabled: Boolean(selectedVideo),
  });

  useEffect(() => {
    if (
      roiType === "phase6_approved" &&
      roiInfo &&
      roiInfo.phase6_suggestions.length === 0
    ) {
      setRoiType("full_frame");
    }
  }, [roiType, roiInfo]);

  useEffect(() => {
    if (roiInfo?.rois?.length) {
      const preferred = settings?.default_roi_mode
        ? roiInfo.rois.find((r) => r.roi_type === settings.default_roi_mode)
        : undefined;
      setActiveRoiId((preferred ?? roiInfo.rois[0]).roi_id);
    }
  }, [roiInfo, settings?.default_roi_mode]);

  const { data: activeJob } = useQuery({
    queryKey: ["analysis-job", activeJobId],
    queryFn: () => api.getAnalysis(activeJobId!),
    enabled: Boolean(activeJobId),
    refetchInterval: (q) => {
      const st = (q.state.data as AnalysisJob | undefined)?.status;
      return st === "completed" || st === "failed" || st === "cancelled" ? false : 1200;
    },
  });

  useEffect(() => {
    if (activeJob?.status === "completed") {
      qc.invalidateQueries({ queryKey: ["analytics-overview"] });
      qc.invalidateQueries({ queryKey: ["assessments-recent"] });
      qc.invalidateQueries({ queryKey: ["events-recent"] });
    }
  }, [activeJob?.status, qc]);

  const handleFileUpload = async (file: File) => {
    setUploadError(null);
    setUploadPct(0);
    try {
      const meta = await api.uploadVideo(file, (pct) => setUploadPct(pct));
      setSelectedVideo(meta);
      setUploadPct(null);
      qc.invalidateQueries({ queryKey: ["videos"] });
    } catch (e) {
      setUploadPct(null);
      setUploadError((e as Error).message);
    }
  };

  const handleSaveRoi = async () => {
    if (!selectedVideo) return;
    setRunError(null);
    try {
      const saved = await api.createVideoRoi(selectedVideo.video_id, {
        zone_id: zoneId || "custom_zone",
        roi_type: roiType,
        coordinates,
        phase6_roi_ref: roiType === "phase6_approved" ? selectedPhase6Ref : null,
      });
      setActiveRoiId(saved.roi_id);
      await refetchRois();
    } catch (e) {
      setRunError((e as Error).message);
    }
  };

  const handleStartAnalysis = async () => {
    if (!selectedVideo || isStarting) return;
    setRunError(null);
    setIsStarting(true);
    try {
      const job = await api.startAnalysis({
        video_id: selectedVideo.video_id,
        roi_id: activeRoiId || undefined,
        window_duration_s: windowDur,
        stride_s: stride,
        frames_per_window: 5,
        max_windows: maxWindows,
        model_id: settings?.gemini_model ?? "gemini-3.5-flash-lite",
        mode: "video_analysis",
        confirmed_external_api: confirmedApi,
      });
      setActiveJobId(job.analysis_id);
    } catch (e) {
      setRunError((e as Error).message);
    } finally {
      setIsStarting(false);
    }
  };

  const isRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const progressPct =
    activeJob && activeJob.total_windows > 0
      ? Math.round((activeJob.completed_windows / activeJob.total_windows) * 100)
      : 0;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Video Analysis Pipeline</h1>
        <p className="mt-0.5 text-sm text-slate-400">
          Upload video → configure ROI → sample 5 frames/window → run Gemini Vision risk assessment
        </p>
      </div>

      {/* Upload Card */}
      <Card>
        <CardHeader title="1. Video Upload & Library" subtitle="Supported codecs: MP4, AVI, MOV, MKV, WMV (max 500 MB)" />
        <CardBody className="grid gap-6 lg:grid-cols-2">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const f = e.dataTransfer.files[0];
              if (f) handleFileUpload(f);
            }}
            className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-[#090e1a] p-8 text-center transition-colors hover:border-blue-500/60"
          >
            <UploadCloud className="mb-3 h-8 w-8 text-blue-400" />
            <div className="text-sm font-medium text-slate-200">Drag &amp; drop a video file here</div>
            <p className="mt-1 text-xs text-slate-400">OpenCV validates metadata and frame count locally</p>
            <label className="mt-4 cursor-pointer rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500">
              Choose Video File
              <input
                type="file"
                accept=".mp4,.avi,.mov,.mkv,.wmv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFileUpload(f);
                }}
              />
            </label>
            {uploadPct !== null && (
              <div className="mt-3 w-full max-w-xs text-xs text-blue-300">Uploading... {uploadPct}%</div>
            )}
            {uploadError && <div className="mt-3 text-xs text-red-400">{uploadError}</div>}
          </div>

          <div className="space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Uploaded Videos ({videos.length})
            </div>
            <div className="max-h-52 space-y-2 overflow-y-auto">
              {videos.map((v) => (
                <div
                  key={v.video_id}
                  onClick={() => setSelectedVideo(v)}
                  className={`flex cursor-pointer items-center justify-between rounded-lg border px-3.5 py-2.5 text-xs ${
                    selectedVideo?.video_id === v.video_id
                      ? "border-blue-500 bg-blue-500/10"
                      : "border-slate-800 bg-[#090e1a] hover:border-slate-700"
                  }`}
                >
                  <div>
                    <div className="flex items-center gap-2 font-medium text-slate-100">
                      <Film className="h-3.5 w-3.5 text-blue-400" />
                      {v.original_filename}
                    </div>
                    <div className="mt-0.5 text-slate-400">
                      {v.width}×{v.height} • {v.fps} FPS • {v.duration_s}s • {v.frame_count} frames •{" "}
                      {formatBytes(v.file_size_bytes)}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      api.deleteVideo(v.video_id).then(() => {
                        if (selectedVideo?.video_id === v.video_id) setSelectedVideo(null);
                        qc.invalidateQueries({ queryKey: ["videos"] });
                      });
                    }}
                    className="rounded p-1 text-slate-400 hover:bg-red-500/20 hover:text-red-400"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              ))}
              {videosLoading && (
                <div className="space-y-2">
                  <Skeleton className="h-14 w-full" />
                  <Skeleton className="h-14 w-full" />
                </div>
              )}
              {!videosLoading && videos.length === 0 && <p className="text-xs text-slate-500">No videos uploaded yet.</p>}
            </div>
          </div>
        </CardBody>
      </Card>

      {/* ROI & Configuration */}
      {selectedVideo && (
        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader
              title="2. Region of Interest (ROI)"
              subtitle="Apply Full Frame, Rectangle, Polygon, or Approved Phase 6 ROI v1.0"
            />
            <CardBody className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="text-xs text-slate-400">ROI Mode</label>
                  <select
                    value={roiType}
                    onChange={(e) => {
                      const val = e.target.value as RoiType;
                      setRoiType(val);
                      setCoordinates([]);
                    }}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  >
                    <option value="full_frame">Full Frame</option>
                    <option value="rectangle">Custom Rectangle</option>
                    <option value="polygon">Custom Polygon</option>
                    {roiInfo?.phase6_suggestions && roiInfo.phase6_suggestions.length > 0 && (
                      <option value="phase6_approved">Approved Phase 6 ROI (v1.0)</option>
                    )}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-slate-400">Zone ID</label>
                  <input
                    value={zoneId}
                    onChange={(e) => setZoneId(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  />
                </div>
              </div>

              {roiType === "phase6_approved" && roiInfo?.phase6_suggestions && (
                <div>
                  <label className="text-xs text-slate-400">Phase 6 Approved Polygon</label>
                  <select
                    value={selectedPhase6Ref}
                    onChange={(e) => {
                      const ref = e.target.value;
                      setSelectedPhase6Ref(ref);
                      const found = roiInfo.phase6_suggestions.find((s) => s.roi_ref === ref);
                      if (found) {
                        setCoordinates(found.polygon_px);
                        setZoneId(found.zone_id);
                      }
                    }}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  >
                    <option value="">Select approved ROI...</option>
                    {roiInfo.phase6_suggestions.map((s) => (
                      <option key={s.roi_ref} value={s.roi_ref}>
                        {s.roi_ref} ({s.zone_id})
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <RoiSelectorCanvas
                video={selectedVideo}
                roiType={roiType}
                coordinates={coordinates}
                onChangeCoordinates={setCoordinates}
              />

              <div className="flex items-center justify-between gap-3">
                <select
                  value={activeRoiId}
                  onChange={(e) => setActiveRoiId(e.target.value)}
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                >
                  {roiInfo?.rois.map((r) => (
                    <option key={r.roi_id} value={r.roi_id}>
                      Active ROI: {r.zone_id} ({r.roi_type})
                    </option>
                  ))}
                </select>
                <Button variant="secondary" size="sm" onClick={handleSaveRoi}>
                  Save &amp; Select ROI
                </Button>
              </div>
            </CardBody>
          </Card>

          <Card>
            <CardHeader
              title="3. Processing Configuration & Confirmation"
              subtitle="5 frames/window"
            />
            <CardBody className="space-y-4">
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className="text-xs text-slate-400">Window (s)</label>
                  <input
                    type="number"
                    min={2}
                    max={30}
                    value={windowDur}
                    onChange={(e) => setWindowDur(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  />
                </div>
                <div>
                  <label className="text-xs text-slate-400">Stride (s)</label>
                  <input
                    type="number"
                    min={1}
                    max={30}
                    value={stride}
                    onChange={(e) => setStride(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  />
                </div>
                <div>
                  <label className="text-xs text-slate-400">Max Windows</label>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={maxWindows}
                    onChange={(e) => setMaxWindows(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                  />
                </div>
              </div>

              <label className="flex items-center gap-2.5 rounded-lg border border-slate-800 bg-[#090e1a] px-3.5 py-2.5 text-xs font-medium text-slate-200">
                <input
                  type="checkbox"
                  checked={confirmedApi}
                  onChange={(e) => setConfirmedApi(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-900"
                />
                I confirm
              </label>

              {settingsError && (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-300">
                  Could not load saved default settings; using fallback defaults.
                </div>
              )}
              {runError && (
                <div className="rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-300">
                  {runError}
                </div>
              )}

              <div className="flex items-center gap-3">
                <Button onClick={handleStartAnalysis} disabled={!confirmedApi || isStarting || isRunning}>
                  {isStarting || isRunning ? <Spinner /> : <Play className="h-4 w-4" />}
                  {isStarting ? "Starting Analysis..." : isRunning ? "Processing..." : "Run Analysis"}
                </Button>
                {activeJob && (
                  <div className="text-xs text-slate-300">
                    Status: <strong className="text-blue-400">{activeJob.status}</strong> •{" "}
                    {activeJob.completed_windows} / {activeJob.total_windows} windows
                  </div>
                )}
              </div>

              {activeJob && (
                <div className="space-y-1">
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full bg-blue-500 transition-all duration-300"
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>
                </div>
              )}

              {activeJob?.status === "completed" && (
                <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-xs text-emerald-300">
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                  Analysis complete ({activeJob.completed_windows} / {activeJob.total_windows} windows).
                </div>
              )}

              {activeJob?.error_message && (
                <div className="rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-300">
                  {activeJob.error_message}
                </div>
              )}
            </CardBody>
          </Card>
        </div>
      )}

      {/* Results & Sampled Frames */}
      {activeJob?.assessments && activeJob.assessments.length > 0 && (
        <Card>
          <CardHeader
            title="4. Analysis Results & Sampled Frames"
            subtitle="Structured Gemini Vision outputs and generated Module B events"
          />
          <CardBody className="space-y-6">
            {activeJob.assessments.map((a) => (
              <div key={a.assessment_id} className="space-y-3 rounded-xl border border-slate-800 bg-[#090e1a] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-sm font-semibold text-white">
                    Window {a.window_index + 1}: {a.start_seconds}s – {a.end_seconds}s ({a.zone_id})
                  </div>
                  <div className="flex items-center gap-3 text-xs">
                    <span className="text-slate-400">{a.processing_time_s}s latency</span>
                    <RiskBadge riskLevel={a.risk_level} status={a.assessment_status} />
                  </div>
                </div>

                <div className="grid grid-cols-5 gap-2">
                  {a.sampled_frames.map((sf) => (
                    <div key={sf.frame_order} className="overflow-hidden rounded-lg border border-slate-800 bg-black">
                      <img src={sf.image_url} alt={`Frame ${sf.frame_order}`} className="w-full object-cover" />
                      <div className="px-2 py-1 text-[10px] font-mono text-slate-400">
                        #{sf.frame_index} • {sf.timestamp_s}s
                      </div>
                    </div>
                  ))}
                </div>

                <div className="rounded-lg border border-slate-800 bg-[#0d1322] p-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-200">
                      Estimated Headcount: {formatHeadcountDisplay(a)}
                    </span>
                    <span className="text-[10px] text-blue-300">AI visual estimate</span>
                  </div>
                  <p className="mt-0.5 text-slate-400">
                    {a.headcount_estimation_note ||
                      "AI visual estimate. Occlusion and overlapping individuals may affect accuracy."}
                  </p>
                </div>

                <p className="text-xs text-slate-200">{a.reason}</p>
                <div className="grid gap-4 text-xs md:grid-cols-2 lg:grid-cols-3">
                  <div>
                    <div className="font-semibold text-emerald-400">Observable Evidence</div>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-300">
                      {a.observable_evidence.map((x, i) => (
                        <li key={i}>{x}</li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <div className="font-semibold text-blue-400">Temporal Observations</div>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-300">
                      {a.temporal_observations.map((x, i) => (
                        <li key={i}>{x}</li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <div className="font-semibold text-amber-400">Unobserved &amp; Limitations</div>
                    {a.unobserved_or_unverifiable.length > 0 || a.limitations.length > 0 ? (
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-300">
                        {[...a.unobserved_or_unverifiable, ...a.limitations].map((x, i) => (
                          <li key={i}>{x}</li>
                        ))}
                      </ul>
                    ) : (
                      <p className="mt-1 italic text-slate-500">
                        No additional limitations identified from the sampled frames.
                      </p>
                    )}
                  </div>
                </div>
                <div className="flex items-center gap-2 text-[11px] text-slate-400">
                  <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                  <CheckCircle2 className="h-3.5 w-3.5 text-blue-400" />
                  Module B event saved to local outbox.
                </div>
              </div>
            ))}
          </CardBody>
        </Card>
      )}
    </div>
  );
}
