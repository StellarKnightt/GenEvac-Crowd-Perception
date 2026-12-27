import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, KeyRound, Save, Wifi } from "lucide-react";
import { Button, Card, CardBody, CardHeader, Spinner } from "@/components/ui/primitives";
import { api } from "@/services/api";

const settingsSchema = z.object({
  gemini_model: z.string().min(1),
  default_window_duration_s: z.coerce.number().min(2).max(30),
  default_stride_s: z.coerce.number().min(1).max(30),
  default_max_windows: z.coerce.number().int().min(1).max(20),
  default_roi_mode: z.enum(["full_frame", "rectangle", "polygon", "phase6_approved"]),
  module_b_enabled: z.boolean(),
  module_b_endpoint_url: z.string().nullable().optional(),
});

type SettingsForm = z.infer<typeof settingsSchema>;

export function SettingsPage() {
  const qc = useQueryClient();
  const { data: settings } = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });
  const { data: sys } = useQuery({ queryKey: ["system-status"], queryFn: api.getSystemStatus });
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<{
    connected: boolean;
    model_id: string;
    latency_s: number;
    error: string | null;
  } | null>(null);
  const [testing, setTesting] = useState(false);

  const { register, handleSubmit, reset } = useForm<SettingsForm>({
    resolver: zodResolver(settingsSchema),
    defaultValues: {
      gemini_model: "gemini-3.5-flash-lite",
      default_window_duration_s: 5,
      default_stride_s: 5,
      default_max_windows: 5,
      default_roi_mode: "full_frame",
      module_b_enabled: false,
      module_b_endpoint_url: "",
    },
  });

  useEffect(() => {
    if (settings) {
      reset({
        gemini_model: settings.gemini_model,
        default_window_duration_s: settings.default_window_duration_s,
        default_stride_s: settings.default_stride_s,
        default_max_windows: settings.default_max_windows,
        default_roi_mode: settings.default_roi_mode,
        module_b_enabled: settings.module_b_enabled,
        module_b_endpoint_url: settings.module_b_endpoint_url ?? "",
      });
    }
  }, [settings, reset]);

  const onSubmit = async (values: SettingsForm) => {
    setSavedMsg(null);
    await api.updateSettings({
      ...values,
      module_b_endpoint_url: values.module_b_endpoint_url || null,
    });
    qc.invalidateQueries({ queryKey: ["settings"] });
    qc.invalidateQueries({ queryKey: ["system-status"] });
    setSavedMsg("Settings saved to backend SQLite.");
  };

  const handleTestGemini = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await api.testGemini();
      setTestResult(res);
    } catch (e) {
      setTestResult({ connected: false, model_id: settings?.gemini_model ?? "", latency_s: 0, error: (e as Error).message });
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Settings</h1>
        <p className="mt-0.5 text-sm text-slate-400">
          Backend-managed defaults, Gemini API connectivity check, and Module B boundary settings
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader title="Gemini API Security & Connectivity" subtitle="API key is read exclusively by FastAPI from root .env" />
          <CardBody className="space-y-4 text-xs">
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#090e1a] p-3">
              <div className="flex items-center gap-2 text-slate-300">
                <KeyRound className="h-4 w-4 text-blue-400" />
                <span>GEMINI_API_KEY (never exposed to browser)</span>
              </div>
              <span className={sys?.gemini_key_configured ? "font-semibold text-emerald-400" : "font-semibold text-red-400"}>
                {sys?.gemini_key_configured ? "Present in .env" : "Missing"}
              </span>
            </div>

            <Button onClick={handleTestGemini} disabled={testing}>
              {testing ? <Spinner /> : <Wifi className="h-4 w-4" />}
              {testing ? "Testing Gemini API..." : "Test Gemini Connectivity"}
            </Button>

            {testResult && (
              <div
                className={`rounded-lg border p-3 ${
                  testResult.connected
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                    : "border-red-500/40 bg-red-500/10 text-red-300"
                }`}
              >
                {testResult.connected
                  ? `Connected to ${testResult.model_id} in ${testResult.latency_s}s.`
                  : `Connection failed: ${testResult.error}`}
              </div>
            )}

            <div className="rounded-lg border border-slate-800 bg-[#090e1a] p-3 text-slate-400">
              <div>Storage Directory:</div>
              <div className="mt-1 font-mono text-slate-200">{settings?.storage_path || "runs/module_a/phase7_react_app"}</div>
            </div>
          </CardBody>
        </Card>

        <Card>
          <CardHeader title="Processing & Module B Defaults" />
          <CardBody>
            <form onSubmit={handleSubmit(onSubmit)} className="space-y-3 text-xs">
              <div>
                <label className="text-slate-400">Gemini Model ID</label>
                <input
                  {...register("gemini_model")}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                />
              </div>
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className="text-slate-400">Window (s)</label>
                  <input
                    type="number"
                    step="0.5"
                    {...register("default_window_duration_s")}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="text-slate-400">Stride (s)</label>
                  <input
                    type="number"
                    step="0.5"
                    {...register("default_stride_s")}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="text-slate-400">Max Windows</label>
                  <input
                    type="number"
                    {...register("default_max_windows")}
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                  />
                </div>
              </div>
              <div>
                <label className="text-slate-400">Default ROI Mode</label>
                <select
                  {...register("default_roi_mode")}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                >
                  <option value="full_frame">Full Frame</option>
                  <option value="rectangle">Rectangle</option>
                  <option value="polygon">Polygon</option>
                  <option value="phase6_approved">Phase 6 Approved</option>
                </select>
              </div>
              <div>
                <label className="text-slate-400">Module B Endpoint URL (disabled until teammate spec)</label>
                <input
                  {...register("module_b_endpoint_url")}
                  placeholder="http://localhost:8001/api/events (future)"
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                />
              </div>

              {savedMsg && (
                <div className="flex items-center gap-2 text-emerald-400">
                  <CheckCircle2 className="h-4 w-4" /> {savedMsg}
                </div>
              )}

              <Button type="submit">
                <Save className="h-4 w-4" /> Save Defaults
              </Button>
            </form>
          </CardBody>
        </Card>
      </div>
    </div>
  );
}

