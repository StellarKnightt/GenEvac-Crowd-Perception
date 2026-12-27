import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  BarChart3,
  Bell,
  Boxes,
  FileSearch,
  Film,
  LayoutDashboard,
  Radio,
  Settings,
  ShieldAlert,
  UserCheck,
} from "lucide-react";
import { api } from "@/services/api";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/monitoring", label: "Live Monitoring", icon: Radio },
  { to: "/analysis", label: "Video Analysis", icon: Film },
  { to: "/assessments", label: "Risk Assessments", icon: FileSearch },
  { to: "/events", label: "Event History", icon: Bell },
  { to: "/analytics", label: "Analytics", icon: BarChart3 },
  { to: "/module-b", label: "Module B Integration", icon: Boxes },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function AppShell() {
  const [clock, setClock] = useState(() => new Date().toLocaleTimeString());
  const { data: sys, isError } = useQuery({
    queryKey: ["system-status"],
    queryFn: api.getSystemStatus,
    refetchInterval: 10000,
  });

  useEffect(() => {
    const t = setInterval(() => setClock(new Date().toLocaleTimeString()), 1000);
    return () => clearInterval(t);
  }, []);

  return (
    <div className="flex min-h-screen bg-[#070b14] text-slate-100">
      {/* Sidebar */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800/80 bg-[#0a101d]">
        <div className="flex items-center gap-3 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600/20 text-blue-400 ring-1 ring-blue-500/40">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-wider text-white">GENEVAC</div>
            <div className="text-[11px] font-medium text-blue-400">Module A • Risk Engine</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors",
                  isActive
                    ? "bg-blue-600/15 text-blue-400 ring-1 ring-blue-500/30"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-100"
                )
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-slate-800/80 p-4 text-xs text-slate-400">
          <div className="flex items-center justify-between">
            <span>API Key</span>
            <span className={sys?.gemini_key_configured ? "text-emerald-400" : "text-red-400"}>
              {sys?.gemini_key_configured ? "Configured (.env)" : "Missing"}
            </span>
          </div>
          <div className="mt-1.5 flex items-center justify-between">
            <span>Module B</span>
            <span className="text-amber-400">Outbox Only</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between border-b border-slate-800/80 bg-[#0a101d]/80 px-6 backdrop-blur">
          <div className="flex items-center gap-4 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1">
              <span
                className={cn(
                  "h-2 w-2 rounded-full",
                  isError ? "bg-red-500" : "bg-emerald-400 animate-pulse"
                )}
              />
              {isError ? "Backend Offline" : "FastAPI Online"}
            </span>
          </div>

          <div className="flex items-center gap-4 text-xs text-slate-400">
            <span className="font-mono">{clock}</span>
            <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1 text-slate-200">
              <UserCheck className="h-3.5 w-3.5 text-blue-400" />
              <span>Academic Prototype</span>
            </div>
          </div>
        </header>

        <main className="flex-1 overflow-y-auto p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}

