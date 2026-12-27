import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppShell } from "@/components/layout/AppShell";
import { OverviewPage } from "@/pages/OverviewPage";
import { LiveMonitoringPage } from "@/pages/LiveMonitoringPage";
import { VideoAnalysisPage } from "@/pages/VideoAnalysisPage";
import { RiskAssessmentsPage } from "@/pages/RiskAssessmentsPage";
import { EventHistoryPage } from "@/pages/EventHistoryPage";
import { AnalyticsPage } from "@/pages/AnalyticsPage";
import { ModuleBPage } from "@/pages/ModuleBPage";
import { SettingsPage } from "@/pages/SettingsPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 2000,
      retry: 1,
    },
  },
});

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/monitoring" element={<LiveMonitoringPage />} />
            <Route path="/analysis" element={<VideoAnalysisPage />} />
            <Route path="/assessments" element={<RiskAssessmentsPage />} />
            <Route path="/events" element={<EventHistoryPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/module-b" element={<ModuleBPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

