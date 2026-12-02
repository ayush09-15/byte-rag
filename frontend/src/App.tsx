import { useCallback, useEffect, useState } from "react";

interface HealthResponse {
  status: "ok";
  service: string;
  environment: string;
  version: string;
}

type HealthState =
  | { kind: "loading" }
  | { kind: "healthy"; data: HealthResponse }
  | { kind: "error"; message: string };

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export default function App() {
  const [health, setHealth] = useState<HealthState>({ kind: "loading" });

  const checkHealth = useCallback(async () => {
    setHealth({ kind: "loading" });
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/health`);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data: HealthResponse = await response.json();
      setHealth({ kind: "healthy", data });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Backend unreachable";
      setHealth({ kind: "error", message });
    }
  }, []);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
      <section className="w-full max-w-2xl rounded-2xl border border-slate-800 bg-slate-900/70 p-8 shadow-xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <span className="inline-flex items-center rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-300">
              RAG-Quest 2026 • Project Foundation
            </span>
            <h1 className="mt-3 text-3xl font-semibold tracking-tight text-white">
              BYTE
            </h1>
            <p className="mt-1 text-sm text-slate-400">
              Multi-source enterprise investigation chatbot workspace.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void checkHealth()}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors cursor-pointer"
          >
            Refresh Health
          </button>
        </div>

        <div className="mt-6 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
              Backend API Status
            </span>
            {health.kind === "loading" && (
              <span className="text-xs text-slate-400">Checking /api/v1/health...</span>
            )}
            {health.kind === "healthy" && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                {health.data.status.toUpperCase()}
              </span>
            )}
            {health.kind === "error" && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-300">
                <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
                UNAVAILABLE ({health.message})
              </span>
            )}
          </div>

          {health.kind === "healthy" && (
            <dl className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
              <div className="rounded-lg bg-slate-900/80 p-3">
                <dt className="text-slate-400">Service</dt>
                <dd className="mt-1 font-medium text-slate-100">{health.data.service}</dd>
              </div>
              <div className="rounded-lg bg-slate-900/80 p-3">
                <dt className="text-slate-400">Environment</dt>
                <dd className="mt-1 font-medium text-slate-100">{health.data.environment}</dd>
              </div>
              <div className="rounded-lg bg-slate-900/80 p-3">
                <dt className="text-slate-400">Version</dt>
                <dd className="mt-1 font-medium text-slate-100">{health.data.version}</dd>
              </div>
            </dl>
          )}
        </div>
      </section>
    </main>
  );
}
