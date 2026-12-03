import type { HealthResponse, InvestigateResponse } from "../types/investigation";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/health`);
  if (!response.ok) {
    throw new Error(`Health check failed (HTTP ${response.status})`);
  }
  return (await response.json()) as HealthResponse;
}

export async function runInvestigation(question: string): Promise<InvestigateResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/investigate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });

  if (!response.ok) {
    let detail = `Request failed (HTTP ${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: unknown };
      if (typeof errBody.detail === "string" && errBody.detail.trim()) {
        detail = errBody.detail;
      }
    } catch {
      // Ignore JSON parse failures on non-JSON error responses.
    }
    throw new Error(detail);
  }

  return (await response.json()) as InvestigateResponse;
}
