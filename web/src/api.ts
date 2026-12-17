// Thin typed client for the reactorcore API. Every call rejects with an ApiError on HTTP errors.
import type {
  Flood, Geometry, JobStatus, Result, Scenario, Schema, SweepResult, Validation, WorthCurve,
} from "./types";

export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly path: string | null = null) {
    super(message);
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    let path: string | null = null;
    try {
      const body = await res.json();
      const detail = body.detail;
      if (typeof detail === "string") message = detail;
      else if (detail?.error) ({ error: message, path } = detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(message, res.status, path);
  }
  const type = res.headers.get("content-type") ?? "";
  if (type.includes("application/json")) return (await res.json()) as T;
  if (type.startsWith("text/")) return (await res.text()) as T;
  return (await res.blob()) as T;
}

function post<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export const api = {
  reference: () => request<Scenario>("/api/scenario/reference"),
  schema: () => request<Schema>("/api/schema"),
  validate: (scenario: Scenario, signal?: AbortSignal) =>
    post<Validation>("/api/validate", { scenario }, signal),
  geometry: (scenario: Scenario, signal?: AbortSignal) =>
    post<Geometry>("/api/geometry", { scenario }, signal),
  evaluate: (scenario: Scenario, signal?: AbortSignal) =>
    post<Result>("/api/evaluate", { scenario }, signal),
  worthCurve: (scenario: Scenario, n_points = 19, signal?: AbortSignal) =>
    post<WorthCurve>("/api/worth-curve", { scenario, n_points }, signal),
  flood: (scenario: Scenario, signal?: AbortSignal) => post<Flood>("/api/flood", { scenario }, signal),
  startSweep: (
    scenario: Scenario,
    x: { path: string; values: number[] },
    y: { path: string; values: number[] },
  ) => post<{ id: string }>("/api/sweep", { scenario, x, y }),
  job: (id: string) => request<JobStatus>(`/api/jobs/${id}`),
  cancelJob: (id: string) => request<JobStatus>(`/api/jobs/${id}`, { method: "DELETE" }),
  sweepResult: (id: string) => request<SweepResult>(`/api/jobs/${id}/result`),
  toToml: (scenario: Scenario) => post<string>("/api/scenario/toml", { scenario }),
  parseToml: (text: string) =>
    request<Scenario>("/api/scenario/parse", {
      method: "POST",
      headers: { "Content-Type": "text/plain" },
      body: text,
    }),
  exportZip: (scenario: Scenario) => post<Blob>("/api/export", { scenario }),
};
