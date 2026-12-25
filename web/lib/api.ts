export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type Filters = { contracts: string[]; internet: string[]; tenure: [number, number] };
export type Meta = {
  model_name: string; threshold: number; total: number; tenure_max: number;
  risk_thresholds: { medium: number; high: number };
  assumptions: { offer_cost: number; offer_success_rate: number; value_horizon_months: number };
  contracts: string[]; internet: string[];
};
export type Figure = { data: any[]; layout: Record<string, any> } | null;
export type Overview =
  | { count: 0; total: number }
  | {
      count: number; total: number;
      kpis: {
        total: number; pct_base: number; churned: number; churn_rate: number;
        high_risk: number; high_risk_share: number; revenue_at_risk: number; avg_high_revenue: number;
      };
      figures: { risk_donut: Figure; revenue_treemap: Figure; gain_curve: Figure; contract_churn: Figure };
    };

export type Table = { columns: { name: string; align: "left" | "right" }[]; rows: string[][] };
export type Analytics = { count: number; figures?: Record<"heatmap" | "distribution" | "scatter" | "internet" | "payment" | "tenure_band" | "tenure_curve" | "revenue", Figure> };
export type Subgroups = {
  pools: { test: string; all: string }; pool: "test" | "all"; groupings: string[]; grouping: string; threshold: number;
  summary: Table; table: Table; figures: { recall: Figure; calibration: Figure };
};

/** An error response from the API, with the message the server wrote for the user. */
export class ApiError extends Error {
  constructor(public status: number, public detail: string) { super(detail); }
}

// The signed-in user's token. Every request adds it; a 401 while signed in means the session ended.
let authToken: string | null = null;
let onSessionEnded: (() => void) | null = null;
export function setAuth(token: string | null, sessionEnded?: () => void) {
  authToken = token;
  if (sessionEnded) onSessionEnded = sessionEnded;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const isForm = init?.body instanceof FormData;
  const headers: Record<string, string> = { ...(isForm ? {} : { "Content-Type": "application/json" }), ...((init?.headers as Record<string, string>) ?? {}) };
  if (authToken) headers.Authorization = `Bearer ${authToken}`;
  const res = await fetch(`${API_URL}${path}`, { ...init, headers });
  if (!res.ok) {
    if (res.status === 401 && authToken) onSessionEnded?.();
    let detail = `${res.status} ${res.statusText}`;
    try { const body = await res.json(); if (typeof body.detail === "string") detail = body.detail; } catch { /* not JSON */ }
    throw new ApiError(res.status, detail);
  }
  return res as unknown as T;
}
async function json<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const res = (await request<Response>(path, {
    method: body === undefined ? "GET" : "POST",
    body: body === undefined ? undefined : JSON.stringify(body), signal,
  })) as Response;
  return res.json() as Promise<T>;
}

export const getMeta = () => json<Meta>("/dashboard/meta");
export const getOverview = (f: Filters, s?: AbortSignal) => json<Overview>("/dashboard/overview", f, s);
export const getCustomerIds = (f: Filters, s?: AbortSignal) =>
  json<{ count: number; ids: string[] }>("/dashboard/customers", f, s);
export const customerExists = async (id: string) =>
  (await json<{ exists: boolean }>(`/dashboard/customers/${encodeURIComponent(id)}/exists`)).exists;

export async function downloadFile(path: string, body: unknown, filename: string) {
  const res = (await request<Response>(path, { method: "POST", body: JSON.stringify(body) })) as Response;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}
export const downloadReport = (f: Filters) => downloadFile("/dashboard/export", f, "churn_intelligence_report.csv");
export const downloadCampaign = (f: Filters) => downloadFile("/dashboard/campaign/priority.csv", f, "campaign_priority.csv");

export const getAnalytics = (f: Filters, s?: AbortSignal) => json<Analytics>("/dashboard/analytics", f, s);
export const getSubgroups = (pool: "test" | "all", grouping: string | null, s?: AbortSignal) =>
  json<Subgroups>("/dashboard/subgroups", { pool, grouping }, s);

export type Strip = { customer_id: string; risk_level: "High" | "Medium" | "Low"; tenure_months: number; monthly_charges: number; churned: boolean };
export type Driver = { feature: string; description: string; impact: number };
export type Prediction = {
  strip: Strip; medium: number; high: number; figures: { gauge: Figure };
  facts: { churn_probability: number; monthly_charges: number; revenue_at_risk: number;
    profile: { contract: string; tenure_months: number }; drivers_up: Driver[]; drivers_down: Driver[] };
};
export type Explain = { strip: Strip; figures: { global: Figure; waterfall: Figure } };
export type Lever = { feature: string; label: string; current: string | number; options: { value: string | number; label: string }[] };
export type WhatIfLevers = { strip: Strip; levers: Lever[] };
export type WhatIfResult = { baseline: number; simulated: number; delta_pct: number; is_drop: boolean; annual_protected: number };
export type Campaign = {
  roi: { kpis: { label: string; value: string; unit: string; accent?: boolean }[]; priority?: Table };
  notices: { kind: "info" | "warning"; text: string }[];
  metrics: { label: string; value: string; help?: string }[];
  figure: Figure; strategies: Table; group: { customers: number; churned: number };
};
export type CampaignQuery = {
  filters: Filters; roi_offer_cost: number; roi_save_rate: number;
  pool: "test" | "all"; offer_cost: number; success_rate: number; horizon: number; threshold: number;
};

export const getPrediction = (id: string, s?: AbortSignal) => json<Prediction>(`/dashboard/customer/${encodeURIComponent(id)}/prediction`, undefined, s);
export const getExplain = (id: string, s?: AbortSignal) => json<Explain>(`/dashboard/customer/${encodeURIComponent(id)}/explain`, undefined, s);
export const getWhatIfLevers = (id: string, s?: AbortSignal) => json<WhatIfLevers>(`/dashboard/customer/${encodeURIComponent(id)}/whatif`, undefined, s);
export const simulateWhatIf = (id: string, values: Record<string, string | number>, s?: AbortSignal) =>
  json<WhatIfResult>(`/dashboard/customer/${encodeURIComponent(id)}/whatif`, { values }, s);
export const getCampaign = (q: CampaignQuery, s?: AbortSignal) => json<Campaign>("/dashboard/campaign", q, s);

export type Advisor = {
  strip: Strip; badge: string; notice: string | null; llm_configured?: boolean;
  drivers: { description: string; impact: number }[];
  rec: { priority: string; suggested_action: string; recommendation: string; expected_objective: string };
  scripts: { email: string; call: string };
};
export const getAdvisor = (id: string, s?: AbortSignal) => json<Advisor>(`/dashboard/customer/${encodeURIComponent(id)}/advisor`, undefined, s);
export const generateAdvisorLlm = async (id: string): Promise<Advisor> => {
  const res = (await request<Response>(`/dashboard/customer/${encodeURIComponent(id)}/advisor/llm`, { method: "POST" })) as Response;
  return res.json();
};
export const getContacts = (f: Filters, n: number, s?: AbortSignal) =>
  json<{ table: Table | null }>("/dashboard/advisor/contacts", { filters: f, n }, s);
export const downloadContacts = (f: Filters, n: number) =>
  downloadFile("/dashboard/advisor/contacts.csv", { filters: f, n }, "retention_recommendations.csv");
export function downloadText(text: string, filename: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

// ---- read-only pages ----
export type Delta = { text: string; positive: boolean };
export type MetricItem = { label: string; value: string; help?: string; delta?: Delta };
export type Comparison =
  | { missing: true }
  | { missing: false; defaults: { offer_cost: number; success_rate: number; horizon: number };
      notice: { kind: "info" | "success" | "warning"; text: string }; table: Table; spread_caption: string;
      figures: Record<"roc" | "pr" | "calibration" | "net" | "spearman" | "overlap", Figure> };
export const getComparison = (b: { offer_cost: number; success_rate: number; horizon: number }, s?: AbortSignal) =>
  json<Comparison>("/dashboard/comparison", b, s);

export type ModelCard = {
  model_name: string; trained_rows: string; threshold: string; features: number; trained_caption: string;
  training_data: string; feature_columns: string; performance: MetricItem[]; performance_caption: string;
  comparison: Table | null; assumptions: string; drivers: Table | null;
};
export const getModelCard = (s?: AbortSignal) => json<ModelCard>("/dashboard/model-card", undefined, s);

export type Experiments =
  | { empty: true }
  | { empty: false; table: Table; latest_title: string; models: Table; latest_text: string;
      params: { name: string; json: unknown }[]; trend: Figure };
export const getExperiments = (s?: AbortSignal) => json<Experiments>("/dashboard/monitoring/experiments", undefined, s);
export type Drift =
  | { empty: true }
  | { empty: false; count: number; warning: string | null; kpis: MetricItem[]; psi_figure: Figure; table: Table;
      features: string[]; feature: string; feature_figure: Figure;
      prediction: { metrics: MetricItem[]; caption: string } | null };
export const getDrift = (source: "sidebar" | "test" | "upload", f: Filters, feature: string | null, s?: AbortSignal, uploadId?: string) =>
  json<Drift>("/dashboard/monitoring/drift", { source, filters: f, feature, upload_id: uploadId }, s);

export type Survival = {
  groups: string[]; curve_figure: Figure; survival_table: Table; value_title: string; value_figure: Figure;
  value_table: Table; value_caption: string;
  customer: { title: string; state: "churned" | "end" | "ok"; kpis?: MetricItem[]; caption?: string };
};
export const getSurvival = (b: { group: string; horizon: number; customer_id: string }, s?: AbortSignal) =>
  json<Survival>("/dashboard/survival", b, s);
export type Personas = {
  overall: string; table: Table; figures: Record<"churn" | "revenue" | "bubble" | "heatmap", Figure>;
  customer: { title: string; persona: string; churn_rate: string; size: string; focus: string };
};
export const getPersonas = (b: { k: number; customer_id: string }, s?: AbortSignal) => json<Personas>("/dashboard/personas", b, s);
export const getSilhouette = (s?: AbortSignal) => json<{ figure: Figure }>("/dashboard/personas/silhouette", undefined, s);
export const downloadPersonas = (k: number, customer_id: string) =>
  downloadFile("/dashboard/personas/customers.csv", { k, customer_id }, "customer_personas.csv");
export type Report = { filter_text: string; kpis: Table; findings: string[]; pdf_b64: string; xlsx_b64: string;
  contact: { count: number; table: Table } | null };
export const prepareReport = (b: { filters: Filters; levels: string[]; top_n: number }) =>
  json<Report>("/dashboard/reports/prepare", b);
export function downloadBase64(b64: string, mime: string, filename: string) {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

// ---- Upload & Score ----
export type UploadResult = {
  upload_id: string; count: number; has_labels: boolean;
  kpis: { label: string; value: string; sub: string; color: string }[];
  performance: { metrics: MetricItem[]; caption: string } | null;
  figures: { donut: Figure; treemap: Figure } | null;
  ids: string[]; contacts: { candidates: number; max: number; default: number };
};
async function postFile<T>(path: string, file: File): Promise<T> {
  const body = new FormData();
  body.append("file", file);
  return ((await request<Response>(path, { method: "POST", body })) as Response).json();
}
export const uploadScore = (file: File) => postFile<UploadResult>("/dashboard/upload/score", file);
export const uploadForDrift = (file: File) => postFile<{ upload_id: string; count: number }>("/dashboard/monitoring/upload", file);
export const getUploadInfo = (s?: AbortSignal) => json<{ max_rows: number; required_columns: string }>("/dashboard/upload/info", undefined, s);
export type UploadCustomer = {
  metrics: MetricItem[]; figure: Figure;
  rec: { source: string; priority: string; recommendation: string; suggested_action: string; expected_objective: string };
};
export const getUploadCustomer = (uid: string, cid: string, s?: AbortSignal) =>
  json<UploadCustomer>(`/dashboard/upload/${uid}/customer/${encodeURIComponent(cid)}`, undefined, s);
export const getUploadContacts = (uid: string, n: number, s?: AbortSignal) =>
  json<{ table: Table | null }>(`/dashboard/upload/${uid}/contacts`, { n }, s);
export const downloadUploadContacts = (uid: string, n: number) =>
  downloadFile(`/dashboard/upload/${uid}/contacts.csv`, { n }, "upload_recommendations.csv");
export const downloadUploadScores = (uid: string) => downloadFile(`/dashboard/upload/${uid}/scores.csv`, {}, "upload_scores.csv");
export async function downloadSample() {
  const res = (await request<Response>("/dashboard/upload/sample.csv")) as Response;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url; a.download = "sample_customers.csv"; a.click();
  URL.revokeObjectURL(url);
}

// ---- Sign-in ----
export const getAuthStatus = (s?: AbortSignal) => json<{ required: boolean }>("/auth/status", undefined, s);
export const signIn = (username: string, password: string) =>
  json<{ token: string; user: string; expires_in: number }>("/auth/login", { username, password });
export const whoAmI = (s?: AbortSignal) => json<{ user: string }>("/auth/me", undefined, s);
