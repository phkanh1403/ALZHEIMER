export type Sex = "Male" | "Female" | string;
export type ModelCode = "M0" | "M1" | "M2" | "M3" | string;
export type HorizonYears = 1 | 2 | 3;

export interface HistoryPoint {
  date?: string;
  visit?: string;
  mmse?: number | null;
  faq?: number | null;
  adas13?: number | null;
  ravlt?: number | null;
  hv?: number | null;
  icv?: number | null;
  entor?: number | null;
  field?: string | null;
  [key: string]: unknown;
}

export interface PatientInput {
  patient_id?: string;
  name?: string;
  visit: string; // "YYYY-MM-DD"
  mci_years: number;
  sex: Sex;
  age: number;
  education: number;
  mmse: number;
  faq: number;
  adas13: number;
  ravlt: number;
  mri_date?: string | null;
  hv?: number | null;
  icv?: number | null;
  entor?: number | null;
  field?: string | null;
  cog_history?: HistoryPoint[];
  mri_history?: HistoryPoint[];
  starred?: boolean;
  on_anti_amyloid?: boolean;
}

export interface PatientRecord extends PatientInput {
  id: string;
  created_at?: string;
  updated_at?: string;
  latest_risk?: PredictResponse | null;
}

export interface RiskHorizonEstimate {
  probability: number; // 0..1 hoặc % tùy backend chuẩn hóa
  ci_low?: number | null;
  ci_high?: number | null;
  risk_band?: "Low" | "Moderate" | "High" | string;
}

export interface PredictResponse {
  status?: string;
  patient_id?: string;
  best_model: {
    code: ModelCode;
    name: string;
    description?: string;
  };
  applicable_models: ModelCode[];
  unavailable_reasons?: Record<string, string>;
  risks: {
    "1_year": number | RiskHorizonEstimate;
    "2_year": number | RiskHorizonEstimate;
    "3_year": number | RiskHorizonEstimate;
  };
  trajectory_curve?: Array<{
    days: number;
    years: number;
    risk: number;
    ci_low?: number;
    ci_high?: number;
  }>;
  risk_drivers?: Array<{
    feature: string;
    label?: string;
    contribution: number;
    direction?: "increase" | "decrease";
  }>;
  extracted_features?: Record<string, unknown>;
}

export interface ModelPerformanceRow {
  code: ModelCode;
  name: string;
  horizon_days?: number;
  horizon_years?: HorizonYears;
  auc_cv?: number | null;
  auc_test?: number | null;
  brier?: number | null;
  oe_ratio?: number | null;
  calibration_slope?: number | null;
  n_patients?: number | null;
  [key: string]: unknown;
}

export interface ModelPerformanceResponse {
  models?: Record<string, [string, string] | { name: string; description: string }>;
  metrics?: ModelPerformanceRow[];
  summary?: {
    auc_2y_cv?: number;
    held_out_auc?: number;
    pred_obs_ratio?: number;
    training_patients?: number;
  };
  available_files?: string[];
  [key: string]: unknown;
}

export interface CohortSummaryResponse {
  total_patients?: number;
  conversion_rate?: number;
  mean_age?: number;
  mean_mmse?: number;
  mean_hv?: number;
  sex_breakdown?: Array<{ label: string; count: number }>;
  outcome_breakdown?: Array<{ label: string; count: number }>;
  age_distribution?: Array<{ bin: string; count: number }>;
  mmse_distribution?: Array<{ bin: string; count: number }>;
  [key: string]: unknown;
}

export type FeedbackAgreement = "Agree" | "Partially Agree" | "Disagree";
export type FeedbackStatus = "Logged for review" | "Flagged for follow-up" | "Resolved";

export interface ClinicianFeedbackInput {
  patient_id?: string;
  patient_label?: string;
  visit_date?: string;
  model_used?: ModelCode;
  horizon_years?: HorizonYears;
  predicted_risk?: number | null;
  agreement: FeedbackAgreement;
  tags?: string[];
  caveats?: string[];
  comment: string;
  clinician_name?: string;
}

export interface ClinicianFeedbackItem extends ClinicianFeedbackInput {
  id: string;
  created_at: string;
  status: FeedbackStatus;
}

export class ApiError extends Error {
  status: number;
  details: unknown;

  constructor(message: string, status: number, details: unknown = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.details = details;
  }
}

const RAW_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.trim() || "http://localhost:8000";
const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;

  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers || {}),
      },
      cache: init?.cache ?? "no-store",
    });
  } catch (err) {
    throw new ApiError(
      `Không thể kết nối tới Backend API (${API_BASE_URL}). Hãy kiểm tra xem server FastAPI đã chạy chưa.`,
      0,
      err
    );
  }

  const contentType = res.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const payload = isJson ? await res.json().catch(() => null) : await res.text().catch(() => null);

  if (!res.ok) {
    const detailMessage =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? typeof (payload as { detail: unknown }).detail === "string"
          ? (payload as { detail: string }).detail
          : JSON.stringify((payload as { detail: unknown }).detail)
        : typeof payload === "string" && payload.trim().length > 0
          ? payload
          : `Yêu cầu API thất bại (HTTP ${res.status})`;

    throw new ApiError(detailMessage, res.status, payload);
  }

  return payload as T;
}

// --- 1. Health & Prediction ---

export async function checkApiHealth(): Promise<{ status: string; [key: string]: unknown }> {
  try {
    return await requestJson("/health");
  } catch {
    return await requestJson("/api/health");
  }
}

export async function predictPatientRisk(payload: PatientInput): Promise<PredictResponse> {
  return requestJson<PredictResponse>("/api/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

// --- 2. Model Performance & Study Cohort ---

export async function getModelPerformance(): Promise<ModelPerformanceResponse> {
  return requestJson<ModelPerformanceResponse>("/api/performance");
}

export async function getStudyCohort(): Promise<CohortSummaryResponse> {
  return requestJson<CohortSummaryResponse>("/api/cohort");
}

// --- 3. Patient Management & Import ---

export async function listPatients(query?: string): Promise<PatientRecord[]> {
  const qs = query && query.trim() ? `?q=${encodeURIComponent(query.trim())}` : "";
  const data = await requestJson<PatientRecord[] | { patients: PatientRecord[] }>(
    `/api/patients${qs}`
  );
  return Array.isArray(data) ? data : data.patients || [];
}

export async function upsertPatient(payload: PatientInput): Promise<PatientRecord> {
  return requestJson<PatientRecord>("/api/patients", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function toggleStarPatient(patientId: string, starred: boolean): Promise<PatientRecord> {
  return requestJson<PatientRecord>(`/api/patients/${encodeURIComponent(patientId)}`, {
    method: "PATCH",
    body: JSON.stringify({ starred }),
  });
}

export async function deletePatient(patientId: string): Promise<{ deleted: boolean; id?: string }> {
  return requestJson<{ deleted: boolean; id?: string }>(
    `/api/patients/${encodeURIComponent(patientId)}`,
    {
      method: "DELETE",
    }
  );
}

export async function importAdniZip(file: File): Promise<{ imported_count: number; [key: string]: unknown }> {
  const url = `${API_BASE_URL}/api/patients/import-adni`;
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(url, {
    method: "POST",
    body: formData,
  });

  const data = await res.json().catch(() => null);
  if (!res.ok) {
    throw new ApiError(
      (data && typeof data === "object" && "detail" in data && String(data.detail)) ||
        `Import ADNI thất bại (HTTP ${res.status})`,
      res.status,
      data
    );
  }
  return data;
}

// --- 4. Clinician Feedback (với fallback localStorage nếu backend chưa gắn endpoint feedback) ---

const LOCAL_FEEDBACK_KEY = "mci_dementia_risk_clinician_feedback_v1";

function readLocalFeedback(): ClinicianFeedbackItem[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(LOCAL_FEEDBACK_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeLocalFeedback(items: ClinicianFeedbackItem[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(LOCAL_FEEDBACK_KEY,
  
