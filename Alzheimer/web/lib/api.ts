// Typed client of the FastAPI backend (backend/api.py). All risks are probabilities in [0, 1].

export type ModelCode = 'M0' | 'M1' | 'M2' | 'M3'
export type Band = 'low' | 'mid' | 'high'

export interface ModelInfo {
  code: ModelCode
  name: string
  short: string
  description: string
  persons_train?: number | null
}

export interface HorizonEstimate {
  days: number
  years: number
  label: string
  risk: number
  low: number | null
  high: number | null
  band: Band
  band_label: string
  cohort?: { n: number; share_below: number; counts: number[]; bin_width: number }
}

export interface Driver {
  feature: string
  label: string
  effect: number
  share: number
  direction: 'raises' | 'lowers'
}

export interface VisitValue {
  key: string
  label: string
  unit: string
  value: number | string | null
}

export interface Assessment {
  name: string
  visit: string
  model: ModelInfo
  best_model: ModelCode
  most_complete_model: ModelCode
  applicable_models: ModelInfo[]
  unavailable: Partial<Record<ModelCode, string>>
  horizons: HorizonEstimate[]
  primary_days: number
  by_model: Partial<Record<ModelCode, Array<{ days: number; risk: number; low: number | null; high: number | null; band: Band }>>>
  bands: { lower: number; upper: number; labels: Record<Band, string> }
  drivers: Driver[]
  summary: string
  comparison: null | {
    horizon_days: number
    note: string
    models: Array<{ code: ModelCode; name: string; short: string; risk: number; low: number; high: number; band: Band }>
  }
  values: VisitValue[]
  provenance: Record<string, string | number | null>
}

export interface QuickRisk {
  model: ModelCode
  horizon_days: number
  risk: number
  band: Band
  band_label: string
}

export interface PatientSummary {
  id: string
  name: string
  visit: string
  starred: boolean
  source: 'ADNI import' | 'Manual entry' | 'Other'
  rid: number | null
  age: number | null
  sex: 'Male' | 'Female' | null
  mmse: number | null
  mri_date: string | null
  risk: QuickRisk | null
}

export interface CognitivePoint { date: string; adas13: number | null; faq: number | null }
export interface MriPoint { date: string; hippo: number; icv: number; entor: number; field: '1.5T' | '3T' }

export interface PatientInput {
  name?: string
  visit: string
  mci_years: number
  sex: 'Male' | 'Female'
  age: number
  education: number
  mmse: number
  faq: number
  adas13: number
  ravlt: number
  mri_date?: string | null
  hv?: number | null
  icv?: number | null
  entor?: number | null
  field: '1.5T' | '3T'
  cog_history: CognitivePoint[]
  mri_history: MriPoint[]
  on_anti_amyloid?: boolean
}

export interface ImportResult {
  added: number
  updated: number
  rids: number
  skipped_train: number
  named: number
  imported_count: number
}

export interface Meta {
  models: ModelInfo[]
  horizons: Array<{ days: number; label: string }>
  primary_days: number
  bands: { lower: number; upper: number; labels: Record<Band, string> }
  training_cohort: boolean
  mri_max_age_days: number
  min_trend_span_days: number
  default_name_example: string
}

export interface TrainingRow {
  RID: number
  visits: number
  first_visit: string
  latest_visit: string
  age: number | null
  sex: string | null
  mmse: number | null
  adas13: number | null
  hippo_adj: number | null
  best_model: ModelCode | null
  converted?: boolean | null
}

export interface TrainingPage {
  total: number
  page: number
  page_size: number
  items: TrainingRow[]
  participants: number
  visits: number
}

export interface TrainingVisit {
  visit: string
  best_model: ModelCode | null
  age: number | null
  mmse: number | null
  faq: number | null
  adas13: number | null
  ravlt_delay: number | null
  hippo_adj: number | null
  entor: number | null
  adas13_slope: number | null
  hippo_slope: number | null
  mri_date: string | null
}

export interface TrainingParticipant {
  rid: number
  visit: string
  visits: TrainingVisit[]
  assessment: Assessment | null
  error: string | null
  participant: Omit<TrainingRow, 'RID'>
  trajectory: null | { points: Array<Record<string, number | string>>; caption: string }
}

export interface PerformanceRow {
  code: ModelCode
  h: number
  label: string
  auc_cv: number | null
  auc_test: number | null
  ipa: number | null
  nb: number | null
  brier: number | null
  pred_obs: number | null
  cal_slope: number | null
  persons: number | null
  persons_test: number | null
}

export interface ConfusionItem {
  model: ModelCode
  h: number
  cutoff: number
  cells: { tp: number; fp: number; fn: number; tn: number }
  rates: { sensitivity: number | null; specificity: number | null; ppv: number | null; npv: number | null; f1: number | null; flagged: number | null }
}

export interface Performance {
  models: ModelInfo[]
  horizons: Array<{ days: number; label: string }>
  primary_days: number
  cv: { folds: number; repeats: number }
  band_thresholds: [number, number]
  summary: { auc_cv: number | null; auc_test: number | null; pred_obs: number | null; training_patients: number }
  rows: PerformanceRow[]
  calibration: Record<string, Partial<Record<ModelCode, Array<{ group: number; predicted: number; observed: number }>>>>
  decision_curve: Record<string, Array<Record<string, number>>>
  confusion: { cv?: ConfusionItem[]; test?: ConfusionItem[] }
  repeat_mri: {
    overall: string | null
    test_note: string | null
    tiers: Record<string, Record<'cv' | 'test', { d_auc: number; auc_ci: [number, number]; d_nb: number; nb_ci: [number, number]; conclusion: string }>>
    margin_auc: number
    margin_nb: number
    sensitivity: Array<{ analysis: string; comparison: string; d_auc: number; lo: number; hi: number; rule: string }>
  }
}

type Count = { label: string; count: number }
type BinCount = { bin: string; count: number }

/** Summaries shared by both study-cohort sections. */
export interface CohortProfile {
  available: boolean
  median_age?: number | null
  median_mmse?: number | null
  mean_hippo?: number | null
  sex?: Count[]
  age?: BinCount[]
  mmse?: BinCount[]
  completeness?: Record<string, number>
}

/** ADNI training data (80%), first MCI visit with follow-up. */
export interface CohortSummary extends CohortProfile {
  participants?: number
  mci_visits?: number
  labelled_visits?: number
  patients_labelled?: number
  converted?: number
  longest_label?: string
  outcome?: Count[]
  medians_by_outcome?: Record<string, { age: number | null; mmse: number | null; hippo_adj: number | null }>
  diagnosis_timing?: Array<{ month: number; count: number }>
  quality_checks?: number
}

/** The clinician's own patients (ADNI imports + manual entries, training participants excluded). */
export interface PatientsCohort extends CohortProfile {
  patients?: number
  excluded_training?: number
  with_estimate?: number
  median_risk?: number | null
  source?: Count[]
  risk_band?: Count[]
  models?: Count[]
  risk?: BinCount[]
  first_visit?: string | null
  latest_visit?: string | null
}

export type FeedbackAgreement = 'Agree' | 'Partially Agree' | 'Disagree'
export interface FeedbackInput {
  patient_id?: string
  patient_label?: string
  visit_date?: string
  model_used?: string
  horizon_years?: number
  predicted_risk?: number | null
  agreement: FeedbackAgreement
  tags: string[]
  comment: string
}
export interface FeedbackItem extends FeedbackInput {
  id: string
  created_at: string
  status: 'Logged for review' | 'Flagged for follow-up'
}

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message)
    this.name = 'ApiError'
  }
}

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL?.trim() || 'http://127.0.0.1:8000').replace(/\/+$/, '')

function detailMessage(payload: unknown, status: number): string {
  if (payload && typeof payload === 'object' && 'detail' in payload) {
    const detail = (payload as { detail: unknown }).detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      // FastAPI validation errors: [{loc: [...], msg}]
      return detail
        .map((d) => (d && typeof d === 'object' && 'msg' in d ? `${(d as { loc?: unknown[] }).loc?.slice(1).join('.') ?? ''}: ${(d as { msg: string }).msg}` : String(d)))
        .join('; ')
    }
  }
  if (typeof payload === 'string' && payload.trim()) return payload
  return `Request failed (HTTP ${status})`
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const isForm = init.body instanceof FormData
  let res: Response
  try {
    res = await fetch(`${API_BASE_URL}/api${path}`, {
      ...init,
      headers: isForm ? init.headers : { 'Content-Type': 'application/json', ...init.headers },
      cache: 'no-store',
    })
  } catch {
    throw new ApiError(`Cannot reach the backend API at ${API_BASE_URL}. Start it with: python -m uvicorn backend.api:app --port 8000`, 0)
  }
  const payload = (res.headers.get('content-type') || '').includes('application/json')
    ? await res.json().catch(() => null)
    : await res.text().catch(() => null)
  if (!res.ok) throw new ApiError(detailMessage(payload, res.status), res.status)
  return payload as T
}

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) })
const qs = (params: Record<string, string | number | undefined | null>) => {
  const s = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== '') s.set(k, String(v))
  const text = s.toString()
  return text ? `?${text}` : ''
}

export const api = {
  meta: () => request<Meta>('/meta'),
  patients: (q?: string) => request<PatientSummary[]>(`/patients${qs({ q })}`),
  patient: (id: string, model?: string) =>
    request<{ patient: PatientSummary; assessment: Assessment }>(`/patients/${encodeURIComponent(id)}${qs({ model })}`),
  createPatient: (input: PatientInput) =>
    request<{ patient: PatientSummary; assessment: Assessment }>('/patients', json('POST', input)),
  predict: (input: PatientInput) => request<Assessment>('/predict', json('POST', input)),
  setStar: (id: string, starred: boolean) =>
    request<PatientSummary>(`/patients/${encodeURIComponent(id)}`, json('PATCH', { starred })),
  deletePatient: (id: string) => request<{ deleted: boolean }>(`/patients/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  importAdni: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<ImportResult>('/patients/import-adni', { method: 'POST', body: form })
  },
  trainingCohort: (params: { q?: string; page?: number; page_size?: number; outcome?: string; model?: string }) =>
    request<TrainingPage>(`/training-cohort${qs(params)}`),
  trainingParticipant: (rid: number, visit?: string, model?: string) =>
    request<TrainingParticipant>(`/training-cohort/${rid}${qs({ visit, model })}`),
  performance: () => request<Performance>('/performance'),
  cohort: () => request<CohortSummary>('/cohort'),
  patientsCohort: () => request<PatientsCohort>('/cohort/patients'),
  feedback: () => request<FeedbackItem[]>('/feedback'),
  submitFeedback: (input: FeedbackInput) => request<FeedbackItem>('/feedback', json('POST', input)),
}
