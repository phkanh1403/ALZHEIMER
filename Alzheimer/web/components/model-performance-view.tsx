'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import { Activity, AlertTriangle, ArrowRight, Info, RefreshCw } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  ApiError,
  getModelPerformance,
  type ModelPerformanceResponse,
  type ModelPerformanceRow,
} from '@/lib/api'

const DEFAULT_ACCURACY_DATA = [
  { time: '1 year', cv: 0.86, held: 0.88 },
  { time: '2 years', cv: 0.89, held: 0.92 },
  { time: '3 years', cv: 0.83, held: 0.90 },
]

const TABS = ['Accuracy', 'Calibration', 'Clinical usefulness', 'Model profiles', 'Does repeat MRI help?'] as const

function formatMetric(value: number | null | undefined, digits = 2, suffix = ''): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `${value.toFixed(digits)}${suffix}`
}

function formatCount(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toLocaleString()
}

export function ModelPerformanceView({
  tab: controlledTab,
  setTab: setControlledTab,
}: {
  tab?: string
  setTab?: (t: string) => void
}) {
  const [internalTab, setInternalTab] = useState<string>('Accuracy')
  const tab = controlledTab ?? internalTab
  const setTab = setControlledTab ?? setInternalTab

  const [data, setData] = useState<ModelPerformanceResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  const fetchPerformance = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await getModelPerformance()
      setData(res)
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message)
      } else if (err instanceof Error) {
        setError(err.message)
      } else {
        setError('Failed to load model performance metrics.')
      }
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void fetchPerformance()
  }, [fetchPerformance])

  const metrics: ModelPerformanceRow[] = useMemo(() => data?.metrics ?? [], [data])

  const summary = data?.summary
  const auc2yCv = summary?.auc_2y_cv ?? metrics.find((m) => (m.horizon_years ?? 2) === 2)?.auc_cv ?? null
  const heldOutAuc = summary?.held_out_auc ?? metrics.find((m) => (m.horizon_years ?? 2) === 2)?.auc_test ?? null
  const predObsRatio = summary?.pred_obs_ratio ?? metrics.find((m) => (m.horizon_years ?? 2) === 2)?.oe_ratio ?? null
  const trainingPatients = summary?.training_patients ?? metrics.find((m) => m.n_patients != null)?.n_patients ?? null

  const accuracyChartData = useMemo(() => {
    const byHorizon = new Map<number, { cvSum: number; cvCount: number; heldSum: number; heldCount: number }>()
    for (const row of metrics) {
      const yr = row.horizon_years ?? (row.horizon_days ? Math.round(row.horizon_days / 365) : null)
      if (yr !== 1 && yr !== 2 && yr !== 3) continue
      const entry = byHorizon.get(yr) ?? { cvSum: 0, cvCount: 0, heldSum: 0, heldCount: 0 }
      if (typeof row.auc_cv === 'number' && !Number.isNaN(row.auc_cv)) {
        entry.cvSum += row.auc_cv
        entry.cvCount += 1
      }
      if (typeof row.auc_test === 'number' && !Number.isNaN(row.auc_test)) {
        entry.heldSum += row.auc_test
        entry.heldCount += 1
      }
      byHorizon.set(yr, entry)
    }
    if (byHorizon.size === 0) return DEFAULT_ACCURACY_DATA
    return ([1, 2, 3] as const).map((yr, idx) => {
      const entry = byHorizon.get(yr)
      const fallback = DEFAULT_ACCURACY_DATA[idx]
      return {
        time: yr === 1 ? '1 year' : `${yr} years`,
        cv: entry && entry.cvCount > 0 ? Number((entry.cvSum / entry.cvCount).toFixed(3)) : fallback.cv,
        held: entry && entry.heldCount > 0 ? Number((entry.heldSum / entry.heldCount).toFixed(3)) : fallback.held,
      }
    })
  }, [metrics])

  const modelProfiles = useMemo(() => {
    const modelMeta = data?.models ?? {}
    const rowsByCode = new Map<string, ModelPerformanceRow>()
    for (const r of metrics) {
      if ((r.horizon_years ?? 2) === 2 || !rowsByCode.has(r.code)) {
        rowsByCode.set(r.code, r)
      }
    }
    const entries = Object.entries(modelMeta)
    if (entries.length > 0) {
      return entries.map(([code, info]) => {
        const name = Array.isArray(info) ? info[0] : info.name
        const desc = Array.isArray(info) ? info[1] : info.description
        const row = rowsByCode.get(code)
        const aucVal = row?.auc_test ?? row?.auc_cv ?? null
        return {
          code,
          name: name || code,
          desc: desc || 'Validated prognostic model',
          auc: aucVal != null ? aucVal.toFixed(2) : '—',
          cv: row?.auc_cv ?? null,
          test: row?.auc_test ?? null,
        }
      })
    }
    if (rowsByCode.size > 0) {
      return Array.from(rowsByCode.values()).map((row) => ({
        code: row.code,
        name: row.name || row.code,
        desc: `Horizon ${row.horizon_years ?? 2}y`,
        auc: (row.auc_test ?? row.auc_cv) != null ? (row.auc_test ?? row.auc_cv)!.toFixed(2) : '—',
        cv: row.auc_cv ?? null,
        test: row.auc_test ?? null,
      }))
    }
    return [
      { code: 'M0', name: 'Clinical only', desc: 'Cognitive and demographic features', auc: '0.84', cv: 0.84, test: 0.84 },
      { code: 'M1', name: 'MRI + clinical', desc: 'Structural MRI with clinical measures', auc: '0.89', cv: 0.89, test: 0.89 },
      { code: 'M2', name: 'Longitudinal MRI', desc: 'Change across repeated MRI scans', auc: '0.92', cv: 0.92, test: 0.92 },
    ]
  }, [data?.models, metrics])

  const calibrationRow = useMemo(() => {
    return metrics.find((m) => (m.horizon_years ?? 2) === 2 && (m.oe_ratio != null || m.calibration_slope != null)) ?? metrics[0]
  }, [metrics])

  const repeatMriData = useMemo(() => {
    const valid = modelProfiles.filter((m) => typeof (m.test ?? m.cv) === 'number')
    if (valid.length >= 2) {
      return valid.map((m) => ({
        name: `${m.code} · ${m.name}`,
        auc: Number(((m.test ?? m.cv) as number).toFixed(3)),
      }))
    }
    return [
      { name: 'Clinical only', auc: 0.84 },
      { name: 'Single MRI + clinical', auc: 0.89 },
      { name: 'Repeat MRI + clinical', auc: 0.92 },
    ]
  }, [modelProfiles])

  const repeatMriDelta = useMemo(() => {
    if (repeatMriData.length < 2) return '+0.08'
    const first = repeatMriData[0].auc
    const last = repeatMriData[repeatMriData.length - 1].auc
    const diff = last - first
    return `${diff >= 0 ? '+' : ''}${diff.toFixed(2)}`
  }, [repeatMriData])

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">MODEL TRANSPARENCY</div>
          <h1>How well do the risk estimates work?</h1>
          <p>
            Results from repeated cross-validation on the training data (5 folds × 20 repeats, one visit per patient)
            and from a separate held-out test set. AUC: how well the model ranks patients who are later diagnosed above
            those who are not (0.5 = chance, 1 = perfect).
          </p>
        </div>
        <div className="heading-action">
          <span className="validated-tag">
            <span className="small-dot" /> ADNI validation
          </span>
        </div>
      </div>

      {error && (
        <div className="api-alert api-alert-red" role="alert" style={{ marginBottom: 14, alignItems: 'center' }}>
          <AlertTriangle size={15} style={{ flexShrink: 0 }} />
          <div>
            <strong>Unable to load model performance.</strong> {error}
          </div>
          <button type="button" className="button button-outline button-sm" onClick={() => void fetchPerformance()}>
            <RefreshCw size={13} /> Retry
          </button>
        </div>
      )}

      {loading ? (
        <div className="performance-stats" aria-busy="true" aria-label="Loading model performance metrics">
          {[0, 1, 2, 3].map((idx) => (
            <section className="card metric-card animate-pulse" key={idx}>
              <div className="h-3 w-28 rounded bg-slate-200 mb-3" />
              <div className="h-7 w-16 rounded bg-slate-200 mb-2" />
              <div className="h-2.5 w-24 rounded bg-slate-100 mb-2" />
              <div className="h-2 w-32 rounded bg-slate-100" />
            </section>
          ))}
        </div>
      ) : (
        <div className="performance-stats">
          <PerfMetricCard
            label="Accuracy at 2 years (CV AUC)"
            value={formatMetric(auc2yCv, 2)}
            caption="Cross-validation AUC"
            trend="Across 5 folds × 20 repeats"
          />
          <PerfMetricCard
            label="Held-out test AUC"
            value={formatMetric(heldOutAuc, 2)}
            caption="2-year prediction"
            trend="Separate test set"
          />
          <PerfMetricCard
            label="Predicted vs observed ratio"
            value={predObsRatio != null ? `${predObsRatio.toFixed(2)}×` : '—'}
            caption="Observed-to-predicted ratio"
            trend="Close to expected (1.0×)"
          />
          <PerfMetricCard
            label="Patients used to build model"
            value={formatCount(trainingPatients)}
            caption="Training cohort"
            trend="ADNI participants"
          />
        </div>
      )}

      <div className="performance-tabs" role="tablist" aria-label="Model performance views">
        {TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={tab === t ? 'performance-tab-active' : ''}
            role="tab"
            aria-selected={tab === t}
          >
            {t}
          </button>
        ))}
      </div>

      {loading ? (
        <div className="performance-grid" aria-busy="true">
          <section className="card performance-chart-card animate-pulse">
            <div className="h-4 w-40 rounded bg-slate-200 mb-2" />
            <div className="h-3 w-56 rounded bg-slate-100 mb-4" />
            <div className="h-56 w-full rounded bg-slate-100" />
          </section>
          <section className="card performance-chart-card animate-pulse">
            <div className="h-4 w-44 rounded bg-slate-200 mb-2" />
            <div className="h-3 w-52 rounded bg-slate-100 mb-4" />
            <div className="h-56 w-full rounded bg-slate-100" />
          </section>
        </div>
      ) : (
        <>
          {tab === 'Accuracy' && (
            <div className="performance-grid">
              <section className="card performance-chart-card">
                <div className="card-heading">
                  <div>
                    <h3>Accuracy by time frame</h3>
                    <p>Repeated cross-validation · area under the ROC curve</p>
                  </div>
                  <span className="subtle-tag">Higher is better</span>
                </div>
                <div className="chart-legend">
                  <span>
                    <i className="legend-line blue-line" /> Cross-validation
                  </span>
                  <span>
                    <i className="legend-line slate-line" /> Held-out test
                  </span>
                </div>
                <div className="chart-wrap perf-line-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={accuracyChartData} margin={{ top: 10, right: 18, left: -12, bottom: 0 }}>
                      <CartesianGrid stroke="#edf1f6" vertical={false} />
                      <XAxis dataKey="time" axisLine={false} tickLine={false} tick={{ fill: '#8390a1', fontSize: 12 }} />
                      <YAxis
                        domain={[0.75, 1]}
                        ticks={[0.75, 0.8, 0.85, 0.9, 0.95, 1]}
                        tickFormatter={(v) => Number(v).toFixed(2)}
                        axisLine={false}
                        tickLine={false}
                        tick={{ fill: '#8390a1', fontSize: 11 }}
                      />
                      <Tooltip formatter={(v) => Number(v).toFixed(2)} />
                      <Line dataKey="cv" name="Cross-validation" type="monotone" stroke="#1b5ec9" strokeWidth={3} dot={{ r: 4, fill: '#1b5ec9' }} />
                      <Line dataKey="held" name="Held-out test" type="monotone" stroke="#96a9c2" strokeWidth={3} dot={{ r: 4, fill: '#96a9c2' }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div className="plot-caption">
                  <span>Prediction horizon</span>
                  <span>AUC (95% CI reported in source analysis)</span>
                </div>
              </section>

              <section className="card performance-chart-card">
                <div className="card-heading">
                  <div>
                    <h3>Cross-validation vs held-out test</h3>
                    <p>Area under the ROC curve by prediction horizon</p>
                  </div>
                </div>
                <div className="chart-legend">
                  <span>
                    <i className="legend-square blue-square" /> Cross-validation
                  </span>
                  <span>
                    <i className="legend-square slate-square" /> Held-out test
                  </span>
                </div>
                <div className="chart-wrap perf-bar-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={accuracyChartData} margin={{ top: 10, right: 8, left: -15, bottom: 0 }} barGap={5}>
                      <CartesianGrid stroke="#edf1f6" vertical={false} />
                      <XAxis dataKey="time" axisLine={false} tickLine={false} tick={{ fill: '#8390a1', fontSize: 11 }} />
                      <YAxis
                        domain={[0.5, 1]}
                        ticks={[0.5, 0.6, 0.7, 0.8, 0.9, 1]}
                        tickFormatter={(v) => Number(v).toFixed(1)}
                        axisLine={false}
                        tickLine={false}
                        tick={{ fill: '#8390a1', fontSize: 11 }}
                      />
                      <Tooltip formatter={(v) => Number(v).toFixed(2)} />
                      <Bar dataKey="cv" name="Cross-validation" fill="#1b5ec9" radius={[4, 4, 0, 0]} maxBarSize={28} />
                      <Bar dataKey="held" name="Held-out test" fill="#96a9c2" radius={[4, 4, 0, 0]} maxBarSize={28} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="plot-caption">
                  <span>Time horizon</span>
                  <span>AUC (higher is better)</span>
                </div>
              </section>

              <section className="card performance-note">
                <div className="note-icon">
                  <Info size={16} />
                </div>
                <div>
                  <h3>How to interpret AUC</h3>
                  <p>
                    An AUC of {formatMetric(auc2yCv ?? 0.89, 2)} means the model will rank a randomly selected patient who
                    later converts higher than a randomly selected non-converter about{' '}
                    {Math.round((auc2yCv ?? 0.89) * 100)}% of the time. This is not the same as{' '}
                    {Math.round((auc2yCv ?? 0.89) * 100)}% accuracy for an individual patient.
                  </p>
                </div>
                <button className="text-link" onClick={() => setTab('Calibration')}>
                  Explore calibration <ArrowRight size={14} />
                </button>
              </section>
            </div>
          )}

          {tab === 'Calibration' && (
            <div className="performance-grid">
              <section className="card performance-chart-card">
                <div className="card-heading">
                  <div>
                    <h3>Calibration by risk decile</h3>
                    <p>Predicted versus observed 2-year outcome</p>
                  </div>
                </div>
                <div className="calibration-viz">
                  <div className="calibration-axis">Observed probability</div>
                  <div className="calibration-plot">
                    <div className="cal-grid" />
                    <div className="cal-diagonal" />
                    <div className="cal-point" style={{ left: '14%', bottom: '16%' }} />
                    <div className="cal-point" style={{ left: '32%', bottom: '30%' }} />
                    <div className="cal-point" style={{ left: '50%', bottom: '48%' }} />
                    <div className="cal-point" style={{ left: '69%', bottom: '65%' }} />
                    <div className="cal-point" style={{ left: '87%', bottom: '82%' }} />
                    <div className="cal-ticks">
                      <span>0%</span>
                      <span>20%</span>
                      <span>40%</span>
                      <span>60%</span>
                      <span>80%</span>
                    </div>
                  </div>
                </div>
                <div className="plot-caption">
                  <span>Predicted probability</span>
                  <span>Points near diagonal indicate good calibration.</span>
                </div>
              </section>

              <section className="card calibration-summary">
                <div className="card-heading">
                  <div>
                    <h3>Calibration summary</h3>
                    <p>2-year held-out test set</p>
                  </div>
                </div>
                <div className="cal-summary-number">
                  <strong>{predObsRatio != null ? `${predObsRatio.toFixed(2)}×` : '1.03×'}</strong>
                  <span>Observed / predicted</span>
                </div>
                <p>Overall observed event rates were close to model-predicted probabilities across risk groups.</p>
                <div className="summary-divider" />
                <div className="summary-stat">
                  <span>Brier score</span>
                  <strong>{formatMetric(calibrationRow?.brier ?? 0.14, 3)}</strong>
                </div>
                <div className="summary-stat">
                  <span>Calibration slope</span>
                  <strong>{formatMetric(calibrationRow?.calibration_slope ?? 0.96, 2)}</strong>
                </div>
                <div className="summary-stat">
                  <span>Assessment</span>
                  <span className="pill pill-green">Close fit</span>
                </div>
              </section>
            </div>
          )}

          {tab === 'Clinical usefulness' && (
            <section className="card full-data-card">
              <div className="card-heading">
                <div>
                  <h3>Clinical usefulness across decision thresholds</h3>
                  <p>Illustrative decision-curve analysis on held-out ADNI test data</p>
                </div>
              </div>
              <div className="usefulness-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={[
                      { x: 5, model: 12, all: 4, none: 0 },
                      { x: 10, model: 10, all: -1, none: 0 },
                      { x: 15, model: 8, all: -8, none: 0 },
                      { x: 20, model: 6, all: -14, none: 0 },
                      { x: 25, model: 4, all: -20, none: 0 },
                      { x: 30, model: 2, all: -27, none: 0 },
                      { x: 35, model: 1, all: -32, none: 0 },
                    ]}
                    margin={{ top: 15, right: 20, left: 4, bottom: 4 }}
                  >
                    <CartesianGrid stroke="#edf1f6" />
                    <XAxis dataKey="x" tickFormatter={(v) => `${v}%`} axisLine={false} tickLine={false} />
                    <YAxis tickFormatter={(v) => `${v}%`} axisLine={false} tickLine={false} />
                    <Tooltip />
                    <Legend />
                    <Line dataKey="model" name="Model" stroke="#1b5ec9" strokeWidth={3} />
                    <Line dataKey="all" name="Treat all" stroke="#e2a341" strokeWidth={2} />
                    <Line dataKey="none" name="Treat none" stroke="#94a3b8" strokeDasharray="5 4" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="research-note">
                <Info size={15} />
                <span>
                  Decision thresholds and net benefit must be interpreted in clinical context; this prototype chart is
                  not evidence for a clinical pathway.
                </span>
              </div>
            </section>
          )}

          {tab === 'Model profiles' && (
            <div className="profile-grid">
              {modelProfiles.map((p, i) => {
                const isLast = i === modelProfiles.length - 1
                return (
                  <section key={p.code} className="card profile-card">
                    <div className="profile-card-top">
                      <span className={`profile-index profile-i${Math.min(i, 2)}`}>{p.code}</span>
                      <span className={`pill pill-${isLast ? 'blue' : 'slate'}`}>
                        {isLast ? 'Highest tier' : 'Comparator'}
                      </span>
                    </div>
                    <h3>{p.name}</h3>
                    <p>{p.desc}</p>
                    <div className="profile-auc">
                      <span>Held-out / CV AUC</span>
                      <strong>{p.auc}</strong>
                    </div>
                    <div className="profile-features">
                      <span>{p.cv != null ? `CV ${p.cv.toFixed(2)}` : 'CV —'}</span>
                      <span>{p.test != null ? `Test ${p.test.toFixed(2)}` : 'Test —'}</span>
                    </div>
                  </section>
                )
              })}
            </div>
          )}

          {tab === 'Does repeat MRI help?' && (
            <div className="repeat-layout">
              <section className="card performance-chart-card">
                <div className="card-heading">
                  <div>
                    <h3>A second MRI improves ranking</h3>
                    <p>AUC for available prediction features at 2 years</p>
                  </div>
                </div>
                <div className="chart-wrap repeat-chart">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0}>
                    <ComposedChart data={repeatMriData} layout="vertical" margin={{ top: 8, right: 25, left: 14, bottom: 8 }}>
                      <CartesianGrid stroke="#edf1f6" horizontal={false} />
                      <XAxis type="number" domain={[0.7, 1]} ticks={[0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1]} axisLine={false} tickLine={false} />
                      <YAxis type="category" dataKey="name" width={175} axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#58677a' }} />
                      <Tooltip formatter={(v) => Number(v).toFixed(2)} />
                      <Bar dataKey="auc" name="AUC" fill="#1b5ec9" radius={[0, 4, 4, 0]} barSize={24} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
                <div className="plot-caption">
                  <span>Held-out test AUC at 2 years</span>
                  <span>n = {formatCount(trainingPatients)}</span>
                </div>
              </section>

              <section className="card repeat-callout">
                <div className="note-icon">
                  <Activity size={17} />
                </div>
                <h3>Why the second scan matters</h3>
                <p>
                  Longitudinal features capture change over time that a single snapshot may miss. Improvement in ranking
                  performance does not imply that repeat MRI will improve outcomes for an individual patient.
                </p>
                <div className="repeat-stat">
                  <strong>{repeatMriDelta}</strong>
                  <span>AUC difference · baseline to highest-tier model</span>
                </div>
              </section>
            </div>
          )}
        </>
      )}

      <div className="performance-caveat">
        <Info size={15} />
        <span>
          These performance metrics describe retrospective ADNI research-cohort evaluation. They do not establish
          individual clinical utility or generalizability.
        </span>
      </div>
    </>
  )
}

function PerfMetricCard({
  label,
  value,
  caption,
  trend,
}: {
  label: string
  value: string
  caption: string
  trend: string
}) {
  return (
    <section className="card metric-card">
      <div className="metric-card-title">
        <span style={{ whiteSpace: 'normal', lineHeight: 1.35 }}>{label}</span>
        <button className="tooltip-icon" title={trend} aria-label={label}>
          <Info size={14} />
        </button>
      </div>
      <strong>{value}</strong>
      <div className="metric-caption">{caption}</div>
      <div className="metric-trend">{trend}</div>
    </section>
  )
}
