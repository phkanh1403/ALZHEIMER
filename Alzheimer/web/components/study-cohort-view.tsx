'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Info, RefreshCw } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ApiError, getStudyCohort, type CohortSummaryResponse } from '@/lib/api'

const DONUT_PALETTE = ['#1b5ec9', '#87a4ce', '#d5deea', '#80b29b', '#e5ac6c']
const SEX_PALETTE = ['#7899c5', '#d4deec', '#a9bfdf']
const OUTCOME_PALETTE = ['#80b29b', '#e5ac6c', '#87a4ce']

function toPercentages(
  items: Array<{ label: string; count: number }> | undefined,
  palette: string[]
) {
  if (!items || items.length === 0) return []
  const total = items.reduce((sum, item) => sum + (item.count ?? 0), 0)
  if (total <= 0) return []
  return items.map((item, idx) => ({
    name: item.label ?? `Group ${idx + 1}`,
    value: Math.round(((item.count ?? 0) / total) * 100),
    color: palette[idx % palette.length],
  }))
}

export function StudyCohortView() {
  const [data, setData] = useState<CohortSummaryResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  const fetchCohort = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await getStudyCohort()
      setData(res)
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message)
      } else if (err instanceof Error) {
        setError(err.message)
      } else {
        setError('Failed to load study cohort summary.')
      }
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void fetchCohort()
  }, [fetchCohort])

  const totalPatients = data?.total_patients ?? 0
  const conversionRate = data?.conversion_rate ?? 0
  const meanAge = data?.mean_age ?? 0
  const meanMmse = data?.mean_mmse ?? 0
  const meanHv = data?.mean_hv ?? 0

  const conversionPct = conversionRate <= 1 ? conversionRate * 100 : conversionRate

  const sexDonut = useMemo(
    () => toPercentages(data?.sex_breakdown, SEX_PALETTE),
    [data?.sex_breakdown]
  )

  const outcomeDonut = useMemo(
    () => toPercentages(data?.outcome_breakdown, OUTCOME_PALETTE),
    [data?.outcome_breakdown]
  )

  const ageDistribution = useMemo(
    () =>
      (data?.age_distribution ?? []).map((item) => ({
        age: item.bin ?? '',
        count: item.count ?? 0,
      })),
    [data?.age_distribution]
  )

  const mmseDistribution = useMemo(
    () =>
      (data?.mmse_distribution ?? []).map((item) => ({
        score: item.bin ?? '',
        count: item.count ?? 0,
      })),
    [data?.mmse_distribution]
  )

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">RESEARCH COHORT</div>
          <h1>Study cohort</h1>
          <p>A snapshot of the ADNI cohort used to develop and evaluate this research model.</p>
        </div>
        <div className="heading-action">
          <span className="pill pill-slate">ADNI · Model cohort</span>
        </div>
      </div>

      {error && (
        <div className="api-alert api-alert-red" role="alert" style={{ marginBottom: 14, alignItems: 'center' }}>
          <AlertTriangle size={15} style={{ flexShrink: 0 }} />
          <div>
            <strong>Unable to load study cohort.</strong> {error}
          </div>
          <button type="button" className="button button-outline button-sm" onClick={() => void fetchCohort()}>
            <RefreshCw size={13} /> Retry
          </button>
        </div>
      )}

      {loading ? (
        <div className="cohort-kpis" aria-busy="true" aria-label="Loading cohort summary">
          {[0, 1, 2, 3].map((idx) => (
            <section className="card metric-card animate-pulse" key={idx}>
              <div className="h-3 w-24 rounded bg-slate-200 mb-3" />
              <div className="h-7 w-16 rounded bg-slate-200 mb-2" />
              <div className="h-2.5 w-28 rounded bg-slate-100 mb-2" />
              <div className="h-2 w-20 rounded bg-slate-100" />
            </section>
          ))}
        </div>
      ) : (
        <div className="cohort-kpis">
          <CohortMetricCard
            label="Total participants"
            value={totalPatients > 0 ? totalPatients.toLocaleString() : '—'}
            caption="MCI cohort size"
            trend="ADNI study cohort"
          />
          <CohortMetricCard
            label="Conversion rate"
            value={data?.conversion_rate != null ? `${conversionPct.toFixed(1)}%` : '—'}
            caption="MCI to dementia"
            trend="Follow-up window"
          />
          <CohortMetricCard
            label="Mean age"
            value={data?.mean_age != null ? meanAge.toFixed(1) : '—'}
            caption="Years at baseline"
            trend="ADNI baseline visit"
          />
          <CohortMetricCard
            label="Mean MMSE"
            value={data?.mean_mmse != null ? meanMmse.toFixed(1) : '—'}
            caption="Baseline cognitive score"
            trend={data?.mean_hv != null ? `Mean HV ${meanHv.toFixed(2)} cm³` : 'Cognitive screening'}
          />
        </div>
      )}

      {loading ? (
        <div className="cohort-charts" aria-busy="true">
          {[0, 1, 2, 3, 4, 5].map((idx) => (
            <section className="card donut-card animate-pulse" key={idx}>
              <div className="h-3.5 w-32 rounded bg-slate-200 mb-2" />
              <div className="h-2.5 w-24 rounded bg-slate-100 mb-4" />
              <div className="h-32 w-full rounded bg-slate-100" />
            </section>
          ))}
        </div>
      ) : (
        <div className="cohort-charts">
          <section className="card donut-card">
            <div className="card-heading">
              <div>
                <h3>Study outcome</h3>
                <p>Among participants with MCI</p>
              </div>
            </div>
            <CohortDonut data={outcomeDonut} />
          </section>

          <section className="card donut-card">
            <div className="card-heading">
              <div>
                <h3>Sex at baseline</h3>
                <p>Reported in cohort data</p>
              </div>
            </div>
            <CohortDonut data={sexDonut} />
          </section>

          <section className="card quality-card">
            <div className="card-heading">
              <div>
                <h3>Biomarker &amp; clinical averages</h3>
                <p>Baseline cohort summary</p>
              </div>
            </div>
            <div className="quality-list">
              <div>
                <div>
                  <span>Mean age at baseline</span>
                  <strong>{data?.mean_age != null ? `${meanAge.toFixed(1)} yrs` : '—'}</strong>
                </div>
                <div className="quality-track">
                  <i style={{ width: `${Math.min(100, Math.max(0, (meanAge / 100) * 100))}%` }} />
                </div>
              </div>
              <div>
                <div>
                  <span>Mean MMSE score</span>
                  <strong>{data?.mean_mmse != null ? `${meanMmse.toFixed(1)} / 30` : '—'}</strong>
                </div>
                <div className="quality-track">
                  <i style={{ width: `${Math.min(100, Math.max(0, (meanMmse / 30) * 100))}%` }} />
                </div>
              </div>
              <div>
                <div>
                  <span>Mean hippocampal volume</span>
                  <strong>{data?.mean_hv != null ? `${meanHv.toFixed(2)} cm³` : '—'}</strong>
                </div>
                <div className="quality-track">
                  <i style={{ width: `${Math.min(100, Math.max(0, (meanHv / 10) * 100))}%` }} />
                </div>
              </div>
              <div>
                <div>
                  <span>MCI conversion rate</span>
                  <strong>{data?.conversion_rate != null ? `${conversionPct.toFixed(1)}%` : '—'}</strong>
                </div>
                <div className="quality-track">
                  <i style={{ width: `${Math.min(100, Math.max(0, conversionPct))}%` }} />
                </div>
              </div>
            </div>
          </section>

          <section className="card distribution-card">
            <div className="card-heading">
              <div>
                <h3>Age distribution</h3>
                <p>Participant count by age band</p>
              </div>
            </div>
            <div className="chart-wrap dist-chart">
              {ageDistribution.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%" minWidth={0}>
                  <BarChart data={ageDistribution} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                    <CartesianGrid stroke="#edf1f6" vertical={false} />
                    <XAxis dataKey="age" axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: '#8390a1' }} />
                    <YAxis axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: '#8390a1' }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#5688d1" radius={[4, 4, 0, 0]} maxBarSize={32} />
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div className="table-empty">
                  <span>No age distribution data available.</span>
                </div>
              )}
            </div>
          </section>

          <section className="card distribution-card">
            <div className="card-heading">
              <div>
                <h3>MMSE at baseline</h3>
                <p>Distribution of cognitive screening scores</p>
              </div>
            </div>
            <div className="chart-wrap dist-chart">
              {mmseDistribution.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%" minWidth={0}>
                  <BarChart data={mmseDistribution} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                    <CartesianGrid stroke="#edf1f6" vertical={false} />
                    <XAxis dataKey="score" axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: '#8390a1' }} />
                    <YAxis axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: '#8390a1' }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#87a4ce" radius={[4, 4, 0, 0]} maxBarSize={32} />
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div className="table-empty">
                  <span>No MMSE distribution data available.</span>
                </div>
              )}
            </div>
          </section>

          <section className="card donut-card">
            <div className="card-heading">
              <div>
                <h3>Cohort breakdown</h3>
                <p>Sex and outcome summary</p>
              </div>
            </div>
            <CohortDonut
              data={
                sexDonut.length > 0
                  ? sexDonut.map((item, idx) => ({
                      ...item,
                      color: DONUT_PALETTE[idx % DONUT_PALETTE.length],
                    }))
                  : [{ name: 'Cohort', value: 100, color: '#1b5ec9' }]
              }
            />
          </section>
        </div>
      )}

      <div className="performance-caveat">
        <Info size={15} />
        <span>
          Cohort summary metrics are fetched from the backend ADNI cohort endpoint and do not replace published ADNI data
          documentation.
        </span>
      </div>
    </>
  )
}

function CohortMetricCard({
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

function CohortDonut({ data }: { data: { name: string; value: number; color: string }[] }) {
  if (data.length === 0) {
    return (
      <div className="table-empty">
        <span>No cohort breakdown data available.</span>
      </div>
    )
  }
  const lead = data[0] ?? { name: '—', value: 0, color: '#1b5ec9' }
  return (
    <div className="donut-layout">
      <div className="donut-chart">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie data={data} dataKey="value" innerRadius={38} outerRadius={55} paddingAngle={3} stroke="white" strokeWidth={2}>
              {data.map((d, i) => (
                <Cell key={i} fill={d.color} />
              ))}
            </Pie>
            <Tooltip formatter={(v) => `${v}%`} />
          </PieChart>
        </ResponsiveContainer>
        <div className="donut-total">
          <strong>{lead.value}%</strong>
          <span>{lead.name}</span>
        </div>
      </div>
      <div className="donut-legend">
        {data.map((d) => (
          <div key={d.name}>
            <i style={{ background: d.color }} />
            <span>{d.name}</span>
            <strong>{d.value}%</strong>
          </div>
        ))}
      </div>
    </div>
  )
}
