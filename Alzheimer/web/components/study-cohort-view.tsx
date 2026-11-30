'use client'

import Link from 'next/link'
import { Info } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '@/lib/api'
import { num, pct } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { Alert, Card, CardHeading, Loading, MetricCard, PageTitle, Pill } from './ui'

const OUTCOME_COLORS: Record<string, string> = { 'Diagnosed with dementia': '#c9584c', 'Dementia-free': '#4f9f78' }
const SEX_COLORS = ['#1b5ec9', '#9bb8e6']
const AXIS = { axisLine: false, tickLine: false, tick: { fill: '#8390a1', fontSize: 10 } }

export function StudyCohortView() {
  const { data, error, loading, reload } = useApi(() => api.cohort(), [])
  return (
    <>
      <PageTitle eyebrow="RESEARCH COHORT" title="Study cohort" description="ADNI participants used to build the models (training portion, 80% of participants), at each patient’s first MCI visit with follow-up." action={<Pill tone="slate">ADNI · training data</Pill>} />
      {error && <Alert title="Unable to load the cohort." onRetry={reload}>{error}</Alert>}
      {loading && <Loading />}
      {data && !data.available && (
        <Alert tone="amber" title="Training data not available.">Split the ADNI tables into <code>system/data/train</code> and run <code>python train.py --inputs-only</code>.</Alert>
      )}
      {data?.available && (
        <>
          <div className="cohort-kpis">
            <MetricCard label="Participants with MCI visits" value={num(data.participants)} caption={`${num(data.mci_visits)} MCI visits`} trend={<Link className="text-link" href="/patient-risk?source=training">Browse them in Patient risk</Link>} />
            <MetricCard label="Later diagnosed with dementia" value={num(data.converted)} caption={`of ${num(data.patients_labelled)} patients with follow-up`} trend={pct((data.converted ?? 0) / (data.patients_labelled || 1))} />
            <MetricCard label="Median age" value={num(data.median_age)} caption="Years at first MCI visit" trend={`Median MMSE ${num(data.median_mmse)}`} />
            <MetricCard label="Mean hippocampal volume" value={num(data.mean_hippo)} caption="mm³, head-size adjusted" trend={`${num(data.quality_checks)} records changed by cleaning rules`} />
          </div>
          <div className="cohort-charts">
            <Donut title={`Outcome within ${data.longest_label}`} sub="Of the first MCI visit" data={(data.outcome ?? []).map((o) => ({ ...o, color: OUTCOME_COLORS[o.label] ?? '#9aa5b1' }))} />
            <Donut title="Sex" sub="Patients with follow-up" data={(data.sex ?? []).map((o, i) => ({ ...o, color: SEX_COLORS[i] ?? '#9aa5b1' }))} />
            <Card className="quality-card">
              <CardHeading title="Data available at the first MCI visit" sub="Share of patients" />
              <div className="quality-list">
                {Object.entries(data.completeness ?? {}).map(([k, v]) => (
                  <div key={k}><div><span>{k}</span><strong>{pct(v)}</strong></div><div className="quality-track"><i style={{ width: `${v * 100}%` }} /></div></div>
                ))}
              </div>
            </Card>
            <Histogram title="Age distribution" sub="Age at first MCI visit (years)" data={data.age ?? []} color="#5688d1" />
            <Histogram title="MMSE distribution" sub="MMSE at first MCI visit (0–30, lower = more impaired)" data={data.mmse ?? []} color="#87a4ce" />
            <Card className="distribution-card">
              <CardHeading title="When dementia was recorded" sub="Months after an MCI visit (3-month bins)" />
              <div className="chart-wrap dist-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.diagnosis_timing} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                    <CartesianGrid stroke="#edf1f6" vertical={false} />
                    <XAxis dataKey="month" {...AXIS} />
                    <YAxis {...AXIS} />
                    <Tooltip labelFormatter={(v) => `${v}–${Number(v) + 3} months`} />
                    <Bar dataKey="count" name="Diagnoses" fill="#1b5ec9" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>
          {data.medians_by_outcome && (
            <Card className="full-data-card medians-card">
              <CardHeading title="Medians by later outcome" sub="First MCI visit" />
              <table className="patient-table compact-table">
                <thead><tr><th>Outcome</th><th>Age</th><th>MMSE</th><th>Hippocampus (mm³)</th></tr></thead>
                <tbody>{Object.entries(data.medians_by_outcome).map(([k, v]) => <tr key={k}><td>{k}</td><td>{num(v.age)}</td><td>{num(v.mmse)}</td><td>{num(v.hippo_adj)}</td></tr>)}</tbody>
              </table>
            </Card>
          )}
          <div className="performance-caveat"><Info size={15} /><span>Peaks in the timing chart follow the ADNI visit schedule: dementia is only recognised at a study visit, which the models take into account.</span></div>
        </>
      )}
    </>
  )
}

function Donut({ title, sub, data }: { title: string; sub: string; data: Array<{ label: string; count: number; color: string }> }) {
  const total = data.reduce((s, d) => s + d.count, 0) || 1
  return (
    <Card className="donut-card">
      <CardHeading title={title} sub={sub} />
      <div className="donut-layout">
        <div className="donut-chart">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie data={data} dataKey="count" nameKey="label" innerRadius={38} outerRadius={55} paddingAngle={3} stroke="white" strokeWidth={2}>
                {data.map((d) => <Cell key={d.label} fill={d.color} />)}
              </Pie>
              <Tooltip formatter={(v) => `${v} (${pct(Number(v) / total)})`} />
            </PieChart>
          </ResponsiveContainer>
          <div className="donut-total"><strong>{total.toLocaleString()}</strong><span>patients</span></div>
        </div>
        <div className="donut-legend">
          {data.map((d) => <div key={d.label}><i style={{ background: d.color }} /><span>{d.label}</span><strong>{pct(d.count / total)}</strong></div>)}
        </div>
      </div>
    </Card>
  )
}

function Histogram({ title, sub, data, color }: { title: string; sub: string; data: Array<{ bin: string; count: number }>; color: string }) {
  return (
    <Card className="distribution-card">
      <CardHeading title={title} sub={sub} />
      <div className="chart-wrap dist-chart">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
            <CartesianGrid stroke="#edf1f6" vertical={false} />
            <XAxis dataKey="bin" {...AXIS} />
            <YAxis {...AXIS} />
            <Tooltip />
            <Bar dataKey="count" name="Patients" fill={color} radius={[4, 4, 0, 0]} maxBarSize={32} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}
