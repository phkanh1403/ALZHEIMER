'use client'

import Link from 'next/link'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'
import { Database, Info, Users } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type CohortProfile, type CohortSummary, type PatientsCohort } from '@/lib/api'
import { day, MODEL_COLORS, num, pct } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { Alert, Card, CardHeading, Loading, MetricCard, PageTitle, Segmented } from './ui'

type View = 'training' | 'patients'
type Slice = { label: string; count: number; color: string }

const COLORS: Record<string, string> = {
  'Diagnosed with dementia': '#c9584c', 'Dementia-free': '#4f9f78',
  Male: '#1b5ec9', Female: '#9bb8e6',
  'ADNI import': '#1b5ec9', 'Manual entry': '#9bb8e6',
  'Lower risk': '#4f9f78', 'Intermediate risk': '#d49a32', 'Higher risk': '#c9584c', 'No estimate': '#c5cdd8',
  ...MODEL_COLORS, None: '#c5cdd8',
}
const AXIS = { axisLine: false, tickLine: false, tick: { fill: '#8390a1', fontSize: 10 } }
const colored = (items: Array<{ label: string; count: number }> = []): Slice[] =>
  items.map((x) => ({ ...x, color: COLORS[x.label] ?? '#9aa5b1' }))

export function StudyCohortView() {
  const params = useSearchParams()
  const router = useRouter()
  const pathname = usePathname()
  const view: View = params.get('view') === 'patients' ? 'patients' : 'training'

  return (
    <>
      <PageTitle
        eyebrow="RESEARCH COHORT"
        title="Study cohort"
        description={view === 'training'
          ? 'ADNI participants used to build the models (training portion, 80% of participants), at each patient’s first MCI visit with follow-up.'
          : 'Your own patients: ADNI imports and visits entered by hand. Training participants are never included, so this group is independent of the data the models were built on.'}
        action={
          <Segmented<View>
            label="Cohort"
            value={view}
            onChange={(v) => router.replace(v === 'patients' ? `${pathname}?view=patients` : pathname, { scroll: false })}
            options={[
              { value: 'training', label: <><Database size={12} /> ADNI training data (80%)</> },
              { value: 'patients', label: <><Users size={12} /> My patients</> },
            ]}
          />
        }
      />
      {view === 'training' ? <TrainingSection /> : <PatientsSection />}
    </>
  )
}

function TrainingSection() {
  const { data, error, loading, reload } = useApi(() => api.cohort(), [])
  if (loading) return <Loading />
  if (error) return <Alert title="Unable to load the training cohort." onRetry={reload}>{error}</Alert>
  if (!data?.available)
    return <Alert tone="amber" title="Training data not available.">Split the ADNI tables into <code>system/data/train</code> and run <code>python train.py --inputs-only</code>.</Alert>
  return (
    <>
      <div className="cohort-kpis">
        <MetricCard label="Participants with MCI visits" value={num(data.participants)} caption={`${num(data.mci_visits)} MCI visits`} trend={<Link className="text-link" href="/patient-risk?source=training">Browse them in Patient risk</Link>} />
        <MetricCard label="Later diagnosed with dementia" value={num(data.converted)} caption={`of ${num(data.patients_labelled)} patients with follow-up`} trend={pct((data.converted ?? 0) / (data.patients_labelled || 1))} />
        <MetricCard label="Median age" value={num(data.median_age)} caption="Years at first MCI visit" trend={`Median MMSE ${num(data.median_mmse)}`} />
        <MetricCard label="Mean hippocampal volume" value={num(data.mean_hippo)} caption="mm³, head-size adjusted" trend={`${num(data.quality_checks)} records changed by cleaning rules`} />
      </div>
      <div className="cohort-charts">
        <Donut title={`Outcome within ${data.longest_label}`} sub="Of the first MCI visit" unit="patients" data={colored(data.outcome)} />
        <Donut title="Sex" sub="Patients with follow-up" unit="patients" data={colored(data.sex)} />
        <Availability profile={data} sub="Share of patients at the first MCI visit" />
        <Histogram title="Age distribution" sub="Age at first MCI visit (years)" data={data.age} color="#5688d1" />
        <Histogram title="MMSE distribution" sub="MMSE at first MCI visit (0–30, lower = more impaired)" data={data.mmse} color="#87a4ce" />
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
      <MediansByOutcome data={data} />
      <div className="performance-caveat"><Info size={15} /><span>Peaks in the timing chart follow the ADNI visit schedule: dementia is only recognised at a study visit, which the models take into account.</span></div>
    </>
  )
}

function PatientsSection() {
  const mine = useApi(() => api.patientsCohort(), [])
  const training = useApi(() => api.cohort(), [])
  const data = mine.data
  if (mine.loading) return <Loading label="Summarising your patients…" />
  if (mine.error) return <Alert title="Unable to load your patients." onRetry={mine.reload}>{mine.error}</Alert>
  if (!data?.available)
    return (
      <Alert tone="blue" title="No patients yet.">
        Add a visit in <Link href="/add-patient">Add patient</Link> or import an ADNI ZIP in <Link href="/patient-list">Patient list</Link>; they appear here.
      </Alert>
    )
  const span = data.first_visit ? `Visits ${day(data.first_visit)} – ${day(data.latest_visit)}` : undefined
  return (
    <>
      <div className="cohort-kpis">
        <MetricCard label="Patients" value={num(data.patients)} caption={data.source?.map((s) => `${s.count} ${s.label}`).join(' · ')} trend={<Link className="text-link" href="/patient-list">Open the patient list</Link>} />
        <MetricCard label="With a risk estimate" value={num(data.with_estimate)} caption={`Median 2-year risk ${pct(data.median_risk)}`} trend="Most complete model of each visit" />
        <MetricCard label="Median age" value={num(data.median_age)} caption="Years at the saved visit" trend={`Median MMSE ${num(data.median_mmse)}`} />
        <MetricCard label="Mean hippocampal volume" value={num(data.mean_hippo)} caption="mm³, head-size adjusted" trend={span} />
      </div>
      {(data.excluded_training ?? 0) > 0 && (
        <Alert tone="amber">{data.excluded_training} saved record(s) belong to ADNI training participants and are left out of this summary.</Alert>
      )}
      <div className="cohort-charts">
        <Donut title="Source" sub="How the patient was added" unit="patients" data={colored(data.source)} />
        <Donut title="Risk band (2 years)" sub="Most complete model of each visit" unit="patients" data={colored(data.risk_band)} />
        <Donut title="Sex" sub="At the saved visit" unit="patients" data={colored(data.sex)} />
        <Histogram title="Predicted 2-year risk" sub="Patients per 10-point band of predicted risk (%)" data={data.risk} color="#1b5ec9" />
        <Histogram title="Age distribution" sub="Age at the saved visit (years)" data={data.age} color="#5688d1" />
        <Histogram title="MMSE distribution" sub="MMSE at the saved visit (0–30)" data={data.mmse} color="#87a4ce" />
        <Availability profile={data} sub="Share of patients whose visit has the input" />
        <Donut title="Model used" sub="Most complete model the data allow" unit="patients" data={colored(data.models)} />
        <Comparison mine={data} training={training.data} />
      </div>
      <div className="performance-caveat"><Info size={15} /><span>Your patients have no observed outcome in this app, so this view describes who they are and what the models estimate — not how accurate the estimates are for them.</span></div>
    </>
  )
}

function Donut({ title, sub, unit, data }: { title: string; sub: string; unit: string; data: Slice[] }) {
  const total = data.reduce((s, d) => s + d.count, 0)
  return (
    <Card className="donut-card">
      <CardHeading title={title} sub={sub} />
      <div className="donut-layout">
        <div className="donut-chart">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie data={data} dataKey="count" nameKey="label" innerRadius={38} outerRadius={55} paddingAngle={data.length > 1 ? 3 : 0} stroke="white" strokeWidth={2} isAnimationActive={false}>
                {data.map((d) => <Cell key={d.label} fill={d.color} />)}
              </Pie>
              <Tooltip formatter={(v) => `${v} (${pct(Number(v) / (total || 1))})`} />
            </PieChart>
          </ResponsiveContainer>
          <div className="donut-total"><strong>{total.toLocaleString()}</strong><span>{unit}</span></div>
        </div>
        <div className="donut-legend">
          {data.map((d) => <div key={d.label}><i style={{ background: d.color }} /><span>{d.label}</span><strong>{pct(d.count / (total || 1))}</strong></div>)}
        </div>
      </div>
    </Card>
  )
}

function Histogram({ title, sub, data = [], color }: { title: string; sub: string; data?: Array<{ bin: string; count: number }>; color: string }) {
  return (
    <Card className="distribution-card">
      <CardHeading title={title} sub={sub} />
      <div className="chart-wrap dist-chart">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
            <CartesianGrid stroke="#edf1f6" vertical={false} />
            <XAxis dataKey="bin" {...AXIS} interval={0} />
            <YAxis allowDecimals={false} {...AXIS} />
            <Tooltip />
            <Bar dataKey="count" name="Patients" fill={color} radius={[4, 4, 0, 0]} maxBarSize={32} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

function Availability({ profile, sub }: { profile: CohortProfile; sub: string }) {
  return (
    <Card className="quality-card">
      <CardHeading title="Data available" sub={sub} />
      <div className="quality-list">
        {Object.entries(profile.completeness ?? {}).map(([k, v]) => (
          <div key={k}><div><span>{k}</span><strong>{pct(v)}</strong></div><div className="quality-track"><i style={{ width: `${v * 100}%` }} /></div></div>
        ))}
      </div>
    </Card>
  )
}

function MediansByOutcome({ data }: { data: CohortSummary }) {
  if (!data.medians_by_outcome) return null
  return (
    <Card className="full-data-card medians-card">
      <CardHeading title="Medians by later outcome" sub="First MCI visit" />
      <table className="patient-table compact-table">
        <thead><tr><th>Outcome</th><th>Age</th><th>MMSE</th><th>Hippocampus (mm³)</th></tr></thead>
        <tbody>{Object.entries(data.medians_by_outcome).map(([k, v]) => <tr key={k}><td>{k}</td><td>{num(v.age)}</td><td>{num(v.mmse)}</td><td>{num(v.hippo_adj)}</td></tr>)}</tbody>
      </table>
    </Card>
  )
}

function Comparison({ mine, training }: { mine: PatientsCohort; training: CohortSummary | null }) {
  const rows: Array<[string, (c: CohortProfile) => string]> = [
    ['Median age', (c) => num(c.median_age)],
    ['Median MMSE', (c) => num(c.median_mmse)],
    ['Mean hippocampus (mm³)', (c) => num(c.mean_hippo)],
    ['MRI within a year', (c) => pct(c.completeness?.['MRI within a year'])],
    ['MRI atrophy trend', (c) => pct(c.completeness?.['MRI atrophy trend'])],
  ]
  return (
    <Card className="quality-card">
      <CardHeading title="Compared with the training data" sub="My patients at the saved visit; training data at the first MCI visit with follow-up" />
      <table className="patient-table compact-table">
        <thead><tr><th /><th>My patients</th><th>Training (80%)</th></tr></thead>
        <tbody>{rows.map(([label, f]) => <tr key={label}><td>{label}</td><td><strong>{f(mine)}</strong></td><td>{training?.available ? f(training) : '—'}</td></tr>)}</tbody>
      </table>
    </Card>
  )
}
