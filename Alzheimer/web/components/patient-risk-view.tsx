'use client'

import Link from 'next/link'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight, Database, MessageSquareText, Plus, Search, ShieldCheck, Users } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type Assessment, type ModelCode, type TrainingParticipant } from '@/lib/api'
import { day, initials, num } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { RiskPanels } from './risk-panels'
import { Alert, Card, CardHeading, cx, Empty, Loading, PageTitle, Pill, Segmented } from './ui'

type Source = 'patients' | 'training'
const PAGE_SIZE = 12

export function PatientRiskView() {
  const params = useSearchParams()
  const router = useRouter()
  const pathname = usePathname()
  const source: Source = params.get('rid') || params.get('source') === 'training' ? 'training' : 'patients'
  const patientId = params.get('patient')
  const rid = params.get('rid') ? Number(params.get('rid')) : null
  const visit = params.get('visit') ?? undefined
  const model = params.get('model') ?? undefined
  const [horizon, setHorizon] = useState<number>(730)
  const [onAmyloid, setOnAmyloid] = useState(false)

  const go = (next: Record<string, string | number | null | undefined>) => {
    const s = new URLSearchParams()
    for (const [k, v] of Object.entries(next)) if (v !== null && v !== undefined && v !== '') s.set(k, String(v))
    router.replace(`${pathname}${s.size ? `?${s}` : ''}`, { scroll: false })
  }

  const meta = useApi(() => api.meta(), [])
  const trainingAvailable = meta.data?.training_cohort ?? false

  return (
    <>
      <PageTitle
        eyebrow="PATIENT OVERVIEW"
        title="Patient risk"
        description="Risk of a dementia diagnosis within 1–3 years, its 95% range, the risk band, the position in the study cohort and what drives the estimate."
        action={
          <Segmented<Source>
            label="Patients from"
            value={source}
            onChange={(s) => go(s === 'training' ? { source: 'training' } : {})}
            options={[
              { value: 'patients', label: <><Users size={12} /> My patients</> },
              { value: 'training', label: <><Database size={12} /> ADNI training data (80%)</> },
            ]}
          />
        }
      />
      {source === 'patients' ? (
        <MyPatients patientId={patientId} model={model} horizon={horizon} setHorizon={setHorizon} onAmyloid={onAmyloid} setOnAmyloid={setOnAmyloid} go={go} />
      ) : meta.loading ? (
        <Loading />
      ) : !trainingAvailable ? (
        <Alert tone="amber" title="ADNI training data not found.">
          Put the ADNI tables in <code>system/data/train</code> (<code>python split_dataset.py &lt;original&gt; data/train data/test</code>) and run <code>python train.py --inputs-only</code>, then restart the API.
        </Alert>
      ) : (
        <TrainingCohort rid={rid} visit={visit} model={model} horizon={horizon} setHorizon={setHorizon} onAmyloid={onAmyloid} setOnAmyloid={setOnAmyloid} go={go} />
      )}
    </>
  )
}

type Go = (next: Record<string, string | number | null | undefined>) => void
type Common = { model?: string; horizon: number; setHorizon: (d: number) => void; onAmyloid: boolean; setOnAmyloid: (v: boolean) => void; go: Go }

function MyPatients({ patientId, model, go, ...rest }: Common & { patientId: string | null }) {
  const list = useApi(() => api.patients(), [])
  const [query, setQuery] = useState('')
  const selectedId = patientId ?? list.data?.[0]?.id ?? null
  const detail = useApi(() => (selectedId ? api.patient(selectedId, model) : Promise.resolve(null)), [selectedId, model])
  const options = useMemo(() => {
    const q = query.trim().toLowerCase()
    return (list.data ?? []).filter((p) => !q || p.name.toLowerCase().includes(q) || p.id.toLowerCase().includes(q))
  }, [list.data, query])

  if (list.loading) return <Loading label="Loading patients…" />
  if (list.error) return <Alert title="Patient list unavailable." onRetry={list.reload}>{list.error}</Alert>
  if (!list.data?.length)
    return (
      <Card className="empty-card">
        <Empty icon={<Users size={22} />} title="No patients saved yet">
          Add a visit by hand or import an ADNI export — or switch to <b>ADNI training data (80%)</b> above.
        </Empty>
        <div className="empty-actions">
          <Link className="button button-primary" href="/add-patient"><Plus size={15} /> Add patient</Link>
          <Link className="button button-outline" href="/patient-list">Import ADNI ZIP</Link>
        </div>
      </Card>
    )

  const patient = detail.data?.patient ?? list.data.find((p) => p.id === selectedId)
  return (
    <>
      <Card className="picker-card">
        <label className="search-input"><Search size={15} /><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Filter by name or ID…" /></label>
        <label className="field picker-select">
          <select aria-label="Patient" value={selectedId ?? ''} onChange={(e) => go({ patient: e.target.value })}>
            {options.map((p) => <option key={p.id} value={p.id}>{p.starred ? '★ ' : ''}{p.name} · visit {day(p.visit)} · {p.source}</option>)}
          </select>
        </label>
        <span className="small-muted">{options.length} of {list.data.length} patients</span>
      </Card>
      {patient && (
        <PatientBanner name={patient.name} tag={patient.rid ? `RID ${patient.rid}` : patient.source} detail={[patient.age ? `${num(patient.age)} years` : null, patient.sex, `Visit ${day(patient.visit)}`, patient.mri_date ? `MRI ${day(patient.mri_date)}` : 'No MRI']} />
      )}
      <AssessmentBlock state={detail} model={model} go={(m) => go({ patient: selectedId, model: m })} feedbackHref={selectedId ? `/clinician-feedback?patient=${encodeURIComponent(selectedId)}` : undefined} {...rest} />
    </>
  )
}

function TrainingCohort({ rid, visit, model, go, ...rest }: Common & { rid: number | null; visit?: string }) {
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const [outcome, setOutcome] = useState('all')
  const [best, setBest] = useState('any')
  useEffect(() => setPage(1), [query, outcome, best])
  const list = useApi(() => api.trainingCohort({ q: query, page, page_size: PAGE_SIZE, outcome, model: best }), [query, page, outcome, best])
  const detail = useApi<TrainingParticipant | null>(() => (rid ? api.trainingParticipant(rid, visit, model) : Promise.resolve(null)), [rid, visit, model])
  const pages = list.data ? Math.max(1, Math.ceil(list.data.total / PAGE_SIZE)) : 1

  return (
    <>
      <Card className="patient-table-card training-card">
        <div className="table-toolbar">
          <div>
            <h2>ADNI training participants <span>{list.data ? list.data.participants.toLocaleString() : '…'}</span></h2>
            <p>The 80% of ADNI participants used to build the models · {list.data ? `${list.data.visits.toLocaleString()} MCI visits` : ''} · values at each participant’s latest MCI visit</p>
          </div>
          <div className="table-controls">
            <label className="search-input"><Search size={15} /><input value={query} inputMode="numeric" onChange={(e) => setQuery(e.target.value.replace(/\D/g, ''))} placeholder="Search RID…" /></label>
            <div className="filter-wrap"><select aria-label="Outcome" value={outcome} onChange={(e) => setOutcome(e.target.value)}><option value="all">All outcomes</option><option value="converted">Later diagnosed</option><option value="stable">Not diagnosed</option></select></div>
            <div className="filter-wrap"><select aria-label="Best model" value={best} onChange={(e) => setBest(e.target.value)}><option value="any">Any model</option><option value="M0">M0 only</option><option value="M1">Up to M1</option><option value="M2">Up to M2</option><option value="M3">M3 (atrophy trend)</option></select></div>
          </div>
        </div>
        {list.error && <Alert title="Training data unavailable." onRetry={list.reload}>{list.error}</Alert>}
        <div className="table-overflow">
          <table className="patient-table">
            <thead><tr><th>RID</th><th>MCI visits</th><th>Latest visit</th><th>Age / sex</th><th>MMSE</th><th>ADAS-Cog13</th><th>Hippocampus (mm³)</th><th>Best model</th><th>Later diagnosed</th></tr></thead>
            <tbody>
              {(list.data?.items ?? []).map((r) => (
                <tr key={r.RID} className={cx('clickable-row', r.RID === rid && 'row-selected')} onClick={() => go({ rid: r.RID })}>
                  <td><button type="button" className="table-patient"><span className="table-avatar">{String(r.RID).slice(-4)}</span><span><strong>RID {r.RID}</strong><small>since {day(r.first_visit)}</small></span></button></td>
                  <td>{r.visits}</td>
                  <td>{day(r.latest_visit)}</td>
                  <td>{num(r.age)} <span className="text-muted">/ {r.sex === 'Female' ? 'F' : r.sex === 'Male' ? 'M' : '—'}</span></td>
                  <td>{num(r.mmse)}</td>
                  <td>{num(r.adas13, 1)}</td>
                  <td>{num(r.hippo_adj)}</td>
                  <td>{r.best_model ? <Pill tone={r.best_model === 'M3' ? 'blue' : 'slate'}>{r.best_model}</Pill> : '—'}</td>
                  <td>{r.converted === true ? <Pill tone="elevated">Yes</Pill> : r.converted === false ? <Pill tone="low">No</Pill> : <span className="text-muted">No follow-up</span>}</td>
                </tr>
              ))}
              {list.data && !list.data.items.length && <tr><td colSpan={9}><Empty title="No participants match" /></td></tr>}
            </tbody>
          </table>
        </div>
        <div className="table-bottom">
          <span>{list.loading ? 'Loading…' : <>Showing <strong>{list.data?.items.length ?? 0}</strong> of <strong>{list.data?.total ?? 0}</strong> participants</>}</span>
          <div className="table-pagination">
            <button disabled={page <= 1} onClick={() => setPage(page - 1)} aria-label="Previous page"><ChevronLeft size={12} /></button>
            <button className="page-number">{page} / {pages}</button>
            <button disabled={page >= pages} onClick={() => setPage(page + 1)} aria-label="Next page"><ChevronRight size={12} /></button>
          </div>
        </div>
      </Card>

      {!rid ? (
        <Alert tone="blue">Select a participant above to see the risk assessment and all of their MCI visits.</Alert>
      ) : detail.loading && !detail.data ? (
        <Loading label={`Loading RID ${rid}…`} />
      ) : detail.error ? (
        <Alert title={`RID ${rid}:`} onRetry={detail.reload}>{detail.error}</Alert>
      ) : detail.data ? (
        <>
          <PatientBanner name={`RID ${detail.data.rid}`} tag="ADNI training" detail={[`${num(detail.data.participant.age)} years`, detail.data.participant.sex, `${detail.data.visits.length} MCI visits`, detail.data.participant.converted ? 'Later diagnosed with dementia' : null]}>
            <label className="field visit-select">
              <select aria-label="MCI visit" value={detail.data.visit} onChange={(e) => go({ rid, visit: e.target.value })}>
                {detail.data.visits.map((v) => <option key={v.visit} value={v.visit}>Visit {day(v.visit)}{v.best_model ? ` · ${v.best_model}` : ''}</option>)}
              </select>
            </label>
          </PatientBanner>
          {detail.data.error ? <Alert tone="amber">{detail.data.error}</Alert> : (
            <AssessmentBlock state={{ data: detail.data, loading: detail.loading, error: null, reload: detail.reload }} model={model} go={(m) => go({ rid, visit: detail.data!.visit, model: m })} {...rest} />
          )}
          <Trajectory t={detail.data.trajectory} />
          <VisitTable d={detail.data} onPick={(v) => go({ rid, visit: v })} />
        </>
      ) : null}
    </>
  )
}

function PatientBanner({ name, tag, detail, children }: { name: string; tag: string; detail: Array<string | null | undefined>; children?: React.ReactNode }) {
  return (
    <div className="patient-banner">
      <div className="patient-avatar">{initials(name)}</div>
      <div className="patient-info">
        <div className="patient-name-line"><h2>{name}</h2><Pill tone="slate">{tag}</Pill></div>
        <p>{detail.filter(Boolean).join(' · ')}</p>
      </div>
      <div className="patient-banner-right">{children}</div>
    </div>
  )
}

type DetailState = { data: { assessment: Assessment | null } | null; loading: boolean; error: string | null; reload: () => void }

function AssessmentBlock({ state, horizon, setHorizon, onAmyloid, setOnAmyloid, go, feedbackHref }: Omit<Common, 'go'> & { state: DetailState; go: (model: ModelCode) => void; feedbackHref?: string }) {
  if (state.loading && !state.data) return <Loading label="Computing the estimate…" />
  if (state.error) return <Alert title="No estimate." onRetry={state.reload}>{state.error}</Alert>
  const a = state.data?.assessment
  if (!a) return null
  return (
    <div className={cx(state.loading && 'is-refreshing')}>
      <label className="check-row amyloid-toggle">
        <input type="checkbox" checked={onAmyloid} onChange={(e) => setOnAmyloid(e.target.checked)} />
        <span><strong>Patient is receiving anti-amyloid antibody therapy</strong><small>Lecanemab, donanemab or similar.</small></span>
      </label>
      {onAmyloid ? (
        <Alert title="Estimate not available.">These drugs cause brain volume loss unrelated to disease progression, so MRI-based estimates would be misleading.</Alert>
      ) : (
        <>
          <RiskPanels a={a} horizon={horizon} onHorizon={setHorizon} onModel={go} />
          <div className="clinical-disclaimer">
            <ShieldCheck size={16} />
            <div><strong>Use as one input in a broader clinical assessment.</strong><span> Estimates come from a research cohort and carry uncertainty.</span></div>
            {feedbackHref && <Link className="text-link" href={feedbackHref}><MessageSquareText size={13} /> Give feedback on this estimate</Link>}
          </div>
        </>
      )}
    </div>
  )
}

function Trajectory({ t }: { t: TrainingParticipant['trajectory'] }) {
  if (!t) return null
  const data = t.points.map((p) => ({ visit: day(String(p.visit)), y1: Number(p['365']) * 100, y2: Number(p['730']) * 100, y3: Number(p['1095']) * 100 }))
  return (
    <Card className="chart-card trajectory-card">
      <CardHeading title="Clinical-model risk at each MCI visit" sub="Clinical model (M0), computed from the data available at each visit" />
      <div className="chart-wrap">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 18, left: -10, bottom: 0 }}>
            <CartesianGrid stroke="#edf1f6" vertical={false} />
            <XAxis dataKey="visit" axisLine={false} tickLine={false} tick={{ fill: '#8390a1', fontSize: 10 }} />
            <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} axisLine={false} tickLine={false} tick={{ fill: '#8390a1', fontSize: 10 }} />
            <Tooltip formatter={(v) => `${Number(v).toFixed(0)}%`} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Line isAnimationActive={false} dataKey="y1" name="1 year" stroke="#9fbbe3" strokeWidth={2} dot={{ r: 3 }} />
            <Line isAnimationActive={false} dataKey="y2" name="2 years" stroke="#1b5ec9" strokeWidth={3} dot={{ r: 4 }} />
            <Line isAnimationActive={false} dataKey="y3" name="3 years" stroke="#173f80" strokeWidth={2} dot={{ r: 3 }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="card-caption">{t.caption}</p>
    </Card>
  )
}

function VisitTable({ d, onPick }: { d: TrainingParticipant; onPick: (visit: string) => void }) {
  return (
    <Card className="patient-table-card">
      <div className="table-toolbar"><div><h2>Training data of RID {d.rid} <span>{d.visits.length} MCI visits</span></h2><p>Model inputs at every MCI visit, as used to train the models · click a row to assess that visit</p></div></div>
      <div className="table-overflow">
        <table className="patient-table">
          <thead><tr><th>Visit</th><th>Best model</th><th>Age</th><th>MMSE</th><th>FAQ</th><th>ADAS-Cog13</th><th>Delayed recall</th><th>Hippocampus (mm³)</th><th>Entorhinal (mm)</th><th>ADAS Δ/yr</th><th>Hippocampus Δ/yr</th><th>MRI date</th></tr></thead>
          <tbody>
            {d.visits.map((v) => (
              <tr key={v.visit} className={cx('clickable-row', v.visit === d.visit && 'row-selected')} onClick={() => onPick(v.visit)}>
                <td><strong>{day(v.visit)}</strong></td>
                <td>{v.best_model ?? '—'}</td>
                <td>{num(v.age)}</td><td>{num(v.mmse)}</td><td>{num(v.faq)}</td><td>{num(v.adas13, 1)}</td><td>{num(v.ravlt_delay)}</td>
                <td>{num(v.hippo_adj)}</td><td>{num(v.entor, 2)}</td><td>{num(v.adas13_slope, 2)}</td><td>{num(v.hippo_slope)}</td><td>{day(v.mri_date)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

