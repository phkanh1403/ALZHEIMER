'use client'

import { useSearchParams } from 'next/navigation'
import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Check, Download, Info, MessageSquareText, Minus, ShieldCheck, X } from 'lucide-react'
import { api, type FeedbackAgreement } from '@/lib/api'
import { errorText } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { useToast } from './shell'
import { Alert, Card, CardHeading, cx, Loading, PageTitle, Pill } from './ui'

const TAGS = ['MRI quality', 'Cognitive fluctuation', 'Comorbidities', 'Therapy note', 'Other clinical context']
const AGREEMENTS: Array<{ value: FeedbackAgreement; hint: string; icon: typeof Check }> = [
  { value: 'Agree', hint: 'Estimate aligns with my assessment', icon: Check },
  { value: 'Partially Agree', hint: 'Roughly right, with caveats', icon: Minus },
  { value: 'Disagree', hint: 'Estimate differs from my assessment', icon: X },
]
const FILTERS = ['All', 'Logged for review', 'Flagged for follow-up'] as const

const when = (iso: string) => {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('en-GB', { day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' })
}

export function ClinicianFeedbackView() {
  const notify = useToast()
  const preselect = useSearchParams().get('patient')
  const patients = useApi(() => api.patients(), [])
  const log = useApi(() => api.feedback(), [])
  const [patientId, setPatientId] = useState('')
  const [agreement, setAgreement] = useState<FeedbackAgreement>('Agree')
  const [tag, setTag] = useState(TAGS[0])
  const [comment, setComment] = useState('')
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>('All')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!patients.data?.length || patientId) return
    setPatientId(preselect && patients.data.some((p) => p.id === preselect) ? preselect : patients.data[0].id)
  }, [patients.data, preselect, patientId])

  const entries = log.data ?? []
  const shown = useMemo(() => entries.filter((e) => filter === 'All' || e.status === filter), [entries, filter])
  const patient = patients.data?.find((p) => p.id === patientId)

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const item = await api.submitFeedback({
        patient_id: patient?.id, patient_label: patient?.name, visit_date: patient?.visit, model_used: patient?.risk?.model,
        horizon_years: patient?.risk ? patient.risk.horizon_days / 365 : undefined, predicted_risk: patient?.risk?.risk ?? null,
        agreement, tags: [tag], comment: comment.trim(),
      })
      log.setData([item, ...entries])
      setComment('')
      notify(item.status === 'Flagged for follow-up' ? 'Feedback flagged for follow-up.' : 'Feedback logged for review.')
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }

  const exportCsv = () => {
    const q = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`
    const rows = [['Created', 'Patient', 'Visit', 'Model', 'Predicted 2-year risk', 'Assessment', 'Context', 'Comment', 'Status'],
      ...entries.map((f) => [f.created_at, f.patient_label, f.visit_date, f.model_used, f.predicted_risk, f.agreement, f.tags.join('; '), f.comment, f.status])]
    const url = URL.createObjectURL(new Blob([rows.map((r) => r.map(q).join(',')).join('\n')], { type: 'text/csv' }))
    const a = Object.assign(document.createElement('a'), { href: url, download: 'clinician-feedback.csv' })
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <>
      <PageTitle eyebrow="CLINICIAN–MODEL COLLABORATION" title="Clinician feedback" description="Record how a model estimate compares with your clinical assessment, with any context that may explain a difference." action={<Pill tone="blue"><MessageSquareText size={13} /> Quality review</Pill>} />
      <div className="feedback-layout">
        <Card className="feedback-form-card">
          <CardHeading title="Share a clinical assessment" sub="Linked to the patient's saved visit and its current estimate" />
          {patients.loading ? <Loading /> : (
            <form onSubmit={submit}>
              <label className="field">Patient
                <select value={patientId} onChange={(e) => setPatientId(e.target.value)} disabled={!patients.data?.length}>
                  {!patients.data?.length && <option value="">No saved patients — feedback without a patient</option>}
                  {patients.data?.map((p) => <option key={p.id} value={p.id}>{p.name} · visit {p.visit}</option>)}
                </select>
              </label>
              {patient?.risk && <p className="small-muted">Current estimate: {(patient.risk.risk * 100).toFixed(0)}% within 2 years ({patient.risk.model}, {patient.risk.band_label.toLowerCase()}).</p>}
              <fieldset className="feedback-choice">
                <legend>How does your assessment compare?</legend>
                <div className="choice-grid choice-grid-3">
                  {AGREEMENTS.map(({ value, hint, icon: Icon }) => (
                    <label key={value} className={cx('choice-card', agreement === value && (value === 'Disagree' ? 'choice-disagree' : 'choice-active'))}>
                      <input type="radio" name="agreement" value={value} checked={agreement === value} onChange={() => setAgreement(value)} />
                      <span className="choice-check"><Icon size={12} /></span>
                      <span><strong>{value}</strong><small>{hint}</small></span>
                    </label>
                  ))}
                </div>
              </fieldset>
              <label className="field">Primary context or data caveat<select value={tag} onChange={(e) => setTag(e.target.value)}>{TAGS.map((t) => <option key={t}>{t}</option>)}</select></label>
              <label className="field">Clinical note <span className="optional-label">{agreement === 'Disagree' ? 'required' : 'optional'}</span>
                <textarea value={comment} onChange={(e) => setComment(e.target.value)} rows={4} maxLength={2000} placeholder="Relevant context (avoid directly identifying details)…" />
              </label>
              <div className="feedback-privacy"><ShieldCheck size={14} /> Do not include directly identifying details in notes.</div>
              {error && <Alert>{error}</Alert>}
              <button type="submit" className="button button-primary feedback-submit" disabled={busy}><MessageSquareText size={15} /> {busy ? 'Saving…' : 'Log feedback'}</button>
            </form>
          )}
        </Card>
        <div className="feedback-log">
          <Card className="feedback-log-card">
            <div className="log-heading">
              <div><h2>Feedback log <span>{entries.length}</span></h2><p>Stored with the patient store on this machine</p></div>
              <button className="button button-outline button-sm" onClick={exportCsv} disabled={!entries.length}><Download size={14} /> Export CSV</button>
            </div>
            <div className="log-filter-row"><div className="log-filters">{FILTERS.map((f) => <button key={f} className={filter === f ? 'log-filter-active' : ''} onClick={() => setFilter(f)}>{f}</button>)}</div></div>
            {log.error && <Alert onRetry={log.reload}>{log.error}</Alert>}
            <div className="feedback-entries">
              {shown.length ? shown.map((f) => (
                <article className="feedback-entry" key={f.id}>
                  <div className="entry-avatar">{(f.patient_label ?? '—').slice(0, 2).toUpperCase()}</div>
                  <div className="entry-content">
                    <div className="entry-heading"><strong>{f.patient_label ?? 'No patient'}</strong><span>{when(f.created_at)}</span></div>
                    <div className="entry-kind"><span className={f.agreement === 'Disagree' ? 'disagree-icon' : 'agree-icon'}>{f.agreement === 'Disagree' ? <X size={12} /> : <Check size={12} />}</span>{f.agreement}{f.predicted_risk != null && ` · estimate ${(f.predicted_risk * 100).toFixed(0)}% (${f.model_used})`}</div>
                    <p>{[f.tags.join(', '), f.comment].filter(Boolean).join(' · ')}</p>
                    <Pill tone={f.status === 'Flagged for follow-up' ? 'amber' : 'green'}>{f.status === 'Flagged for follow-up' && <AlertTriangle size={11} />} {f.status}</Pill>
                  </div>
                </article>
              )) : <div className="log-empty"><MessageSquareText size={22} /><strong>No entries</strong><span>{entries.length ? 'Choose another filter.' : 'Logged feedback appears here.'}</span></div>}
            </div>
          </Card>
          <Card className="feedback-guidance">
            <div className="guidance-icon"><Info size={15} /></div>
            <div><strong>How feedback is used</strong><p>A disagreement or a clinical caveat other than MRI quality is flagged for follow-up. Feedback never changes the model estimate.</p></div>
          </Card>
        </div>
      </div>
    </>
  )
}
