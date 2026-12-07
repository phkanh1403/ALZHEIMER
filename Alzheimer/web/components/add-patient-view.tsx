'use client'

import { useRouter } from 'next/navigation'
import { useMemo, useState } from 'react'
import { Activity, ArrowRight, Check, Eye, Info, Plus, ShieldCheck, Trash2 } from 'lucide-react'
import { api, type Assessment, type PatientInput } from '@/lib/api'
import { errorText, pct, todayIso } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { useToast } from './shell'
import { Alert, BandPill, Card, PageTitle, Pill } from './ui'

type Field = '1.5T' | '3T'
type CogRow = { date: string; adas13: string; faq: string }
type MriRow = { date: string; hippo: string; icv: string; entor: string; field: Field }

// Same defaults as the Streamlit form (mci_risk/ui/add_patient.py)
const INITIAL = {
  name: '', visit: todayIso(), mci_years: '1', sex: 'Male' as 'Male' | 'Female', age: '73', education: '16',
  mmse: '27', faq: '3', adas13: '17', ravlt: '4', mri_date: '', hv: '', icv: '', entor: '', field: '3T' as Field,
}
const MIN_SPAN = 300
const daysBetween = (a: string, b: string) => (new Date(b).getTime() - new Date(a).getTime()) / 86_400_000
const toNumber = (v: string) => (v.trim() === '' ? null : Number(v))

export function AddPatientView() {
  const router = useRouter()
  const notify = useToast()
  const meta = useApi(() => api.meta(), [])
  const [f, setF] = useState(INITIAL)
  const [cog, setCog] = useState<CogRow[]>([])
  const [mri, setMri] = useState<MriRow[]>([])
  const [confirmMci, setConfirmMci] = useState(false)
  const [noAmyloid, setNoAmyloid] = useState(false)
  const [busy, setBusy] = useState<'preview' | 'save' | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [preview, setPreview] = useState<Assessment | null>(null)

  const set = (key: keyof typeof INITIAL) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    setF({ ...f, [key]: e.target.value })
    setPreview(null)
  }

  const hasMri = f.hv !== '' && f.icv !== '' && f.entor !== ''
  const cogSpan = Math.max(0, ...cog.filter((r) => r.date && (r.adas13 || r.faq)).map((r) => daysBetween(r.date, f.visit)))
  const mriSpan = Math.max(0, ...mri.filter((r) => r.date && r.hippo && r.icv && r.entor).map((r) => daysBetween(r.date, f.mri_date || f.visit)))
  const expected = useMemo(() => {
    if (!hasMri) return { code: 'M0', why: 'Clinical scores only — add a current MRI for the MRI model.' }
    if (cogSpan < MIN_SPAN) return { code: 'M1', why: `Add earlier ADAS-Cog13/FAQ scores ≥ ${MIN_SPAN} days before the visit for the cognitive trend.` }
    if (mriSpan < MIN_SPAN) return { code: 'M2', why: `Add an earlier MRI ≥ ${MIN_SPAN} days before the current scan (same field strength) for the atrophy trend.` }
    return { code: 'M2', why: 'All inputs present. The atrophy-trend model (M3) is available too, but M2 is used by default: repeat-MRI atrophy rate added no prognostic value.' }
  }, [hasMri, cogSpan, mriSpan])

  const payload = (): PatientInput => ({
    name: f.name.trim() || undefined,
    visit: f.visit, mci_years: Number(f.mci_years), sex: f.sex, age: Number(f.age), education: Number(f.education),
    mmse: Number(f.mmse), faq: Number(f.faq), adas13: Number(f.adas13), ravlt: Number(f.ravlt),
    mri_date: hasMri ? f.mri_date || null : null, hv: hasMri ? toNumber(f.hv) : null, icv: hasMri ? toNumber(f.icv) : null,
    entor: hasMri ? toNumber(f.entor) : null, field: f.field,
    cog_history: cog.filter((r) => r.date || r.adas13 || r.faq).map((r) => ({ date: r.date, adas13: toNumber(r.adas13), faq: toNumber(r.faq) })),
    mri_history: mri.filter((r) => r.date || r.hippo || r.icv || r.entor).map((r) => ({ date: r.date, hippo: Number(r.hippo), icv: Number(r.icv), entor: Number(r.entor), field: r.field })),
  })

  const run = async (mode: 'preview' | 'save') => {
    setError(null)
    if (mode === 'save' && !(confirmMci && noAmyloid)) {
      setError('Confirm both eligibility statements before saving.')
      return
    }
    setBusy(mode)
    try {
      if (mode === 'preview') {
        setPreview(await api.predict(payload()))
      } else {
        const { patient } = await api.createPatient(payload())
        notify(`Saved ${patient.name}.`)
        router.push(`/patient-risk?patient=${encodeURIComponent(patient.id)}`)
      }
    } catch (err) {
      setError(errorText(err))
      setPreview(null)
    } finally {
      setBusy(null)
    }
  }

  const two = preview?.horizons.find((h) => h.days === preview.primary_days)

  return (
    <>
      <PageTitle eyebrow="PATIENT INTAKE" title="Add a patient" description="Enter the values of the current MCI visit. Leave MRI and earlier measurements empty if not available; the best model the data allow is used (M2 when repeat MRI is also available)." action={<Pill tone="slate"><ShieldCheck size={13} /> Saved to the local patient store</Pill>} />
      <div className="intake-layout">
        <form className="intake-main" onSubmit={(e) => { e.preventDefault(); void run('save') }}>
          <Card className="form-card">
            <div className="form-step"><span>01</span><div><h2>Patient and visit</h2><p>Demographics and the current clinical visit</p></div></div>
            <div className="form-grid">
              <label className="field field-wide">Patient name or ID <small>optional</small>
                <input value={f.name} onChange={set('name')} maxLength={120} placeholder={`Leave empty for the default name <No.>-<dd/mm/yyyy>, e.g. ${meta.data?.default_name_example ?? '1-30/11/2026'}`} />
              </label>
              <label className="field">Visit date<input type="date" required value={f.visit} max={todayIso()} onChange={set('visit')} /></label>
              <label className="field">Years since MCI was first diagnosed<input type="number" required min={0} max={20} step={0.5} value={f.mci_years} onChange={set('mci_years')} /></label>
              <label className="field">Sex<select value={f.sex} onChange={set('sex')}><option>Male</option><option>Female</option></select></label>
              <label className="field">Age (years)<input type="number" required min={50} max={100} value={f.age} onChange={set('age')} /></label>
              <label className="field">Education (years)<input type="number" required min={0} max={25} value={f.education} onChange={set('education')} /></label>
            </div>
          </Card>

          <Card className="form-card">
            <div className="form-step"><span>02</span><div><h2>Cognition and daily function</h2><p>Scores from this visit</p></div></div>
            <div className="form-grid">
              <label className="field">MMSE <small>0–30, higher is better</small><input type="number" required min={0} max={30} value={f.mmse} onChange={set('mmse')} /></label>
              <label className="field">FAQ <small>0–30, higher = more difficulty</small><input type="number" required min={0} max={30} value={f.faq} onChange={set('faq')} /></label>
              <label className="field">ADAS-Cog13 <small>0–85, higher = more impairment</small><input type="number" required min={0} max={85} step={0.5} value={f.adas13} onChange={set('adas13')} /></label>
              <label className="field">Delayed word recall, RAVLT <small>0–15</small><input type="number" required min={0} max={15} value={f.ravlt} onChange={set('ravlt')} /></label>
            </div>
          </Card>

          <Card className="form-card">
            <div className="form-step"><span>03</span><div><h2>MRI at this visit (FreeSurfer)</h2><p>Leave empty if there is no MRI from the {meta.data?.mri_max_age_days ?? 365} days before the visit</p></div></div>
            <div className="form-grid">
              <label className="field">MRI date <small>default: visit date</small><input type="date" value={f.mri_date} max={f.visit} onChange={set('mri_date')} /></label>
              <label className="field">Field strength<select value={f.field} onChange={set('field')}><option>3T</option><option>1.5T</option></select></label>
              <label className="field">Hippocampus L+R <small>mm³</small><input type="number" min={2000} max={14000} step={10} value={f.hv} onChange={set('hv')} placeholder="e.g. 6500" /></label>
              <label className="field">Intracranial volume <small>mm³</small><input type="number" min={900000} max={2200000} step={1000} value={f.icv} onChange={set('icv')} placeholder="e.g. 1500000" /></label>
              <label className="field">Entorhinal thickness, mean <small>mm</small><input type="number" min={1} max={6} step={0.01} value={f.entor} onChange={set('entor')} placeholder="e.g. 3.4" /></label>
            </div>
          </Card>

          <Card className="form-card">
            <div className="form-step"><span>04</span><div><h2>Earlier measurements (optional, for trends)</h2><p>Trends need an earlier value ≥ {MIN_SPAN} days before; earlier MRI scans must use the same field strength as the current scan</p></div></div>
            <HistoryTable title="Earlier cognitive tests" columns={['Date', 'ADAS-Cog13', 'FAQ']} rows={cog.map((r) => [r.date, r.adas13, r.faq])}
              onAdd={() => setCog([...cog, { date: '', adas13: '', faq: '' }])}
              onRemove={(i) => setCog(cog.filter((_, j) => j !== i))}
              onChange={(i, c, v) => setCog(cog.map((r, j) => (j === i ? { ...r, [(['date', 'adas13', 'faq'] as const)[c]]: v } : r)))} />
            <HistoryTable title="Earlier MRI scans" columns={['Date', 'Hippocampus (mm³)', 'Intracranial (mm³)', 'Entorhinal (mm)', 'Field']} rows={mri.map((r) => [r.date, r.hippo, r.icv, r.entor, r.field])}
              onAdd={() => setMri([...mri, { date: '', hippo: '', icv: '', entor: '', field: f.field }])}
              onRemove={(i) => setMri(mri.filter((_, j) => j !== i))}
              onChange={(i, c, v) => setMri(mri.map((r, j) => (j === i ? { ...r, [(['date', 'hippo', 'icv', 'entor', 'field'] as const)[c]]: v } : r)))} />
          </Card>

          <Card className="form-card eligibility-card">
            <div className="form-step"><span>05</span><div><h2>Eligibility</h2><p>The model’s intended-use criteria</p></div></div>
            <label className="check-row"><input type="checkbox" checked={confirmMci} onChange={(e) => setConfirmMci(e.target.checked)} /><span><strong>MCI confirmed at this visit</strong><small>Clinician-confirmed MCI and no previous dementia diagnosis.</small></span></label>
            <label className="check-row"><input type="checkbox" checked={noAmyloid} onChange={(e) => setNoAmyloid(e.target.checked)} /><span><strong>Not on anti-amyloid antibody therapy</strong><small>Not receiving lecanemab, donanemab or similar.</small></span></label>
          </Card>

          {error && <Alert title="Not saved.">{error}</Alert>}
          <div className="form-actions">
            <span><ShieldCheck size={15} /> Entries the models were not trained on are rejected with an explanation.</span>
            <div className="action-pair">
              <button type="button" className="button button-outline" disabled={busy !== null} onClick={() => void run('preview')}><Eye size={15} /> {busy === 'preview' ? 'Computing…' : 'Preview estimate'}</button>
              <button type="submit" className="button button-primary" disabled={busy !== null}>{busy === 'save' ? 'Saving…' : 'Save patient'} <ArrowRight size={16} /></button>
            </div>
          </div>
        </form>

        <aside className="intake-aside">
          <Card className="availability-card">
            <span className="availability-icon"><Activity size={18} /></span>
            <h3>Model for this entry</h3>
            <p>{expected.why}</p>
            <div className="availability-meter"><i style={{ width: `${(['M0', 'M1', 'M2', 'M3'].indexOf(expected.code) + 1) * 25}%` }} /></div>
            <div className="availability-stats"><span>Expected model</span><strong>{expected.code}</strong></div>
            <div className="availability-stats"><span>Current MRI</span><strong className={hasMri ? '' : 'text-muted'}>{hasMri ? 'Entered' : 'None'}</strong></div>
            <div className="availability-stats"><span>Cognitive history</span><strong className={cogSpan >= MIN_SPAN ? '' : 'text-muted'}>{cogSpan ? `${Math.round(cogSpan)} days` : 'None'}</strong></div>
            <div className="availability-stats"><span>MRI history</span><strong className={mriSpan >= MIN_SPAN ? '' : 'text-muted'}>{mriSpan ? `${Math.round(mriSpan)} days` : 'None'}</strong></div>
            <div className="availability-note"><Info size={14} /> The server checks every rule (dates, ranges, field strength) and has the final word.</div>
          </Card>
          {preview && two && (
            <Card className="criteria-card preview-card">
              <h3>Preview · {preview.model.name}</h3>
              <div className="preview-risk">{pct(two.risk)}<small>within {two.label}</small></div>
              {two.low !== null && <div className="small-muted">95% range {pct(two.low)}–{pct(two.high)}</div>}
              <BandPill band={two.band} label={two.band_label} />
              {preview.horizons.map((h) => <div key={h.days}><Check size={14} />{h.label}: <b>{pct(h.risk)}</b></div>)}
              <p className="small-muted">Not saved yet.</p>
            </Card>
          )}
          <div className="privacy-note"><ShieldCheck size={14} /> Name left empty → <b>&lt;No.&gt;-&lt;dd/mm/yyyy&gt;</b></div>
        </aside>
      </div>
    </>
  )
}

function HistoryTable({ title, columns, rows, onAdd, onRemove, onChange }: { title: string; columns: string[]; rows: string[][]; onAdd: () => void; onRemove: (i: number) => void; onChange: (row: number, col: number, value: string) => void }) {
  return (
    <div className="history-block">
      <div className="history-head"><strong>{title}</strong><button type="button" className="add-history" onClick={onAdd}><Plus size={14} /> Add row</button></div>
      {rows.length > 0 && (
        <table className="history-table">
          <thead><tr>{columns.map((c) => <th key={c}>{c}</th>)}<th /></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {r.map((v, c) => (
                  <td key={c}>
                    {columns[c] === 'Field' ? (
                      <select value={v} onChange={(e) => onChange(i, c, e.target.value)}><option>3T</option><option>1.5T</option></select>
                    ) : (
                      <input type={c === 0 ? 'date' : 'number'} step="any" value={v} aria-label={`${title} ${columns[c]} row ${i + 1}`} onChange={(e) => onChange(i, c, e.target.value)} />
                    )}
                  </td>
                ))}
                <td><button type="button" className="icon-button delete-action" aria-label="Remove row" onClick={() => onRemove(i)}><Trash2 size={14} /></button></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}
