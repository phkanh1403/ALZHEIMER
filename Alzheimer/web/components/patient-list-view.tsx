'use client'

import Link from 'next/link'
import { useRouter } from 'next/navigation'
import { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Database, FileUp, Loader2, Plus, Search, SlidersHorizontal, Star, Trash2, Upload } from 'lucide-react'
import { api, type ImportResult, type PatientSummary } from '@/lib/api'
import { BAND_TONE, day, errorText, initials, num, pct } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { useToast } from './shell'
import { Alert, Card, cx, Empty, PageTitle, Pill } from './ui'

const PAGE_SIZE = 25
const FILTERS = ['All patients', 'Starred', 'Lower risk', 'Intermediate risk', 'Higher risk', 'ADNI import', 'Manual entry'] as const

export function PatientListView() {
  const router = useRouter()
  const notify = useToast()
  const list = useApi(() => api.patients(), [])
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>('All patients')
  const [importing, setImporting] = useState<string | null>(null)
  const [imported, setImported] = useState<(ImportResult & { file: string }) | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<PatientSummary | null>(null)
  const [page, setPage] = useState(1)
  const fileInput = useRef<HTMLInputElement>(null)
  useEffect(() => setPage(1), [search, filter])

  const patients = list.data ?? []
  const shown = useMemo(() => {
    const q = search.trim().toLowerCase()
    return patients.filter((p) => {
      if (q && !p.name.toLowerCase().includes(q) && !p.id.toLowerCase().includes(q)) return false
      if (filter === 'Starred') return p.starred
      if (filter === 'ADNI import' || filter === 'Manual entry') return p.source === filter
      if (filter !== 'All patients') return p.risk?.band_label === filter
      return true
    })
  }, [patients, search, filter])

  const upload = async (file: File) => {
    setImporting(file.name)
    setError(null)
    setImported(null)
    try {
      const result = await api.importAdni(file)
      setImported({ ...result, file: file.name })
      notify(`Imported ${result.added} new and updated ${result.updated} patients from ${file.name}.`)
      await list.reload()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setImporting(null)
    }
  }

  const toggleStar = async (p: PatientSummary) => {
    try {
      await api.setStar(p.id, !p.starred)
      list.setData(patients.map((x) => (x.id === p.id ? { ...x, starred: !p.starred } : x)))
    } catch (err) {
      setError(errorText(err))
    }
  }

  const remove = async (p: PatientSummary) => {
    setConfirmDelete(null)
    try {
      await api.deletePatient(p.id)
      list.setData(patients.filter((x) => x.id !== p.id))
      notify(`Deleted ${p.name}.`)
    } catch (err) {
      setError(errorText(err))
    }
  }

  const pages = Math.max(1, Math.ceil(shown.length / PAGE_SIZE))
  const visible = shown.slice((Math.min(page, pages) - 1) * PAGE_SIZE, Math.min(page, pages) * PAGE_SIZE)
  const higher = patients.filter((p) => p.risk?.band === 'high').length

  return (
    <>
      <input ref={fileInput} type="file" accept=".zip,application/zip" className="sr-only" aria-label="ADNI ZIP file"
        onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void upload(file) }} />
      <PageTitle eyebrow="PATIENT STORE" title="Patient list" description="Saved patients (entered by hand or imported from an ADNI export). Open one to see the full risk assessment."
        action={<Link className="button button-primary" href="/add-patient"><Plus size={16} /> Add patient</Link>} />

      <div className="list-stats">
        <div><span>Total patients</span><strong>{patients.length}</strong><small>in the local store</small></div>
        <div><span>With an estimate</span><strong>{patients.filter((p) => p.risk).length}</strong><small>core clinical inputs present</small></div>
        <div><span>Higher risk (2 years)</span><strong>{higher}</strong><small><i className="mini-dot red-bg" /> ≥ 30% within 2 years</small></div>
        <div><span>Starred</span><strong>{patients.filter((p) => p.starred).length}</strong><small>saved for follow-up</small></div>
      </div>

      <Card className="import-panel import-panel-main">
        <div className="import-symbol"><FileUp size={19} /></div>
        <div className="import-description">
          <h3>Import an ADNI data export (ZIP)</h3>
          <p>
            The ZIP needs DXSUM, MMSE, FAQ, PTDEMOG, UCSFFSX7, ADAS and NEUROBAT (.csv, any folder). Each participant’s most recent MCI visit is imported.
            Participants in the training data (80%) are skipped — view them under <Link href="/patient-risk?source=training">Patient risk → ADNI training data</Link>.
            Names come from a name column in the data if there is one; otherwise <b>&lt;No.&gt;-&lt;dd/mm/yyyy&gt;</b>.
          </p>
        </div>
        <button className="button button-primary" disabled={importing !== null} onClick={() => fileInput.current?.click()}>
          {importing ? <><Loader2 size={15} className="spin" /> Importing…</> : <><Upload size={15} /> Select ZIP file</>}
        </button>
      </Card>
      {importing && <Alert tone="blue">Reading <b>{importing}</b> and computing model inputs for every participant. A full ADNI export takes about a minute.</Alert>}
      {imported && (
        <Alert tone="green" title={`${imported.file}:`}>
          {imported.rids.toLocaleString()} participants with MCI visits · <b>{imported.added}</b> added, <b>{imported.updated}</b> updated · {imported.skipped_train.toLocaleString()} skipped (training data) · {imported.named} with a name from the data.
        </Alert>
      )}
      {(error || list.error) && <Alert title="Error." onRetry={list.error ? list.reload : undefined}>{error ?? list.error}</Alert>}

      <Card className="patient-table-card">
        <div className="table-toolbar">
          <div><h2>Patients <span>{patients.length}</span></h2><p>2-year risk from the most complete model for each visit</p></div>
          <div className="table-controls">
            <label className="search-input"><Search size={15} /><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search name or ID…" /></label>
            <div className="filter-wrap"><SlidersHorizontal size={15} /><select aria-label="Filter patients" value={filter} onChange={(e) => setFilter(e.target.value as (typeof FILTERS)[number])}>{FILTERS.map((x) => <option key={x}>{x}</option>)}</select></div>
          </div>
        </div>
        <div className="table-overflow">
          <table className="patient-table">
            <thead><tr><th>Patient</th><th>Source</th><th>Age / sex</th><th>MMSE</th><th>2-year risk</th><th>Model</th><th>Visit</th><th>Latest MRI</th><th><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>
              {list.loading && !list.data && <tr><td colSpan={9}><Empty icon={<Loader2 size={20} className="spin" />} title="Loading patients…" /></td></tr>}
              {visible.map((p) => (
                <tr key={p.id} className="clickable-row" onClick={() => router.push(`/patient-risk?patient=${encodeURIComponent(p.id)}`)}>
                  <td><span className="table-patient"><span className="table-avatar">{initials(p.name)}</span><span><strong>{p.name}</strong><small>{p.rid ? `RID ${p.rid}` : p.id.slice(0, 15)}</small></span></span></td>
                  <td><Pill tone={p.source === 'ADNI import' ? 'blue' : 'slate'}>{p.source}</Pill></td>
                  <td>{num(p.age)} <span className="text-muted">/ {p.sex === 'Female' ? 'F' : p.sex === 'Male' ? 'M' : '—'}</span></td>
                  <td>{num(p.mmse)}<span className="text-muted"> / 30</span></td>
                  <td>{p.risk ? <div className="risk-cell"><span className={`risk-dot ${BAND_TONE[p.risk.band]}`} /><strong>{pct(p.risk.risk)}</strong><Pill tone={BAND_TONE[p.risk.band]}>{p.risk.band_label}</Pill></div> : <span className="text-muted">No estimate</span>}</td>
                  <td>{p.risk?.model ?? '—'}</td>
                  <td>{day(p.visit)}</td>
                  <td>{day(p.mri_date)}</td>
                  <td onClick={(e) => e.stopPropagation()}>
                    <div className="row-actions">
                      <button className={cx('icon-button', p.starred && 'is-starred')} aria-label={p.starred ? 'Remove star' : 'Star patient'} onClick={() => void toggleStar(p)}><Star size={16} fill={p.starred ? 'currentColor' : 'none'} /></button>
                      <button className="icon-button delete-action" aria-label="Delete patient" onClick={() => setConfirmDelete(p)}><Trash2 size={15} /></button>
                    </div>
                  </td>
                </tr>
              ))}
              {list.data && !shown.length && (
                <tr><td colSpan={9}><Empty icon={<Database size={22} />} title={patients.length ? 'No patients match' : 'No patients yet'}>{patients.length ? 'Try another search or filter.' : 'Add a patient or import an ADNI ZIP above.'}</Empty></td></tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="table-bottom">
          <span>Showing <strong>{visible.length}</strong> of <strong>{shown.length}</strong> patients{shown.length !== patients.length && ` (${patients.length} in total)`}</span>
          <div className="table-pagination">
            <button disabled={page <= 1} onClick={() => setPage(page - 1)} aria-label="Previous page"><ChevronLeft size={12} /></button>
            <button className="page-number">{Math.min(page, pages)} / {pages}</button>
            <button disabled={page >= pages} onClick={() => setPage(page + 1)} aria-label="Next page"><ChevronRight size={12} /></button>
          </div>
        </div>
      </Card>

      {confirmDelete && (
        <div className="modal-scrim" role="dialog" aria-modal="true" aria-label="Delete patient">
          <Card className="modal-card">
            <h3>Delete {confirmDelete.name}?</h3>
            <p>The saved visit and its inputs are removed from the patient store. This cannot be undone.</p>
            <div className="action-pair">
              <button className="button button-outline" onClick={() => setConfirmDelete(null)}>Cancel</button>
              <button className="button button-danger" onClick={() => void remove(confirmDelete)}><Trash2 size={14} /> Delete</button>
            </div>
          </Card>
        </div>
      )}
    </>
  )
}
