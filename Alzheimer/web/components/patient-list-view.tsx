'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Check,
  Download,
  FileUp,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Star,
  Trash2,
  X,
} from 'lucide-react'
import {
  ApiError,
  deletePatient,
  importAdniZip,
  listPatients,
  toggleStarPatient,
  type PatientRecord,
  type PredictResponse,
  type RiskHorizonEstimate,
} from '@/lib/api'

export type WorkspacePatient = {
  id: string
  name: string
  initials: string
  age: number
  sex: string
  mmse: number
  risk: number
  band: string
  mri: string
  starred?: boolean
}

function extractRiskPct(val: number | RiskHorizonEstimate | undefined): number {
  if (val === undefined || val === null) return 0
  if (typeof val === 'number') return Math.round(val > 1 ? val : val * 100)
  return Math.round(val.probability > 1 ? val.probability : val.probability * 100)
}

function extractRiskBand(val: number | RiskHorizonEstimate | undefined, pct: number): string {
  if (val && typeof val === 'object' && val.risk_band) return val.risk_band
  return pct < 25 ? 'Low' : pct < 50 ? 'Moderate' : 'Elevated'
}

function toWorkspacePatient(record: PatientRecord): WorkspacePatient {
  const displayName = record.name?.trim() || record.patient_id || record.id
  const initials = displayName
    .split(/\s+/)
    .map((n) => n[0] ?? '')
    .join('')
    .slice(0, 2)
    .toUpperCase() || 'PT'
  const twoYear = record.latest_risk?.risks?.['2_year']
  const risk = twoYear !== undefined ? extractRiskPct(twoYear) : 0
  const band = twoYear !== undefined ? extractRiskBand(twoYear, risk) : 'Low'
  return {
    id: record.id,
    name: displayName,
    initials,
    age: record.age ?? 0,
    sex: record.sex ?? 'Unknown',
    mmse: record.mmse ?? 0,
    risk,
    band,
    mri: record.mri_date || record.visit || '—',
    starred: Boolean(record.starred),
  }
}

export function PatientListView({
  onSelectPatient,
  onAddPatient,
  onNotice,
}: {
  onSelectPatient?: (patient: WorkspacePatient, predictResult?: PredictResponse | null) => void
  onAddPatient?: () => void
  onNotice?: (text: string) => void
}) {
  const [records, setRecords] = useState<PatientRecord[]>([])
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState('All patients')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [localToast, setLocalToast] = useState('')
  const [confirmDelete, setConfirmDelete] = useState<WorkspacePatient | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [importing, setImporting] = useState(false)
  const [starringId, setStarringId] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const notify = useCallback(
    (msg: string) => {
      if (onNotice) {
        onNotice(msg)
      } else {
        setLocalToast(msg)
        window.setTimeout(() => setLocalToast(''), 3200)
      }
    },
    [onNotice]
  )

  const fetchPatients = useCallback(async (query: string) => {
    setLoading(true)
    setError(null)
    try {
      const list = await listPatients(query)
      setRecords(list)
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Failed to load patient list.'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void fetchPatients(search)
    }, 200)
    return () => window.clearTimeout(timer)
  }, [search, fetchPatients])

  const mappedPatients = useMemo(() => records.map(toWorkspacePatient), [records])

  const filteredPatients = useMemo(() => {
    return mappedPatients.filter((p) => {
      if (filter === 'All patients') return true
      if (filter === 'Starred') return Boolean(p.starred)
      return p.band.toLowerCase() === filter.toLowerCase()
    })
  }, [mappedPatients, filter])

  const handleToggleStar = async (patient: WorkspacePatient) => {
    const nextStarred = !patient.starred
    setStarringId(patient.id)
    try {
      await toggleStarPatient(patient.id, nextStarred)
      setRecords((prev) =>
        prev.map((r) => (r.id === patient.id ? { ...r, starred: nextStarred } : r))
      )
      notify(nextStarred ? `Starred ${patient.name}.` : `Removed star from ${patient.name}.`)
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Failed to update star status.'
      setError(msg)
      notify(msg)
    } finally {
      setStarringId(null)
    }
  }

  const handleConfirmDelete = async () => {
    if (!confirmDelete) return
    setDeleting(true)
    try {
      await deletePatient(confirmDelete.id)
      const deletedName = confirmDelete.name
      setConfirmDelete(null)
      notify(`Deleted ${deletedName}.`)
      await fetchPatients(search)
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Failed to delete patient.'
      setError(msg)
      notify(msg)
      setConfirmDelete(null)
    } finally {
      setDeleting(false)
    }
  }

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return

    setImporting(true)
    setError(null)
    notify(`Uploading ${file.name}…`)
    try {
      const res = await importAdniZip(file)
      const count = res.imported_count ?? 0
      notify(`Imported ${count} patient${count === 1 ? '' : 's'} from ${file.name}.`)
      await fetchPatients(search)
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Failed to import ADNI ZIP.'
      setError(msg)
      notify(msg)
    } finally {
      setImporting(false)
    }
  }

  const elevatedCount = mappedPatients.filter((p) => p.band.toLowerCase() === 'elevated').length
  const starredCount = mappedPatients.filter((p) => p.starred).length
  const withRiskCount = records.filter((r) => r.latest_risk != null).length
  const availablePct = mappedPatients.length > 0 ? Math.round((withRiskCount / mappedPatients.length) * 100) : 0

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept=".zip,application/zip"
        className="sr-only"
        aria-label="Upload ADNI ZIP file"
        onChange={handleFileChange}
      />

      <div className="page-heading">
        <div>
          <div className="eyebrow">RESEARCH WORKSPACE</div>
          <h1>Patient list</h1>
          <p>Browse MCI patients and open their longitudinal risk profile.</p>
        </div>
        {onAddPatient && (
          <div className="heading-action">
            <button className="button button-primary" onClick={onAddPatient}>
              <Plus size={16} /> Add patient
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="api-alert api-alert-red" role="alert" style={{ marginBottom: 14, alignItems: 'center' }}>
          <AlertTriangle size={15} style={{ flexShrink: 0 }} />
          <div>
            <strong>Patient list error.</strong> {error}
          </div>
          <button type="button" className="button button-outline button-sm" onClick={() => void fetchPatients(search)}>
            <RefreshCw size={13} /> Retry
          </button>
        </div>
      )}

      <div className="list-stats">
        <div>
          <span>Total patients</span>
          <strong>{mappedPatients.length}</strong>
          <small>in this workspace</small>
        </div>
        <div>
          <span>Model available</span>
          <strong>{mappedPatients.length > 0 ? `${availablePct}%` : '—'}</strong>
          <small>
            <i className="mini-dot green-bg" /> {withRiskCount} of {mappedPatients.length} with estimates
          </small>
        </div>
        <div>
          <span>Elevated risk</span>
          <strong>{elevatedCount}</strong>
          <small>
            <i className="mini-dot red-bg" /> Needs follow-up
          </small>
        </div>
        <div>
          <span>Starred</span>
          <strong>{starredCount}</strong>
          <small>saved profiles</small>
        </div>
      </div>

      <section className="card patient-table-card">
        <div className="table-toolbar">
          <div>
            <h2>
              Patients <span>{mappedPatients.length}</span>
            </h2>
            <p>{loading ? 'Syncing with backend…' : 'Synced with backend'}</p>
          </div>
          <div className="table-controls">
            <label className="search-input">
              <Search size={15} />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search name or ID..."
              />
            </label>
            <div className="filter-wrap">
              <SlidersHorizontal size={15} />
              <select aria-label="Filter patients" value={filter} onChange={(e) => setFilter(e.target.value)}>
                <option>All patients</option>
                <option>Starred</option>
                <option>Low</option>
                <option>Moderate</option>
                <option>Elevated</option>
              </select>
            </div>
            <button
              type="button"
              className="button button-outline button-sm"
              disabled={importing}
              onClick={() => fileInputRef.current?.click()}
            >
              {importing ? (
                <>
                  <Loader2 size={14} style={{ animation: 'spin 1s linear infinite' }} /> Importing…
                </>
              ) : (
                <>
                  <FileUp size={15} /> Import ADNI ZIP
                </>
              )}
            </button>
          </div>
        </div>

        <div className="table-overflow">
          <table className="patient-table">
            <thead>
              <tr>
                <th>Patient</th>
                <th>Age / sex</th>
                <th>MMSE</th>
                <th>2-year risk</th>
                <th>Latest MRI</th>
                <th>Model status</th>
                <th>
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {loading && records.length === 0 ? (
                <tr>
                  <td colSpan={7}>
                    <div className="table-empty">
                      <Loader2 size={22} style={{ animation: 'spin 1s linear infinite' }} />
                      <strong>Loading patients…</strong>
                      <span>Fetching patient records from backend.</span>
                    </div>
                  </td>
                </tr>
              ) : (
                filteredPatients.map((p) => {
                  const rec = records.find((r) => r.id === p.id)
                  const bandKey = p.band.toLowerCase()
                  return (
                    <tr key={p.id}>
                      <td>
                        <button
                          className="table-patient"
                          onClick={() => onSelectPatient?.(p, rec?.latest_risk ?? null)}
                        >
                          <span className="table-avatar">{p.initials}</span>
                          <span>
                            <strong>{p.name}</strong>
                            <small>{p.id}</small>
                          </span>
                        </button>
                      </td>
                      <td>
                        {p.age} <span className="text-muted">/ {p.sex === 'Female' ? 'F' : p.sex === 'Male' ? 'M' : p.sex}</span>
                      </td>
                      <td>
                        {p.mmse}
                        <span className="text-muted"> / 30</span>
                      </td>
                      <td>
                        <div className="risk-cell">
                          <span className={`risk-dot ${bandKey}`} />
                          <strong>{p.risk}%</strong>
                          <span className={`pill pill-${bandKey}`}>{p.band}</span>
                        </div>
                      </td>
                      <td>{p.mri}</td>
                      <td>
                        <span className="model-available">
                          <i /> {rec?.latest_risk ? `Model ${rec.latest_risk.best_model.code}` : 'Available'}
                        </span>
                      </td>
                      <td>
                        <div className="row-actions">
                          <button
                            className={`icon-button${p.starred ? ' is-starred' : ''}`}
                            aria-label={p.starred ? 'Remove star' : 'Star patient'}
                            disabled={starringId === p.id}
                            onClick={() => void handleToggleStar(p)}
                          >
                            <Star size={16} fill={p.starred ? 'currentColor' : 'none'} />
                          </button>
                          <button
                            className="icon-button delete-action"
                            aria-label="Delete patient"
                            onClick={() => setConfirmDelete(p)}
                          >
                            <Trash2 size={15} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })
              )}
              {!loading && filteredPatients.length === 0 && (
                <tr>
                  <td colSpan={7}>
                    <div className="table-empty">
                      <Search size={22} />
                      <strong>No patients found</strong>
                      <span>Try a different search, filter, or import an ADNI ZIP.</span>
                    </div>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="table-bottom">
          <span>
            Showing <strong>{filteredPatients.length}</strong> of <strong>{mappedPatients.length}</strong> patients
          </span>
          <div className="table-pagination">
            <button disabled>Previous</button>
            <button className="page-number">1</button>
            <button disabled>Next</button>
          </div>
        </div>
      </section>

      <section className="card import-panel">
        <div className="import-symbol">
          <FileUp size={19} />
        </div>
        <div className="import-description">
          <h3>Import an ADNI data export</h3>
          <p>Upload a ZIP containing a supported ADNI export to batch-import patient records into the workspace.</p>
        </div>
        <button
          type="button"
          className="button button-outline"
          disabled={importing}
          onClick={() => fileInputRef.current?.click()}
        >
          <Download size={15} /> {importing ? 'Uploading…' : 'Select ADNI ZIP'}
        </button>
      </section>

      {confirmDelete && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-dialog-title"
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(20, 35, 58, 0.45)',
            display: 'grid',
            placeItems: 'center',
            zIndex: 70,
            padding: 16,
          }}
        >
          <section className="card" style={{ maxWidth: 400, width: '100%', padding: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <h3 id="delete-dialog-title" style={{ margin: 0, fontSize: 14, fontWeight: 650 }}>
                Delete patient record?
              </h3>
              <button
                type="button"
                className="icon-button"
                aria-label="Close confirmation"
                onClick={() => setConfirmDelete(null)}
              >
                <X size={16} />
              </button>
            </div>
            <p style={{ margin: '0 0 16px', fontSize: 11, color: '#64738a', lineHeight: 1.55 }}>
              Are you sure you want to remove <strong>{confirmDelete.name}</strong> ({confirmDelete.id})? This action
              cannot be undone.
            </p>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button
                type="button"
                className="button button-outline"
                disabled={deleting}
                onClick={() => setConfirmDelete(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="button button-primary"
                style={{ background: '#b83b32' }}
                disabled={deleting}
                onClick={() => void handleConfirmDelete()}
              >
                {deleting ? (
                  <>
                    <Loader2 size={14} style={{ animation: 'spin 1s linear infinite' }} /> Deleting…
                  </>
                ) : (
                  'Delete patient'
                )}
              </button>
            </div>
          </section>
        </div>
      )}

      {localToast && (
        <div className="toast-message" role="status">
          <Check size={16} />
          {localToast}
        </div>
      )}
    </>
  )
}
