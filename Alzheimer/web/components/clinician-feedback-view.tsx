'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  ArrowRight,
  Check,
  Download,
  Filter,
  Info,
  Loader2,
  MessageSquareText,
  RefreshCw,
  ShieldCheck,
  X,
} from 'lucide-react'
import {
  ApiError,
  listClinicianFeedback,
  submitClinicianFeedback,
  type ClinicianFeedbackInput,
  type ClinicianFeedbackItem,
  type FeedbackAgreement,
} from '@/lib/api'

const DEFAULT_PATIENTS = [
  { id: 'ADNI-0412', name: 'Margaret Chen' },
  { id: 'ADNI-0387', name: 'Robert Williams' },
  { id: 'ADNI-0521', name: 'Eleanor Brooks' },
  { id: 'ADNI-0294', name: 'James Patterson' },
  { id: 'ADNI-0618', name: 'Aisha Patel' },
]

const CONTEXT_TAGS = [
  'MRI quality',
  'Cognitive fluctuation',
  'Comorbidities',
  'Therapy note',
  'Other clinical context',
]

function formatFeedbackDate(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  })
}

export function ClinicianFeedbackView({
  patients = DEFAULT_PATIENTS,
  onNotice,
}: {
  patients?: Array<{ id: string; name: string }>
  onNotice?: (text: string) => void
}) {
  const [entries, setEntries] = useState<ClinicianFeedbackItem[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [localToast, setLocalToast] = useState('')

  const [filter, setFilter] = useState('All')
  const [patientName, setPatientName] = useState(patients[0]?.name ?? 'Margaret Chen')
  const [visitDate, setVisitDate] = useState('')

  useEffect(() => {
    setVisitDate((prev) => prev || new Date().toISOString().slice(0, 10))
  }, [])
  const [agreement, setAgreement] = useState<FeedbackAgreement>('Agree')
  const [contextTag, setContextTag] = useState('MRI quality')
  const [comment, setComment] = useState('')
  const [submitting, setSubmitting] = useState(false)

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

  const fetchFeedback = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const list = await listClinicianFeedback()
      setEntries(list)
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Failed to load clinician feedback.'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void fetchFeedback()
  }, [fetchFeedback])

  const filteredEntries = useMemo(
    () => entries.filter((f) => filter === 'All' || f.status === filter),
    [entries, filter]
  )

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    setSubmitting(true)
    setError(null)

    const selected = patients.find((p) => p.name === patientName)
    const payload: ClinicianFeedbackInput = {
      patient_id: selected?.id,
      patient_label: patientName,
      visit_date: visitDate || undefined,
      agreement,
      tags: contextTag ? [contextTag] : [],
      comment: comment.trim(),
    }

    try {
      const created = await submitClinicianFeedback(payload)
      setEntries((prev) => [created, ...prev])
      setComment('')
      setAgreement('Agree')
      setContextTag('MRI quality')
      notify('Clinician feedback logged.')
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Failed to submit clinician feedback.'
      setError(msg)
      notify(msg)
    } finally {
      setSubmitting(false)
    }
  }

  const flaggedCount = entries.filter((f) => f.status === 'Flagged for follow-up').length

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">CLINICIAN–MODEL COLLABORATION</div>
          <h1>Clinician feedback</h1>
          <p>
            Record how a model estimate aligns with your clinical assessment and surface context for review.
          </p>
        </div>
        <div className="heading-action">
          <span className="pill pill-blue">
            <MessageSquareText size={13} /> Two-way learning
          </span>
        </div>
      </div>

      {error && (
        <div className="api-alert api-alert-red" role="alert" style={{ marginBottom: 14, alignItems: 'center' }}>
          <AlertTriangle size={15} style={{ flexShrink: 0 }} />
          <div>
            <strong>Feedback error.</strong> {error}
          </div>
          <button type="button" className="button button-outline button-sm" onClick={() => void fetchFeedback()}>
            <RefreshCw size={13} /> Retry
          </button>
        </div>
      )}

      <div className="feedback-overview">
        <div className="feedback-overview-icon">
          <MessageSquareText size={18} />
        </div>
        <div>
          <strong>Clinical context matters.</strong>
          <span>
            {' '}
            Your feedback is recorded alongside the model estimate to help review disagreements and identify potential
            data caveats.
          </span>
        </div>
        <div className="feedback-overview-stats">
          <div>
            <strong>{entries.length}</strong>
            <span>Entries logged</span>
          </div>
          <div>
            <strong>{flaggedCount}</strong>
            <span>For follow-up</span>
          </div>
        </div>
      </div>

      <div className="feedback-layout">
        <section className="card feedback-form-card">
          <div className="card-heading">
            <div>
              <h3>Share a clinical assessment</h3>
              <p>Capture your interpretation and any relevant context</p>
            </div>
          </div>

          <form onSubmit={handleSubmit}>
            <label className="field">
              Patient or visit
              <select value={patientName} onChange={(e) => setPatientName(e.target.value)}>
                {patients.map((p) => (
                  <option key={p.id} value={p.name}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              Visit date
              <input type="date" value={visitDate} onChange={(e) => setVisitDate(e.target.value)} />
            </label>

            <fieldset className="feedback-choice">
              <legend>How does your assessment compare?</legend>
              <div className="choice-grid">
                <label className={`choice-card${agreement === 'Agree' ? ' choice-active' : ''}`}>
                  <input
                    type="radio"
                    name="agreement"
                    value="Agree"
                    checked={agreement === 'Agree'}
                    onChange={() => setAgreement('Agree')}
                  />
                  <span className="choice-check">
                    <Check size={12} />
                  </span>
                  <span>
                    <strong>Agree</strong>
                    <small>Estimate aligns with assessment</small>
                  </span>
                </label>

                <label className={`choice-card${agreement === 'Disagree' ? ' choice-disagree' : ''}`}>
                  <input
                    type="radio"
                    name="agreement"
                    value="Disagree"
                    checked={agreement === 'Disagree'}
                    onChange={() => setAgreement('Disagree')}
                  />
                  <span className="choice-check">
                    <X size={12} />
                  </span>
                  <span>
                    <strong>Disagree</strong>
                    <small>Estimate differs from assessment</small>
                  </span>
                </label>
              </div>
            </fieldset>

            <label className="field">
              Primary context or data caveat
              <select value={contextTag} onChange={(e) => setContextTag(e.target.value)}>
                {CONTEXT_TAGS.map((tag) => (
                  <option key={tag} value={tag}>
                    {tag}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              Clinical note <span className="optional-label">Optional</span>
              <textarea
                value={comment}
                onChange={(e) => setComment(e.target.value)}
                rows={4}
                placeholder="Add relevant context (avoid directly identifying details)..."
              />
            </label>

            <div className="feedback-privacy">
              <ShieldCheck size={14} /> Do not include patient names or other directly identifying details in notes.
            </div>

            <button type="submit" className="button button-primary feedback-submit" disabled={submitting}>
              {submitting ? (
                <>
                  <Loader2 size={15} style={{ animation: 'spin 1s linear infinite' }} /> Submitting…
                </>
              ) : (
                <>
                  <MessageSquareText size={15} /> Log feedback
                </>
              )}
            </button>
          </form>
        </section>

        <div className="feedback-log">
          <section className="card feedback-log-card">
            <div className="log-heading">
              <div>
                <h2>
                  Feedback log <span>{filteredEntries.length}</span>
                </h2>
                <p>Recent clinician-submitted entries</p>
              </div>
              <button
                type="button"
                className="button button-outline button-sm"
                onClick={() => {
                  const csv = [
                    'Patient,Visit Date,Assessment,Tags,Comment,Status,Created At',
                    ...entries.map(
                      (f) =>
                        `"${f.patient_label || f.patient_id || 'Unknown'}","${f.visit_date || ''}","${f.agreement}","${(f.tags || []).join('; ')}","${(f.comment || '').replace(/"/g, '""')}","${f.status}","${f.created_at}"`
                    ),
                  ].join('\n')
                  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }))
                  const a = document.createElement('a')
                  a.href = url
                  a.download = 'clinician-feedback.csv'
                  a.click()
                  URL.revokeObjectURL(url)
                }}
              >
                <Download size={14} /> Export
              </button>
            </div>

            <div className="log-filter-row">
              <div className="log-filters">
                {['All', 'Logged for review', 'Flagged for follow-up'].map((f) => (
                  <button
                    key={f}
                    type="button"
                    className={filter === f ? 'log-filter-active' : ''}
                    onClick={() => setFilter(f)}
                  >
                    {f}
                  </button>
                ))}
              </div>
              <button type="button" className="icon-button" aria-label="Filter feedback log">
                <Filter size={15} />
              </button>
            </div>

            <div className="feedback-entries">
              {loading ? (
                <div className="log-empty">
                  <Loader2 size={22} style={{ animation: 'spin 1s linear infinite' }} />
                  <strong>Loading feedback…</strong>
                  <span>Fetching clinician feedback entries.</span>
                </div>
              ) : filteredEntries.length > 0 ? (
                filteredEntries.map((f) => {
                  const label = f.patient_label || f.patient_id || 'Patient'
                  const initials = label
                    .split(' ')
                    .map((n) => n[0] ?? '')
                    .join('')
                    .slice(0, 2)
                    .toUpperCase()
                  const isAgree = f.agreement === 'Agree'
                  const isFlagged = f.status === 'Flagged for follow-up'
                  const contextSummary = [
                    ...(f.tags ?? []),
                    f.comment?.trim() ? f.comment.trim() : null,
                  ]
                    .filter(Boolean)
                    .join(' · ')

                  return (
                    <article className="feedback-entry" key={f.id}>
                      <div className="entry-avatar">{initials || 'PT'}</div>
                      <div className="entry-content">
                        <div className="entry-heading">
                          <strong>{label}</strong>
                          <span>{formatFeedbackDate(f.created_at)}</span>
                        </div>
                        <div className="entry-kind">
                          <span className={isAgree ? 'agree-icon' : 'disagree-icon'}>
                            {isAgree ? <Check size={12} /> : <X size={12} />}
                          </span>
                          {f.agreement} with model estimate
                          {f.visit_date ? ` · Visit ${f.visit_date}` : ''}
                        </div>
                        {contextSummary && <p>{contextSummary}</p>}
                        <span className={`pill pill-${isFlagged ? 'amber' : 'green'}`}>
                          {isFlagged && <AlertTriangle size={11} />} {f.status}
                        </span>
                      </div>
                    </article>
                  )
                })
              ) : (
                <div className="log-empty">
                  <MessageSquareText size={22} />
                  <strong>No entries match this filter</strong>
                  <span>Submit feedback or choose another filter to view the feedback log.</span>
                </div>
              )}
            </div>

            <div className="log-footer">
              <span>
                Showing <strong>{filteredEntries.length}</strong> of {entries.length} entries
              </span>
              <span>
                Synced <i className="status-dot" />
              </span>
            </div>
          </section>

          <section className="card feedback-guidance">
            <div className="guidance-icon">
              <Info size={15} />
            </div>
            <div>
              <strong>How feedback is used</strong>
              <p>
                Entries are intended for quality review and research. A disagreement does not change the model estimate
                or establish a diagnosis.
              </p>
            </div>
            <button type="button" className="text-link">
              Feedback guidance <ArrowRight size={13} />
            </button>
          </section>
        </div>
      </div>

      <div className="performance-caveat">
        <Info size={15} />
        <span>
          Feedback entries are persisted to the backend when available, with automatic local browser fallback if the
          endpoint is unavailable.
        </span>
      </div>

      {localToast && (
        <div className="toast-message" role="status">
          <Check size={16} />
          {localToast}
        </div>
      )}
    </>
  )
}
