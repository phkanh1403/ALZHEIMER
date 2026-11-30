import type { Band } from './api'

export const pct = (p: number | null | undefined, digits = 0) =>
  p === null || p === undefined || Number.isNaN(p) ? '—' : `${(p * 100).toFixed(digits)}%`

export const num = (v: number | string | null | undefined, digits = 0) => {
  if (v === null || v === undefined || v === '') return '—'
  if (typeof v === 'string') return v
  return Number.isFinite(v) ? v.toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits }) : '—'
}

export const signed = (v: number | null | undefined, digits = 3) =>
  v === null || v === undefined ? '—' : `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}`

/** ISO day (YYYY-MM-DD) -> dd/mm/yyyy, the format used for default patient names. */
export const day = (iso: string | null | undefined) => {
  if (!iso) return '—'
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso)
  return m ? `${m[3]}/${m[2]}/${m[1]}` : iso
}

export const todayIso = () => {
  const d = new Date()
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10)
}

export const BAND_TONE: Record<Band, string> = { low: 'low', mid: 'moderate', high: 'elevated' }
export const BAND_COLOR: Record<Band, string> = { low: '#3f9a6c', mid: '#d49a32', high: '#c9584c' }
export const MODEL_COLORS: Record<string, string> = { M0: '#9aa5b1', M1: '#7fa7de', M2: '#4a7fcf', M3: '#1b5ec9' }

export const initials = (name: string) => {
  const words = name.replace(/[^\p{L}\p{N}\s]/gu, ' ').trim().split(/\s+/).filter(Boolean)
  if (!words.length) return 'PT'
  if (/^\d+$/.test(words[0])) return `#${words[0]}`.slice(0, 4)
  return words.map((w) => w[0]).join('').slice(0, 2).toUpperCase()
}

export const errorText = (err: unknown, fallback = 'Something went wrong.') =>
  err instanceof Error ? err.message : fallback
