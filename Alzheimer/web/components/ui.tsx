'use client'

import type { ReactNode } from 'react'
import { AlertTriangle, Info, Loader2, RefreshCw } from 'lucide-react'
import type { Band } from '@/lib/api'
import { BAND_TONE } from '@/lib/format'

export const cx = (...classes: Array<string | false | null | undefined>) => classes.filter(Boolean).join(' ')

export function PageTitle({ eyebrow, title, description, action }: { eyebrow?: string; title: string; description?: ReactNode; action?: ReactNode }) {
  return (
    <div className="page-heading">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {action && <div className="heading-action">{action}</div>}
    </div>
  )
}

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={cx('card', className)}>{children}</section>
}

export function CardHeading({ title, sub, action }: { title: string; sub?: ReactNode; action?: ReactNode }) {
  return (
    <div className="card-heading">
      <div>
        <h3>{title}</h3>
        {sub && <p>{sub}</p>}
      </div>
      {action}
    </div>
  )
}

export function Pill({ children, tone = 'blue' }: { children: ReactNode; tone?: string }) {
  return <span className={`pill pill-${tone}`}>{children}</span>
}

export function BandPill({ band, label }: { band: Band; label: string }) {
  return (
    <Pill tone={BAND_TONE[band]}>
      <span className="small-dot" />
      {label}
    </Pill>
  )
}

export function MetricCard({ label, value, caption, trend }: { label: string; value: ReactNode; caption?: ReactNode; trend?: ReactNode }) {
  return (
    <Card className="metric-card">
      <div className="metric-card-title"><span>{label}</span></div>
      <strong>{value}</strong>
      {caption && <div className="metric-caption">{caption}</div>}
      {trend && <div className="metric-trend">{trend}</div>}
    </Card>
  )
}

export function Alert({ tone = 'red', title, children, onRetry }: { tone?: 'red' | 'amber' | 'blue' | 'green'; title?: string; children?: ReactNode; onRetry?: () => void }) {
  const Icon = tone === 'blue' || tone === 'green' ? Info : AlertTriangle
  return (
    <div className={`alert alert-${tone}`} role={tone === 'red' ? 'alert' : 'status'}>
      <Icon size={15} />
      <div>
        {title && <strong>{title} </strong>}
        {children}
      </div>
      {onRetry && (
        <button type="button" className="button button-outline button-sm" onClick={onRetry}>
          <RefreshCw size={13} /> Retry
        </button>
      )}
    </div>
  )
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="loading-row" aria-busy="true">
      <Loader2 size={16} className="spin" /> {label}
    </div>
  )
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="table-empty">
      {icon}
      <strong>{title}</strong>
      {children && <span>{children}</span>}
    </div>
  )
}

/** Renders the **bold** markup used by the narrative texts of the Python system. */
export function RichText({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g)
  return <>{parts.map((p, i) => (p.startsWith('**') && p.endsWith('**') ? <strong key={i}>{p.slice(2, -2)}</strong> : p))}</>
}

export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: Array<{ value: T; label: ReactNode }>; onChange: (v: T) => void; label: string }) {
  return (
    <div className="horizon-control" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} className={value === o.value ? 'horizon-selected' : ''} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Tabs<T extends string>({ tabs, value, onChange, label }: { tabs: readonly T[]; value: T; onChange: (t: T) => void; label: string }) {
  return (
    <div className="performance-tabs" role="tablist" aria-label={label}>
      {tabs.map((t) => (
        <button key={t} type="button" role="tab" aria-selected={value === t} className={value === t ? 'performance-tab-active' : ''} onClick={() => onChange(t)}>
          {t}
        </button>
      ))}
    </div>
  )
}
