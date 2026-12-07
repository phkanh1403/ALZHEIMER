'use client'

import { ArrowDownRight, ArrowUpRight, Info } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Assessment, HorizonEstimate, ModelCode } from '@/lib/api'
import { BAND_COLOR, num, pct } from '@/lib/format'
import { BandPill, Card, CardHeading, cx, RichText, Segmented } from './ui'

const TILE_KEYS = ['age', 'sex', 'education', 'tau', 'mmse', 'faq', 'adas13', 'ravlt_delay', 'hippo_adj', 'entor', 'adas13_slope', 'hippo_slope']
const DIGITS: Record<string, number> = { tau: 1, adas13: 1, entor: 2, adas13_slope: 2, faq_slope: 2, entor_slope: 3, hippo_slope: 0 }

export function RiskPanels({ a, horizon, onHorizon, onModel }: { a: Assessment; horizon: number; onHorizon: (d: number) => void; onModel: (m: ModelCode) => void }) {
  const h = a.horizons.find((x) => x.days === horizon) ?? a.horizons.find((x) => x.days === a.primary_days)!
  return (
    <>
      <Card className="summary-card">
        <RichText text={a.summary} />
      </Card>
      <div className="risk-layout">
        <div className="risk-primary">
          <EstimateCard a={a} h={h} onHorizon={onHorizon} />
          <CohortCard h={h} />
        </div>
        <div className="risk-secondary">
          <ModelCard a={a} horizon={h.days} onModel={onModel} />
          <DriversCard a={a} />
        </div>
      </div>
      <ValuesCard a={a} />
    </>
  )
}

function EstimateCard({ a, h, onHorizon }: { a: Assessment; h: HorizonEstimate; onHorizon: (d: number) => void }) {
  const crosses = h.low !== null && h.high !== null && [a.bands.lower, a.bands.upper].some((c) => h.low! < c && c <= h.high!)
  return (
    <Card className="estimate-card">
      <div className="estimate-top">
        <div>
          <span className="metric-label">RISK OF A DEMENTIA DIAGNOSIS WITHIN {h.label.toUpperCase()}</span>
          <div className="risk-number" style={{ color: BAND_COLOR[h.band] }}>{(h.risk * 100).toFixed(0)}<span>%</span></div>
        </div>
        <Segmented label="Time frame" value={String(h.days)} onChange={(v) => onHorizon(Number(v))} options={a.horizons.map((x) => ({ value: String(x.days), label: x.label }))} />
      </div>
      <div className="estimate-bottom">
        <BandPill band={h.band} label={h.band_label} />
        {h.low !== null && <span className="ci-label">95% range <strong>{pct(h.low)}–{pct(h.high)}</strong></span>}
        <span className="estimate-disclaimer">{a.model.name}</span>
      </div>
      <div className="band-meter" aria-hidden>
        <span className="band-zone low" style={{ width: `${a.bands.lower * 100}%` }} />
        <span className="band-zone mid" style={{ width: `${(a.bands.upper - a.bands.lower) * 100}%` }} />
        <span className="band-zone high" style={{ width: `${(1 - a.bands.upper) * 100}%` }} />
        {h.low !== null && <i className="band-range" style={{ left: `${h.low * 100}%`, width: `${(h.high! - h.low) * 100}%` }} />}
        <b className="band-needle" style={{ left: `${h.risk * 100}%` }} />
      </div>
      <div className="band-scale"><span>0%</span><span style={{ left: `${a.bands.lower * 100}%` }}>{pct(a.bands.lower)}</span><span style={{ left: `${a.bands.upper * 100}%` }}>{pct(a.bands.upper)}</span><span>100%</span></div>
      <p className="card-caption">
        Bands: {a.bands.labels.low.toLowerCase()} &lt; {pct(a.bands.lower)}, {a.bands.labels.mid.toLowerCase()} {pct(a.bands.lower)}–{pct(a.bands.upper)}, {a.bands.labels.high.toLowerCase()} ≥ {pct(a.bands.upper)} (the decision thresholds used to evaluate the models, not a clinical guideline).
        {crosses && ' The 95% range crosses a band boundary, so the band is uncertain.'}
      </p>
    </Card>
  )
}

function CohortCard({ h }: { h: HorizonEstimate }) {
  if (!h.cohort) return null
  const { counts, bin_width, n, share_below } = h.cohort
  const patientBin = Math.min(counts.length - 1, Math.floor(h.risk / bin_width))
  const data = counts.map((c, i) => ({ x: Math.round(i * bin_width * 100), count: c, i }))
  return (
    <Card className="chart-card">
      <CardHeading title="Compared with the study cohort" sub={`Predicted risk within ${h.label} · same model · latest MCI visit of each training patient`} action={<span className="source-tag">ADNI · n={n.toLocaleString()}</span>} />
      <div className="chart-wrap cohort-chart">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 8, left: -18, bottom: 0 }} barCategoryGap={1}>
            <CartesianGrid stroke="#edf1f6" vertical={false} />
            <XAxis dataKey="x" tickFormatter={(v) => `${v}%`} interval={4} axisLine={false} tickLine={false} tick={{ fill: '#8390a1', fontSize: 10 }} />
            <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#8390a1', fontSize: 10 }} />
            <Tooltip formatter={(v) => [`${v} patients`, 'Study patients']} labelFormatter={(v) => `Risk ${v}–${Number(v) + Math.round(bin_width * 100)}%`} />
            <Bar dataKey="count" radius={[3, 3, 0, 0]}>
              {data.map((d) => <Cell key={d.i} fill={d.i === patientBin ? BAND_COLOR[h.band] : '#cfdbea'} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="cohort-compare-note"><span className="cohort-key" style={{ background: BAND_COLOR[h.band] }} /> This patient: <strong>{pct(h.risk)}</strong> — higher than <strong>{pct(share_below)}</strong> of study patients.</div>
    </Card>
  )
}

function ModelCard({ a, horizon, onModel }: { a: Assessment; horizon: number; onModel: (m: ModelCode) => void }) {
  const rows = a.applicable_models.map((m) => ({ m, e: a.by_model[m.code]?.find((x) => x.days === horizon) }))
  // models that are missing for the same reason are listed together (M1–M3 all need an MRI, for example)
  const missing = Object.entries(
    (['M1', 'M2', 'M3'] as ModelCode[]).reduce<Record<string, ModelCode[]>>((acc, c) => {
      const why = a.unavailable[c]
      if (why) acc[why] = [...(acc[why] ?? []), c]
      return acc
    }, {}),
  )
  return (
    <Card className="model-compare">
      <CardHeading title="Models for this visit" sub="Click a model to use it · the recommended model is the default" />
      {rows.map(({ m, e }) => (
        <button key={m.code} type="button" className={cx('model-row', m.code === a.model.code && 'model-row-active')} onClick={() => onModel(m.code)}>
          <span className="model-code">{m.code}</span>
          <span className="model-name">{m.name}{m.code === a.best_model && <em> · recommended</em>}</span>
          <span className="compare-meter"><i style={{ width: `${(e?.risk ?? 0) * 100}%`, background: e ? BAND_COLOR[e.band] : undefined }} /></span>
          <strong>{pct(e?.risk)}</strong>
        </button>
      ))}
      {missing.length > 0 && (
        <ul className="unavailable-list">
          {missing.map(([why, codes]) => <li key={why}><b>{codes.join(', ')}</b> not available: {why}</li>)}
        </ul>
      )}
      {a.comparison && (
        <div className="comparison-note">
          <strong>Four models on the same patients (paired set, {a.comparison.horizon_days / 365} years)</strong>
          <p><RichText text={a.comparison.note} /></p>
        </div>
      )}
    </Card>
  )
}

function DriversCard({ a }: { a: Assessment }) {
  const max = Math.max(...a.drivers.map((d) => Math.abs(d.effect)), 1e-9)
  return (
    <Card className="driver-card">
      <CardHeading title="What drives this estimate" sub="Effect on the log hazard vs an average study patient" action={<span className="tooltip-icon" title="Associations, not causal effects."><Info size={14} /></span>} />
      <div className="driver-list">
        {a.drivers.map((d) => (
          <div className="driver-row" key={d.feature}>
            <div className="driver-label"><span>{d.label}</span><span className="driver-value">{d.effect > 0 ? '+' : '−'}{Math.abs(d.effect).toFixed(2)}</span></div>
            <div className="driver-track"><span style={{ width: `${(Math.abs(d.effect) / max) * 100}%`, background: d.direction === 'raises' ? '#d0675b' : '#4f9f78' }} /></div>
            <div className="driver-direction"><span className="driver-arrow">{d.direction === 'raises' ? <ArrowUpRight size={13} /> : <ArrowDownRight size={13} />}</span>{d.direction === 'raises' ? 'Raises the estimate' : 'Lowers the estimate'}</div>
          </div>
        ))}
      </div>
      <div className="driver-note"><Info size={13} /> The model also adjusts for MRI field strength.</div>
    </Card>
  )
}

function ValuesCard({ a }: { a: Assessment }) {
  const values = a.values.filter((v) => TILE_KEYS.includes(v.key) || (v.value !== null && v.key.endsWith('slope')))
  const p = a.provenance
  return (
    <Card className="biomarker-card values-card">
      <CardHeading title="Values used at this visit" sub={`Visit ${a.visit} · “—” means not available at this visit`} />
      <div className="values-grid">
        {values.map((v) => (
          <div className="measure-tile" key={v.key}>
            <span>{v.label}</span>
            <div className="measure-value">{typeof v.value === 'number' ? num(v.value, DIGITS[v.key] ?? (Number.isInteger(v.value) ? 0 : 1)) : v.value ?? '—'}<small>{v.value !== null ? v.unit : ''}</small></div>
          </div>
        ))}
      </div>
      <div className="measure-footer provenance">
        <span>Latest MRI: <b>{p.mri_date ?? '—'}</b>{p.scanner && p.scanner !== 'NA' ? ` · scanner ${p.scanner}` : ''}</span>
        <span>MRI trend from <b>{p.mri_from ?? '—'}</b>{p.mri_span_days ? ` (${p.mri_span_days} days)` : ''}</span>
        <span>ADAS-Cog13 trend from <b>{p.adas13_from ?? '—'}</b></span>
        <span>Model trained on <b>{num(a.model.persons_train)}</b> ADNI participants</span>
      </div>
    </Card>
  )
}
