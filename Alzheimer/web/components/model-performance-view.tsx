'use client'

import { useMemo, useState } from 'react'
import { Info } from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api, type ModelCode, type Performance } from '@/lib/api'
import { MODEL_COLORS, num, pct, signed } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { Alert, Card, CardHeading, Loading, MetricCard, PageTitle, Pill, Segmented, Tabs } from './ui'

const TABS = ['Accuracy', 'Calibration', 'Clinical usefulness', 'Confusion matrix', 'Model profiles', 'Does repeat MRI help?'] as const
type Tab = (typeof TABS)[number]
const AXIS = { axisLine: false, tickLine: false, tick: { fill: '#8390a1', fontSize: 11 } }

export function ModelPerformanceView() {
  const { data, error, loading, reload } = useApi(() => api.performance(), [])
  const [tab, setTab] = useState<Tab>('Accuracy')

  return (
    <>
      <PageTitle eyebrow="MODEL TRANSPARENCY" title="How well do the risk estimates work?"
        description={<>Repeated cross-validation on the training data ({data ? `${data.cv.folds} folds × ${data.cv.repeats} repeats` : '…'}, one visit per patient) and a separate held-out test set (20% of participants). AUC: how well the model ranks patients later diagnosed above those who are not (0.5 = chance, 1 = perfect).</>}
        action={<span className="validated-tag"><span className="small-dot" /> ADNI validation</span>} />
      {error && <Alert title="Unable to load model performance." onRetry={reload}>{error}</Alert>}
      {loading && <Loading label="Loading results…" />}
      {data && (
        <>
          <div className="performance-stats">
            <MetricCard label="Accuracy at 2 years" value={num(data.summary.auc_cv, 2)} caption="Cross-validation AUC" trend="Most complete model" />
            <MetricCard label="Held-out test AUC" value={num(data.summary.auc_test, 2)} caption="2-year prediction" trend="Separate 20% test set" />
            <MetricCard label="Predicted vs observed" value={data.summary.pred_obs ? `${data.summary.pred_obs.toFixed(2)}×` : '—'} caption="Predicted ÷ observed diagnoses" trend="1.00× = perfect" />
            <MetricCard label="Patients used to build models" value={num(data.summary.training_patients)} caption="Training cohort" trend="ADNI participants with MCI" />
          </div>
          <Tabs tabs={TABS} value={tab} onChange={setTab} label="Model performance views" />
          {tab === 'Accuracy' && <AccuracyTab p={data} />}
          {tab === 'Calibration' && <CalibrationTab p={data} />}
          {tab === 'Clinical usefulness' && <DecisionTab p={data} />}
          {tab === 'Confusion matrix' && <ConfusionTab p={data} />}
          {tab === 'Model profiles' && <ProfilesTab p={data} />}
          {tab === 'Does repeat MRI help?' && <RepeatMriTab p={data} />}
        </>
      )}
      <div className="performance-caveat"><Info size={15} /><span>Retrospective evaluation in the ADNI research cohort. These results do not establish clinical utility or generalisability.</span></div>
    </>
  )
}

const short = (p: Performance, code: string) => p.models.find((m) => m.code === code)?.short ?? code
const horizonOptions = (p: Performance) => p.horizons.map((h) => ({ value: String(h.days), label: h.label }))

function AccuracyTab({ p }: { p: Performance }) {
  const byHorizon = p.horizons.map((h) => ({ time: h.label, ...Object.fromEntries(p.rows.filter((r) => r.h === h.days).map((r) => [r.code, r.auc_cv])) }))
  const primary = p.rows.filter((r) => r.h === p.primary_days).map((r) => ({ model: short(p, r.code), cv: r.auc_cv, test: r.auc_test }))
  return (
    <div className="performance-grid">
      <Card className="performance-chart-card">
        <CardHeading title="Accuracy by time frame" sub="Cross-validation AUC, one line per model" action={<span className="subtle-tag">Higher is better</span>} />
        <div className="chart-wrap perf-line-chart">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={byHorizon} margin={{ top: 10, right: 18, left: -12, bottom: 0 }}>
              <CartesianGrid stroke="#edf1f6" vertical={false} />
              <XAxis dataKey="time" {...AXIS} />
              <YAxis domain={[0.8, 0.95]} tickFormatter={(v) => Number(v).toFixed(2)} {...AXIS} />
              <Tooltip formatter={(v) => Number(v).toFixed(3)} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {p.models.map((m) => <Line key={m.code} dataKey={m.code} name={m.short} stroke={MODEL_COLORS[m.code]} strokeWidth={m.code === 'M3' ? 3 : 2} dot={{ r: 4 }} />)}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="card-caption">Each model is evaluated on the patients who have its inputs.</p>
      </Card>
      <Card className="performance-chart-card">
        <CardHeading title="Cross-validation vs held-out test" sub="AUC at 2 years" />
        <div className="chart-wrap perf-bar-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={primary} margin={{ top: 10, right: 8, left: -15, bottom: 0 }} barGap={4}>
              <CartesianGrid stroke="#edf1f6" vertical={false} />
              <XAxis dataKey="model" {...AXIS} tick={{ ...AXIS.tick, fontSize: 10 }} />
              <YAxis domain={[0.5, 1]} tickFormatter={(v) => Number(v).toFixed(1)} {...AXIS} />
              <Tooltip formatter={(v) => Number(v).toFixed(3)} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="cv" name="Cross-validation" fill="#1b5ec9" radius={[4, 4, 0, 0]} maxBarSize={26} />
              <Bar dataKey="test" name="Held-out test" fill="#96a9c2" radius={[4, 4, 0, 0]} maxBarSize={26} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="card-caption">With a test set this small, test AUC can differ from cross-validation by a few hundredths by chance alone.</p>
      </Card>
    </div>
  )
}

function CalibrationTab({ p }: { p: Performance }) {
  const [h, setH] = useState(String(p.primary_days))
  const groups = p.calibration[h] ?? {}
  const models = Object.keys(groups) as ModelCode[]
  const max = Math.min(1, Math.ceil(Math.max(0.1, ...models.flatMap((m) => groups[m]!.flatMap((g) => [g.predicted, g.observed]))) * 10) / 10)
  const ticks = Array.from({ length: Math.round(max * 10) + 1 }, (_, i) => Math.round(i * 10) / 100)
  const ratios = p.rows.filter((r) => String(r.h) === h).map((r) => ({ model: short(p, r.code), ratio: r.pred_obs, code: r.code }))
  const nTest = p.rows.filter((r) => String(r.h) === h).map((r) => r.persons_test ?? 0)
  return (
    <div className="performance-grid calibration-grid">
      <Card className="performance-chart-card">
        <CardHeading title="Calibration by risk decile" sub="Held-out test set · 10 equal-sized risk groups per model" action={<Segmented label="Time frame" value={h} onChange={setH} options={horizonOptions(p)} />} />
        {models.length === 0 ? <Alert tone="amber">Calibration appears after running evaluate.py.</Alert> : (
          <div className="chart-wrap calibration-chart">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 18, left: 0, bottom: 18 }}>
                <CartesianGrid stroke="#edf1f6" />
                <XAxis type="number" dataKey="predicted" name="Predicted" domain={[0, max]} ticks={ticks} tickFormatter={(v) => `${Math.round(v * 100)}%`} {...AXIS}
                  label={{ value: 'Average predicted risk in the group', position: 'insideBottom', offset: -10, fill: '#8390a1', fontSize: 11 }} />
                <YAxis type="number" dataKey="observed" name="Observed" domain={[0, max]} ticks={ticks} tickFormatter={(v) => `${Math.round(v * 100)}%`} {...AXIS}
                  label={{ value: 'Observed rate', angle: -90, position: 'insideLeft', offset: 12, fill: '#8390a1', fontSize: 11 }} />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: max, y: max }]} stroke="#8a97a8" strokeDasharray="5 4" ifOverflow="hidden" label={{ value: 'Perfect agreement', position: 'insideTopLeft', fill: '#8a97a8', fontSize: 10 }} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} formatter={(v, name) => [pct(Number(v), 1), name]} />
                <Legend verticalAlign="top" height={26} wrapperStyle={{ fontSize: 11 }} itemSorter={null} />
                {p.models.map((x) => x.code).filter((m) => groups[m]).map((m) => (
                  <Scatter key={m} name={short(p, m)} data={groups[m]} fill={MODEL_COLORS[m]} line={{ stroke: MODEL_COLORS[m], strokeWidth: m === 'M3' ? 2.5 : 1.5 }} lineType="joint" />
                ))}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        )}
        <p className="card-caption">
          Each point is one of 10 equal-sized risk groups: average predicted risk (x) against the observed rate (y, Turnbull estimator, which accounts for dementia being recognised only at visits). Points on the dashed line mean predictions match what happened.
          {nTest.length > 0 && ` With about ${Math.floor(Math.min(...nTest) / 10)}–${Math.floor(Math.max(...nTest) / 10)} test patients per group, single points scatter by chance.`}
        </p>
      </Card>
      <Card className="performance-chart-card">
        <CardHeading title="Predicted ÷ observed diagnoses" sub="Cross-validation · 1.00 = perfect" />
        <div className="chart-wrap perf-bar-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={ratios} layout="vertical" margin={{ top: 8, right: 30, left: 20, bottom: 8 }}>
              <CartesianGrid stroke="#edf1f6" horizontal={false} />
              <XAxis type="number" domain={[0.8, 1.2]} ticks={[0.8, 0.9, 1, 1.1, 1.2]} {...AXIS} />
              <YAxis type="category" dataKey="model" width={110} {...AXIS} />
              <ReferenceLine x={1} stroke="#555" strokeDasharray="4 3" />
              <Tooltip formatter={(v) => `${Number(v).toFixed(2)}×`} />
              <Bar dataKey="ratio" name="Predicted ÷ observed" radius={[0, 4, 4, 0]} barSize={20}>
                {ratios.map((r) => <Cell key={r.code} fill={MODEL_COLORS[r.code]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="card-caption">Above 1 the model over-predicts, below 1 it under-predicts. Here: {ratios.map((r) => `${r.model} ${r.ratio?.toFixed(2)}`).join(', ')}.</p>
      </Card>
    </div>
  )
}

function DecisionTab({ p }: { p: Performance }) {
  const [h, setH] = useState(String(p.primary_days))
  const points = p.decision_curve[h] ?? []
  const [lo, hi] = p.band_thresholds
  return (
    <Card className="full-data-card">
      <CardHeading title="Clinical usefulness across decision thresholds" sub="Net benefit per 100 patients (cross-validation, main analysis)" action={<Segmented label="Time frame" value={h} onChange={setH} options={horizonOptions(p)} />} />
      <div className="usefulness-chart">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 15, right: 20, left: 4, bottom: 18 }}>
            <CartesianGrid stroke="#edf1f6" />
            <ReferenceArea x1={lo * 100} x2={hi * 100} fill="#eef3fb" />
            <XAxis dataKey="threshold" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(v) => `${v}%`} {...AXIS}
              label={{ value: 'Risk threshold for closer follow-up', position: 'insideBottom', offset: -10, fill: '#8390a1', fontSize: 11 }} />
            <YAxis domain={[-5, 'auto']} {...AXIS} />
            <Tooltip formatter={(v) => Number(v).toFixed(1)} labelFormatter={(v) => `Threshold ${v}%`} />
            <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 11 }} />
            {p.models.map((m) => <Line key={m.code} dataKey={m.code} name={m.short} stroke={MODEL_COLORS[m.code]} strokeWidth={m.code === 'M3' ? 3 : 2} dot={{ r: 3 }} />)}
            <Line dataKey="treat_all" name="Follow everyone closely" stroke="#e2a341" strokeWidth={2} dot={false} />
            <Line dataKey="treat_none" name="Follow no one closely" stroke="#333" strokeDasharray="5 4" dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="card-caption">A model is useful where its line is above both “follow everyone” and “follow no one”. A threshold t accepts (1 − t)/t false alarms per correctly flagged patient. The shaded band ({pct(lo)}–{pct(hi)}) is the range used to judge the models.</p>
    </Card>
  )
}

function ConfusionTab({ p }: { p: Performance }) {
  const [model, setModel] = useState<ModelCode>('M3')
  const [h, setH] = useState(String(p.primary_days))
  const [cut, setCut] = useState(String(p.band_thresholds[0]))
  const [source, setSource] = useState<'cv' | 'test'>('cv')
  const items = p.confusion[source] ?? []
  const item = items.find((i) => i.model === model && String(i.h) === h && String(i.cutoff) === cut)
  const all = useMemo(() => items.filter((i) => String(i.h) === h), [items, h])
  if (!items.length) return <Alert tone="amber">The confusion matrix appears after running validation.py and evaluate.py.</Alert>
  const c = item?.cells
  const per100 = (v?: number) => (v === undefined ? '—' : (v * 100).toFixed(1))
  return (
    <div className="performance-grid">
      <Card className="performance-chart-card">
        <CardHeading title="Per 100 patients with known status" sub="IPCW-weighted, averaged over repeats" />
        <div className="confusion-controls">
          <select aria-label="Model" value={model} onChange={(e) => setModel(e.target.value as ModelCode)}>{p.models.map((m) => <option key={m.code} value={m.code}>{m.name}</option>)}</select>
          <Segmented label="Time frame" value={h} onChange={setH} options={horizonOptions(p)} />
          <Segmented label="Cut-off" value={cut} onChange={setCut} options={p.band_thresholds.map((t) => ({ value: String(t), label: `≥ ${pct(t)}` }))} />
          <Segmented label="Data" value={source} onChange={setSource} options={[{ value: 'cv', label: 'Cross-validation' }, { value: 'test', label: 'Held-out test' }]} />
        </div>
        <div className="confusion-grid">
          <span /><b>Flagged</b><b>Not flagged</b>
          <b>Diagnosed</b><div className="cm-cell cm-good"><small>True positive</small>{per100(c?.tp)}</div><div className="cm-cell cm-bad"><small>Missed</small>{per100(c?.fn)}</div>
          <b>Not diagnosed</b><div className="cm-cell cm-bad"><small>False alarm</small>{per100(c?.fp)}</div><div className="cm-cell cm-good"><small>True negative</small>{per100(c?.tn)}</div>
        </div>
        {item && (
          <div className="rate-grid">
            {(['sensitivity', 'specificity', 'ppv', 'npv', 'f1', 'flagged'] as const).map((k) => (
              <div key={k}><span>{{ sensitivity: 'Sensitivity', specificity: 'Specificity', ppv: 'PPV', npv: 'NPV', f1: 'F1', flagged: 'Flagged' }[k]}</span><strong>{k === 'f1' ? num(item.rates[k], 2) : pct(item.rates[k])}</strong></div>
            ))}
          </div>
        )}
      </Card>
      <Card className="performance-chart-card">
        <CardHeading title="All models at both cut-offs" sub={`${source === 'cv' ? 'Cross-validation' : 'Held-out test'} · ${p.horizons.find((x) => String(x.days) === h)?.label}`} />
        <div className="table-overflow">
          <table className="patient-table compact-table">
            <thead><tr><th>Model</th><th>Cut-off</th><th>Sens.</th><th>Spec.</th><th>PPV</th><th>NPV</th><th>F1</th></tr></thead>
            <tbody>{all.map((i) => (
              <tr key={`${i.model}-${i.cutoff}`}><td>{short(p, i.model)}</td><td>≥ {pct(i.cutoff)}</td><td>{pct(i.rates.sensitivity)}</td><td>{pct(i.rates.specificity)}</td><td>{pct(i.rates.ppv)}</td><td>{pct(i.rates.npv)}</td><td>{num(i.rates.f1, 2)}</td></tr>
            ))}</tbody>
          </table>
        </div>
        <p className="card-caption">The lower cut-off catches more patients who will be diagnosed at the cost of more false alarms. The cut-offs are the app’s risk bands, set before these results.</p>
      </Card>
    </div>
  )
}

function ProfilesTab({ p }: { p: Performance }) {
  const rows = p.rows.filter((r) => r.h === p.primary_days)
  return (
    <div className="profile-grid profile-grid-4">
      {rows.map((r) => {
        const m = p.models.find((x) => x.code === r.code)!
        return (
          <Card key={r.code} className="profile-card">
            <div className="profile-card-top"><span className="profile-index" style={{ background: MODEL_COLORS[r.code], color: '#fff' }}>{r.code}</span><Pill tone={r.code === 'M3' ? 'blue' : 'slate'}>{r.code === 'M3' ? 'Most complete' : 'Nested model'}</Pill></div>
            <h3>{m.name}</h3>
            <p>{m.description}</p>
            <div className="profile-auc"><span>AUC · CV / test (2 years)</span><strong>{num(r.auc_cv, 3)} / {num(r.auc_test, 3)}</strong></div>
            <div className="profile-features">
              <span>IPA {num(r.ipa, 3)}</span><span>Net benefit {num(r.nb, 3)}</span><span>{num(r.persons)} patients</span>
            </div>
          </Card>
        )
      })}
    </div>
  )
}

function RepeatMriTab({ p }: { p: Performance }) {
  const r = p.repeat_mri
  const shown = r.sensitivity.filter((s) => s.comparison === 'M3 − M2' || s.comparison.startsWith('M3_twopoint') || s.comparison.startsWith('M2_bsi'))
  return (
    <div className="repeat-stack">
      {r.overall && <Alert tone="blue" title="Conclusion:">{r.overall}. {r.test_note}</Alert>}
      <Card className="performance-chart-card">
        <CardHeading title="Does the atrophy trend from repeat MRI add value?" sub="AUC and net-benefit gain of + atrophy trend over + cognitive trend (95% interval)" />
        <div className="table-overflow">
          <table className="patient-table compact-table">
            <thead><tr><th>Time frame</th><th>Data</th><th>AUC gain</th><th>Net-benefit gain</th><th>Verdict</th></tr></thead>
            <tbody>
              {Object.entries(r.tiers).flatMap(([h, tier]) => (['cv', 'test'] as const).map((k) => (
                <tr key={`${h}-${k}`}>
                  <td>{p.horizons.find((x) => String(x.days) === h)?.label}</td><td>{k === 'cv' ? 'Cross-validation' : 'Held-out test'}</td>
                  <td>{signed(tier[k].d_auc)} ({signed(tier[k].auc_ci[0])} to {signed(tier[k].auc_ci[1])})</td>
                  <td>{signed(tier[k].d_nb)} ({signed(tier[k].nb_ci[0])} to {signed(tier[k].nb_ci[1])})</td>
                  <td><Pill tone={tier[k].conclusion === 'Added value' ? 'green' : tier[k].conclusion === 'Equivalent' ? 'blue' : 'slate'}>{tier[k].conclusion}</Pill></td>
                </tr>
              )))}
            </tbody>
          </table>
        </div>
        <p className="card-caption">Rule set before analysis: “Added value” needs an AUC gain ≥ {r.margin_auc} with a positive lower bound and a positive net-benefit gain; “Equivalent” needs the AUC interval within ±{r.margin_auc} and the net-benefit gain ≤ {r.margin_nb}.</p>
      </Card>
      {shown.length > 0 && (
        <Card className="performance-chart-card">
          <CardHeading title="Across alternative analyses" sub={`AUC gain at 2 years · shaded = ±${r.margin_auc} equivalence margin`} />
          <div className="forest">
            {shown.map((s) => {
              const scale = (v: number) => `${((v + 0.05) / 0.1) * 100}%`
              return (
                <div className="forest-row" key={`${s.analysis}-${s.comparison}`}>
                  <span title={s.analysis}>{s.analysis.replace(/^(S\d+[a-z]?|L1) · /, '')}{s.comparison !== 'M3 − M2' ? ` (${s.comparison})` : ''}</span>
                  <div className="forest-track">
                    <i className="forest-margin" style={{ left: scale(-r.margin_auc), width: `${(r.margin_auc / 0.05) * 50}%` }} />
                    <i className="forest-zero" style={{ left: scale(0) }} />
                    <i className="forest-ci" style={{ left: scale(Math.max(-0.05, s.lo)), width: `calc(${scale(Math.min(0.05, s.hi))} - ${scale(Math.max(-0.05, s.lo))})` }} />
                    <b className="forest-dot" style={{ left: scale(s.d_auc) }} />
                  </div>
                  <em>{signed(s.d_auc)}</em>
                </div>
              )
            })}
            <div className="forest-axis"><span>−0.05</span><span>0</span><span>+0.05</span></div>
          </div>
        </Card>
      )}
    </div>
  )
}
