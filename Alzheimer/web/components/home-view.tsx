'use client'

import Link from 'next/link'
import { Activity, AlertTriangle, ArrowRight, Brain, Check, Database, Info, Sparkles, UserRound, Users } from 'lucide-react'
import { api } from '@/lib/api'
import { num } from '@/lib/format'
import { useApi } from '@/lib/use-api'
import { Card, CardHeading, PageTitle, Pill } from './ui'

const CONDITIONS = [
  { icon: Check, tone: 'green', title: 'Confirmed MCI diagnosis', text: 'For adults with a clinician-confirmed mild cognitive impairment and no previous dementia diagnosis.' },
  { icon: AlertTriangle, tone: 'amber', title: 'Not during anti-amyloid therapy', text: 'Not for patients receiving lecanemab, donanemab or similar antibodies: treatment-related brain volume loss would distort MRI-based estimates.' },
  { icon: UserRound, tone: 'blue', title: 'Decision support, not diagnosis', text: 'Supports follow-up planning and clinician–patient conversations. It does not diagnose or replace clinical judgement.' },
  { icon: Activity, tone: 'blue', title: 'Uses the data available', text: 'The best model the visit allows: clinical scores, then MRI and cognitive trend. The atrophy-trend model (repeat MRI ≥ 300 days apart, same field strength) is shown for comparison but is not the default, because it added no prognostic value.' },
  { icon: Users, tone: 'slate', title: 'ADNI research cohort', text: 'Developed and checked on the Alzheimer’s Disease Neuroimaging Initiative (80% of participants for training, 20% held out). Performance in other populations is not established.' },
]

export function HomeView() {
  const perf = useApi(() => api.performance(), [])
  const meta = useApi(() => api.meta(), [])
  const s = perf.data?.summary

  return (
    <>
      <PageTitle eyebrow="WELCOME" title="Clinical scope & intended use" description="Where this research model can — and cannot — support your clinical workflow." action={<Pill tone="green"><span className="small-dot" /> Research model v8</Pill>} />
      <div className="welcome-banner">
        <div className="welcome-icon"><Brain size={23} /></div>
        <div>
          <span className="banner-overline">MCI DEMENTIA RISK ESTIMATION</span>
          <h2>Risk of a dementia diagnosis within 1, 2 and 3 years.</h2>
          <p>Enter a visit, import an ADNI export, or explore the ADNI training participants the models were built on.</p>
        </div>
        <Link className="button button-primary" href="/patient-risk">View patient risk <ArrowRight size={16} /></Link>
        <div className="banner-decoration" />
      </div>
      <div className="section-head"><div><h2>Before you begin</h2><p>Review eligibility and intended use for every assessment.</p></div></div>
      <div className="scope-grid">
        {CONDITIONS.map(({ icon: Icon, tone, title, text }, i) => (
          <Card className="scope-card" key={title}>
            <div className={`scope-icon scope-${tone}`}><Icon size={18} /></div>
            <div className="scope-copy">
              <div className="scope-topline"><h3>{title}</h3><span className="scope-index">0{i + 1}</span></div>
              <p>{text}</p>
            </div>
          </Card>
        ))}
      </div>
      <div className="home-bottom-grid">
        <Card>
          <CardHeading title="Model at a glance" sub="Most complete model, 2-year time frame" action={<Link className="text-link" href="/model-performance">Full report <ArrowRight size={14} /></Link>} />
          <div className="glance-metrics">
            <div><strong>{num(s?.auc_cv, 2)}</strong><span>Cross-validation AUC</span></div>
            <div><strong>{num(s?.auc_test, 2)}</strong><span>Held-out test AUC</span></div>
            <div><strong>{num(s?.training_patients)}</strong><span>Patients used to build models</span></div>
          </div>
        </Card>
        <Card className="workflow-card">
          <div className="workflow-icon">{meta.data?.training_cohort ? <Database size={18} /> : <Sparkles size={18} />}</div>
          <div>
            <h3>Ready to review a patient?</h3>
            <p>
              Add a visit by hand (the name is optional — default <code>{meta.data?.default_name_example ?? '1-dd/mm/yyyy'}</code>), import an ADNI ZIP, or open a training participant.
            </p>
            <Link className="text-link" href="/add-patient">Add a patient <ArrowRight size={14} /></Link>
          </div>
        </Card>
      </div>
      <div className="research-note"><Info size={15} /><span>Estimates come from the fitted research models on this machine; they are not validated for clinical decision-making.</span></div>
    </>
  )
}
