'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import { Activity, Brain, Check, ClipboardList, HeartPulse, Home, Menu, MessageSquareText, Plus, ShieldCheck, Users, X } from 'lucide-react'
import { api } from '@/lib/api'
import { cx } from './ui'

const NAV = [
  { href: '/', label: 'Home', icon: Home },
  { href: '/patient-risk', label: 'Patient Risk', icon: HeartPulse },
  { href: '/add-patient', label: 'Add Patient', icon: Plus },
  { href: '/patient-list', label: 'Patient List', icon: Users },
  { href: '/model-performance', label: 'Model Performance', icon: Activity },
  { href: '/study-cohort', label: 'Study Cohort', icon: ClipboardList },
  { href: '/clinician-feedback', label: 'Clinician Feedback', icon: MessageSquareText },
] as const

const ToastContext = createContext<(text: string) => void>(() => {})
export const useToast = () => useContext(ToastContext)

export function Shell({ children }: { children: ReactNode }) {
  const pathname = usePathname()
  const [mobileNav, setMobileNav] = useState(false)
  const [toast, setToast] = useState('')
  const [apiUp, setApiUp] = useState<boolean | null>(null)

  const notify = useCallback((text: string) => {
    setToast(text)
    window.setTimeout(() => setToast((current) => (current === text ? '' : current)), 3600)
  }, [])

  useEffect(() => {
    api.meta().then(() => setApiUp(true), () => setApiUp(false))
  }, [])

  const active = NAV.find((n) => (n.href === '/' ? pathname === '/' : pathname.startsWith(n.href))) ?? NAV[0]

  return (
    <ToastContext.Provider value={notify}>
      <div className="app-shell">
        <aside className={cx('sidebar', mobileNav && 'sidebar-open')}>
          <div className="brand">
            <div className="brand-mark"><Brain size={19} strokeWidth={2.4} /></div>
            <div>
              <span className="brand-name">neuro<span>path</span></span>
              <span className="brand-caption">MCI DEMENTIA RISK</span>
            </div>
            <button className="icon-button mobile-close" aria-label="Close navigation" onClick={() => setMobileNav(false)}><X size={18} /></button>
          </div>
          <div className="nav-label">WORKSPACE</div>
          <nav className="nav-list" aria-label="Main navigation">
            {NAV.map(({ href, label, icon: Icon }) => (
              <Link key={href} href={href} onClick={() => setMobileNav(false)} className={cx('nav-item', active.href === href && 'nav-active')} aria-current={active.href === href ? 'page' : undefined}>
                <Icon size={17} strokeWidth={1.9} />
                <span>{label}</span>
              </Link>
            ))}
          </nav>
          <div className="sidebar-bottom">
            <div className={cx('model-status', apiUp === false && 'model-status-down')}>
              <div className="status-dot" />
              <div>
                <strong>{apiUp === null ? 'Connecting…' : apiUp ? 'Models loaded' : 'Backend unreachable'}</strong>
                <span>{apiUp === false ? 'Start the FastAPI backend' : 'Interval-censored models · ADNI'}</span>
              </div>
            </div>
            <div className="sidebar-foot">RESEARCH USE ONLY <span>•</span> ADNI COHORT</div>
          </div>
        </aside>
        {mobileNav && <button className="mobile-scrim" aria-label="Close menu" onClick={() => setMobileNav(false)} />}
        <main className="main-area">
          <header className="topbar">
            <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMobileNav(true)}><Menu size={20} /></button>
            <div className="breadcrumbs"><span>Workspace</span><span className="crumb-slash">/</span><strong>{active.label}</strong></div>
            <div className="topbar-right"><span className="secure-label"><ShieldCheck size={14} /> Local research workspace</span></div>
          </header>
          <div className="page-content">{children}</div>
          <footer className="global-footer">
            <span>Research decision-support tool for adults with MCI; it does not diagnose.</span>
            <span>Models developed and checked on ADNI</span>
          </footer>
        </main>
        {toast && <div className="toast-message" role="status"><Check size={16} />{toast}</div>}
      </div>
    </ToastContext.Provider>
  )
}
