import { useState, useEffect } from 'react'
import { Routes, Route, NavLink, useLocation } from 'react-router-dom'
import api from './api/client'
import OverviewPage from './pages/OverviewPage'
import DataPage from './pages/DataPage'
import TrainPage from './pages/TrainPage'
import EvaluatePage from './pages/EvaluatePage'
import BatchPredictPage from './pages/BatchPredictPage'
import styles from './App.module.css'

const NAV = [
  { to: '/', label: 'Overview', icon: 'grid' },
  { to: '/data', label: 'Data & EDA', icon: 'data' },
  { to: '/train', label: 'Train model', icon: 'train' },
  { to: '/evaluate', label: 'Model health', icon: 'pulse' },
  { to: '/batch', label: 'Bulk predict', icon: 'batch' },
]

function formatRelativeTime(iso) {
  if (!iso) return ''
  const diffSec = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 1000))
  if (diffSec < 60) return 'just now'
  const mins = Math.floor(diffSec / 60)
  if (mins < 60) return `${mins}m ago`
  const hrs = Math.floor(mins / 60)
  if (hrs < 24) return `${hrs}h ago`
  const days = Math.floor(hrs / 24)
  if (days < 14) return `${days}d ago`
  return new Date(iso).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
}

export default function App() {
  const { pathname } = useLocation()
  const [session, setSession] = useState(null)

  useEffect(() => {
    api.get('/api/session')
      .then(r => setSession(r.data))
      .catch(() => { })
  }, [pathname])

  const auc = session?.metrics?.roc_auc
  const footerTitle = session?.has_model
    ? `XGBoost${auc != null ? ` · ${(auc * 100).toFixed(1)}% AUC` : ''}`
    : session?.has_data
      ? 'Dataset loaded'
      : 'No model trained'

  const footerSub = session?.has_model && session?.trained_at
    ? `trained ${formatRelativeTime(session.trained_at)}`
    : session?.original_filename || 'load data to begin'

  const footerTooltip = session?.has_model
    ? `${session.original_filename || 'Dataset'} · threshold ${(session.threshold ?? 0.5).toFixed(2)}`
    : undefined

  return (
    <div className={styles.shell}>
      <aside className={styles.sidebar}>
        <div className={styles.logo}>
          <div className={styles.logoIcon} aria-hidden="true">
            <span />
          </div>
          <div className={styles.brandCopy}>
            <span className={styles.logoText}>Retentia</span>
          </div>
        </div>

        <nav className={styles.nav} aria-label="Primary navigation">
          {NAV.map(({ to, label, icon }, index) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `${styles.navItem} ${isActive ? styles.navActive : ''}`
              }
              style={{ '--nav-index': index }}
            >
              <span className={`${styles.navIcon} ${styles[`navIcon_${icon}`]}`} aria-hidden="true" />
              <span className={styles.navLabel}>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className={styles.sidebarFooter} title={footerTooltip}>
          <span className={styles.statusDot} />
          <div className={styles.footerCopy}>
            <span className={styles.footerVersion}>{footerTitle}</span>
            <span>{footerSub}</span>
          </div>
        </div>
      </aside>

      <main className={styles.main}>
        <div key={pathname} className={styles.routeStage}>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/data" element={<DataPage />} />
            <Route path="/train" element={<TrainPage />} />
            <Route path="/evaluate" element={<EvaluatePage />} />
            <Route path="/batch" element={<BatchPredictPage />} />
          </Routes>
        </div>
      </main>
    </div>
  )
}
