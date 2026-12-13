import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import api from '../api/client'
import Spinner from '../components/Spinner'
import ReachOutModal from '../components/ReachOutModal'
import styles from './OverviewPage.module.css'

// ── Mini donut gauge ───────────────────────────────────────────────────────
function MiniGauge({ prob }) {
  if (prob === null) return null
  const pct   = Math.round(prob * 100)
  const r     = 44
  const circ  = 2 * Math.PI * r
  const fill  = circ * (1 - pct / 100)
  const color = pct >= 75 ? '#F97316' : pct >= 45 ? '#FBBF24' : '#2DD4BF'
  const label = pct >= 75 ? 'High risk' : pct >= 45 ? 'Medium risk' : 'Low risk'

  return (
    <div className={styles.gaugeWrap}>
      <svg width="110" height="110" viewBox="0 0 110 110">
        <circle cx="55" cy="55" r={r} fill="none" stroke="#1E2330" strokeWidth="10" />
        <circle
          cx="55" cy="55" r={r}
          fill="none" stroke={color} strokeWidth="10"
          strokeDasharray={circ}
          strokeDashoffset={fill}
          strokeLinecap="round"
          transform="rotate(-90 55 55)"
          style={{ transition: 'stroke-dashoffset 0.6s ease', filter: `drop-shadow(0 0 6px ${color}88)` }}
        />
        <text x="55" y="50" textAnchor="middle" fontSize="20" fontWeight="800"
          fill={color} fontFamily="Inter, sans-serif">{pct}%</text>
        <text x="55" y="66" textAnchor="middle" fontSize="9" fontWeight="600"
          fill="#64748B" fontFamily="Inter, sans-serif">churn risk</text>
      </svg>
      <span style={{
        fontSize: 11, fontWeight: 700, padding: '3px 10px', borderRadius: 999,
        background: color + '20', color, border: `1px solid ${color}50`,
      }}>{label}</span>
    </div>
  )
}

function riskColor(prob) {
  const pct = Math.round(prob * 100)
  return pct >= 75 ? '#F97316' : pct >= 45 ? '#FBBF24' : '#2DD4BF'
}

// Map OHE / numeric SHAP feature names back to unique raw source columns
function pickTopPredictColumns(importanceList, numericCols = [], categoricalCols = [], limit = 5) {
  const allRaw = [...numericCols, ...categoricalCols]
  const sortedCats = [...categoricalCols].sort((a, b) => b.length - a.length)
  const picked = []

  for (const item of importanceList || []) {
    const feat = item.feature
    let rawCol = null
    if (allRaw.includes(feat)) {
      rawCol = feat
    } else {
      rawCol = sortedCats.find(c => feat.startsWith(`${c}_`)) || null
    }
    if (rawCol && !picked.includes(rawCol)) {
      picked.push(rawCol)
      if (picked.length >= limit) break
    }
  }

  for (const col of allRaw) {
    if (picked.length >= limit) break
    if (!picked.includes(col)) picked.push(col)
  }
  return picked
}

// ── Main page ──────────────────────────────────────────────────────────────
export default function OverviewPage() {
  const navigate = useNavigate()

  const [metrics,    setMetrics]    = useState(null)
  const [importance, setImportance] = useState([])
  const [atRisk,     setAtRisk]     = useState([])
  const [loading,    setLoading]    = useState(true)
  const [hasModel,   setHasModel]   = useState(false)
  const [session,    setSession]    = useState(null)

  // Inline prediction
  const [meta,        setMeta]        = useState(null)
  const [form,        setForm]        = useState({})
  const [predProb,    setPredProb]    = useState(null)
  const [predLoading, setPredLoading] = useState(false)

  // Reach-out modal
  const [activeCustomer, setActiveCustomer] = useState(null)

  useEffect(() => {
    async function load() {
      try {
        const [mRes, iRes, aRes, sRes] = await Promise.all([
          api.get('/api/evaluate/metrics'),
          api.get('/api/evaluate/feature-importance?top_n=15'),
          api.get('/api/evaluate/at-risk?top_n=10'),
          api.get('/api/session'),
        ])
        setMetrics(mRes.data)
        setImportance(iRes.data.slice(0, 8))
        setAtRisk(aRes.data)
        setSession(sRes.data)
        setHasModel(true)

        // Populate inline prediction fields using top SHAP drivers instead of first CSV columns
        const s = sRes.data
        const hasCols = (s.numeric_cols?.length > 0) || (s.categorical_cols?.length > 0)
        let metaSource = hasCols ? s : null
        if (!metaSource) {
          try {
            metaSource = (await api.post('/api/data/prepare', null, { params: { target_col: '' } })).data
          } catch {}
        }
        if (metaSource) {
          setMeta(metaSource)
          const topCols = pickTopPredictColumns(
            iRes.data,
            metaSource.numeric_cols || [],
            metaSource.categorical_cols || [],
            5,
          )
          const f = {}
          topCols.forEach(c => { f[c] = '' })
          setForm(f)
        }
      } catch {
        setHasModel(false)
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [])

  async function predict() {
    if (!meta) return
    setPredLoading(true); setPredProb(null)
    const features = {}
    Object.entries(form).forEach(([k, v]) => {
      const n = parseFloat(v); features[k] = isNaN(n) ? (v || null) : n
    })
    try {
      const res = await api.post('/api/predict/single', { features })
      setPredProb(res.data.probability)
    } catch {}
    finally { setPredLoading(false) }
  }

  const churnRate = metrics
    ? ((metrics.score_distribution.y_test.filter(v => v === 1).length
        / metrics.score_distribution.y_test.length) * 100).toFixed(1)
    : null

  const hasAccountValue = atRisk.some(row => row.monthly_value != null)

  if (loading) return <Spinner label="Loading dashboard…" />

  if (!hasModel) return (
    <div className={styles.page}>
      <div className={styles.emptyState}>
        <p className={styles.emptyTitle}>No model trained yet</p>
        <p className={styles.emptyDesc}>Load your data, train the model, then come back here.</p>
        <button className={styles.emptyBtn} onClick={() => navigate('/data')}>
          Get started →
        </button>
      </div>
    </div>
  )

  return (
    <div className={styles.page}>

      {/* ── Header ── */}
      <div className={styles.header}>
        <div className={styles.headerRow}>
          <div>
            <h1 className={styles.title}>Who is about to leave?</h1>
            <p className={styles.subtitle}>
              Predictions from last training run. Act on the highest-risk accounts first.
            </p>
          </div>
          <button className={styles.exportBtn} onClick={() => navigate('/batch')}>
            Export at-risk list
          </button>
        </div>
      </div>

      {/* ── Dataset info banner ── */}
      {session && (
        <div className={styles.datasetBanner}>
          <span className={styles.datasetIcon}>◧</span>
          <span className={styles.datasetText}>
            Predictions based on <strong>{session.original_filename || 'training dataset'}</strong>
            {' · '}{session.train_samples?.toLocaleString()} train rows, {session.test_samples?.toLocaleString()} test rows
            {' · '}{session.feature_count || session.feature_names?.length} features
          </span>
          {session.trained_at && (
            <span className={styles.datasetDate}>
              Trained {new Date(session.trained_at).toLocaleDateString(undefined, {
                month: 'short', day: 'numeric', year: 'numeric',
              })}
            </span>
          )}
        </div>
      )}

      {/* ── KPIs ── */}
      <div className={styles.kpiRow}>
        <div className={styles.kpiCard}>
          <p className={styles.kpiLabel}>Churn rate, test set</p>
          <p className={styles.kpiValue}>{churnRate}%</p>
          <p className={`${styles.kpiDelta} ${styles.up}`}>customers labeled as churned</p>
        </div>
        <div className={styles.kpiCard}>
          <p className={styles.kpiLabel}>Model AUC</p>
          <p className={styles.kpiValue}>{metrics.roc_auc}</p>
          <p className={`${styles.kpiDelta} ${styles.neutral}`}>holdout set</p>
        </div>
        <div className={styles.kpiCard}>
          <p className={styles.kpiLabel}>Precision</p>
          <p className={styles.kpiValue}>{(metrics.precision * 100).toFixed(1)}%</p>
          <p className={styles.kpiSub}>of flagged are true churners</p>
        </div>
        <div className={styles.kpiCard}>
          <p className={styles.kpiLabel}>Recall</p>
          <p className={styles.kpiValue}>{(metrics.recall * 100).toFixed(1)}%</p>
          <p className={styles.kpiSub}>of churners caught</p>
        </div>
      </div>

      {/* ── Drivers + Predict ── */}
      <div className={styles.midRow}>

        <div className={styles.card}>
          <p className={styles.cardTitle}>Top churn drivers</p>
          {importance.map(feat => {
            const pct = Math.round((feat.importance / importance[0].importance) * 100)
            return (
              <div key={feat.feature} className={styles.driverRow}>
                <div className={styles.driverTop}>
                  <span className={styles.driverName}>{feat.feature}</span>
                  <span className={styles.driverPct}>{pct}%</span>
                </div>
                <div className={styles.barTrack}>
                  <div className={styles.barFill} style={{ width: `${pct}%` }} />
                </div>
              </div>
            )
          })}
        </div>

        <div className={styles.predictCard}>
          <p className={styles.cardTitle}>Try a prediction</p>
          {!meta ? (
            <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Prepare data first to enable inline predictions.
            </p>
          ) : (
            <div className={styles.predictBody}>
              <div>
                {Object.keys(form).map(col => {
                  const isCat = meta.categorical_cols.includes(col)
                  return (
                    <div key={col} className={styles.fieldWrap}>
                      <label className={styles.fieldLabel}>{col}</label>
                      {isCat ? (
                        <select
                          className={styles.select}
                          value={form[col]}
                          onChange={e => setForm(f => ({ ...f, [col]: e.target.value }))}
                        >
                          <option value="">— select —</option>
                          {(meta.categorical_options[col] || []).map(o => (
                            <option key={o} value={o}>{o}</option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type="number" step="any" className={styles.input}
                          value={form[col]}
                          onChange={e => setForm(f => ({ ...f, [col]: e.target.value }))}
                          placeholder="0"
                        />
                      )}
                    </div>
                  )
                })}
                <button
                  className={styles.predictBtn}
                  onClick={predict}
                  disabled={predLoading}
                >
                  {predLoading ? 'Computing…' : 'Predict churn'}
                </button>
              </div>
              <MiniGauge prob={predProb} />
            </div>
          )}
        </div>
      </div>

      {/* ── At-risk table ── */}
      <div className={styles.tableSection}>
        <div className={styles.tableTitleRow}>
          <p className={styles.tableTitle}>Highest-risk accounts</p>
          <p className={styles.tableSubtitle}>
            Sorted by churn probability · click Reach out to draft an intervention email
          </p>
        </div>
        <div className={styles.card} style={{ padding: 0, overflow: 'hidden' }}>
          <table className={styles.riskTable}>
            <thead>
              <tr>
                <th>Customer</th>
                <th>Plan</th>
                {hasAccountValue && <th>Account value</th>}
                <th>Risk</th>
                <th>Main reason</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {atRisk.map((row, i) => {
                const pct   = Math.round(row.probability * 100)
                const color = riskColor(row.probability)
                return (
                  <tr key={i}>
                    <td>
                      <span className={styles.customerName}>{row.customer_id}</span>
                    </td>
                    <td>
                      {row.plan
                        ? <span className={styles.planBadge}>{row.plan}</span>
                        : <span className={styles.planBadge} style={{ opacity: 0.4 }}>—</span>
                      }
                    </td>
                    {hasAccountValue && (
                      <td>
                        <span className={styles.monthlyVal}>{row.monthly_value}</span>
                      </td>
                    )}
                    <td>
                      <div className={styles.riskBarWrap}>
                        <div className={styles.riskBarTrack}>
                          <div
                            className={styles.riskBarFill}
                            style={{ width: `${pct}%`, background: color, boxShadow: `0 0 6px ${color}66` }}
                          />
                        </div>
                        <span className={styles.riskPct} style={{ color }}>{pct}%</span>
                      </div>
                    </td>
                    <td>
                      <span className={styles.mainReason}>{row.reason}</span>
                    </td>
                    <td>
                      <button
                        className={styles.reachBtn}
                        onClick={() => setActiveCustomer(row)}
                      >
                        Reach out
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* ── Reach-out modal ── */}
      {activeCustomer && (
        <ReachOutModal
          customer={activeCustomer}
          onClose={() => setActiveCustomer(null)}
        />
      )}

    </div>
  )
}
