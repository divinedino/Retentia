import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import api from '../api/client'
import Card from '../components/Card'
import Alert from '../components/Alert'
import Spinner from '../components/Spinner'
import MetricTile from '../components/MetricTile'
import ReachOutModal from '../components/ReachOutModal'
import styles from './BatchPredictPage.module.css'

const RISK_COLORS = {
  'High Risk':   '#F97316',
  'Medium Risk': '#FBBF24',
  'Low Risk':    '#2DD4BF',
}

function riskColor(prob) {
  const pct = Math.round(prob * 100)
  return pct >= 75 ? '#F97316' : pct >= 45 ? '#FBBF24' : '#2DD4BF'
}

const ID_KEYS   = ['customerid', 'customer_id', 'id', 'accountid', 'account_id', 'rownumber', 'name', 'customer']
const PLAN_KEYS = ['contract', 'contract_type', 'plan', 'subscription', 'tier', 'cardtype', 'card_type', 'numofproducts', 'numberofproducts', 'numproducts', 'num_products', 'preferredchannel', 'preferred_channel']
const VAL_KEYS = ['monthly_value', 'monthlycharges', 'monthly_charges', 'monthly_price_usd', 'mrr', 'revenue', 'account_value', 'customer_value', 'value']
const PRODUCT_COUNT_KEYS = new Set(['numofproducts', 'numberofproducts', 'numproducts', 'num_products'])

function buildFallbackAtRisk(results) {
  return [...results]
    .filter(r => r.ChurnProbability >= 0.45)
    .sort((a, b) => b.ChurnProbability - a.ChurnProbability)
    .slice(0, 10)
    .map((r, i) => {
      const keys = Object.keys(r)
      const idKey = keys.find(k => ID_KEYS.includes(k.toLowerCase()))
      const customerId = idKey && r[idKey] != null ? String(r[idKey]) : `Customer #${i + 1}`

      const planKey = keys.find(k => PLAN_KEYS.includes(k.toLowerCase()))
      let plan = null
      if (planKey && r[planKey] != null) {
        if (PRODUCT_COUNT_KEYS.has(planKey.toLowerCase())) {
          const n = parseInt(r[planKey], 10)
          plan = Number.isFinite(n) ? `${n} product${n === 1 ? '' : 's'}` : String(r[planKey])
        } else {
          plan = String(r[planKey])
        }
      }

      const valKey = keys.find(k => VAL_KEYS.includes(k.toLowerCase()))
      const parsedVal = valKey && r[valKey] != null ? parseFloat(r[valKey]) : NaN
      const value = Number.isFinite(parsedVal)
        ? `$${parsedVal.toLocaleString(undefined, { maximumFractionDigits: 0 })}`
        : null

      return {
        customer_id: customerId,
        plan,
        monthly_value: value,
        probability: r.ChurnProbability,
        risk_label: r.RiskLabel,
        reason: r.RiskLabel || 'High churn probability',
        contributions: [],
        index: i,
      }
    })
}

export default function BatchPredictPage() {
  const [file,       setFile]       = useState(null)
  const [validating, setValidating] = useState(false)
  const [validation, setValidation] = useState(null)   // result of /validate
  const [loading,    setLoading]    = useState(false)
  const [result,     setResult]     = useState(null)
  const [error,      setError]      = useState(null)
  const [activeCustomer, setActiveCustomer] = useState(null)

  const onDrop = useCallback(async (files) => {
    if (!files[0]) return
    setFile(files[0])
    setResult(null)
    setError(null)
    setValidation(null)

    // Auto-validate on drop
    setValidating(true)
    const form = new FormData()
    form.append('file', files[0])
    try {
      const r = await api.post('/api/predict/batch/validate', form)
      setValidation(r.data)
    } catch (e) {
      const detail = e.response?.data?.detail || 'Validation failed.'
      setError(detail)
      setFile(null)   // clear the file so the user has to re-upload a correct one
    } finally { setValidating(false) }
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop, accept: { 'text/csv': ['.csv'] }, multiple: false,
  })

  async function predict() {
    if (!file) return
    setLoading(true); setError(null); setResult(null)
    const form = new FormData()
    form.append('file', file)
    try {
      const r = await api.post('/api/predict/batch', form)
      setResult(r.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Scoring failed.')
    } finally { setLoading(false) }
  }

  async function download() {
    if (!file) return
    const form = new FormData()
    form.append('file', file)
    const res = await api.post('/api/predict/batch/download', form, { responseType: 'blob' })
    const url = URL.createObjectURL(res.data)
    const a = Object.assign(document.createElement('a'), {
      href: url, download: 'churn_predictions.csv',
    })
    a.click(); URL.revokeObjectURL(url)
  }

  const cols = result?.results?.length ? Object.keys(result.results[0]) : []
  const hasAccountValue = result?.at_risk?.some(row => row.monthly_value != null)

  return (
    <div className={styles.page}>
      <div className={styles.pageHeader}>
        <h1 className={styles.title}>Bulk Predict</h1>
        <p className={styles.subtitle}>
          Upload a CSV of new customers — same columns as your training data — and the model scores every row.
        </p>
      </div>

      {error && <Alert type="error">{error}</Alert>}

      {/* ── Upload zone ── */}
      <Card className={styles.uploadCard}>
        <div
          {...getRootProps()}
          className={`${styles.dropzone} ${isDragActive ? styles.active : ''}`}
        >
          <input {...getInputProps()} />
          <span className={styles.dropIcon}>◧</span>
          {file ? (
            <>
              <span className={styles.fileName}>{file.name}</span>
              <span className={styles.fileSize}>{(file.size / 1024).toFixed(1)} KB</span>
            </>
          ) : (
            <span>{isDragActive ? 'Drop it here…' : 'Drag & drop a CSV, or click to browse'}</span>
          )}
        </div>

        {validating && (
          <p className={styles.validatingNote}>Checking your file…</p>
        )}

        {/* Validation summary */}
        {validation && !validating && (
          <div className={styles.validationBox}>
            <div className={styles.validationHeader}>
              <span className={styles.validationOk}>✓ File looks good</span>
              <span className={styles.validationMeta}>
                {validation.total_rows.toLocaleString()} rows · ready to score
              </span>
            </div>

            {validation.warnings.length > 0 && (
              <ul className={styles.warningList}>
                {validation.warnings.map((w, i) => (
                  <li key={i} className={styles.warningItem}>
                    <span className={styles.warningIcon}>⚠</span> {w}
                  </li>
                ))}
              </ul>
            )}

          </div>
        )}

        <button
          className={styles.runBtn}
          onClick={predict}
          disabled={loading || !file || validating}
        >
          {loading ? 'Scoring…' : 'Score customers'}
        </button>
      </Card>

      {loading && <Spinner label="Running model on all rows…" />}

      {result && !loading && (
        <>
          <Alert type="success">
            Done — {result.total.toLocaleString()} customers scored.
          </Alert>

          <div className={styles.tiles}>
            <MetricTile label="High Risk"   value={result.summary.high_risk.toLocaleString()}   accent="#F97316" />
            <MetricTile label="Medium Risk" value={result.summary.medium_risk.toLocaleString()} accent="#FBBF24" />
            <MetricTile label="Low Risk"    value={result.summary.low_risk.toLocaleString()}    accent="#2DD4BF" />
            <MetricTile label="Total"       value={result.total.toLocaleString()} />
          </div>

          {/* ── Highest-risk accounts ── */}
          {(() => {
            const highRisk = Array.isArray(result.at_risk)
              ? result.at_risk
              : buildFallbackAtRisk(result.results)

            if (!highRisk.length) return null
            return (
              <div className={styles.atRiskSection}>
                <div className={styles.atRiskHeader}>
                  <p className={styles.atRiskTitle}>Highest-risk accounts</p>
                  <p className={styles.atRiskSub}>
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
                      {highRisk.map((row, i) => {
                        const pct   = Math.round(row.probability * 100)
                        const color = riskColor(row.probability)
                        return (
                          <tr key={i}>
                            <td><span className={styles.customerName}>{row.customer_id}</span></td>
                            <td>
                              {row.plan
                                ? <span className={styles.planBadge}>{row.plan}</span>
                                : <span className={styles.planBadge} style={{ opacity: 0.4 }}>—</span>
                              }
                            </td>
                            {hasAccountValue && (
                              <td><span className={styles.monthlyVal}>{row.monthly_value}</span></td>
                            )}
                            <td>
                              <div className={styles.riskBarWrap}>
                                <div className={styles.riskBarTrack}>
                                  <div className={styles.riskBarFill}
                                    style={{ width: `${pct}%`, background: color, boxShadow: `0 0 6px ${color}66` }} />
                                </div>
                                <span className={styles.riskPct} style={{ color }}>{pct}%</span>
                              </div>
                            </td>
                            <td>
                              <span className={styles.mainReason}>{row.reason ?? 'High churn probability'}</span>
                            </td>
                            <td>
                              <button className={styles.reachBtn} onClick={() => setActiveCustomer(row)}>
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
            )
          })()}

          <div className={styles.tableActions}>
            <button className={styles.dlBtn} onClick={download}>
              ↓ Download scored CSV
            </button>
          </div>

          <Card className={styles.tableCard}>
            <div className={styles.tableWrap}>
              <table className={styles.table}>
                <thead>
                  <tr>{cols.map(c => <th key={c}>{c}</th>)}</tr>
                </thead>
                <tbody>
                  {result.results.slice(0, 200).map((row, i) => (
                    <tr key={i}>
                      {cols.map(c => (
                        <td
                          key={c}
                          style={
                            c === 'RiskLabel'
                              ? { color: RISK_COLORS[row[c]], fontWeight: 600 }
                              : c === 'ChurnProbability'
                              ? { fontVariantNumeric: 'tabular-nums' }
                              : {}
                          }
                        >
                          {c === 'ChurnProbability'
                            ? `${(row[c] * 100).toFixed(1)}%`
                            : String(row[c] ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              {result.results.length > 200 && (
                <p className={styles.truncNote}>
                  Showing 200 of {result.results.length.toLocaleString()} rows — download the CSV for the full dataset.
                </p>
              )}
            </div>
          </Card>
        </>
      )}

      {activeCustomer && (
        <ReachOutModal
          customer={activeCustomer}
          onClose={() => setActiveCustomer(null)}
        />
      )}
    </div>
  )
}
