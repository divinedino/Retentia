import { useState, useEffect } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import api from '../api/client'
import Card from '../components/Card'
import Alert from '../components/Alert'
import Spinner from '../components/Spinner'
import GaugeChart from '../components/GaugeChart'
import styles from './SinglePredictPage.module.css'

const TT_STYLE = {
  background: 'var(--surface-2)',
  border: '1px solid var(--border)',
  borderRadius: 8,
  fontSize: 12,
  color: 'var(--text)',
}

const RISK_COLOR = r =>
  r === 'High Risk' ? '#F43F5E' : r === 'Medium Risk' ? '#F59E0B' : '#10B981'

export default function SinglePredictPage() {
  const [meta, setMeta]           = useState(null)
  const [form, setForm]           = useState({})
  const [loading, setLoading]     = useState(false)
  const [result, setResult]       = useState(null)
  const [error, setError]         = useState(null)

  useEffect(() => {
    api.get('/api/session')
      .then(r => {
        const s = r.data
        if ((s.numeric_cols?.length > 0) || (s.categorical_cols?.length > 0)) {
          setMeta(s)
          initForm(s)
        }
      })
      .catch(() => {})
  }, [])

  function initForm(m) {
    const f = {}
    m.numeric_cols.forEach(c => { f[c] = '' })
    m.categorical_cols.forEach(c => { f[c] = '' })
    setForm(f)
  }

  async function predict() {
    setLoading(true); setError(null); setResult(null)
    const features = {}
    Object.entries(form).forEach(([k, v]) => {
      const n = parseFloat(v)
      features[k] = isNaN(n) ? (v || null) : n
    })
    try { setResult((await api.post('/api/predict/single', { features })).data) }
    catch (e) { setError(e.response?.data?.detail || 'Prediction failed.') }
    finally { setLoading(false) }
  }

  return (
    <div className={styles.page}>
      <div className={styles.pageHeader}>
        <h1 className={styles.title}>Single Prediction</h1>
        <p className={styles.subtitle}>Enter one customer's details and get an instant churn risk score with SHAP explanation.</p>
      </div>

      {!meta && (
        <Alert type="warning">
          No prepared data found. Go to <a href="/data" style={{ color: 'var(--accent)' }}>Data & EDA</a> first, then <a href="/train" style={{ color: 'var(--accent)' }}>Train Model</a>.
        </Alert>
      )}

      {error && <Alert type="error">{error}</Alert>}

      {meta && (
        <Card className={styles.formCard}>
          <p className={styles.cardTitle}>Customer Details</p>
          <p className={styles.formHint}>Missing values are imputed automatically.</p>
          <div className={styles.formGrid}>
            <div>
              <p className={styles.groupTitle}>Numeric</p>
              {meta.numeric_cols.map(col => (
                <div key={col} className={styles.fieldRow}>
                  <label className={styles.fieldLabel}>{col}</label>
                  <input
                    type="number" step="any"
                    className={styles.input}
                    value={form[col] ?? ''}
                    onChange={e => setForm(f => ({ ...f, [col]: e.target.value }))}
                    placeholder="0"
                  />
                </div>
              ))}
            </div>
            <div>
              <p className={styles.groupTitle}>Categorical</p>
              {meta.categorical_cols.map(col => (
                <div key={col} className={styles.fieldRow}>
                  <label className={styles.fieldLabel}>{col}</label>
                  <select
                    className={styles.select}
                    value={form[col] ?? ''}
                    onChange={e => setForm(f => ({ ...f, [col]: e.target.value }))}
                  >
                    <option value="">— select —</option>
                    {(meta.categorical_options[col] || []).map(opt => (
                      <option key={opt} value={opt}>{opt}</option>
                    ))}
                  </select>
                </div>
              ))}
            </div>
          </div>
          <button className={styles.predictBtn} onClick={predict} disabled={loading}>
            {loading ? 'Computing…' : 'Predict Churn Risk'}
          </button>
        </Card>
      )}

      {loading && <Spinner label="Computing prediction and SHAP values…" />}

      {result && !loading && (
        <div className={styles.resultSection}>
          <h2 className={styles.resultTitle}>Result</h2>
          <div className={styles.resultRow}>
            <Card className={styles.gaugeCard}>
              <GaugeChart prob={result.probability} />
              <div
                className={styles.riskBadge}
                style={{
                  background: RISK_COLOR(result.risk_label) + '18',
                  color: RISK_COLOR(result.risk_label),
                  borderColor: RISK_COLOR(result.risk_label) + '50',
                }}
              >
                {result.risk_label}
              </div>
              <p className={styles.probText}>
                Probability: <strong style={{ color: 'var(--text)' }}>{(result.probability * 100).toFixed(1)}%</strong>
              </p>
            </Card>

            <Card className={styles.verdictCard}>
              {result.prediction === 1
                ? <Alert type="error">This customer is predicted to <strong>churn</strong>.</Alert>
                : <Alert type="success">This customer is predicted to <strong>stay</strong>.</Alert>
              }
              <p className={styles.shapTitle}>Feature Contributions (SHAP)</p>
              <ResponsiveContainer width="100%" height={Math.min(result.shap_contributions.length * 34, 360)}>
                <BarChart
                  data={result.shap_contributions.slice(0, 12)}
                  layout="vertical"
                  margin={{ top: 4, right: 32, bottom: 4, left: 160 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis type="number" tick={{ fontSize: 10, fill: '#64748B' }} />
                  <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fill: '#94A3B8' }} width={150} />
                  <Tooltip contentStyle={TT_STYLE} formatter={v => v.toFixed(4)} />
                  <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                    {result.shap_contributions.slice(0, 12).map((entry, i) => (
                      <Cell key={i} fill={entry.shap_value > 0 ? '#F43F5E' : '#10B981'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </Card>
          </div>

          <details className={styles.shapDetails}>
            <summary className={styles.shapSummary}>↓ All SHAP Contributions</summary>
            <Card style={{ marginTop: 10 }}>
              <table className={styles.shapTable}>
                <thead>
                  <tr><th>Feature</th><th>SHAP Value</th><th>Direction</th></tr>
                </thead>
                <tbody>
                  {result.shap_contributions.map(r => (
                    <tr key={r.feature}>
                      <td>{r.feature}</td>
                      <td style={{ color: r.shap_value > 0 ? '#F43F5E' : '#10B981', fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
                        {r.shap_value.toFixed(4)}
                      </td>
                      <td style={{ fontSize: 11, color: 'var(--text-muted)' }}>{r.direction}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </details>
        </div>
      )}
    </div>
  )
}
