import { useState, useEffect, useMemo } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  BarChart, Bar, Legend, ReferenceLine,
} from 'recharts'
import api from '../api/client'
import Card from '../components/Card'
import Alert from '../components/Alert'
import Spinner from '../components/Spinner'
import MetricTile from '../components/MetricTile'
import styles from './EvaluatePage.module.css'

const TT_STYLE = {
  background: '#1E2330',
  border: '1px solid rgba(255,255,255,0.08)',
  borderRadius: 8,
  fontSize: 12,
  color: '#E2E8F0',
}

function computeThresholdStats(yProb, yTest, threshold) {
  let tp = 0, fp = 0, tn = 0, fn = 0
  for (let i = 0; i < yProb.length; i++) {
    const pred = yProb[i] >= threshold ? 1 : 0
    const actual = yTest[i]
    if (pred === 1 && actual === 1) tp++
    else if (pred === 1 && actual === 0) fp++
    else if (pred === 0 && actual === 0) tn++
    else fn++
  }

  const total = yProb.length || 1
  const accuracy = (tp + tn) / total
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0

  const ncPrecision = tn + fn > 0 ? tn / (tn + fn) : 0
  const ncRecall = tn + fp > 0 ? tn / (tn + fp) : 0
  const ncF1 = ncPrecision + ncRecall > 0 ? (2 * ncPrecision * ncRecall) / (ncPrecision + ncRecall) : 0

  return {
    tp, fp, tn, fn,
    flagged: tp + fp,
    total: yProb.length,
    accuracy,
    precision,
    recall,
    f1,
    report: [
      { label: 'No Churn', precision: ncPrecision, recall: ncRecall, f1: ncF1, support: tn + fp },
      { label: 'Churn', precision, recall, f1, support: tp + fn },
    ],
  }
}

function findBestF1Threshold(yProb, yTest) {
  let bestT = 0.5
  let bestF1 = -1
  for (let step = 10; step <= 90; step++) {
    const t = step / 100
    const { f1 } = computeThresholdStats(yProb, yTest, t)
    if (f1 > bestF1) {
      bestF1 = f1
      bestT = t
    }
  }
  return bestT
}

export default function EvaluatePage() {
  const [loading, setLoading]               = useState(true)
  const [error, setError]                   = useState(null)
  const [metrics, setMetrics]               = useState(null)
  const [importance, setImportance]         = useState([])
  const [threshold, setThreshold]           = useState(0.5)
  const [savedThreshold, setSavedThreshold] = useState(0.5)
  const [savingThresh, setSavingThresh]     = useState(false)

  useEffect(() => {
    async function load() {
      try {
        const [mRes, iRes] = await Promise.all([
          api.get('/api/evaluate/metrics'),
          api.get('/api/evaluate/feature-importance?top_n=15'),
        ])
        setMetrics(mRes.data)
        setImportance(iRes.data)
        const initialT = typeof mRes.data.threshold === 'number' ? mRes.data.threshold : 0.5
        setThreshold(initialT)
        setSavedThreshold(initialT)
      } catch (e) {
        setError(e.response?.data?.detail || 'No trained model found. Train one first.')
      } finally { setLoading(false) }
    }
    load()
  }, [])

  const yProb = metrics?.score_distribution?.y_prob || []
  const yTest = metrics?.score_distribution?.y_test || []

  const stats = useMemo(
    () => (metrics ? computeThresholdStats(yProb, yTest, threshold) : null),
    [metrics, yProb, yTest, threshold]
  )

  const bestF1Threshold = useMemo(
    () => (metrics && yProb.length ? findBestF1Threshold(yProb, yTest) : 0.5),
    [metrics, yProb, yTest]
  )

  async function applyThreshold() {
    setSavingThresh(true)
    try {
      const res = await api.put('/api/evaluate/threshold', { threshold })
      setSavedThreshold(res.data.threshold)
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not save threshold.')
    } finally { setSavingThresh(false) }
  }

  if (loading) return <Spinner label="Loading evaluation metrics…" />
  if (error)   return <div className={styles.page}><Alert type="warning">{error}</Alert></div>

  const cmData = [
    { label: 'True Negative',  value: stats.tn, color: '#10B981', bg: 'rgba(16,185,129,0.08)' },
    { label: 'False Positive', value: stats.fp, color: '#F43F5E', bg: 'rgba(244,63,94,0.08)'  },
    { label: 'False Negative', value: stats.fn, color: '#F43F5E', bg: 'rgba(244,63,94,0.08)'  },
    { label: 'True Positive',  value: stats.tp, color: '#10B981', bg: 'rgba(16,185,129,0.08)' },
  ]

  const rocData = metrics.roc_curve.fpr
    .map((fpr, i) => ({ fpr: +fpr.toFixed(3), tpr: +metrics.roc_curve.tpr[i].toFixed(3) }))
    .filter((_, i) => i % 10 === 0)

  const prData = metrics.pr_curve.precision
    .map((p, i) => ({ precision: +p.toFixed(3), recall: +metrics.pr_curve.recall[i].toFixed(3) }))
    .filter((_, i) => i % 10 === 0)

  const distData = Array.from({ length: 20 }, (_, i) => ({
    bucket: ((i + 0.5) / 20).toFixed(2),
    noChurn: 0,
    churn: 0,
  }))
  yProb.forEach((p, i) => {
    const idx = Math.min(Math.max(Math.floor(p * 20), 0), 19)
    if (yTest[i] === 1) distData[idx].churn++
    else distData[idx].noChurn++
  })

  const activeBucket = ((Math.min(Math.max(Math.floor(threshold * 20), 0), 19) + 0.5) / 20).toFixed(2)
  const isSynced = Math.abs(threshold - savedThreshold) < 0.005

  return (
    <div className={styles.page}>
      <div className={styles.pageHeader}>
        <h1 className={styles.title}>Model Evaluation</h1>
        <p className={styles.subtitle}>Performance on the held-out test set. Adjust the decision threshold to balance recall vs precision.</p>
      </div>

      {/* ── Decision Threshold Control ── */}
      <Card className={styles.thresholdCard}>
        <div className={styles.thresholdTop}>
          <div>
            <p className={styles.thresholdTitle}>
              Decision Threshold: <span className={styles.thresholdVal}>{(threshold * 100).toFixed(0)}%</span>
              <span className={styles.thresholdCode}>({threshold.toFixed(2)})</span>
            </p>
            <p className={styles.thresholdMeta}>
              F1 Score: <strong>{(stats.f1 * 100).toFixed(1)}%</strong> · Flagged as churn:{' '}
              <strong>{stats.flagged.toLocaleString()}</strong> / {stats.total.toLocaleString()} customers
            </p>
          </div>
          <div className={styles.thresholdActions}>
            <button
              type="button"
              className={styles.threshBtn}
              onClick={() => setThreshold(bestF1Threshold)}
            >
              Best F1 ({bestF1Threshold.toFixed(2)})
            </button>
            <button
              type="button"
              className={styles.threshBtn}
              onClick={() => setThreshold(0.5)}
              disabled={Math.abs(threshold - 0.5) < 0.005}
            >
              Reset (0.50)
            </button>
            {isSynced ? (
              <span className={styles.syncedBadge}>✓ Active across app</span>
            ) : (
              <button
                type="button"
                className={styles.applyBtn}
                onClick={applyThreshold}
                disabled={savingThresh}
              >
                {savingThresh ? 'Saving…' : 'Apply to predictions'}
              </button>
            )}
          </div>
        </div>
        <div className={styles.sliderRow}>
          <span className={styles.sliderBound}>0.10 (Catch more churners)</span>
          <input
            type="range"
            min="0.10"
            max="0.90"
            step="0.01"
            value={threshold}
            onChange={e => setThreshold(parseFloat(e.target.value))}
            className={styles.slider}
          />
          <span className={styles.sliderBound}>0.90 (Fewer false alarms)</span>
        </div>
      </Card>

      <div className={styles.tiles}>
        <MetricTile label="Accuracy"  value={(stats.accuracy  * 100).toFixed(1) + '%'} />
        <MetricTile label="ROC-AUC"   value={(metrics.roc_auc * 100).toFixed(1) + '%'} accent="#6366F1" />
        <MetricTile label="Precision" value={(stats.precision * 100).toFixed(1) + '%'} />
        <MetricTile label="Recall"    value={(stats.recall    * 100).toFixed(1) + '%'} />
      </div>

      <div className={styles.row2}>
        {/* Confusion Matrix */}
        <Card>
          <p className={styles.chartTitle}>Confusion Matrix</p>
          <div className={styles.cmWrap}>
            <div className={styles.cmRow}>
              <div className={styles.cmSpacer} />
              <div className={styles.cmColHead}>Predicted No Churn</div>
              <div className={styles.cmColHead}>Predicted Churn</div>
            </div>
            <div className={styles.cmRow}>
              <div className={styles.cmRowHead}>Actual No Churn</div>
              {cmData.slice(0,2).map(c => (
                <div key={c.label} className={styles.cmCell}
                  style={{ background: c.bg, borderColor: c.color + '44' }}>
                  <span className={styles.cmValue} style={{ color: c.color }}>{c.value.toLocaleString()}</span>
                  <span className={styles.cmLabel}>{c.label}</span>
                </div>
              ))}
            </div>
            <div className={styles.cmRow}>
              <div className={styles.cmRowHead}>Actual Churn</div>
              {cmData.slice(2).map(c => (
                <div key={c.label} className={styles.cmCell}
                  style={{ background: c.bg, borderColor: c.color + '44' }}>
                  <span className={styles.cmValue} style={{ color: c.color }}>{c.value.toLocaleString()}</span>
                  <span className={styles.cmLabel}>{c.label}</span>
                </div>
              ))}
            </div>
          </div>
        </Card>

        {/* ROC Curve */}
        <Card>
          <p className={styles.chartTitle}>ROC Curve — AUC {metrics.roc_auc}</p>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={rocData} margin={{ top: 10, right: 20, bottom: 24, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="fpr" tick={{ fontSize: 10, fill: '#64748B' }}
                label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -12, fill: '#64748B', fontSize: 11 }} />
              <YAxis tick={{ fontSize: 10, fill: '#64748B' }}
                label={{ value: 'TPR', angle: -90, position: 'insideLeft', fill: '#64748B', fontSize: 11 }} />
              <Tooltip contentStyle={TT_STYLE} formatter={v => v.toFixed(3)} />
              <Line type="monotone" dataKey="tpr" stroke="#2DD4BF" dot={false} strokeWidth={2.5} />
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <div className={styles.row2}>
        {/* Precision-Recall */}
        <Card>
          <p className={styles.chartTitle}>Precision-Recall Curve</p>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={prData} margin={{ top: 10, right: 20, bottom: 24, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="recall" tick={{ fontSize: 10, fill: '#64748B' }}
                label={{ value: 'Recall', position: 'insideBottom', offset: -12, fill: '#64748B', fontSize: 11 }} />
              <YAxis tick={{ fontSize: 10, fill: '#64748B' }}
                label={{ value: 'Precision', angle: -90, position: 'insideLeft', fill: '#64748B', fontSize: 11 }} />
              <Tooltip contentStyle={TT_STYLE} formatter={v => v.toFixed(3)} />
              <Line type="monotone" dataKey="precision" stroke="#2DD4BF" dot={false} strokeWidth={2.5} />
            </LineChart>
          </ResponsiveContainer>
        </Card>

        {/* Score Distribution */}
        <Card>
          <p className={styles.chartTitle}>Predicted Probability Distribution</p>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={distData} margin={{ top: 6, right: 20, bottom: 24, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="bucket" tick={{ fontSize: 10, fill: '#64748B' }}
                label={{ value: 'Churn Probability', position: 'insideBottom', offset: -12, fill: '#64748B', fontSize: 11 }} />
              <YAxis tick={{ fontSize: 10, fill: '#64748B' }} />
              <Tooltip contentStyle={TT_STYLE} />
              <Legend verticalAlign="top" align="right" height={28} wrapperStyle={{ fontSize: 11 }} />
              <ReferenceLine x={activeBucket} stroke="#FBBF24" strokeDasharray="4 4" strokeWidth={2} />
              <Bar dataKey="noChurn" name="No Churn" fill="#10B981" opacity={0.8} radius={[3,3,0,0]} />
              <Bar dataKey="churn"   name="Churn"    fill="#F97316" opacity={0.85} radius={[3,3,0,0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      {/* Feature Importance */}
      <Card className={styles.importanceCard}>
        <p className={styles.chartTitle}>Feature Importance — mean |SHAP value|</p>
        <ResponsiveContainer width="100%" height={Math.max(280, importance.length * 30)}>
          <BarChart
            data={[...importance].reverse()}
            layout="vertical"
            margin={{ top: 8, right: 32, bottom: 8, left: 160 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis type="number" tick={{ fontSize: 10, fill: '#64748B' }} />
            <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fill: '#94A3B8' }} width={150} />
            <Tooltip contentStyle={TT_STYLE} formatter={v => v.toFixed(4)} />
            <Bar dataKey="importance" fill="#2DD4BF" radius={[0, 4, 4, 0]} opacity={0.9} />
          </BarChart>
        </ResponsiveContainer>
      </Card>

      <details className={styles.reportDetails}>
        <summary className={styles.reportSummary}>↓ Full Classification Report</summary>
        <Card className={styles.reportCard}>
          <table className={styles.reportTable}>
            <thead>
              <tr>
                <th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th>
              </tr>
            </thead>
            <tbody>
              {stats.report.map(row => (
                <tr key={row.label}>
                  <td>{row.label}</td>
                  <td>{(row.precision * 100).toFixed(1)}%</td>
                  <td>{(row.recall    * 100).toFixed(1)}%</td>
                  <td>{(row.f1        * 100).toFixed(1)}%</td>
                  <td>{row.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </details>
    </div>
  )
}
