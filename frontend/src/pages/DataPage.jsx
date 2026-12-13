import { useState, useCallback, useEffect } from 'react'
import { useDropzone } from 'react-dropzone'
import { useNavigate } from 'react-router-dom'
import {
  PieChart, Pie, Cell, Tooltip, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Legend,
} from 'recharts'
import api from '../api/client'
import Card from '../components/Card'
import Alert from '../components/Alert'
import Spinner from '../components/Spinner'
import MetricTile from '../components/MetricTile'
import styles from './DataPage.module.css'

const PIE_COLORS = ['#2DD4BF', '#F97316']

const TT = {
  background: '#1E2330',
  border: '1px solid rgba(255,255,255,0.08)',
  borderRadius: 8,
  fontSize: 12,
  color: '#E2E8F0',
}

function isChurnVal(val) {
  const s = String(val ?? '').trim().toLowerCase()
  return s === 'yes' || s === '1' || s === 'true' || s === 'churn'
}

function buildNumericHistData(rows, binCount = 8) {
  if (!rows?.length) return []
  let min = Infinity
  let max = -Infinity
  for (const r of rows) {
    if (r.value < min) min = r.value
    if (r.value > max) max = r.value
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return []
  if (min === max) {
    const counts = { range: String(Math.round(min * 10) / 10), 'No Churn': 0, Churn: 0 }
    rows.forEach(r => { counts[isChurnVal(r.churn) ? 'Churn' : 'No Churn']++ })
    return [counts]
  }
  const step = (max - min) / binCount
  const bins = Array.from({ length: binCount }, (_, i) => {
    const start = min + i * step
    const label = Math.abs(start) >= 1000
      ? `${(start / 1000).toFixed(1)}k`
      : start % 1 === 0 ? String(start) : start.toFixed(1)
    return { range: label, 'No Churn': 0, Churn: 0 }
  })
  rows.forEach(({ value, churn }) => {
    const idx = Math.min(Math.max(Math.floor((value - min) / step), 0), binCount - 1)
    bins[idx][isChurnVal(churn) ? 'Churn' : 'No Churn']++
  })
  return bins
}

export default function DataPage() {
  const navigate       = useNavigate()
  const [loading,    setLoading]    = useState(false)
  const [preparing,  setPreparing]  = useState(false)
  const [error,      setError]      = useState(null)
  const [data,       setData]       = useState(null)
  const [prepared,   setPrepared]   = useState(null)
  const [savedFiles, setSavedFiles] = useState([])
  const [session,    setSession]    = useState(null)

  useEffect(() => {
    let cancelled = false

    async function loadPageData() {
      try {
        const [filesResponse, sessionResponse] = await Promise.all([
          api.get('/api/data/saved'),
          api.get('/api/session'),
        ])
        if (cancelled) return

        setSavedFiles(filesResponse.data)
        setSession(sessionResponse.data)

        if (sessionResponse.data.original_filename) {
          setLoading(true)
          const previewResponse = await api.get('/api/data/inspect-current')
          if (!cancelled) setData(previewResponse.data)
        }
      } catch (e) {
        if (!cancelled) setError(e.response?.data?.detail || 'Could not load the active dataset preview.')
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    loadPageData()
    return () => { cancelled = true }
  }, [])

  async function loadDemo() {
    setLoading(true); setError(null); setPrepared(null)
    try {
      const r = await api.post('/api/data/load-demo')
      setData(r.data)
      refreshSaved()
    } catch (e) {
      setError(e.response?.data?.detail || 'Failed to load demo data.')
    } finally { setLoading(false) }
  }

  const onDrop = useCallback(async (files) => {
    if (!files[0]) return
    setLoading(true); setError(null); setPrepared(null)
    const form = new FormData()
    form.append('file', files[0])
    try {
      const r = await api.post('/api/data/upload', form)
      setData(r.data)
      refreshSaved()
    } catch (e) {
      setError(e.response?.data?.detail || 'Upload failed.')
    } finally { setLoading(false) }
  }, [])

  async function loadSaved(filename) {
    setLoading(true); setError(null); setPrepared(null)
    try {
      const r = await api.post(`/api/data/load-saved?filename=${encodeURIComponent(filename)}`)
      setData(r.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not load file.')
    } finally { setLoading(false) }
  }

  async function inspectCurrent() {
    setLoading(true); setError(null)
    try {
      const r = await api.get('/api/data/inspect-current')
      setData(r.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not inspect the active dataset.')
    } finally { setLoading(false) }
  }

  function refreshSaved() {
    api.get('/api/data/saved').then(r => setSavedFiles(r.data)).catch(() => {})
    api.get('/api/session').then(r => setSession(r.data)).catch(() => {})
  }

  const { getRootProps, getInputProps, isDragActive } =
    useDropzone({ onDrop, accept: { 'text/csv': ['.csv'] } })

  async function prepareData() {
    setPreparing(true); setError(null)
    try {
      const r = await api.post(`/api/data/prepare?target_col=${data.target_col || ''}`)
      setPrepared(r.data)
      api.get('/api/session').then(s => setSession(s.data)).catch(() => {})
    } catch (e) {
      setError(e.response?.data?.detail || 'Preparation failed.')
    } finally { setPreparing(false) }
  }

  function catChartData(colData) {
    const counts = {}
    colData.forEach(({ value, churn }) => {
      counts[value] = counts[value] || { name: value, 'No Churn': 0, Churn: 0 }
      counts[value][isChurnVal(churn) ? 'Churn' : 'No Churn']++
    })
    return Object.values(counts).slice(0, 8)
  }

  function fmtDate(ts) {
    return new Date(ts * 1000).toLocaleDateString(undefined, {
      month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
    })
  }

  const activeName = data?.original_filename || session?.original_filename

  return (
    <div className={styles.page}>
      <div className={styles.pageHeader}>
        <div>
          <h1 className={styles.title}>Data &amp; Exploratory Analysis</h1>
          <p className={styles.subtitle}>Load a dataset, inspect feature distributions, then prepare it for training.</p>
        </div>
        {activeName && (
          <div className={styles.activeBadge}>
            <span className={styles.activeDot} />
            <span>Active: {activeName}</span>
          </div>
        )}
      </div>

      {/* ── Current session summary (before a file is opened for EDA) ── */}
      {!data && session?.has_data && (
        <div className={styles.sessionBanner}>
          <span className={styles.sessionIcon}>◧</span>
          <span className={styles.sessionText}>
            Current session uses <strong>{session.original_filename}</strong>
            {' · '}{session.train_samples?.toLocaleString()} train / {session.test_samples?.toLocaleString()} test rows
            {' · '}{session.feature_names?.length ?? 0} features (target: <strong>{session.target_col}</strong>)
          </span>
          <button
            type="button"
            className={styles.sessionBtn}
            onClick={inspectCurrent}
            disabled={loading}
          >
            Inspect dataset →
          </button>
        </div>
      )}

      {error && <Alert type="error">{error}</Alert>}

      {/* ── 2-column dataset loader ── */}
      <div className={savedFiles.length > 0 ? styles.loaderGrid : styles.loaderSingle}>
        {savedFiles.length > 0 && (
          <Card className={styles.savedCard}>
            <div className={styles.cardHeadRow}>
              <p className={styles.cardTitle}>Previously saved datasets</p>
              <span className={styles.countPill}>{savedFiles.length}</span>
            </div>
            <div className={styles.savedList}>
              {savedFiles.map(f => {
                const isCurrent = f.name === activeName
                return (
                  <button
                    key={f.name}
                    className={`${styles.savedItem} ${isCurrent ? styles.savedItemActive : ''}`}
                    onClick={() => loadSaved(f.name)}
                    disabled={loading}
                  >
                    <span className={styles.savedIcon}>◧</span>
                    <span className={styles.savedName}>{f.name}</span>
                    {isCurrent && <span className={styles.currentTag}>Active</span>}
                    <span className={styles.savedMeta}>{f.size_kb} KB · {fmtDate(f.modified)}</span>
                    <span className={styles.savedLoad}>Load →</span>
                  </button>
                )
              })}
            </div>
          </Card>
        )}

        <Card className={styles.sourceCard}>
          <p className={styles.cardTitle}>Load new dataset</p>
          <div
            {...getRootProps()}
            className={`${styles.dropzone} ${isDragActive ? styles.dropzoneActive : ''}`}
          >
            <input {...getInputProps()} />
            <span className={styles.dropIcon}>◧</span>
            <span className={styles.dropMain}>
              {isDragActive ? 'Drop CSV here…' : 'Drag & drop a CSV, or click to browse'}
            </span>
            <span className={styles.dropHint}>
              Minimum 50 rows · auto-detects target column (churn, target, label, exited)
            </span>
          </div>

          <div className={styles.demoRow}>
            <span className={styles.orLabel}>Want sample data instead?</span>
            <button className={styles.demoBtn} onClick={loadDemo} disabled={loading}>
              Load Telco Demo
            </button>
          </div>
        </Card>
      </div>

      {loading && <Spinner label="Loading dataset…" />}

      {data && !loading && (
        <>
          <div className={styles.actionBar}>
            <div className={styles.actionInfo}>
              <span className={styles.actionFile}>{data.original_filename || 'Loaded dataset'}</span>
              {data.target_col ? (
                <span className={styles.targetPill}>Target: {data.target_col}</span>
              ) : (
                <span className={styles.targetWarn}>No target column auto-detected</span>
              )}
            </div>
            <button className={styles.prepareBtn} onClick={prepareData} disabled={preparing}>
              {preparing ? 'Preparing…' : 'Confirm & Prepare for Training'}
            </button>
          </div>

          {preparing && <Spinner label="Preparing dataset…" />}

          {prepared && (
            <div className={styles.preparedBox}>
              <Alert type="success">
                Ready — {prepared.train_samples.toLocaleString()} training samples,{' '}
                {prepared.test_samples.toLocaleString()} test samples, {prepared.feature_count} features.
              </Alert>
              <button className={styles.nextBtn} onClick={() => navigate('/train')}>
                Go to Train Model →
              </button>
            </div>
          )}

          <div className={styles.tiles}>
            <MetricTile label="Rows"                 value={data.profile.rows.toLocaleString()} />
            <MetricTile label="Columns"              value={data.profile.columns} />
            <MetricTile label="Numeric Features"     value={data.profile.numeric_features} />
            <MetricTile label="Categorical Features" value={data.profile.categorical_features} />
          </div>

          {data.profile.missing_values > 0 && (
            <Alert type="warning">
              {data.profile.missing_values.toLocaleString()} missing values ({data.profile.missing_pct}%) — median/mode imputation will be applied during preprocessing.
            </Alert>
          )}

          {data.warnings?.map((w, i) => (
            <Alert key={i} type="warning">{w}</Alert>
          ))}

          {data.churn_distribution && (
            <Card className={styles.chartCard}>
              <p className={styles.chartTitle}>Churn Distribution</p>
              <div className={styles.pieLayout}>
                <ResponsiveContainer width="100%" height={220}>
                  <PieChart>
                    <Pie
                      data={data.churn_distribution.labels.map((l, i) => ({
                        name: l, value: data.churn_distribution.values[i],
                      }))}
                      cx="50%" cy="50%" innerRadius={54} outerRadius={84}
                      paddingAngle={3} dataKey="value"
                    >
                      {data.churn_distribution.labels.map((_, i) => (
                        <Cell key={i} fill={PIE_COLORS[i % 2]} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={TT} />
                  </PieChart>
                </ResponsiveContainer>
                <div className={styles.pieLegend}>
                  {data.churn_distribution.labels.map((lbl, i) => {
                    const val = data.churn_distribution.values[i]
                    const total = data.churn_distribution.values.reduce((a, b) => a + b, 0) || 1
                    const pct = ((val / total) * 100).toFixed(1)
                    return (
                      <div key={lbl} className={styles.pieStat}>
                        <span className={styles.pieSwatch} style={{ background: PIE_COLORS[i % 2] }} />
                        <div>
                          <p className={styles.pieName}>{lbl}</p>
                          <p className={styles.pieNum}>{val.toLocaleString()} rows ({pct}%)</p>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </Card>
          )}

          {data.feature_samples && Object.keys(data.feature_samples).length > 0 && (
            <Card className={styles.chartCard}>
              <p className={styles.chartTitle}>Feature Distributions by Churn Status</p>
              <div className={styles.featGrid}>
                {Object.entries(data.feature_samples).map(([col, info]) => {
                  const chartData = info.type === 'categorical'
                    ? catChartData(info.data)
                    : buildNumericHistData(info.data)
                  const xKey = info.type === 'categorical' ? 'name' : 'range'
                  return (
                    <div key={col} className={styles.featBox}>
                      <div className={styles.featHeader}>
                        <p className={styles.featLabel}>{col}</p>
                        <span className={styles.featType}>{info.type}</span>
                      </div>
                      <ResponsiveContainer width="100%" height={180}>
                        <BarChart data={chartData} margin={{ top: 6, right: 6, bottom: 16, left: -12 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                          <XAxis dataKey={xKey} tick={{ fontSize: 10, fill: '#64748B' }} />
                          <YAxis tick={{ fontSize: 10, fill: '#64748B' }} />
                          <Tooltip contentStyle={TT} />
                          <Legend verticalAlign="top" align="right" height={22} wrapperStyle={{ fontSize: 10 }} />
                          <Bar dataKey="No Churn" fill="#2DD4BF" radius={[3,3,0,0]} />
                          <Bar dataKey="Churn"    fill="#F97316" radius={[3,3,0,0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )
                })}
              </div>
            </Card>
          )}

          <Card className={styles.tableCard}>
            <p className={styles.chartTitle}>Data Preview — first 50 rows</p>
            <div className={styles.tableWrap}>
              <table className={styles.table}>
                <thead>
                  <tr>{data.columns.map(c => <th key={c}>{c}</th>)}</tr>
                </thead>
                <tbody>
                  {data.preview.map((row, i) => (
                    <tr key={i}>{data.columns.map(c => <td key={c}>{String(row[c] ?? '')}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  )
}
