import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import api from '../api/client'
import Card from '../components/Card'
import Alert from '../components/Alert'
import Spinner from '../components/Spinner'
import MetricTile from '../components/MetricTile'
import styles from './TrainPage.module.css'

const BASE_HYPERPARAMS = [
  { label: 'Algorithm',     value: 'XGBoost' },
  { label: 'Trees',         value: '300' },
  { label: 'Max depth',     value: '5' },
  { label: 'Learning rate', value: '0.05' },
  { label: 'Subsample',     value: '0.80' },
]

export default function TrainPage() {
  const navigate = useNavigate()
  const [runCV, setRunCV]       = useState(false)
  const [useSmote, setUseSmote] = useState(true)
  const [loading, setLoading]   = useState(false)
  const [error, setError]       = useState(null)
  const [result, setResult]     = useState(null)
  const [session, setSession]   = useState(null)

  useEffect(() => {
    api.get('/api/session')
      .then(r => {
        setSession(r.data)
        if (typeof r.data.use_smote === 'boolean') {
          setUseSmote(r.data.use_smote)
        }
      })
      .catch(() => {})
  }, [])

  async function train() {
    setLoading(true); setError(null); setResult(null)
    try {
      const res = await api.post(`/api/train/?run_cv=${runCV}&use_smote=${useSmote}`)
      setResult(res.data)
      const sRes = await api.get('/api/session')
      setSession(sRes.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Training failed. Make sure data is prepared first.')
    } finally { setLoading(false) }
  }

  const hasData = session?.has_data
  const hasModel = session?.has_model && session?.metrics?.roc_auc != null
  const activeThreshold = typeof session?.threshold === 'number' ? session.threshold : 0.5

  return (
    <div className={styles.page}>
      <div className={styles.pageHeader}>
        <div>
          <h1 className={styles.title}>Train Model</h1>
          <p className={styles.subtitle}>
            Fit an XGBoost classifier on your prepared dataset and compute SHAP explanations.
          </p>
        </div>
        {session?.original_filename && (
          <div className={styles.datasetBadge}>
            <span className={styles.badgeDot} />
            <span>{session.original_filename}</span>
          </div>
        )}
      </div>

      {session && !hasData && (
        <Alert type="warning">
          No prepared dataset found yet. Load and prepare your data in{' '}
          <button type="button" className={styles.inlineLink} onClick={() => navigate('/data')}>
            Data &amp; EDA
          </button>{' '}
          before training.
        </Alert>
      )}

      {error && <Alert type="error">{error}</Alert>}

      {/* ── Prepared dataset summary ── */}
      {hasData && (
        <div className={styles.summaryGrid}>
          <MetricTile
            label="Train Rows"
            value={session.train_samples?.toLocaleString() ?? '—'}
            sub={session.use_smote === false ? '80% split (unweighted)' : '80% split (+ SMOTE)'}
          />
          <MetricTile
            label="Holdout Test Rows"
            value={session.test_samples?.toLocaleString() ?? '—'}
            sub="20% untouched"
          />
          <MetricTile
            label="Model Features"
            value={session.feature_names?.length ?? '—'}
            sub={`${session.numeric_cols?.length ?? 0} num · ${session.categorical_cols?.length ?? 0} cat`}
          />
          <MetricTile
            label="Target Column"
            value={session.target_col || 'Churn'}
            sub={`Threshold ${activeThreshold.toFixed(2)}`}
            accent="var(--accent)"
          />
        </div>
      )}

      {/* ── Main 2-column configuration & action area ── */}
      <div className={styles.mainGrid}>
        <Card className={styles.configCard}>
          <p className={styles.cardTitle}>Training Pipeline &amp; Configuration</p>

          <div className={styles.pipeline}>
            <div className={styles.pipeStep}>
              <span className={styles.pipeNum}>01</span>
              <div>
                <p className={styles.pipeTitle}>Class Balancing</p>
                <p className={styles.pipeDesc}>
                  {useSmote
                    ? 'SMOTE balances minority churners when under 40% (boosts raw scores).'
                    : 'Unweighted training keeps predicted probabilities calibrated to real churn rates.'}
                </p>
              </div>
            </div>
            <div className={styles.pipeStep}>
              <span className={styles.pipeNum}>02</span>
              <div>
                <p className={styles.pipeTitle}>Pre-tuned XGBoost Fit</p>
                <p className={styles.pipeDesc}>
                  Trains 300 gradient-boosted trees with regularization tuned for churn tabular data.
                </p>
              </div>
            </div>
            <div className={styles.pipeStep}>
              <span className={styles.pipeNum}>03</span>
              <div>
                <p className={styles.pipeTitle}>SHAP &amp; Holdout Scoring</p>
                <p className={styles.pipeDesc}>
                  Scores the untouched 20% test set and builds per-customer SHAP churn drivers.
                </p>
              </div>
            </div>
          </div>

          <div className={styles.paramGrid}>
            {[...BASE_HYPERPARAMS, { label: 'Imbalance', value: useSmote ? 'SMOTE (<40%)' : 'Calibrated (off)' }].map(p => (
              <div key={p.label} className={styles.paramChip}>
                <span className={styles.paramLabel}>{p.label}</span>
                <span className={styles.paramVal}>{p.value}</span>
              </div>
            ))}
          </div>

          <div className={styles.optionsGroup}>
            <label className={styles.cvLabel}>
              <input type="checkbox" checked={useSmote} onChange={e => setUseSmote(e.target.checked)} />
              <div>
                <span className={styles.cvTitle}>Apply SMOTE class balancing</span>
                <span className={styles.cvSub}>
                  Turn off for real-world calibrated probabilities (then tune recall with the Evaluation threshold)
                </span>
              </div>
            </label>

            <label className={styles.cvLabel}>
              <input type="checkbox" checked={runCV} onChange={e => setRunCV(e.target.checked)} />
              <div>
                <span className={styles.cvTitle}>Run 5-fold stratified cross-validation</span>
                <span className={styles.cvSub}>
                  Tests 5 rotating 80/20 splits to verify score consistency (adds ~60s)
                </span>
              </div>
            </label>
          </div>
        </Card>

        <Card className={styles.actionCard}>
          <p className={styles.cardTitle}>
            {hasModel ? 'Current Active Model' : 'Ready to Train'}
          </p>

          {hasModel ? (
            <>
              <div className={styles.statusRow}>
                <span className={styles.statusPill}>● Model saved on disk</span>
                {session.trained_at && (
                  <span className={styles.trainedAt}>
                    {new Date(session.trained_at).toLocaleDateString(undefined, {
                      month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
                    })}
                  </span>
                )}
              </div>

              <div className={styles.miniMetrics}>
                <div className={styles.miniBox}>
                  <span className={styles.miniLabel}>ROC-AUC</span>
                  <span className={styles.miniVal} style={{ color: '#6366F1' }}>
                    {(session.metrics.roc_auc * 100).toFixed(1)}%
                  </span>
                </div>
                <div className={styles.miniBox}>
                  <span className={styles.miniLabel}>Accuracy</span>
                  <span className={styles.miniVal}>
                    {(session.metrics.accuracy * 100).toFixed(1)}%
                  </span>
                </div>
                <div className={styles.miniBox}>
                  <span className={styles.miniLabel}>Precision</span>
                  <span className={styles.miniVal}>
                    {(session.metrics.precision * 100).toFixed(1)}%
                  </span>
                </div>
                <div className={styles.miniBox}>
                  <span className={styles.miniLabel}>Recall</span>
                  <span className={styles.miniVal}>
                    {(session.metrics.recall * 100).toFixed(1)}%
                  </span>
                </div>
              </div>

              <div className={styles.metaStrip}>
                <span>
                  F1 Score: <strong>{session.metrics.f1 != null ? `${(session.metrics.f1 * 100).toFixed(1)}%` : '—'}</strong>
                </span>
                <span>
                  Threshold: <strong>{activeThreshold.toFixed(2)}</strong>
                </span>
              </div>
            </>
          ) : (
            <p className={styles.emptyModelNote}>
              No trained model is currently saved for this session. Run training to generate predictions, SHAP explanations, and evaluation charts.
            </p>
          )}

          <div className={styles.actionBtns}>
            <button
              className={styles.trainBtn}
              onClick={train}
              disabled={loading || (session && !hasData)}
            >
              {loading ? 'Training…' : hasModel ? 'Retrain Model' : 'Train Model'}
            </button>
            {hasModel && (
              <button
                type="button"
                className={styles.evalLinkBtn}
                onClick={() => navigate('/evaluate')}
              >
                Open Evaluation →
              </button>
            )}
          </div>
        </Card>
      </div>

      {loading && <Spinner label="Training XGBoost classifier…" />}

      {result && !loading && (
        <div className={styles.resultsWrap}>
          <Alert type="success">{result.message}</Alert>

          <div className={styles.tiles}>
            <MetricTile label="Accuracy"  value={(result.metrics.accuracy  * 100).toFixed(1) + '%'} />
            <MetricTile label="ROC-AUC"   value={(result.metrics.roc_auc   * 100).toFixed(1) + '%'} accent="#6366F1" />
            <MetricTile label="Precision" value={(result.metrics.precision * 100).toFixed(1) + '%'} />
            <MetricTile label="Recall"    value={(result.metrics.recall    * 100).toFixed(1) + '%'} />
          </div>

          {result.cv_results && (
            <Card className={styles.cvCard}>
              <p className={styles.cardTitle}>5-Fold Cross-Validation Results</p>
              <div className={styles.cvRows}>
                {[
                  ['ROC-AUC',  result.cv_results.cv_roc_auc],
                  ['Accuracy', result.cv_results.cv_accuracy],
                  ['F1 Score', result.cv_results.cv_f1],
                ].map(([k, v]) => (
                  <div key={k} className={styles.cvRow}>
                    <span className={styles.cvKey}>{k}</span>
                    <span className={styles.cvVal}>{v}</span>
                  </div>
                ))}
              </div>
            </Card>
          )}

          <button className={styles.nextBtn} onClick={() => navigate('/evaluate')}>
            View Full Evaluation →
          </button>
        </div>
      )}
    </div>
  )
}
