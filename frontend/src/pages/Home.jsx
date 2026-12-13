import { useNavigate } from 'react-router-dom'
import MetricTile from '../components/MetricTile'
import styles from './Home.module.css'

const STEPS = [
  { step: 'Step 01', title: 'Load Data',     desc: 'Use the Telco demo dataset or upload your own CSV.',          to: '/data',     icon: '◧' },
  { step: 'Step 02', title: 'Train Model',   desc: 'XGBoost with SMOTE balancing and pre-tuned hyperparameters.', to: '/train',    icon: '◈' },
  { step: 'Step 03', title: 'Evaluate',      desc: 'ROC-AUC, confusion matrix, feature importance via SHAP.',     to: '/evaluate', icon: '◉' },
  { step: 'Step 04', title: 'Predict',       desc: 'Score one customer or an entire CSV batch.',                  to: '/predict',  icon: '◎' },
]

const FEATURES = [
  'Automated data profiling and EDA',
  'SMOTE oversampling for class imbalance',
  'XGBoost with optimised hyperparameters',
  'ROC, Precision-Recall, and Confusion Matrix',
  'Per-customer SHAP waterfall explanations',
  'Batch prediction with CSV export',
  'REST API — integrate into any system',
  'Dark, modern UI built for real use',
]

export default function Home() {
  const navigate = useNavigate()
  return (
    <div className={styles.page}>

      <section className={styles.hero}>
        <div className={styles.eyebrow}>
          <span className={styles.eyebrowDot} />
          ML Platform · v1.0
        </div>
        <h1 className={styles.heroTitle}>
          Predict customer churn<br />
          <span>before it happens.</span>
        </h1>
        <p className={styles.heroSub}>
          A production-grade machine learning platform for identifying at-risk customers,
          powered by XGBoost and SHAP explainability.
        </p>
        <button className={styles.heroCta} onClick={() => navigate('/data')}>
          Start with your data →
        </button>
      </section>

      <div className={styles.tiles}>
        <MetricTile label="Algorithm"      value="XGBoost" />
        <MetricTile label="Explainability" value="SHAP" />
        <MetricTile label="API"            value="FastAPI" />
        <MetricTile label="Frontend"       value="React" />
      </div>

      <div className={styles.sectionHeader}>
        <h2 className={styles.sectionTitle}>How it works</h2>
        <p className={styles.sectionSub}>Four steps from raw data to predictions.</p>
      </div>
      <div className={styles.steps}>
        {STEPS.map(({ step, title, desc, to, icon }) => (
          <button key={step} className={styles.stepCard} onClick={() => navigate(to)}>
            <span className={styles.stepNum}>{step}</span>
            <span className={styles.stepIcon}>{icon}</span>
            <h3 className={styles.stepTitle}>{title}</h3>
            <p className={styles.stepDesc}>{desc}</p>
          </button>
        ))}
      </div>

      <div className={styles.sectionHeader}>
        <h2 className={styles.sectionTitle}>What's included</h2>
      </div>
      <div className={styles.featureGrid}>
        {FEATURES.map(f => (
          <div key={f} className={styles.featureItem}>
            <span className={styles.featureCheck}>✓</span>
            {f}
          </div>
        ))}
      </div>

    </div>
  )
}
