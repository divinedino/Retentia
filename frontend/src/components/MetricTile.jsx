import styles from './MetricTile.module.css'

export default function MetricTile({ label, value, sub, accent }) {
  return (
    <div className={styles.tile}>
      <p className={styles.label}>{label}</p>
      <p className={styles.value} style={accent ? { color: accent } : {}}>{value}</p>
      {sub && <p className={styles.sub}>{sub}</p>}
    </div>
  )
}
