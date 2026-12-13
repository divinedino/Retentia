import styles from './Spinner.module.css'

export default function Spinner({ label = 'Loading…' }) {
  return (
    <div className={styles.wrap}>
      <div className={styles.ring} />
      <p className={styles.label}>{label}</p>
    </div>
  )
}
