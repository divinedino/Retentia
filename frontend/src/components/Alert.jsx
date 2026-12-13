import styles from './Alert.module.css'

const MAP = {
  info:    styles.info,
  success: styles.success,
  warning: styles.warning,
  error:   styles.error,
}

const ICONS = { info: 'ℹ', success: '✓', warning: '⚠', error: '✕' }

export default function Alert({ type = 'info', children }) {
  return (
    <div className={`${styles.alert} ${MAP[type]}`}>
      <span className={styles.icon}>{ICONS[type]}</span>
      <span>{children}</span>
    </div>
  )
}
