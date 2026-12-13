import { useEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import styles from './ReachOutModal.module.css'

// Draft a contextual email body based on the customer's top churn reason
function draftEmail(customer, reason, probability, contributions) {
  const pct = Math.round(probability * 100)
  const topDrivers = contributions
    .filter(c => c.pushes === 'churn')
    .slice(0, 3)
    .map(c => `• ${c.label}`)
    .join('\n')

  return `Subject: We'd love to hear from you, ${customer}

Hi ${customer},

I wanted to reach out personally because we value your relationship with us and want to make sure you're getting the most out of our service.

We noticed a few signals that suggest you might not be fully satisfied — particularly around: ${reason.toLowerCase()}.

I'd love to schedule a quick 15-minute call to understand how we can better serve you, address any issues, and explore options that might be a better fit for your needs.

Would any of the following times work for you?
  • Tuesday at 10am
  • Wednesday at 2pm
  • Thursday at 11am

Just reply to this email and we'll get it set up.

Looking forward to speaking with you.

Best regards,
[Your name]
Customer Success Team`
}

function riskColor(prob) {
  const pct = Math.round(prob * 100)
  return pct >= 75 ? '#F97316' : pct >= 45 ? '#FBBF24' : '#2DD4BF'
}

export default function ReachOutModal({ customer, onClose }) {
  const overlayRef = useRef()
  const { customer_id, probability, reason, monthly_value, plan, contributions = [] } = customer

  const color   = riskColor(probability)
  const pct     = Math.round(probability * 100)
  const email = draftEmail(customer_id, reason, probability, contributions)
  const gmailHref = `https://mail.google.com/mail/?view=cm&fs=1&su=${encodeURIComponent(`Following up — ${customer_id}`)}&body=${encodeURIComponent(email)}`

  // Close on overlay click or Escape
  useEffect(() => {
    function onKey(e) { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
    }
  }, [onClose])

  function handleOverlay(e) {
    if (e.target === overlayRef.current) onClose()
  }

  return createPortal(
    <div className={styles.overlay} ref={overlayRef} onClick={handleOverlay} role="dialog" aria-modal="true">
      <div className={styles.modal}>

        {/* Header */}
        <div className={styles.header}>
          <div className={styles.headerLeft}>
            <div className={styles.avatar}>{customer_id.slice(0, 2).toUpperCase()}</div>
            <div>
              <h2 className={styles.customerName}>{customer_id}</h2>
              <div className={styles.meta}>
                {plan && <span className={styles.badge}>{plan}</span>}
                {monthly_value && <span className={styles.metaVal}>{monthly_value}/mo</span>}
              </div>
            </div>
          </div>
          <button className={styles.closeBtn} onClick={onClose}>✕</button>
        </div>

        {/* Risk summary */}
        <div className={styles.riskRow}>
          <div className={styles.riskBlock} style={{ borderColor: color + '40', background: color + '0D' }}>
            <span className={styles.riskLabel} style={{ color }}>Churn probability</span>
            <span className={styles.riskValue} style={{ color }}>{pct}%</span>
          </div>
          <div className={styles.riskBlock} style={{ borderColor: 'var(--border)' }}>
            <span className={styles.riskLabel}>Top reason</span>
            <span className={styles.riskReason}>{reason}</span>
          </div>
        </div>

        {/* SHAP breakdown */}
        <div className={styles.section}>
          <p className={styles.sectionTitle}>Why this customer is at risk</p>
          <div className={styles.shapList}>
            {contributions.map((c, i) => {
              const barColor = c.pushes === 'churn' ? '#F97316' : '#2DD4BF'
              const maxVal   = Math.max(...contributions.map(x => Math.abs(x.shap_value)))
              const barWidth = Math.round((Math.abs(c.shap_value) / maxVal) * 100)
              return (
                <div key={i} className={styles.shapRow}>
                  <div className={styles.shapLeft}>
                    <span className={styles.shapLabel}>{c.label}</span>
                    <span className={styles.shapDir} style={{ color: barColor }}>
                      {c.pushes === 'churn' ? '↑ increases risk' : '↓ reduces risk'}
                    </span>
                  </div>
                  <div className={styles.shapBarWrap}>
                    <div
                      className={styles.shapBar}
                      style={{ width: `${barWidth}%`, background: barColor, boxShadow: `0 0 6px ${barColor}66` }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {/* Draft email */}
        <div className={styles.section}>
          <p className={styles.sectionTitle}>Suggested outreach</p>
          <textarea
            className={styles.emailDraft}
            defaultValue={email}
            rows={14}
            spellCheck={false}
          />
        </div>

        {/* Actions */}
        <div className={styles.actions}>
          <a href={gmailHref} target="_blank" rel="noopener noreferrer" className={styles.mailBtn}>
            Open in Gmail
          </a>
          <button
            className={styles.copyBtn}
            onClick={() => navigator.clipboard.writeText(email)}
          >
            Copy to clipboard
          </button>
          <button className={styles.dismissBtn} onClick={onClose}>
            Dismiss
          </button>
        </div>

      </div>
    </div>,
    document.body,
  )
}
