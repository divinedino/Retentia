export default function GaugeChart({ prob }) {
  const pct = Math.round(prob * 100)
  // Arc: center (110, 110), radius 82, 180° sweep left→right
  const toXY = (deg) => {
    const rad = ((deg - 180) * Math.PI) / 180
    return [110 + 82 * Math.cos(rad), 110 + 82 * Math.sin(rad)]
  }
  const angle = (pct / 100) * 180
  const end   = toXY(angle)
  const large = angle > 90 ? 1 : 0

  const color  = pct >= 75 ? '#F43F5E' : pct >= 45 ? '#F59E0B' : '#10B981'
  const glow   = pct >= 75 ? 'rgba(244,63,94,0.3)' : pct >= 45 ? 'rgba(245,158,11,0.3)' : 'rgba(16,185,129,0.3)'
  const label  = pct >= 75 ? 'High Risk' : pct >= 45 ? 'Medium Risk' : 'Low Risk'

  return (
    <svg viewBox="0 0 220 130" style={{ width: '100%', maxWidth: 260 }}>
      <defs>
        <filter id="glow">
          <feGaussianBlur stdDeviation="3" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>

      {/* Track */}
      <path
        d="M 28 110 A 82 82 0 0 1 192 110"
        fill="none" stroke="#1E2535" strokeWidth="12" strokeLinecap="round"
      />

      {/* Fill */}
      {angle > 0 && (
        <path
          d={`M 28 110 A 82 82 0 ${large} 1 ${end[0]} ${end[1]}`}
          fill="none" stroke={color} strokeWidth="12" strokeLinecap="round"
          filter="url(#glow)"
        />
      )}

      {/* Needle dot */}
      {angle > 0 && (
        <circle cx={end[0]} cy={end[1]} r="5" fill={color} filter="url(#glow)" />
      )}

      {/* Center text */}
      <text x="110" y="92" textAnchor="middle" fontSize="28" fontWeight="800"
        fill={color} fontFamily="Inter, sans-serif" letterSpacing="-1">
        {pct}%
      </text>
      <text x="110" y="110" textAnchor="middle" fontSize="10" fontWeight="600"
        fill={color} fontFamily="Inter, sans-serif" letterSpacing="0.05em"
        textTransform="uppercase">
        {label}
      </text>

      {/* Tick labels */}
      <text x="24"  y="126" textAnchor="middle" fontSize="9" fill="#334155" fontFamily="Inter, sans-serif">0</text>
      <text x="110" y="20"  textAnchor="middle" fontSize="9" fill="#334155" fontFamily="Inter, sans-serif">50</text>
      <text x="196" y="126" textAnchor="middle" fontSize="9" fill="#334155" fontFamily="Inter, sans-serif">100</text>
    </svg>
  )
}
