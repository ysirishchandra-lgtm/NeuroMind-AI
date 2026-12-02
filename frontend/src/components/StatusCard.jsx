export function StatusCard({ label, value, detail, pillStatus, pillText, accent = 'default' }) {
  return (
    <div className={`card status-card accent-${accent}`}>
      <div className="card-label">{label}</div>
      {pillText ? (
        <span className={`status-pill ${pillStatus}`}>
          <span className="status-dot" aria-hidden="true" />
          {pillText}
        </span>
      ) : (
        <div className="card-value">{value}</div>
      )}
      {detail && <p className="card-detail">{detail}</p>}
    </div>
  );
}
