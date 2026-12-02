export function Header({ onRefresh, isLoading }) {
  return (
    <header className="header">
      <div>
        <span className="brand-badge">Motor Imagery EEG Workspace</span>
        <h1>NeuroMind AI</h1>
        <p className="header-subtitle">
          Motor Imagery EEG Signal Classification Using MiniRocket and CNN-LSTM
        </p>
      </div>
      <button
        type="button"
        className="refresh-btn"
        onClick={onRefresh}
        disabled={isLoading}
      >
        {isLoading ? 'Checking API...' : 'Refresh Status'}
      </button>
    </header>
  );
}
