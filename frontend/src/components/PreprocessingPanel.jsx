export function PreprocessingPanel({
  config,
  result,
  loadingConfig,
  running,
  error,
  onRunPreprocessing,
}) {
  const splits = result?.splits;
  const splitRows = splits
    ? [
        { key: 'train', label: 'Train (70%)', data: splits.train },
        { key: 'validation', label: 'Validation (15%)', data: splits.validation },
        { key: 'test', label: 'Test (15%)', data: splits.test },
      ]
    : [];

  const pipelineSteps = [
    {
      step: '01',
      title: 'Tensor & NaN Validation',
      desc: 'Verify (samples, 64, 641) shape and sanitize non-finite traces.',
    },
    {
      step: '02',
      title: '8–30 Hz Butterworth Filter',
      desc: 'Zero-phase 4th-order bandpass isolating mu & beta motor rhythms.',
    },
    {
      step: '03',
      title: 'Stratified 70/15/15 Split',
      desc: 'Reproducible seed-42 split executed before normalization.',
    },
    {
      step: '04',
      title: 'Train-Only Z-Score Scaler',
      desc: 'Fit per-channel mean/std exclusively on X_train to prevent leakage.',
    },
  ];

  return (
    <section className="card panel-section">
      <div className="panel-header">
        <div>
          <h2 className="section-title">EEG Signal Preprocessing &amp; Leakage-Free Splits</h2>
          <p className="panel-subtitle">
            Shared signal preparation pipeline guaranteeing identical inputs for Model A and Model B
          </p>
        </div>
        <button
          type="button"
          className="primary-btn"
          onClick={onRunPreprocessing}
          disabled={running}
        >
          {running ? 'Running Preprocessing...' : 'Run Preprocessing'}
        </button>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          Preprocessing error: {error}
        </div>
      )}

      <div className="pipeline-flow-grid">
        {pipelineSteps.map((item) => (
          <div className="flow-step-card" key={item.step}>
            <span className="flow-step-num">{item.step}</span>
            <div className="flow-step-title">{item.title}</div>
            <p className="flow-step-desc">{item.desc}</p>
          </div>
        ))}
      </div>

      {loadingConfig && !config && (
        <p className="card-detail">Loading preprocessing configuration...</p>
      )}

      {config && (
        <div className="metrics-grid">
          <div className="metric-box">
            <span className="metric-label">Bandpass Filter</span>
            <span className="metric-value mono">
              {config.low_freq_hz}–{config.high_freq_hz} Hz
            </span>
          </div>
          <div className="metric-box">
            <span className="metric-label">Filter Order</span>
            <span className="metric-value mono">Butterworth {config.filter_order}th</span>
          </div>
          <div className="metric-box">
            <span className="metric-label">Normalization Scope</span>
            <span className="metric-value">Train-only Z-score</span>
          </div>
          <div className="metric-box">
            <span className="metric-label">Split Ratios / Seed</span>
            <span className="metric-value mono">
              {Math.round(config.train_ratio * 100)}/
              {Math.round(config.val_ratio * 100)}/
              {Math.round(config.test_ratio * 100)} (seed {config.random_seed})
            </span>
          </div>
        </div>
      )}

      {running && (
        <div className="skeleton-grid" aria-busy="true" aria-label="Running preprocessing">
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
        </div>
      )}

      {result && !running && (
        <div className="panel-body">
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Split</th>
                  <th>Samples</th>
                  <th>Tensor Shape</th>
                  <th>Left fist</th>
                  <th>Right fist</th>
                  <th>Both fists</th>
                  <th>Both feet</th>
                </tr>
              </thead>
              <tbody>
                {splitRows.map((row) => (
                  <tr key={row.key}>
                    <td>{row.label}</td>
                    <td className="mono">{row.data.num_samples}</td>
                    <td className="mono">[{row.data.dimensions.join(', ')}]</td>
                    <td className="mono">{row.data.class_counts['Left fist'] ?? 0}</td>
                    <td className="mono">{row.data.class_counts['Right fist'] ?? 0}</td>
                    <td className="mono">{row.data.class_counts['Both fists'] ?? 0}</td>
                    <td className="mono">{row.data.class_counts['Both feet'] ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="split-two-col">
            <div className="subcard">
              <h3 className="subcard-title">Model A Tensor Compatibility</h3>
              <p className="card-detail">{result.model_compatibility?.minirocket_ridge}</p>
            </div>
            <div className="subcard">
              <h3 className="subcard-title">Model B Tensor Compatibility</h3>
              <p className="card-detail">{result.model_compatibility?.cnn_lstm}</p>
            </div>
          </div>

          {splits?.single_subject_limitation && (
            <div className="info-note">{splits.single_subject_limitation}</div>
          )}
        </div>
      )}
    </section>
  );
}
