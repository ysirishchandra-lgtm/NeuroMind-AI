function pct(val) {
  return val !== undefined && val !== null ? `${(Number(val) * 100).toFixed(1)}%` : '—';
}

export function ModelLabPanel({
  modelAState,
  modelBState,
  onTrainA,
  onTrainB,
  onLoadEvalA,
  onLoadEvalB,
  onNavigate,
}) {
  const models = [
    {
      key: 'model-a',
      badge: 'Model A · Classical / Kernel',
      title: 'MiniRocket + Ridge Classifier',
      desc: 'Deterministic 10,000-kernel multivariate time-series transform (sktime) paired with L2-regularized Ridge classification tuned on validation F1.',
      state: modelAState,
      onTrain: onTrainA,
      onLoadEval: onLoadEvalA,
      specs: [
        ['Kernel Transform', 'MiniRocketMultivariate (10,000 kernels)'],
        ['Extracted Features', modelAState.evaluation?.config?.num_extracted_features ?? '9,996'],
        ['Validation Tuning', 'Ridge alpha grid [0.01 .. 1000]'],
      ],
    },
    {
      key: 'model-b',
      badge: 'Model B · Deep Learning (CPU)',
      title: '1D-CNN + LSTM Network',
      desc: 'PyTorch spatio-temporal convolutional encoder followed by a compact single-layer LSTM with AdamW, mini-batching (8), and validation early stopping.',
      state: modelBState,
      onTrain: onTrainB,
      onLoadEval: onLoadEvalB,
      specs: [
        ['Architecture', 'Conv1d(32→48) + LSTM(32) + Linear(4)'],
        ['Trainable Params', modelBState.evaluation?.runtime?.trainable_parameters ?? '32,804'],
        ['Validation Tuning', 'LR & Dropout grid + Early Stopping'],
      ],
    },
  ];

  return (
    <section className="section-stack">
      <div className="card">
        <div className="panel-header">
          <div>
            <h2 className="section-title">AI Model Laboratory</h2>
            <p className="panel-subtitle">
              Train or inspect each independent model on the exact same preprocessed
              PhysioNet Subject 1 splits (62 train / 14 val / 14 test). Training is
              always explicitly user-triggered.
            </p>
          </div>
          <button
            type="button"
            className="secondary-btn"
            onClick={() => onNavigate('comparison')}
          >
            View Performance Comparison
          </button>
        </div>
      </div>

      <div className="split-two-col">
        {models.map((item) => {
          const ev = item.state.evaluation;
          const tm = ev?.test_metrics;
          return (
            <article className="card lab-card" key={item.key}>
              <div className="lab-card-top">
                <span className={`lab-badge ${item.key}`}>{item.badge}</span>
                <span className={`stage-badge ${ev ? 'status-ready' : 'status-available'}`}>
                  {ev ? 'Trained' : 'Ready'}
                </span>
              </div>

              <h3 className="lab-title">{item.title}</h3>
              <p className="card-detail">{item.desc}</p>

              <div className="lab-specs">
                {item.specs.map(([k, v]) => (
                  <div className="lab-spec-row" key={k}>
                    <span>{k}</span>
                    <strong className="mono">{v}</strong>
                  </div>
                ))}
              </div>

              {item.state.error && (
                <div className="error-banner" role="alert">
                  {item.title} error: {item.state.error}
                </div>
              )}

              <div className="lab-metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Test Acc.</span>
                  <span className="metric-value mono">
                    {tm ? pct(tm.accuracy) : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Macro F1</span>
                  <span className="metric-value mono">
                    {tm ? pct(tm.f1_score) : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Train Time</span>
                  <span className="metric-value mono">
                    {ev ? `${ev.training_time_seconds.toFixed(2)}s` : '—'}
                  </span>
                </div>
              </div>

              <div className="lab-actions">
                <button
                  type="button"
                  className="primary-btn"
                  onClick={item.onTrain}
                  disabled={item.state.training || item.state.loadingEval}
                >
                  {item.state.training ? 'Training on CPU...' : `Train ${item.key === 'model-a' ? 'Model A' : 'Model B'}`}
                </button>
                <button
                  type="button"
                  className="refresh-btn"
                  onClick={item.onLoadEval}
                  disabled={item.state.loadingEval || item.state.training}
                >
                  {item.state.loadingEval ? 'Loading...' : 'Load Saved Eval'}
                </button>
                <button
                  type="button"
                  className="ghost-link-btn"
                  onClick={() => onNavigate(item.key)}
                >
                  Open Workspace →
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
