const STAGE_TARGET_SECTION = {
  dataset_loading: 'dataset',
  preprocessing: 'preprocessing',
  minirocket: 'model-a',
  cnn_lstm: 'model-b',
  evaluation: 'comparison',
};

export function PipelineOverview({ stages, onNavigate }) {
  return (
    <section className="card">
      <div className="panel-header">
        <div>
          <h2 className="section-title">End-to-End ML Pipeline Status</h2>
          <p className="panel-subtitle">
            Live readiness reported directly from FastAPI backend artifacts
          </p>
        </div>
      </div>

      {stages.length === 0 ? (
        <p className="card-detail">
          Connect the FastAPI backend to inspect pipeline milestone status.
        </p>
      ) : (
        <div className="stages-list">
          {stages.map((stage, idx) => {
            const target = STAGE_TARGET_SECTION[stage.id];
            return (
              <div className="stage-item" key={stage.id}>
                <div className="stage-left">
                  <span className="stage-step-num">{String(idx + 1).padStart(2, '0')}</span>
                  <div>
                    <div className="stage-name">{stage.name}</div>
                    <p className="stage-desc">{stage.description}</p>
                  </div>
                </div>
                <div className="stage-right">
                  <span className={`stage-badge status-${stage.status}`}>{stage.status}</span>
                  {onNavigate && target && (
                    <button
                      type="button"
                      className="ghost-link-btn"
                      onClick={() => onNavigate(target)}
                    >
                      Open
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
