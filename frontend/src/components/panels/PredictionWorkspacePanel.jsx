import { useState } from 'react';
import { PlotlyChart } from '../PlotlyChart';

function PredictionResultCard({ title, accentClass, result }) {
  const pred = result?.predictions?.[0];
  if (!pred) {
    return null;
  }

  const isMatch = pred.true_label && pred.predicted_label === pred.true_label;

  return (
    <div className={`subcard prediction-card ${accentClass}`}>
      <div className="lab-card-top">
        <h3 className="subcard-title">{title}</h3>
        {pred.true_label && (
          <span className={isMatch ? 'badge-match' : 'badge-mismatch'}>
            {isMatch ? 'Correct Match' : 'Mismatch'}
          </span>
        )}
      </div>

      <div className="prediction-box">
        <div className="prediction-row">
          <span>Predicted Class:</span>
          <strong>{pred.predicted_label}</strong>
        </div>
        {pred.true_label && (
          <div className="prediction-row">
            <span>Ground Truth:</span>
            <strong>{pred.true_label}</strong>
          </div>
        )}
        <div className="prediction-row">
          <span>Epoch Index:</span>
          <span className="mono">#{pred.sample_index}</span>
        </div>
        <div className="prediction-row">
          <span>Inference Latency:</span>
          <span className="mono">
            {(result.inference_time_seconds * 1000).toFixed(2)} ms
          </span>
        </div>

        <div className="confidence-list">
          {Object.entries(pred.confidence_scores).map(([clsName, score]) => (
            <div className="confidence-item" key={clsName}>
              <div className="confidence-label-row">
                <span>{clsName}</span>
                <span className="mono">{(Number(score) * 100).toFixed(1)}%</span>
              </div>
              <div className="confidence-bar-bg">
                <div
                  className="confidence-bar-fill"
                  style={{ width: `${Math.min(100, Number(score) * 100)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export function PredictionWorkspacePanel({
  modelAState,
  modelBState,
  onPredictA,
  onPredictB,
  onNavigate,
}) {
  const [sampleIndex, setSampleIndex] = useState(0);

  const maxIndex = Math.max(
    0,
    (modelAState.evaluation?.dataset_splits?.test_samples ??
      modelBState.evaluation?.dataset_splits?.test_samples ??
      14) - 1
  );

  const boundedIndex = Math.min(Math.max(0, Number(sampleIndex) || 0), maxIndex);

  const handlePredictBoth = async (e) => {
    e.preventDefault();
    const payload = { use_test_sample_index: boundedIndex, subject: 1 };
    await Promise.all([onPredictA(payload), onPredictB(payload)]);
  };

  const predA = modelAState.predictionResult?.predictions?.[0];
  const predB = modelBState.predictionResult?.predictions?.[0];
  const classes = predA
    ? Object.keys(predA.confidence_scores)
    : predB
      ? Object.keys(predB.confidence_scores)
      : [];

  return (
    <section className="card panel-section">
      <div className="panel-header">
        <div>
          <h2 className="section-title">EEG Prediction Workspace</h2>
          <p className="panel-subtitle">
            Run live CPU inference on held-out Subject 1 test epochs using Model A,
            Model B, or both models side-by-side
          </p>
        </div>
        <button
          type="button"
          className="secondary-btn"
          onClick={() => onNavigate('lab')}
        >
          Back to Model Lab
        </button>
      </div>

      <form className="prediction-toolbar" onSubmit={handlePredictBoth}>
        <label className="input-label">
          Held-Out Test Epoch Index (0–{maxIndex}):
          <input
            type="number"
            min={0}
            max={maxIndex}
            value={sampleIndex}
            onChange={(e) => setSampleIndex(e.target.value)}
            className="number-input"
          />
        </label>

        <div className="panel-actions">
          <button
            type="button"
            className="secondary-btn"
            disabled={modelAState.predicting}
            onClick={() =>
              onPredictA({ use_test_sample_index: boundedIndex, subject: 1 })
            }
          >
            {modelAState.predicting ? 'Predicting A...' : 'Run Model A'}
          </button>
          <button
            type="button"
            className="secondary-btn"
            disabled={modelBState.predicting}
            onClick={() =>
              onPredictB({ use_test_sample_index: boundedIndex, subject: 1 })
            }
          >
            {modelBState.predicting ? 'Predicting B...' : 'Run Model B'}
          </button>
          <button
            type="submit"
            className="primary-btn"
            disabled={modelAState.predicting || modelBState.predicting}
          >
            {modelAState.predicting || modelBState.predicting
              ? 'Running Inference...'
              : 'Predict with Both Models'}
          </button>
        </div>
      </form>

      {modelAState.error && (
        <div className="error-banner" role="alert">
          Model A prediction error: {modelAState.error}
        </div>
      )}
      {modelBState.error && (
        <div className="error-banner" role="alert">
          Model B prediction error: {modelBState.error}
        </div>
      )}

      {!predA && !predB && (
        <div className="empty-state">
          <p className="empty-state-title">Ready for Held-Out EEG Inference</p>
          <p className="card-detail">
            Choose a held-out test epoch index above and trigger inference to compare
            predicted motor imagery classes, ground-truth alignment, and class
            probability distributions.
          </p>
        </div>
      )}

      {(predA || predB) && (
        <div className="panel-body">
          <div className="split-two-col">
            <PredictionResultCard
              title="Model A · MiniRocket + Ridge"
              accentClass="accent-cyan"
              result={modelAState.predictionResult}
            />
            <PredictionResultCard
              title="Model B · CNN-LSTM"
              accentClass="accent-violet"
              result={modelBState.predictionResult}
            />
          </div>

          {classes.length > 0 && (
            <div className="chart-container">
              <PlotlyChart
                data={[
                  ...(predA
                    ? [
                        {
                          type: 'bar',
                          name: 'Model A (MiniRocket + Ridge)',
                          x: classes,
                          y: classes.map((c) =>
                            Number(((predA.confidence_scores[c] ?? 0) * 100).toFixed(1))
                          ),
                          marker: { color: '#22d3ee' },
                        },
                      ]
                    : []),
                  ...(predB
                    ? [
                        {
                          type: 'bar',
                          name: 'Model B (CNN-LSTM)',
                          x: classes,
                          y: classes.map((c) =>
                            Number(((predB.confidence_scores[c] ?? 0) * 100).toFixed(1))
                          ),
                          marker: { color: '#a78bfa' },
                        },
                      ]
                    : []),
                ]}
                layout={{
                  barmode: 'group',
                  title: {
                    text: `Epoch #${boundedIndex} Class Confidence Distribution (%)`,
                    font: { size: 13, color: '#f1f5f9' },
                  },
                  yaxis: { title: 'Probability (%)', range: [0, 105] },
                  legend: { orientation: 'h', y: -0.22 },
                  margin: { t: 45, r: 20, b: 78, l: 55 },
                  height: 310,
                }}
              />
            </div>
          )}
        </div>
      )}
    </section>
  );
}
