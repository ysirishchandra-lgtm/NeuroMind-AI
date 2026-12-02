import { useState } from 'react';
import { PlotlyChart } from './PlotlyChart';
import { buildConfusionMatrixChart } from './confusionMatrixUtils';

function formatPercent(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function buildDiagnosticsChart(evaluation) {
  // Model A: Ridge alpha validation search curve
  if (evaluation?.config?.selected_alpha !== undefined && evaluation?.validation_search?.length > 0) {
    const alphas = evaluation.validation_search.map((row) => String(row.alpha));
    const accs = evaluation.validation_search.map((row) => Number((row.accuracy * 100).toFixed(2)));
    const f1s = evaluation.validation_search.map((row) => Number((row.f1_score * 100).toFixed(2)));
    return {
      data: [
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Validation Accuracy (%)',
          x: alphas,
          y: accs,
          line: { color: '#22d3ee', width: 2.5 },
          marker: { size: 7 },
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Validation Macro F1 (%)',
          x: alphas,
          y: f1s,
          line: { color: '#a78bfa', width: 2.5 },
          marker: { size: 7 },
        },
      ],
      layout: {
        title: {
          text: 'Ridge Regularization (Alpha) Validation Tuning',
          font: { size: 13, color: '#f1f5f9' },
        },
        xaxis: { title: 'Ridge Alpha (log grid)' },
        yaxis: { title: 'Score (%)', range: [0, 105] },
        legend: { orientation: 'h', y: -0.22 },
        margin: { t: 45, r: 20, b: 75, l: 55 },
        height: 315,
      },
    };
  }

  // Model B: Training & validation loss + accuracy across epochs
  if (evaluation?.best_epoch_history?.length > 0) {
    const epochs = evaluation.best_epoch_history.map((e) => e.epoch);
    const trainLoss = evaluation.best_epoch_history.map((e) => Number(e.train_loss.toFixed(4)));
    const valLoss = evaluation.best_epoch_history.map((e) => Number(e.val_loss.toFixed(4)));
    const valAcc = evaluation.best_epoch_history.map((e) => Number(e.val_accuracy.toFixed(4)));

    return {
      data: [
        {
          type: 'scatter',
          mode: 'lines',
          name: 'Train Loss',
          x: epochs,
          y: trainLoss,
          line: { color: '#22d3ee', width: 2.2 },
        },
        {
          type: 'scatter',
          mode: 'lines',
          name: 'Validation Loss',
          x: epochs,
          y: valLoss,
          line: { color: '#a78bfa', width: 2.2 },
        },
        {
          type: 'scatter',
          mode: 'lines',
          name: 'Validation Accuracy',
          x: epochs,
          y: valAcc,
          line: { color: '#34d399', width: 2, dash: 'dot' },
        },
      ],
      layout: {
        title: {
          text: `CNN-LSTM Training Curve (Best Checkpoint: Epoch ${evaluation.config.best_epoch})`,
          font: { size: 13, color: '#f1f5f9' },
        },
        xaxis: { title: 'Epoch' },
        yaxis: { title: 'Loss / Accuracy' },
        legend: { orientation: 'h', y: -0.22 },
        margin: { t: 45, r: 20, b: 75, l: 55 },
        height: 315,
      },
    };
  }

  return null;
}

export function ModelWorkspacePanel({
  modelLabel,
  architectureSummary,
  evaluation,
  loadingEval,
  training,
  predicting,
  error,
  predictionResult,
  onTrain,
  onRefreshEvaluate,
  onPredict,
}) {
  const [sampleIndex, setSampleIndex] = useState(0);

  const testMetrics = evaluation?.test_metrics;
  const valMetrics = evaluation?.validation_metrics;
  const maxTestIndex = Math.max(
    0,
    (evaluation?.dataset_splits?.test_samples ?? 14) - 1
  );

  const handlePredictSubmit = (e) => {
    e.preventDefault();
    const bounded = Math.min(Math.max(0, Number(sampleIndex) || 0), maxTestIndex);
    onPredict({ use_test_sample_index: bounded, subject: 1 });
  };

  const firstPrediction = predictionResult?.predictions?.[0];
  const cmChart = testMetrics
    ? buildConfusionMatrixChart(
        testMetrics.confusion_matrix,
        testMetrics.class_names,
        `${modelLabel} — Held-out Test Confusion Matrix`
      )
    : null;
  const diagnosticsChart = evaluation ? buildDiagnosticsChart(evaluation) : null;

  return (
    <section className="card panel-section">
      <div className="panel-header">
        <div>
          <h2 className="section-title">{modelLabel}</h2>
          <p className="panel-subtitle">{architectureSummary}</p>
        </div>
        <div className="panel-actions">
          <button
            type="button"
            className="refresh-btn"
            onClick={onRefreshEvaluate}
            disabled={loadingEval || training}
          >
            {loadingEval ? 'Loading...' : 'Load Evaluation'}
          </button>
          <button
            type="button"
            className="primary-btn"
            onClick={onTrain}
            disabled={training || loadingEval}
          >
            {training ? 'Training on CPU...' : 'Train Model'}
          </button>
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          {modelLabel} error: {error}
        </div>
      )}

      {(loadingEval || training) && (
        <div className="skeleton-grid" aria-busy="true" aria-label={`Loading ${modelLabel}`}>
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
        </div>
      )}

      {!evaluation && !loadingEval && !training && (
        <div className="empty-state">
          <p className="empty-state-title">No Saved Evaluation Loaded</p>
          <p className="card-detail">
            Click &ldquo;Load Evaluation&rdquo; to read persisted checkpoint metrics
            or &ldquo;Train Model&rdquo; to train on Subject 1 training splits.
          </p>
        </div>
      )}

      {evaluation && testMetrics && !training && (
        <div className="panel-body">
          <div className="metrics-grid">
            <div className="metric-box highlight">
              <span className="metric-label">Test Accuracy</span>
              <span className="metric-value mono">
                {formatPercent(testMetrics.accuracy)}
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Macro Precision</span>
              <span className="metric-value mono">
                {formatPercent(testMetrics.precision)}
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Macro Recall</span>
              <span className="metric-value mono">
                {formatPercent(testMetrics.recall)}
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Macro F1-score</span>
              <span className="metric-value mono">
                {formatPercent(testMetrics.f1_score)}
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Weighted F1</span>
              <span className="metric-value mono">
                {formatPercent(testMetrics.f1_score_weighted)}
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Training Time</span>
              <span className="metric-value mono">
                {evaluation.training_time_seconds.toFixed(3)} s
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Test Inference</span>
              <span className="metric-value mono">
                {(testMetrics.inference_time_seconds * 1000).toFixed(1)} ms
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Validation Accuracy</span>
              <span className="metric-value mono">
                {valMetrics ? formatPercent(valMetrics.accuracy) : '—'}
              </span>
            </div>
          </div>

          <div className="split-two-col">
            <div className="chart-container">
              {cmChart && (
                <PlotlyChart data={cmChart.data} layout={cmChart.layout} />
              )}
            </div>

            {diagnosticsChart ? (
              <div className="chart-container">
                <PlotlyChart
                  data={diagnosticsChart.data}
                  layout={diagnosticsChart.layout}
                />
              </div>
            ) : (
              <div className="subcard">
                <h3 className="subcard-title">Model Configuration</h3>
                <p className="card-detail">
                  Run training to inspect validation tuning curves across epochs or
                  hyperparameters.
                </p>
              </div>
            )}
          </div>

          <div className="subcard">
            <div className="subcard-header">
              <div>
                <h3 className="subcard-title">Held-out EEG Epoch Prediction</h3>
                <p className="card-detail">
                  Run real inference on Subject 1 held-out test epochs (indices 0–
                  {maxTestIndex}).
                </p>
              </div>
              <div className="config-meta-inline mono">
                {evaluation.config.selected_alpha !== undefined && (
                  <span>
                    Alpha: <strong>{evaluation.config.selected_alpha}</strong> ·
                    Features:{' '}
                    <strong>{evaluation.config.num_extracted_features}</strong>
                  </span>
                )}
                {evaluation.config.selected_learning_rate !== undefined && (
                  <span>
                    LR: <strong>{evaluation.config.selected_learning_rate}</strong>{' '}
                    · Dropout:{' '}
                    <strong>{evaluation.config.selected_dropout}</strong> · Best
                    Epoch: <strong>{evaluation.config.best_epoch}</strong>
                    {evaluation.runtime?.trainable_parameters
                      ? ` · Params: ${evaluation.runtime.trainable_parameters}`
                      : ''}
                  </span>
                )}
              </div>
            </div>

            <form className="predict-form" onSubmit={handlePredictSubmit}>
              <label className="input-label">
                Test Epoch Index:
                <input
                  type="number"
                  min={0}
                  max={maxTestIndex}
                  value={sampleIndex}
                  onChange={(e) => setSampleIndex(e.target.value)}
                  className="number-input"
                />
              </label>
              <button
                type="submit"
                className="primary-btn"
                disabled={predicting || training}
              >
                {predicting ? 'Predicting...' : 'Predict Epoch'}
              </button>
            </form>

            {firstPrediction && (
              <div className="prediction-box">
                <div className="prediction-row">
                  <span>Predicted Label:</span>
                  <strong>{firstPrediction.predicted_label}</strong>
                </div>
                {firstPrediction.true_label && (
                  <div className="prediction-row">
                    <span>True Label:</span>
                    <strong>
                      {firstPrediction.true_label}{' '}
                      <span
                        className={
                          firstPrediction.predicted_label ===
                          firstPrediction.true_label
                            ? 'match-tag'
                            : 'mismatch-tag'
                        }
                      >
                        {firstPrediction.predicted_label ===
                        firstPrediction.true_label
                          ? 'Match'
                          : 'Mismatch'}
                      </span>
                    </strong>
                  </div>
                )}
                <div className="prediction-row">
                  <span>Inference Time:</span>
                  <span className="mono">
                    {(predictionResult.inference_time_seconds * 1000).toFixed(2)}{' '}
                    ms
                  </span>
                </div>

                <div className="confidence-list">
                  {Object.entries(firstPrediction.confidence_scores).map(
                    ([clsName, score]) => (
                      <div className="confidence-item" key={clsName}>
                        <div className="confidence-label-row">
                          <span>{clsName}</span>
                          <span className="mono">
                            {(Number(score) * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="confidence-bar-bg">
                          <div
                            className="confidence-bar-fill"
                            style={{
                              width: `${Math.min(100, Number(score) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    )
                  )}
                </div>
              </div>
            )}
          </div>

          {evaluation.limitations && (
            <div className="info-note">{evaluation.limitations}</div>
          )}
        </div>
      )}
    </section>
  );
}
