import { PlotlyChart } from './PlotlyChart';
import { buildConfusionMatrixChart } from './confusionMatrixUtils';

function pct(value) {
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatDiffPct(diff) {
  const pctVal = Number(diff) * 100;
  const sign = pctVal > 0 ? '+' : '';
  return `${sign}${pctVal.toFixed(2)}%`;
}

function formatDiffSec(diff) {
  const val = Number(diff);
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(4)} s`;
}

export function ComparisonPanel({ comparison, loading, error, onCompare }) {
  const ma = comparison?.models?.model_a;
  const mb = comparison?.models?.model_b;
  const diffs = comparison?.metric_differences;
  const winner = comparison?.overall_winner;

  const metricLabels = [
    'Test Accuracy',
    'Macro Precision',
    'Macro Recall',
    'Macro F1',
    'Weighted F1',
  ];

  const modelAValues = ma
    ? [
        ma.test_accuracy,
        ma.macro_precision,
        ma.macro_recall,
        ma.macro_f1_score,
        ma.weighted_f1_score,
      ].map((v) => Number((v * 100).toFixed(2)))
    : [];

  const modelBValues = mb
    ? [
        mb.test_accuracy,
        mb.macro_precision,
        mb.macro_recall,
        mb.macro_f1_score,
        mb.weighted_f1_score,
      ].map((v) => Number((v * 100).toFixed(2)))
    : [];

  const cmAChart = ma
    ? buildConfusionMatrixChart(
        ma.confusion_matrix,
        ma.class_names,
        'Model A Confusion Matrix (MiniRocket + Ridge)'
      )
    : null;

  const cmBChart = mb
    ? buildConfusionMatrixChart(
        mb.confusion_matrix,
        mb.class_names,
        'Model B Confusion Matrix (CNN-LSTM)'
      )
    : null;

  return (
    <section className="card panel-section">
      <div className="panel-header">
        <div>
          <h2 className="section-title">
            Model Performance Comparison &amp; Analysis
          </h2>
          <p className="panel-subtitle">
            Side-by-side held-out test metrics, timing comparison, and confusion
            matrices loaded directly from saved evaluation metadata
          </p>
        </div>
        <button
          type="button"
          className="primary-btn"
          onClick={onCompare}
          disabled={loading}
        >
          {loading ? 'Comparing...' : 'Refresh Comparison'}
        </button>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          Comparison error: {error}
        </div>
      )}

      {loading && (
        <div className="skeleton-grid" aria-busy="true" aria-label="Comparing models">
          <div className="skeleton-box" />
          <div className="skeleton-box" />
        </div>
      )}

      {!comparison && !loading && !error && (
        <div className="empty-state">
          <p className="empty-state-title">Comparison Not Yet Loaded</p>
          <p className="card-detail">
            Ensure both Model A and Model B have saved evaluations, then click
            &ldquo;Refresh Comparison&rdquo; to inspect side-by-side metrics.
          </p>
        </div>
      )}

      {comparison && ma && mb && winner && !loading && (
        <div className="panel-body">
          <div className="winner-banner">
            <div>
              <span className="winner-tag">Observed Winner</span>
              <h3>{winner.winner_name}</h3>
              <p className="card-detail">{winner.summary}</p>
            </div>
            <span className="stage-badge status-ready">
              {comparison.dataset_context.splits_match
                ? 'Identical Splits Verified'
                : 'Split Mismatch'}
            </span>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Model A (MiniRocket + Ridge)</th>
                  <th>Model B (CNN-LSTM)</th>
                  <th>Delta (A − B)</th>
                  <th>Better</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Test Accuracy</td>
                  <td className="mono">{pct(ma.test_accuracy)}</td>
                  <td className="mono">{pct(mb.test_accuracy)}</td>
                  <td className="mono">{diffs ? formatDiffPct(diffs.test_accuracy_diff) : '—'}</td>
                  <td>{comparison.best_model_by_metric.test_accuracy}</td>
                </tr>
                <tr>
                  <td>Macro Precision</td>
                  <td className="mono">{pct(ma.macro_precision)}</td>
                  <td className="mono">{pct(mb.macro_precision)}</td>
                  <td className="mono">{diffs ? formatDiffPct(diffs.macro_precision_diff) : '—'}</td>
                  <td>{comparison.best_model_by_metric.macro_precision}</td>
                </tr>
                <tr>
                  <td>Macro Recall</td>
                  <td className="mono">{pct(ma.macro_recall)}</td>
                  <td className="mono">{pct(mb.macro_recall)}</td>
                  <td className="mono">{diffs ? formatDiffPct(diffs.macro_recall_diff) : '—'}</td>
                  <td>{comparison.best_model_by_metric.macro_recall}</td>
                </tr>
                <tr>
                  <td>Macro F1-score</td>
                  <td className="mono">{pct(ma.macro_f1_score)}</td>
                  <td className="mono">{pct(mb.macro_f1_score)}</td>
                  <td className="mono">{diffs ? formatDiffPct(diffs.macro_f1_score_diff) : '—'}</td>
                  <td>{comparison.best_model_by_metric.macro_f1_score}</td>
                </tr>
                <tr>
                  <td>Weighted F1-score</td>
                  <td className="mono">{pct(ma.weighted_f1_score)}</td>
                  <td className="mono">{pct(mb.weighted_f1_score)}</td>
                  <td className="mono">{diffs ? formatDiffPct(diffs.weighted_f1_score_diff) : '—'}</td>
                  <td>{comparison.best_model_by_metric.weighted_f1_score}</td>
                </tr>
                <tr>
                  <td>Training Time (s)</td>
                  <td className="mono">{ma.training_time_seconds.toFixed(4)} s</td>
                  <td className="mono">{mb.training_time_seconds.toFixed(4)} s</td>
                  <td className="mono">{diffs ? formatDiffSec(diffs.training_time_diff_seconds) : '—'}</td>
                  <td>{comparison.best_model_by_metric.training_speed}</td>
                </tr>
                <tr>
                  <td>Test Inference Time (s)</td>
                  <td className="mono">{ma.inference_time_seconds.toFixed(4)} s</td>
                  <td className="mono">{mb.inference_time_seconds.toFixed(4)} s</td>
                  <td className="mono">{diffs ? formatDiffSec(diffs.inference_time_diff_seconds) : '—'}</td>
                  <td>{comparison.best_model_by_metric.inference_speed}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="split-two-col">
            <div className="chart-container">
              <PlotlyChart
                data={[
                  {
                    type: 'bar',
                    name: 'Model A (MiniRocket + Ridge)',
                    x: metricLabels,
                    y: modelAValues,
                    marker: { color: '#22d3ee' },
                  },
                  {
                    type: 'bar',
                    name: 'Model B (CNN-LSTM)',
                    x: metricLabels,
                    y: modelBValues,
                    marker: { color: '#a78bfa' },
                  },
                ]}
                layout={{
                  barmode: 'group',
                  title: {
                    text: 'Held-out Test Metrics (%)',
                    font: { size: 13, color: '#f1f5f9' },
                  },
                  yaxis: { title: 'Score (%)', range: [0, 105] },
                  legend: { orientation: 'h', y: -0.22 },
                  margin: { t: 45, r: 20, b: 80, l: 55 },
                  height: 320,
                }}
              />
            </div>

            <div className="chart-container">
              <PlotlyChart
                data={[
                  {
                    type: 'bar',
                    name: 'Model A (MiniRocket + Ridge)',
                    x: ['Training Time', 'Test Inference Time'],
                    y: [
                      Number(ma.training_time_seconds.toFixed(4)),
                      Number(ma.inference_time_seconds.toFixed(4)),
                    ],
                    marker: { color: '#22d3ee' },
                  },
                  {
                    type: 'bar',
                    name: 'Model B (CNN-LSTM)',
                    x: ['Training Time', 'Test Inference Time'],
                    y: [
                      Number(mb.training_time_seconds.toFixed(4)),
                      Number(mb.inference_time_seconds.toFixed(4)),
                    ],
                    marker: { color: '#a78bfa' },
                  },
                ]}
                layout={{
                  barmode: 'group',
                  title: {
                    text: 'Execution Time Comparison (seconds)',
                    font: { size: 13, color: '#f1f5f9' },
                  },
                  yaxis: { title: 'Seconds' },
                  legend: { orientation: 'h', y: -0.22 },
                  margin: { t: 45, r: 20, b: 80, l: 55 },
                  height: 320,
                }}
              />
            </div>
          </div>

          <div className="split-two-col">
            <div className="chart-container">
              {cmAChart && (
                <PlotlyChart data={cmAChart.data} layout={cmAChart.layout} />
              )}
            </div>
            <div className="chart-container">
              {cmBChart && (
                <PlotlyChart data={cmBChart.data} layout={cmBChart.layout} />
              )}
            </div>
          </div>

          {comparison.analysis_notes?.length > 0 && (
            <ul className="notes-list">
              {comparison.analysis_notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
