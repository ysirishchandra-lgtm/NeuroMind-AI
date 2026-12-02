import { StatusCard } from '../StatusCard';
import { PipelineOverview } from '../PipelineOverview';

function pct(val) {
  return val !== undefined && val !== null ? `${(Number(val) * 100).toFixed(1)}%` : '—';
}

export function ExecutiveOverview({
  health,
  pipeline,
  loading,
  datasetInfo,
  modelAEval,
  modelBEval,
  comparison,
  backendPillStatus,
  backendPillText,
  onNavigate,
}) {
  const bestModelName = comparison?.overall_winner?.winner_name;
  const bestAcc =
    comparison?.overall_winner?.winner_key === 'model_a'
      ? comparison?.models?.model_a?.test_accuracy
      : comparison?.overall_winner?.winner_key === 'model_b'
        ? comparison?.models?.model_b?.test_accuracy
        : null;

  return (
    <div className="section-stack">
      <section className="hero-panel">
        <div className="hero-content">
          <span className="hero-eyebrow">Motor Imagery Brain-Computer Interface Lab</span>
          <h2 className="hero-title">
            Dual-Paradigm EEG Signal Classification Studio
          </h2>
          <p className="hero-desc">
            End-to-end comparative evaluation of{' '}
            <strong>MiniRocket + Ridge</strong> (random convolutional kernel transform)
            and <strong>CNN-LSTM</strong> (PyTorch spatio-temporal deep learning) on
            real 64-channel PhysioNet EEGBCI recordings.
          </p>
          <div className="hero-actions">
            <button
              type="button"
              className="primary-btn"
              onClick={() => onNavigate('dataset')}
            >
              Explore EEG Dataset
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={() => onNavigate('lab')}
            >
              Open AI Model Lab
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={() => onNavigate('prediction')}
            >
              EEG Prediction Studio
            </button>
          </div>
        </div>

        <div className="hero-telemetry">
          <div className="telemetry-row">
            <span className="telemetry-label">Active Dataset</span>
            <span className="telemetry-val">PhysioNet EEGBCI · Subject 1</span>
          </div>
          <div className="telemetry-row">
            <span className="telemetry-label">Paradigm</span>
            <span className="telemetry-val">4-Class Motor Imagery (64ch @ 160 Hz)</span>
          </div>
          <div className="telemetry-row">
            <span className="telemetry-label">Model A Test Acc.</span>
            <span className="telemetry-val accent-cyan">
              {modelAEval ? pct(modelAEval.test_metrics?.accuracy) : 'Not loaded'}
            </span>
          </div>
          <div className="telemetry-row">
            <span className="telemetry-label">Model B Test Acc.</span>
            <span className="telemetry-val accent-violet">
              {modelBEval ? pct(modelBEval.test_metrics?.accuracy) : 'Not loaded'}
            </span>
          </div>
        </div>
      </section>

      <section className="grid-top">
        <StatusCard
          label="FastAPI Backend"
          pillStatus={backendPillStatus}
          pillText={backendPillText}
          accent="cyan"
          detail={
            health
              ? `${health.app_name} v${health.version} (${health.environment})`
              : loading
                ? 'Connecting to FastAPI backend...'
                : 'Waiting for /api/health response'
          }
        />
        <StatusCard
          label="EEG Dataset"
          value={pipeline?.dataset_loaded ? 'Loaded' : 'Not Loaded'}
          detail={
            datasetInfo
              ? `Subject ${datasetInfo.subject}: ${datasetInfo.num_samples} epochs (${datasetInfo.num_channels}ch @ ${datasetInfo.sampling_frequency_hz} Hz)`
              : 'PhysioNet EEGBCI Subject 1 runs [4, 8, 12, 6, 10, 14]'
          }
        />
        <StatusCard
          label="Saved Checkpoints"
          value={pipeline ? String(pipeline.models_available.length) : '0'}
          detail={
            pipeline?.models_available?.length
              ? `Ready: ${pipeline.models_available.join(', ')}`
              : 'No trained model checkpoints found yet'
          }
        />
        <StatusCard
          label="Leading Model"
          accent="violet"
          value={bestAcc !== null && bestAcc !== undefined ? pct(bestAcc) : 'Pending'}
          detail={
            bestModelName
              ? `${bestModelName} (held-out test split)`
              : 'Train both models to compute comparison winner'
          }
        />
      </section>

      <PipelineOverview stages={pipeline?.stages ?? []} onNavigate={onNavigate} />
    </div>
  );
}
