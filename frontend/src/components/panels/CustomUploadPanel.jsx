import { useRef, useState } from 'react';
import { predictCustomEdf, validateCustomEdf } from '../../services/api';

const MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024;

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function ModelPredictionTable({ title, accentClass, modelData }) {
  if (!modelData) return null;

  return (
    <div className={`subcard ${accentClass}`}>
      <div className="subcard-header">
        <div>
          <h3 className="subcard-title">{title}</h3>
          <p className="card-detail">
            Evaluated {modelData.num_samples} epochs in{' '}
            <span className="mono">
              {(modelData.inference_time_seconds * 1000).toFixed(1)} ms
            </span>
          </p>
        </div>
        <span className="stage-badge status-ready">Unverified Predictions</span>
      </div>

      <div className="metrics-grid">
        {Object.entries(modelData.class_summary || {}).map(([cls, count]) => (
          <div className="metric-box" key={cls}>
            <span className="metric-label">{cls}</span>
            <span className="metric-value mono">{count}</span>
          </div>
        ))}
      </div>

      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Epoch</th>
              <th>Predicted Class</th>
              <th>Top Confidence</th>
              <th>Class Probabilities</th>
            </tr>
          </thead>
          <tbody>
            {modelData.predictions.map((pred) => {
              const scores = Object.entries(pred.confidence_scores || {});
              const topScore = scores.reduce(
                (max, [, val]) => (Number(val) > max ? Number(val) : max),
                0
              );
              return (
                <tr key={pred.sample_index}>
                  <td className="mono">#{pred.sample_index}</td>
                  <td>
                    <strong>{pred.predicted_label}</strong>
                  </td>
                  <td className="mono">{(topScore * 100).toFixed(1)}%</td>
                  <td className="mono" style={{ fontSize: '0.76rem' }}>
                    {scores
                      .map(([k, v]) => `${k}: ${(Number(v) * 100).toFixed(0)}%`)
                      .join(' · ')}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function CustomUploadPanel() {
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  const [validating, setValidating] = useState(false);
  const [predictingModel, setPredictingModel] = useState('');
  const [validationReport, setValidationReport] = useState(null);
  const [predictionReport, setPredictionReport] = useState(null);
  const [error, setError] = useState('');

  const handleFileSelected = (file) => {
    setError('');
    setValidationReport(null);
    setPredictionReport(null);

    if (!file) {
      setSelectedFile(null);
      return;
    }

    if (!file.name.toLowerCase().endsWith('.edf')) {
      setSelectedFile(null);
      setError('Invalid file type. Please select an EDF (.edf) EEG recording.');
      return;
    }

    if (file.size <= 0) {
      setSelectedFile(null);
      setError('Selected EDF file is empty (0 bytes).');
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      setSelectedFile(null);
      setError('Selected EDF file exceeds the 50 MB upload limit.');
      return;
    }

    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      handleFileSelected(file);
    }
  };

  const handleValidate = async () => {
    if (!selectedFile) return;
    setValidating(true);
    setError('');
    setPredictionReport(null);
    try {
      const report = await validateCustomEdf(selectedFile);
      setValidationReport(report);
    } catch (err) {
      setValidationReport(null);
      setError(err instanceof Error ? err.message : 'EDF validation failed.');
    } finally {
      setValidating(false);
    }
  };

  const handleRunInference = async (targetModel) => {
    if (!selectedFile) return;
    setPredictingModel(targetModel);
    setError('');
    try {
      const report = await predictCustomEdf(selectedFile, targetModel);
      setValidationReport(report);
      setPredictionReport(report);
    } catch (err) {
      setPredictionReport(null);
      setError(err instanceof Error ? err.message : 'EDF prediction failed.');
    } finally {
      setPredictingModel('');
    }
  };

  const activeReport = predictionReport || validationReport;
  const val = activeReport?.validation;
  const prep = activeReport?.preprocessing;
  const isBusy = validating || Boolean(predictingModel);
  const canPredict = Boolean(selectedFile) && !isBusy && (val ? val.compatible_for_prediction : true);

  return (
    <section className="card panel-section">
      <div className="panel-header">
        <div>
          <h2 className="section-title">Custom EEG Upload &amp; Prediction</h2>
          <p className="panel-subtitle">
            Upload a local EDF (.edf) EEG recording to validate compatibility and run
            inference using saved Model A (MiniRocket + Ridge) and Model B (CNN-LSTM)
            without retraining.
          </p>
        </div>
      </div>

      <div
        className={`upload-dropzone ${isDragging ? 'dragging' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        role="region"
        aria-label="EDF file upload dropzone"
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".edf"
          className="sr-only-input"
          aria-label="Select EDF file"
          onChange={(e) => handleFileSelected(e.target.files?.[0] || null)}
        />

        <div className="dropzone-content">
          <p className="dropzone-title">
            Drag and drop an <span className="mono">.edf</span> EEG recording here
          </p>
          <p className="card-detail">
            Supports PhysioNet-compatible 64-channel, 160 Hz EDF recordings up to 50 MB.
          </p>
          <button
            type="button"
            className="secondary-btn"
            onClick={() => fileInputRef.current?.click()}
            disabled={isBusy}
          >
            Browse Files
          </button>
        </div>
      </div>

      {selectedFile && (
        <div className="selected-file-bar">
          <div>
            <span className="card-label">Selected Recording</span>
            <div className="selected-file-meta">
              <strong className="mono">{selectedFile.name}</strong>
              <span className="mono">({formatBytes(selectedFile.size)})</span>
            </div>
          </div>

          <div className="panel-actions">
            <button
              type="button"
              className="primary-btn"
              onClick={handleValidate}
              disabled={isBusy}
            >
              {validating ? 'Validating EDF...' : 'Upload and Validate'}
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={() => handleRunInference('model_a')}
              disabled={!canPredict}
            >
              {predictingModel === 'model_a' ? 'Running Model A...' : 'Run Model A'}
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={() => handleRunInference('model_b')}
              disabled={!canPredict}
            >
              {predictingModel === 'model_b' ? 'Running Model B...' : 'Run Model B'}
            </button>
            <button
              type="button"
              className="primary-btn"
              onClick={() => handleRunInference('both')}
              disabled={!canPredict}
            >
              {predictingModel === 'both' ? 'Running Both...' : 'Run Both Models'}
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="error-banner" role="alert">
          Custom EEG upload error: {error}
        </div>
      )}

      {isBusy && (
        <div className="skeleton-grid" aria-busy="true" aria-label="Processing EDF file">
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
        </div>
      )}

      {activeReport && val && prep && !isBusy && (
        <div className="panel-body">
          <div className="split-two-col">
            <div className="subcard">
              <div className="subcard-header">
                <h3 className="subcard-title">EEG Validation Status</h3>
                <span
                  className={`stage-badge ${
                    val.compatible_for_prediction ? 'status-ready' : 'status-danger'
                  }`}
                >
                  {val.compatible_for_prediction ? 'Compatible' : 'Incompatible'}
                </span>
              </div>

              <div className="lab-specs">
                <div className="lab-spec-row">
                  <span>Sampling Frequency</span>
                  <strong className="mono">
                    {val.sampling_frequency_hz} Hz (expected{' '}
                    {val.expected_sampling_frequency_hz} Hz)
                  </strong>
                </div>
                <div className="lab-spec-row">
                  <span>EEG Channels</span>
                  <strong className="mono">
                    {val.num_channels_found} / {val.expected_num_channels}
                    {val.channels_reordered ? ' (reordered)' : ''}
                  </strong>
                </div>
                <div className="lab-spec-row">
                  <span>Duration</span>
                  <strong className="mono">
                    {activeReport.file_info.duration_seconds} s
                  </strong>
                </div>
                <div className="lab-spec-row">
                  <span>Annotations Detected</span>
                  <strong className="mono">
                    {val.annotations_detected.length > 0
                      ? val.annotations_detected.join(', ')
                      : 'None'}
                  </strong>
                </div>
                <div className="lab-spec-row">
                  <span>Extracted Epochs</span>
                  <strong className="mono">
                    {val.epochs_extracted}{' '}
                    {val.extracted_epoch_shape
                      ? `[${val.extracted_epoch_shape.join(', ')}]`
                      : ''}
                  </strong>
                </div>
              </div>

              <p className="card-detail">{val.annotation_message}</p>

              {val.compatibility_issues.length > 0 && (
                <div className="error-banner" role="alert">
                  <strong>Compatibility Issues:</strong>
                  <ul className="notes-list" style={{ marginTop: '0.35rem' }}>
                    {val.compatibility_issues.map((issue) => (
                      <li key={issue}>{issue}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            <div className="subcard">
              <div className="subcard-header">
                <h3 className="subcard-title">Preprocessing Status</h3>
                <span
                  className={`stage-badge ${
                    prep.status === 'ready' ? 'status-ready' : 'status-available'
                  }`}
                >
                  {prep.status}
                </span>
              </div>

              <div className="lab-specs">
                <div className="lab-spec-row">
                  <span>Bandpass Filter</span>
                  <strong className="mono">
                    {prep.bandpass_hz[0]}–{prep.bandpass_hz[1]} Hz (Order{' '}
                    {prep.filter_order})
                  </strong>
                </div>
                <div className="lab-spec-row">
                  <span>Channel Scaling</span>
                  <strong className="mono">{prep.normalization}</strong>
                </div>
                <div className="lab-spec-row">
                  <span>Non-Finite Values Replaced</span>
                  <strong className="mono">{prep.nonfinite_values_replaced}</strong>
                </div>
                <div className="lab-spec-row">
                  <span>Ground-Truth Labels</span>
                  <strong className="mono">
                    {val.ground_truth_available ? 'Explicitly Annotated' : 'Unverified / Not Assumed'}
                  </strong>
                </div>
              </div>

              <div className="info-note">{activeReport.research_notice}</div>
            </div>
          </div>

          {predictionReport?.model_results && (
            <div className="section-stack">
              <ModelPredictionTable
                title="Model A · MiniRocket + Ridge Predictions"
                accentClass="accent-cyan"
                modelData={predictionReport.model_results.model_a}
              />
              <ModelPredictionTable
                title="Model B · CNN-LSTM Predictions"
                accentClass="accent-violet"
                modelData={predictionReport.model_results.model_b}
              />
            </div>
          )}
        </div>
      )}
    </section>
  );
}
