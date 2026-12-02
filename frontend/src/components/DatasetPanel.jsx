import { useState } from 'react';
import { PlotlyChart } from './PlotlyChart';

export function DatasetPanel({
  datasetInfo,
  loading,
  error,
  downloadIfMissing,
  onToggleDownload,
  onInspect,
}) {
  const [channelFilter, setChannelFilter] = useState('');

  const labels = datasetInfo
    ? Object.keys(datasetInfo.label_distribution || {})
    : [];
  const counts = datasetInfo
    ? Object.values(datasetInfo.label_distribution || {})
    : [];

  const channels = datasetInfo?.channel_names || [];
  const filteredChannels = channelFilter.trim()
    ? channels.filter((ch) =>
        ch.toLowerCase().includes(channelFilter.trim().toLowerCase())
      )
    : channels;

  return (
    <section className="card panel-section">
      <div className="panel-header">
        <div>
          <h2 className="section-title">EEG Dataset Explorer</h2>
          <p className="panel-subtitle">
            PhysioNet EEG Motor Movement/Imagery (EEGBCI) — Subject 1, Runs [4,
            8, 12, 6, 10, 14]
          </p>
        </div>
        <div className="panel-actions">
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={downloadIfMissing}
              onChange={(e) => onToggleDownload(e.target.checked)}
              disabled={loading}
            />
            Download if missing
          </label>
          <button
            type="button"
            className="primary-btn"
            onClick={onInspect}
            disabled={loading}
          >
            {loading ? 'Inspecting EDF...' : 'Inspect Subject 1 Dataset'}
          </button>
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          Dataset inspection error: {error}
        </div>
      )}

      {loading && (
        <div className="skeleton-grid" aria-busy="true" aria-label="Loading dataset">
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
        </div>
      )}

      {!datasetInfo && !loading && !error && (
        <div className="empty-state">
          <p className="empty-state-title">Dataset Metadata Not Loaded</p>
          <p className="card-detail">
            Click &ldquo;Inspect Subject 1 Dataset&rdquo; to read real PhysioNet EDF
            recordings via MNE-Python and inspect epoch counts, sampling frequency,
            and the 64-channel 10-10 montage.
          </p>
        </div>
      )}

      {datasetInfo && !loading && (
        <div className="panel-body">
          <div className="metrics-grid">
            <div className="metric-box highlight">
              <span className="metric-label">Total Epochs</span>
              <span className="metric-value mono">{datasetInfo.num_samples}</span>
            </div>
            <div className="metric-box">
              <span className="metric-label">EEG Channels</span>
              <span className="metric-value mono">{datasetInfo.num_channels}</span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Timepoints / Epoch</span>
              <span className="metric-value mono">{datasetInfo.num_timepoints}</span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Sampling Rate</span>
              <span className="metric-value mono">
                {datasetInfo.sampling_frequency_hz} Hz
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">Signal Tensor</span>
              <span className="metric-value mono">
                [{datasetInfo.signal_dimensions.join(', ')}]
              </span>
            </div>
            <div className="metric-box">
              <span className="metric-label">EDF Files Loaded</span>
              <span className="metric-value mono">{datasetInfo.files_loaded}</span>
            </div>
          </div>

          <div className="split-two-col">
            <div className="chart-container">
              <PlotlyChart
                data={[
                  {
                    type: 'bar',
                    x: labels,
                    y: counts,
                    text: counts.map(String),
                    textposition: 'auto',
                    marker: {
                      color: ['#22d3ee', '#38bdf8', '#a78bfa', '#34d399'],
                    },
                  },
                ]}
                layout={{
                  title: {
                    text: 'Subject 1 Four-Class Epoch Distribution',
                    font: { size: 14, color: '#f1f5f9' },
                  },
                  xaxis: { title: 'Motor Imagery Class' },
                  yaxis: { title: 'Epochs', dtick: 5 },
                  height: 300,
                }}
              />
            </div>

            <div className="subcard">
              <div className="subcard-header">
                <h3 className="subcard-title">
                  10-10 Sensor Montage ({channels.length} EEG Channels)
                </h3>
                <input
                  type="search"
                  className="search-input"
                  placeholder="Filter channel (e.g. C3, Cz)..."
                  value={channelFilter}
                  onChange={(e) => setChannelFilter(e.target.value)}
                  aria-label="Filter EEG channels"
                />
              </div>
              <div className="channel-chips">
                {filteredChannels.map((ch) => (
                  <span className="channel-chip" key={ch}>
                    {ch}
                  </span>
                ))}
                {filteredChannels.length === 0 && (
                  <p className="card-detail">No channels match &ldquo;{channelFilter}&rdquo;.</p>
                )}
              </div>
              <p className="card-detail">
                Epoch window: [{datasetInfo.epoch_window_seconds?.tmin ?? 0.0}s,{' '}
                {datasetInfo.epoch_window_seconds?.tmax ?? 4.0}s] relative to cue
                onset.
              </p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
