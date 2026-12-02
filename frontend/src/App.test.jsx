import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';

vi.mock('./components/PlotlyChart', () => ({
  PlotlyChart: ({ layout }) => (
    <div data-testid="plotly-chart">{layout?.title?.text || 'Plotly Chart'}</div>
  ),
}));

const HEALTH_OK = {
  status: 'ok',
  app_name: 'NeuroMind AI API',
  version: '0.1.0',
  environment: 'development',
};

const PREPROC_CONFIG = {
  low_freq_hz: 8.0,
  high_freq_hz: 30.0,
  filter_order: 4,
  normalize: true,
  normalization_scope: 'train_only_per_channel_zscore',
  train_ratio: 0.7,
  val_ratio: 0.15,
  test_ratio: 0.15,
  random_seed: 42,
  stratify: true,
  epoch_window_seconds: { tmin: 0.0, tmax: 4.0 },
  compatible_models: ['MiniRocket + Ridge Classifier', 'CNN-LSTM'],
};

const MODEL_A_EVAL = {
  model_name: 'Model A: MiniRocket + Ridge Classifier',
  subject: 1,
  runs: [4, 8, 12, 6, 10, 14],
  config: {
    num_kernels: 10000,
    max_dilations_per_kernel: 32,
    num_extracted_features: 9996,
    alpha_candidates: [0.01, 0.1, 1.0],
    selected_alpha: 0.01,
    random_seed: 42,
  },
  dataset_splits: {
    train_samples: 62,
    validation_samples: 14,
    test_samples: 14,
    input_shape_per_sample: [64, 641],
  },
  training_time_seconds: 2.05,
  validation_search: [
    { alpha: 0.01, accuracy: 0.6429, f1_score: 0.5917 },
    { alpha: 0.1, accuracy: 0.6429, f1_score: 0.5917 },
  ],
  validation_metrics: {
    num_samples: 14,
    accuracy: 0.6429,
    precision: 0.6917,
    recall: 0.6042,
    f1_score: 0.5917,
    precision_weighted: 0.6833,
    recall_weighted: 0.6429,
    f1_score_weighted: 0.6119,
    confusion_matrix: [
      [3, 0, 0, 1],
      [1, 1, 0, 1],
      [1, 1, 1, 0],
      [0, 0, 0, 4],
    ],
    class_names: ['Left fist', 'Right fist', 'Both fists', 'Both feet'],
    inference_time_seconds: 0.31,
  },
  test_metrics: {
    num_samples: 14,
    accuracy: 0.8571,
    precision: 0.9,
    recall: 0.8333,
    f1_score: 0.8444,
    precision_weighted: 0.8857,
    recall_weighted: 0.8571,
    f1_score_weighted: 0.8508,
    confusion_matrix: [
      [4, 0, 0, 0],
      [1, 2, 0, 0],
      [0, 0, 2, 1],
      [0, 0, 0, 4],
    ],
    class_names: ['Left fist', 'Right fist', 'Both fists', 'Both feet'],
    inference_time_seconds: 0.32,
  },
  saved_artifacts: {},
  limitations: 'Single-subject small dataset.',
};

const MODEL_B_EVAL = {
  model_name: 'Model B: CNN-LSTM',
  subject: 1,
  runs: [4, 8, 12, 6, 10, 14],
  runtime: {
    device: 'cpu',
    torch_version: '2.5.1+cpu',
    cpu_threads: 4,
    trainable_parameters: 32804,
  },
  config: {
    conv1_channels: 32,
    conv2_channels: 48,
    lstm_hidden_size: 32,
    lstm_num_layers: 1,
    batch_size: 8,
    max_epochs: 35,
    patience: 7,
    weight_decay: 0.0001,
    learning_rate_candidates: [0.001, 0.0005],
    dropout_candidates: [0.3, 0.5],
    selected_learning_rate: 0.0005,
    selected_dropout: 0.3,
    best_epoch: 20,
    epochs_trained: 27,
    random_seed: 42,
  },
  dataset_splits: {
    train_samples: 62,
    validation_samples: 14,
    test_samples: 14,
    input_shape_per_sample: [64, 641],
  },
  training_time_seconds: 18.74,
  validation_search: [],
  best_epoch_history: [
    { epoch: 1, train_loss: 1.4, val_loss: 1.39, val_accuracy: 0.21, val_f1_score: 0.09 },
    { epoch: 2, train_loss: 1.35, val_loss: 1.32, val_accuracy: 0.35, val_f1_score: 0.24 },
  ],
  validation_metrics: {
    num_samples: 14,
    accuracy: 0.5,
    precision: 0.372,
    recall: 0.5,
    f1_score: 0.4199,
    precision_weighted: 0.3597,
    recall_weighted: 0.5,
    f1_score_weighted: 0.4119,
    confusion_matrix: [
      [0, 0, 2, 2],
      [0, 2, 1, 0],
      [0, 1, 1, 1],
      [0, 0, 0, 4],
    ],
    class_names: ['Left fist', 'Right fist', 'Both fists', 'Both feet'],
    inference_time_seconds: 0.011,
  },
  test_metrics: {
    num_samples: 14,
    accuracy: 0.4286,
    precision: 0.2571,
    recall: 0.4375,
    f1_score: 0.3167,
    precision_weighted: 0.2633,
    recall_weighted: 0.4286,
    f1_score_weighted: 0.319,
    confusion_matrix: [
      [0, 2, 1, 1],
      [0, 0, 2, 1],
      [0, 0, 3, 0],
      [0, 0, 1, 3],
    ],
    class_names: ['Left fist', 'Right fist', 'Both fists', 'Both feet'],
    inference_time_seconds: 0.012,
  },
  saved_artifacts: {},
  limitations: 'Single-subject small dataset.',
};

const COMPARE_DATA = {
  dataset_context: {
    subject: 1,
    runs: [4, 8, 12, 6, 10, 14],
    train_samples: 62,
    validation_samples: 14,
    test_samples: 14,
    input_shape_per_sample: [64, 641],
    class_names: ['Left fist', 'Right fist', 'Both fists', 'Both feet'],
    splits_match: true,
  },
  models: {
    model_a: {
      model_key: 'model_a',
      model_name: 'Model A: MiniRocket + Ridge Classifier',
      subject: 1,
      runs: [4, 8, 12, 6, 10, 14],
      test_accuracy: 0.8571,
      macro_precision: 0.9,
      macro_recall: 0.8333,
      macro_f1_score: 0.8444,
      weighted_f1_score: 0.8508,
      training_time_seconds: 2.05,
      inference_time_seconds: 0.32,
      confusion_matrix: MODEL_A_EVAL.test_metrics.confusion_matrix,
      class_names: ['Left fist', 'Right fist', 'Both fists', 'Both feet'],
      validation_accuracy: 0.6429,
      validation_f1_score: 0.5917,
      limitations: '',
    },
    model_b: {
      model_key: 'model_b',
      model_name: 'Model B: CNN-LSTM',
      subject: 1,
      runs: [4, 8, 12, 6, 10, 14],
      test_accuracy: 0.4286,
      macro_precision: 0.2571,
      macro_recall: 0.4375,
      macro_f1_score: 0.3167,
      weighted_f1_score: 0.319,
      training_time_seconds: 18.74,
      inference_time_seconds: 0.012,
      confusion_matrix: MODEL_B_EVAL.test_metrics.confusion_matrix,
      class_names: ['Left fist', 'Right fist', 'Both fists', 'Both feet'],
      validation_accuracy: 0.5,
      validation_f1_score: 0.4199,
      limitations: '',
    },
  },
  metric_differences: {
    test_accuracy_diff: 0.4285,
    macro_precision_diff: 0.6429,
    macro_recall_diff: 0.3958,
    macro_f1_score_diff: 0.5277,
    weighted_f1_score_diff: 0.5318,
    training_time_diff_seconds: -16.69,
    inference_time_diff_seconds: 0.308,
  },
  best_model_by_metric: {
    test_accuracy: 'Model A: MiniRocket + Ridge Classifier',
    macro_precision: 'Model A: MiniRocket + Ridge Classifier',
    macro_recall: 'Model A: MiniRocket + Ridge Classifier',
    macro_f1_score: 'Model A: MiniRocket + Ridge Classifier',
    weighted_f1_score: 'Model A: MiniRocket + Ridge Classifier',
    training_speed: 'Model A: MiniRocket + Ridge Classifier',
    inference_speed: 'Model B: CNN-LSTM',
  },
  overall_winner: {
    winner_key: 'model_a',
    winner_name: 'Model A: MiniRocket + Ridge Classifier',
    selection_basis: 'Primary: macro F1-score',
    summary: 'Model A outperforms Model B on held-out test metrics.',
  },
  analysis_notes: ['Model A achieved 85.71% accuracy vs Model B 42.86%.'],
  report_markdown: '# Report',
};

describe('App', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('navigates across all 8 sections, renders genuine backend data, and never auto-trains on load', async () => {
    const fetchMock = vi.fn((url) => {
      const u = String(url);
      if (u.includes('/api/health')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(HEALTH_OK) });
      }
      if (u.includes('/api/pipeline/status')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              project_title:
                'Motor Imagery EEG Signal Classification Using MiniRocket and CNN-LSTM',
              dataset_loaded: true,
              models_available: ['model_a', 'model_b'],
              stages: [
                {
                  id: 'dataset_loading',
                  name: 'EEG Dataset Loading',
                  status: 'ready',
                  description: 'Load PhysioNet EEG.',
                },
              ],
            }),
        });
      }
      if (u.includes('/api/preprocessing/config')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(PREPROC_CONFIG) });
      }
      if (u.includes('/api/dataset/inspect')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              dataset_name: 'PhysioNet EEG Motor Movement/Imagery (EEGBCI)',
              subject: 1,
              runs: [4, 8, 12, 6, 10, 14],
              num_samples: 90,
              num_channels: 64,
              num_timepoints: 641,
              sampling_frequency_hz: 160.0,
              num_classes: 4,
              class_mapping: { '0': 'Left fist' },
              label_distribution: {
                'Left fist': 23,
                'Right fist': 22,
                'Both fists': 21,
                'Both feet': 24,
              },
              signal_dimensions: [90, 64, 641],
              channel_names: ['FC5', 'C3', 'Cz', 'C4'],
              epoch_window_seconds: { tmin: 0.0, tmax: 4.0 },
              files_loaded: 6,
            }),
        });
      }
      if (u.includes('/api/preprocessing/run')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              subject: 1,
              runs: [4, 8, 12, 6, 10, 14],
              sampling_frequency_hz: 160.0,
              num_channels: 64,
              num_timepoints: 641,
              num_classes: 4,
              class_mapping: {},
              preprocessing: {
                bandpass_hz: [8.0, 30.0],
                filter_order: 4,
                normalization: 'per_channel_zscore_train_only',
                nonfinite_values_replaced: 0,
                train_scaler_mean_range: [0, 0],
                train_scaler_std_range: [1, 1],
              },
              splits: {
                split_strategy: 'stratified_epoch_split',
                random_seed: 42,
                single_subject_limitation: 'Single subject limitation note.',
                train: {
                  num_samples: 62,
                  dimensions: [62, 64, 641],
                  class_counts: { 'Left fist': 15, 'Right fist': 16, 'Both fists': 15, 'Both feet': 16 },
                },
                validation: {
                  num_samples: 14,
                  dimensions: [14, 64, 641],
                  class_counts: { 'Left fist': 4, 'Right fist': 3, 'Both fists': 3, 'Both feet': 4 },
                },
                test: {
                  num_samples: 14,
                  dimensions: [14, 64, 641],
                  class_counts: { 'Left fist': 4, 'Right fist': 3, 'Both fists': 3, 'Both feet': 4 },
                },
              },
              model_compatibility: {
                tensor_shape_format: '[samples, channels, timepoints]',
                dtype: 'float32',
                minirocket_ridge: 'Accepts 3D arrays directly.',
                cnn_lstm: 'Accepts PyTorch tensors directly.',
              },
            }),
        });
      }
      if (u.includes('/api/models/model-a/evaluate')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(MODEL_A_EVAL) });
      }
      if (u.includes('/api/models/model-b/evaluate')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(MODEL_B_EVAL) });
      }
      if (u.includes('/api/models/compare')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(COMPARE_DATA) });
      }
      if (u.includes('/api/models/model-a/predict')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              model_name: 'Model A: MiniRocket + Ridge Classifier',
              num_samples: 1,
              inference_time_seconds: 0.05,
              predictions: [
                {
                  sample_index: 0,
                  predicted_class_id: 0,
                  predicted_label: 'Left fist',
                  true_class_id: 0,
                  true_label: 'Left fist',
                  confidence_scores: {
                    'Left fist': 0.82,
                    'Right fist': 0.08,
                    'Both fists': 0.05,
                    'Both feet': 0.05,
                  },
                },
              ],
            }),
        });
      }
      if (u.includes('/api/models/model-b/predict')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              model_name: 'Model B: CNN-LSTM',
              num_samples: 1,
              inference_time_seconds: 0.01,
              predictions: [
                {
                  sample_index: 0,
                  predicted_class_id: 1,
                  predicted_label: 'Right fist',
                  true_class_id: 0,
                  true_label: 'Left fist',
                  confidence_scores: {
                    'Left fist': 0.2,
                    'Right fist': 0.5,
                    'Both fists': 0.15,
                    'Both feet': 0.15,
                  },
                },
              ],
            }),
        });
      }
      return Promise.reject(new Error(`Unexpected URL: ${u}`));
    });
    globalThis.fetch = fetchMock;

    render(<App />);

    // 1. Executive Overview Dashboard
    await waitFor(() => {
      expect(screen.getAllByText('Connected').length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText('Dual-Paradigm EEG Signal Classification Studio')).toBeInTheDocument();
    });
    expect(screen.getByText(/not a medical device or clinical diagnostic system/i)).toBeInTheDocument();

    // Never auto-train on load
    const calledUrls = fetchMock.mock.calls.map(([u]) => String(u));
    expect(calledUrls.some((u) => u.includes('/train'))).toBe(false);

    // 2. EEG Dataset Explorer
    fireEvent.click(screen.getByRole('button', { name: 'EEG Dataset Explorer' }));
    fireEvent.click(screen.getByRole('button', { name: 'Inspect Subject 1 Dataset' }));
    await waitFor(() => {
      expect(screen.getByText('[90, 64, 641]')).toBeInTheDocument();
      expect(screen.getByText('FC5')).toBeInTheDocument();
    });

    // 3. EEG Signal Preprocessing
    fireEvent.click(screen.getByRole('button', { name: 'EEG Signal Preprocessing' }));
    fireEvent.click(screen.getByRole('button', { name: 'Run Preprocessing' }));
    await waitFor(() => {
      expect(screen.getByText('[62, 64, 641]')).toBeInTheDocument();
    });

    // 4. AI Model Laboratory
    fireEvent.click(screen.getByRole('button', { name: 'AI Model Laboratory' }));
    expect(screen.getByRole('button', { name: 'Train Model A' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Train Model B' })).toBeInTheDocument();

    // 5. Model A Workspace
    fireEvent.click(screen.getByRole('button', { name: 'Model A · MiniRocket + Ridge' }));
    expect(screen.getByText('Ridge Regularization (Alpha) Validation Tuning')).toBeInTheDocument();

    // 6. Model B Workspace
    fireEvent.click(screen.getByRole('button', { name: 'Model B · CNN-LSTM' }));
    expect(
      screen.getByText('CNN-LSTM Training Curve (Best Checkpoint: Epoch 20)')
    ).toBeInTheDocument();

    // 7. Performance Comparison
    fireEvent.click(screen.getByRole('button', { name: 'Performance Comparison' }));
    expect(screen.getByText('Observed Winner')).toBeInTheDocument();

    // 8. EEG Prediction Workspace
    fireEvent.click(screen.getByRole('button', { name: 'EEG Prediction Workspace' }));
    fireEvent.click(screen.getByRole('button', { name: 'Predict with Both Models' }));
    await waitFor(() => {
      expect(screen.getByText('Correct Match')).toBeInTheDocument();
      expect(screen.getByText('Mismatch')).toBeInTheDocument();
    });
  });

  it('supports Custom EEG Upload validation, prediction, and invalid file rejection', async () => {
    globalThis.fetch = vi.fn((url) => {
      const u = String(url);
      if (u.includes('/api/health')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(HEALTH_OK) });
      }
      if (u.includes('/api/pipeline/status')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              project_title: 'NeuroMind AI',
              dataset_loaded: true,
              models_available: ['model_a', 'model_b'],
              stages: [],
            }),
        });
      }
      if (u.includes('/api/preprocessing/config')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(PREPROC_CONFIG) });
      }
      if (u.includes('/api/models/model-a/evaluate')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(MODEL_A_EVAL) });
      }
      if (u.includes('/api/models/model-b/evaluate')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(MODEL_B_EVAL) });
      }
      if (u.includes('/api/models/compare')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve(COMPARE_DATA) });
      }
      if (u.includes('/api/custom-eeg/validate')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              file_info: { filename: 'S001R04.edf', file_size_bytes: 2048, duration_seconds: 125.0 },
              validation: {
                is_valid_edf: true,
                compatible_for_prediction: true,
                sampling_frequency_hz: 160.0,
                expected_sampling_frequency_hz: 160.0,
                sfreq_matches: true,
                num_channels_found: 64,
                expected_num_channels: 64,
                channels_present: true,
                channels_reordered: false,
                missing_channels: [],
                annotations_status: 'valid_cue_markers',
                annotations_detected: ['T0', 'T1', 'T2'],
                event_mapping_mode: 'physionet_cue_markers_unlabeled',
                ground_truth_available: false,
                annotation_message: 'Detected PhysioNet cue markers (T1/T2).',
                epochs_extracted: 15,
                extracted_epoch_shape: [15, 64, 641],
                compatibility_issues: [],
              },
              preprocessing: {
                status: 'ready',
                bandpass_hz: [8.0, 30.0],
                filter_order: 4,
                normalization: 'saved_training_channel_scaler',
                nonfinite_values_replaced: 0,
              },
              available_models: ['model_a', 'model_b'],
              research_notice: 'Predictions on an uploaded EEG recording are unverified model outputs.',
            }),
        });
      }
      if (u.includes('/api/custom-eeg/predict')) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              file_info: { filename: 'S001R04.edf', file_size_bytes: 2048, duration_seconds: 125.0 },
              validation: {
                is_valid_edf: true,
                compatible_for_prediction: true,
                sampling_frequency_hz: 160.0,
                expected_sampling_frequency_hz: 160.0,
                sfreq_matches: true,
                num_channels_found: 64,
                expected_num_channels: 64,
                channels_present: true,
                channels_reordered: false,
                missing_channels: [],
                annotations_status: 'valid_cue_markers',
                annotations_detected: ['T0', 'T1', 'T2'],
                event_mapping_mode: 'physionet_cue_markers_unlabeled',
                ground_truth_available: false,
                annotation_message: 'Detected PhysioNet cue markers (T1/T2).',
                epochs_extracted: 15,
                extracted_epoch_shape: [15, 64, 641],
                compatibility_issues: [],
              },
              preprocessing: {
                status: 'ready',
                bandpass_hz: [8.0, 30.0],
                filter_order: 4,
                normalization: 'saved_training_channel_scaler',
                nonfinite_values_replaced: 0,
              },
              available_models: ['model_a', 'model_b'],
              research_notice: 'Predictions on an uploaded EEG recording are unverified model outputs.',
              target_model: 'both',
              model_results: {
                model_a: {
                  model_name: 'Model A: MiniRocket + Ridge Classifier',
                  num_samples: 1,
                  inference_time_seconds: 0.12,
                  class_summary: { 'Left fist': 1, 'Right fist': 0, 'Both fists': 0, 'Both feet': 0 },
                  predictions: [
                    {
                      sample_index: 0,
                      predicted_class_id: 0,
                      predicted_label: 'Left fist',
                      confidence_scores: { 'Left fist': 0.85, 'Right fist': 0.05, 'Both fists': 0.05, 'Both feet': 0.05 },
                    },
                  ],
                },
                model_b: {
                  model_name: 'Model B: CNN-LSTM',
                  num_samples: 1,
                  inference_time_seconds: 0.02,
                  class_summary: { 'Left fist': 0, 'Right fist': 1, 'Both fists': 0, 'Both feet': 0 },
                  predictions: [
                    {
                      sample_index: 0,
                      predicted_class_id: 1,
                      predicted_label: 'Right fist',
                      confidence_scores: { 'Left fist': 0.2, 'Right fist': 0.55, 'Both fists': 0.15, 'Both feet': 0.1 },
                    },
                  ],
                },
              },
            }),
        });
      }
      return Promise.reject(new Error(`Unexpected URL: ${u}`));
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getAllByText('Connected').length).toBeGreaterThanOrEqual(1);
    });

    fireEvent.click(screen.getByRole('button', { name: 'Custom EEG Upload' }));

    const fileInput = screen.getByLabelText('Select EDF file');
    // Invalid non-EDF file rejected client-side
    const badFile = new File(['hello'], 'notes.txt', { type: 'text/plain' });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    expect(screen.getByText(/Invalid file type/i)).toBeInTheDocument();

    // Valid EDF file selected, validated, and run on both models
    const edfFile = new File(['EDF'], 'S001R04.edf', { type: 'application/octet-stream' });
    fireEvent.change(fileInput, { target: { files: [edfFile] } });
    expect(screen.getByText('S001R04.edf')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Upload and Validate' }));
    await waitFor(() => {
      expect(screen.getByText('Compatible')).toBeInTheDocument();
      expect(screen.getByText('15 [15, 64, 641]')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: 'Run Both Models' }));
    await waitFor(() => {
      expect(screen.getByText('Model A · MiniRocket + Ridge Predictions')).toBeInTheDocument();
      expect(screen.getByText('Model B · CNN-LSTM Predictions')).toBeInTheDocument();
    });
  });

  it('displays backend error message when API is unreachable', async () => {
    globalThis.fetch = vi.fn(() => Promise.reject(new Error('Network down')));
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Backend connection error: Network down/i)).toBeInTheDocument();
    });
  });
});
