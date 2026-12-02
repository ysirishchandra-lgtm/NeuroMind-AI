const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

async function requestJson(path, options = {}) {
  const isFormData = options.body instanceof FormData;
  const headers = {
    ...(options.body && !isFormData ? { 'Content-Type': 'application/json' } : {}),
    ...(options.headers || {}),
  };

  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let detailMessage = response.statusText || 'Request failed';
    try {
      const errBody = await response.json();
      if (errBody?.detail) {
        detailMessage =
          typeof errBody.detail === 'string'
            ? errBody.detail
            : JSON.stringify(errBody.detail);
      }
    } catch {
      // Ignore JSON parse failures on non-JSON error payloads
    }
    const err = new Error(`(${response.status}) ${detailMessage}`);
    err.status = response.status;
    throw err;
  }

  return response.json();
}

export function fetchHealth() {
  return requestJson('/api/health');
}

export function fetchPipelineStatus() {
  return requestJson('/api/pipeline/status');
}

export function inspectDataset({ subject = 1, download = false } = {}) {
  const params = new URLSearchParams({
    subject: String(subject),
    download: String(download),
  });
  return requestJson(`/api/dataset/inspect?${params.toString()}`);
}

export function fetchPreprocessingConfig() {
  return requestJson('/api/preprocessing/config');
}

export function runPreprocessing({ subject = 1, download = false } = {}) {
  return requestJson('/api/preprocessing/run', {
    method: 'POST',
    body: JSON.stringify({ subject, download }),
  });
}

export function trainModelA(payload = { subject: 1, download: false }) {
  return requestJson('/api/models/model-a/train', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function evaluateModelA() {
  return requestJson('/api/models/model-a/evaluate');
}

export function predictModelA(payload) {
  return requestJson('/api/models/model-a/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function trainModelB(payload = { subject: 1, download: false }) {
  return requestJson('/api/models/model-b/train', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function evaluateModelB() {
  return requestJson('/api/models/model-b/evaluate');
}

export function predictModelB(payload) {
  return requestJson('/api/models/model-b/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function compareModels() {
  return requestJson('/api/models/compare');
}

export function validateCustomEdf(file) {
  const formData = new FormData();
  formData.append('file', file);
  return requestJson('/api/custom-eeg/validate', {
    method: 'POST',
    body: formData,
  });
}

export function predictCustomEdf(file, model = 'both') {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('model', model);
  return requestJson('/api/custom-eeg/predict', {
    method: 'POST',
    body: formData,
  });
}
