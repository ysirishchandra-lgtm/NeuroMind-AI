# NeuroMind AI Backend

FastAPI backend for Motor Imagery EEG Signal Classification Using MiniRocket and CNN-LSTM.

## Setup & Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

For full ML dependencies (`mne`, `scikit-learn`, `sktime`, `torch`):

```powershell
pip install -r requirements.txt
```

## Run Tests

```powershell
pytest
```
