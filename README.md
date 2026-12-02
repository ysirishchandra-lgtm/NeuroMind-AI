# NeuroMind AI

**Motor Imagery EEG Signal Classification Using MiniRocket and CNN-LSTM**

NeuroMind AI is an end-to-end AI/ML web application for loading, preprocessing, classifying, and visualizing Motor Imagery EEG signals using **MiniRocket + Ridge** and a **CNN-LSTM** deep learning model.

> **Current Milestone:** Initial Project Setup (Backend + Frontend scaffolding, health check integration, and startup verification). The full ML pipeline will be implemented in subsequent milestones.

---

## Technology Stack

- **Frontend:** React + Vite + Plotly
- **Backend:** Python + FastAPI
- **Machine Learning:** Scikit-learn, sktime, PyTorch
- **EEG Processing:** MNE-Python, NumPy

---

## Project Structure

```text
NeuroMind-AI/
├── README.md
├── .gitignore
├── backend/
│   ├── README.md
│   ├── requirements.txt          # Full backend + ML dependencies
│   ├── requirements-api.txt      # Lightweight API + test dependencies for quick server setup
│   ├── .env.example
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI app entrypoint & CORS configuration
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   └── config.py         # Application settings
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes/
│   │   │       ├── __init__.py
│   │   │       ├── health.py     # Health check endpoint (/api/health)
│   │   │       └── pipeline.py   # Planned pipeline status endpoint (/api/pipeline/status)
│   │   ├── ml/
│   │   │   ├── __init__.py
│   │   │   └── README.md         # Roadmap for EEG loader, preprocessing, MiniRocket, CNN-LSTM
│   │   └── schemas/
│   │       ├── __init__.py
│   │       └── health.py         # Pydantic response models
│   ├── data/                     # Place real EEG datasets here
│   ├── saved_models/             # Trained model artifacts (.joblib / .pt)
│   └── tests/
│       ├── __init__.py
│       └── test_health.py        # Backend API smoke tests
└── frontend/
    ├── README.md
    ├── package.json
    ├── vite.config.js
    ├── index.html
    ├── .env.example
    └── src/
        ├── main.jsx
        ├── index.css
        ├── App.css
        ├── App.jsx
        ├── services/
        │   └── api.js            # Fetch wrapper for FastAPI backend
        └── components/
            ├── Header.jsx
            ├── StatusCard.jsx
            └── PipelineOverview.jsx
```

---

## Getting Started

### 1. Run the Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt
# Or install all ML dependencies when ready for ML milestones:
# pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- API Root: `http://127.0.0.1:8000/`
- Health Check: `http://127.0.0.1:8000/api/health`
- Interactive Docs (Swagger UI): `http://127.0.0.1:8000/docs`

Run backend tests:

```powershell
cd backend
pytest
```

### 2. Run the Frontend (React + Vite)

Open a new terminal:

```powershell
cd frontend
npm install
npm run dev
```

- Dashboard URL: `http://localhost:5173`

---

## Next Steps (Upcoming Milestones)

1. **EEG Dataset Loading:** Implement MNE-based dataset ingestion (e.g., BCI Competition IV / PhysioNet Motor Imagery EDF/GDF files) without using fake results or mislabeling synthetic data.
2. **EEG Signal Preprocessing:** Bandpass filtering (e.g., mu/beta rhythms 8–30 Hz), artifact handling, epoching, and channel normalization.
3. **MiniRocket + Ridge Classifier:** Feature extraction with `sktime` MiniRocket and Ridge classification with saved `.joblib` artifacts.
4. **CNN-LSTM Model:** PyTorch temporal-spatial CNN + LSTM architecture, training loop, and `.pt` checkpoint saving.
5. **Evaluation & Visualization:** Compute real Accuracy, Precision, Recall, F1-score, and Confusion Matrix data via backend APIs and render interactive Plotly charts in the React dashboard.
