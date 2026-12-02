# ML Modules Roadmap

This folder is reserved for the NeuroMind AI Motor Imagery EEG classification pipeline:

1. `dataset_loader.py` — MNE-based real EEG dataset loader
2. `preprocessing.py` — Bandpass filtering, epoching, and NumPy normalization
3. `minirocket_model.py` — `sktime` MiniRocket + `scikit-learn` Ridge classifier
4. `cnn_lstm_model.py` — PyTorch CNN-LSTM neural network architecture & trainer
5. `evaluation.py` — Accuracy, precision, recall, F1-score, and confusion matrix computation
