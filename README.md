# Hand Gesture Recognition System

A modular, reproducible hand gesture recognition pipeline with a Streamlit web app. Supports image upload prediction, live webcam inference, training, and evaluation.

## Setup

### 1. Create virtual environment

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## Generate Toy Data

Create a tiny dataset for sanity checking:

```bash
python scripts/make_toy_dataset.py
```

This creates:

```
data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

Default classes: `palm`, `fist`, `thumbs_up`, `thumbs_down`, `peace`, `okay` (configurable in `src/config.py`).

## Train Model

### From command line

```bash
python -m src.train_tf
```

### From Streamlit app

Run the app (see below) and use the **Train** page.

Training saves:

- Checkpoints to `outputs/checkpoints/<run_name>/`
- History CSV and training curves to `outputs/reports/`
- `run_config.json` for reproducibility

## Export Model

After training, export the best checkpoint to SavedModel format:

```python
from pathlib import Path
from src.export import export_model
from src.data.dataloader_tf import discover_classes
from src.config import TRAIN_DIR

labels = discover_classes(TRAIN_DIR)
export_model(Path("outputs/checkpoints/<run_name>/best.keras"), labels)
```

Or use the **Train** page, which auto-exports after training.

Exported artifacts:

- `outputs/exported_model/model.keras` — Keras model (or SavedModel if using legacy export)
- `outputs/exported_model/labels.json` — class labels

## Run App

```bash
streamlit run app/streamlit_app.py
```

Pages:

- **Home** — Quick start and overview
- **Predict** — Upload image → get gesture label, confidence, top-k probabilities
- **Train** — Run training from UI
- **Evaluate** — Run evaluation, view confusion matrix and classification report
- **Live Webcam** — Instructions for webcam script

## Run Webcam (Standalone)

Streamlit cannot display real-time webcam; use the OpenCV script:

```bash
python src/realtime_webcam.py
```

- Opens a window with webcam feed
- Overlays predicted label, confidence, and FPS
- Press **q** to quit

## Project Structure

```
.
├── src/
│   ├── config.py
│   ├── utils/ (seed, io, viz)
│   ├── data/ (dataloader_tf, augmentations)
│   ├── models/ (cnn_tf)
│   ├── train_tf.py
│   ├── eval_tf.py
│   ├── tune_tf.py
│   ├── export.py
│   ├── inference/ (predict, preprocess)
│   └── realtime_webcam.py
├── app/
│   ├── streamlit_app.py
│   └── pages/ (1_Predict, 2_Train_Model, 3_Evaluate_Model, 4_Live_Webcam)
├── scripts/
│   ├── make_toy_dataset.py
│   └── run_experiment.sh
├── outputs/
│   ├── checkpoints/
│   ├── exported_model/
│   └── reports/
├── requirements.txt
└── README.md
```

## Reproducibility

- Global seeds set for Python, NumPy, TensorFlow (`src/utils/seed.py`)
- `run_config.json` saved per run
- Training history saved to CSV
- Confusion matrix and `classification_report.txt` saved on evaluation

## Accuracy Tuning

- Run hyperparameter tuning: `python -m src.tune_tf` (saves `tuning_results.csv`)
- Adjust `EPOCHS`, `LEARNING_RATE`, `BATCH_SIZE` in `src/config.py`
- Add more data or augmentations in `src/data/augmentations.py`

## Constraints

- Runs on CPU by default (TensorFlow will use GPU if available)
- Uses relative paths only
- Clear errors if model or data is missing
