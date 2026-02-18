#!/bin/bash
# Run full experiment: toy data -> train -> export -> evaluate

set -e
cd "$(dirname "$0")/.."

echo "=== Creating toy dataset ==="
python scripts/make_toy_dataset.py

echo "=== Training ==="
python -m src.train_tf

echo "=== Exporting (using latest checkpoint) ==="
python scripts/export_latest.py

echo "=== Evaluating ==="
python -c "
from src.eval_tf import evaluate_from_saved_model
m = evaluate_from_saved_model(run_name='exported')
print('Accuracy:', m['accuracy'])
"

echo "=== Done ==="
