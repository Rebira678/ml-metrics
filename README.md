# ML Metrics Library

A small Python library to compute classification metrics: accuracy, precision, recall, F1-score, and confusion matrix.

## Installation

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## Run Tests

python -m pytest -v

## Example Usage

```python
from src.metrics import accuracy, f1_score

y_true = [1,0,1,1]
y_pred = [1,0,0,1]

print("Accuracy:", accuracy(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))