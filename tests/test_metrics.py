import pytest
from src.metrics import accuracy,precision,recall,f1_score,confusion_matrix

y_true = [1, 0, 1, 1, 0, 1, 0]
y_pred = [1, 0, 1, 0, 0, 1, 1]

def test_accuracy():
    assert accuracy(y_true, y_pred) == 5/7

def test_precision():
    assert round(precision(y_true, y_pred, positive=1), 2) == 0.75

def test_recall():
    assert round(recall(y_true, y_pred, positive=1), 2) == 0.75

def test_f1_score():
    assert round(f1_score(y_true, y_pred, positive=1), 2) == 0.75

def test_confusion_matrix():
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    assert cm == [[2,1],[1,3]]