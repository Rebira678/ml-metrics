from collections import Counter

def accuracy(y_true,y_pred):
    if not y_true:
        return 0.0
    
    correct=sum(t==p for t,p in zip(y_true,y_pred))
    return correct/len(y_true)

def precision(y_true,y_pred,positive=1):
    tp = sum((t == p == positive) for t, p in zip(y_true, y_pred))
    fp = sum((p == positive and t != positive) for t, p in zip(y_true, y_pred))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred, positive=1):
    tp = sum((t == p == positive) for t, p in zip(y_true, y_pred))
    fn = sum((t == positive and p != positive) for t, p in zip(y_true, y_pred))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true, y_pred, positive=1):
    p = precision(y_true, y_pred, positive)
    r = recall(y_true, y_pred, positive)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def confusion_matrix(y_true, y_pred, labels=None):
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    label_idx = {label: i for i, label in enumerate(labels)}
    size = len(labels)
    matrix = [[0] * size for _ in range(size)]
    for t, p in zip(y_true, y_pred):
        matrix[label_idx[t]][label_idx[p]] += 1
    return matrix