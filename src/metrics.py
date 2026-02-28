from collections import Counter

# Compute accuracy: proportion of correct predictions
def accuracy(y_true, y_pred):
    if not y_true:  # Handle empty list
        return 0.0
    correct = sum(t == p for t, p in zip(y_true, y_pred))  # Count matches
    return correct / len(y_true)  # Divide by total number of samples


# Compute precision for a given positive class
def precision(y_true, y_pred, positive=1):
    # True positives: predicted positive and actually positive
    tp = sum((t == p == positive) for t, p in zip(y_true, y_pred))
    # False positives: predicted positive but actually not
    fp = sum((p == positive and t != positive) for t, p in zip(y_true, y_pred))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0  # Avoid division by zero


# Compute recall for a given positive class
def recall(y_true, y_pred, positive=1):
    # True positives: predicted positive and actually positive
    tp = sum((t == p == positive) for t, p in zip(y_true, y_pred))
    # False negatives: actually positive but predicted not positive
    fn = sum((t == positive and p != positive) for t, p in zip(y_true, y_pred))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Avoid division by zero


# Compute F1-score for a given positive class
def f1_score(y_true, y_pred, positive=1):
    p = precision(y_true, y_pred, positive)  # Get precision
    r = recall(y_true, y_pred, positive)     # Get recall
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0  # Harmonic mean, handle zero


# Compute confusion matrix
def confusion_matrix(y_true, y_pred, labels=None):
    # Determine all unique labels if not provided
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    
    # Map each label to an index in matrix
    label_idx = {label: i for i, label in enumerate(labels)}
    size = len(labels)
    
    # Initialize empty matrix
    matrix = [[0] * size for _ in range(size)]
    
    # Fill the matrix: row = true label, column = predicted label
    for t, p in zip(y_true, y_pred):
        matrix[label_idx[t]][label_idx[p]] += 1
    
    return matrix