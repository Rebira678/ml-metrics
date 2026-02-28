
---

# 📝 Step 7 — EXPLANATION.md

```markdown
# Explanation

## What this project does
Computes common classification metrics used in AI/ML evaluation.

## Design decisions
- Functions are small and pure for testability.
- Optional `positive` label for binary metrics.
- Confusion matrix supports multi-class dynamically.

## Why it works
All metrics handle edge cases (empty lists, zero division) and are fully unit-tested.

## Edge case not covered
Extremely large lists may need NumPy for efficiency; current implementation is pure Python.

## How to run tests
Locally: python -m pytest -v  
Docker: docker build -t ml-metrics . && docker run --rm ml-metrics