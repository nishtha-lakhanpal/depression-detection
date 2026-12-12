import numpy as np

from src.metrics import best_threshold, report


def test_perfect_scores():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    r = report(y, s, best_threshold(y, s))
    assert r["f1"] == 1.0 and r["roc_auc"] == 1.0


def test_threshold_in_range():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.random(200)
    t = best_threshold(y, s)
    assert 0 <= t <= 1
