"""Step 4a: are the predicted probabilities trustworthy?

A score of 0.8 should mean "about 80% of posts like this are from r/depression". Class weights and
fine-tuning usually break that. This fits two calibrators on the validation scores and checks them
on test:
  * Platt scaling (logistic regression on the score's log-odds)
  * isotonic regression

It picks up every model whose scores are in results/:
  results/<task>_<mask>_val_scores.csv / _test_scores.csv           (from src.baseline)
  results/<task>_<mask>_<model>_val_scores.csv / _test_scores.csv   (from the Colab notebook)

    python -m src.calibrate --task hard --mask keywords
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss  # noqa: E402

from src import config  # noqa: E402

SKIP = {"label", "sentiment_only"}  # sentiment polarity isn't a probability to begin with


def ece(y, p, bins=15) -> float:
    """Expected calibration error: average gap between confidence and accuracy, weighted by bin size."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(_logit(p), y)
        return self

    def predict(self, p):
        return self.m.predict_proba(_logit(p))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def predict(self, p):
        return self.m.predict(p)


def scores_metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"brier": float(brier_score_loss(y, p)), "ece": ece(y, p), "log_loss": float(log_loss(y, p))}


def load_scores(task, mask):
    """Return {model: (y_val, s_val, y_test, s_test)} for every score file pair found."""
    out = {}
    for val_path in sorted(config.RESULTS_DIR.glob(f"{task}_{mask}*_val_scores.csv")):
        test_path = val_path.with_name(val_path.name.replace("_val_scores", "_test_scores"))
        if not test_path.exists():
            continue
        v, t = pd.read_csv(val_path), pd.read_csv(test_path)
        for col in v.columns:
            if col not in SKIP and col in t.columns:
                out[col] = (v["label"].values, v[col].values, t["label"].values, t[col].values)
    return out


def reliability_plot(curves, path, bins=10):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="perfect")
    edges = np.linspace(0, 1, bins + 1)
    for name, (y, p) in curves.items():
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
        xs = [p[idx == b].mean() for b in range(bins) if (idx == b).any()]
        ys = [y[idx == b].mean() for b in range(bins) if (idx == b).any()]
        ax.plot(xs, ys, marker="o", lw=1.5, label=name)
    ax.set_xlabel("predicted probability of depression")
    ax.set_ylabel("actual share of r/depression posts")
    ax.set_title("Reliability on the test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(task, mask):
    data = load_scores(task, mask)
    if not data:
        raise FileNotFoundError(f"No score files for {task}_{mask} in {config.RESULTS_DIR}. "
                                "Run src.baseline first.")
    results, curves = {}, {}
    for model, (yv, sv, yt, st) in data.items():
        row = {"raw": scores_metrics(yt, st)}
        curves[f"{model} (raw)"] = (yt, st)
        for name, cls in (("platt", Platt), ("isotonic", Isotonic)):
            cal = cls().fit(sv, yv)
            pt = cal.predict(st)
            row[name] = scores_metrics(yt, pt)
            if name == "platt":
                curves[f"{model} (Platt)"] = (yt, pt)
        results[model] = row
    config.RESULTS_DIR.mkdir(exist_ok=True)
    reliability_plot(curves, config.RESULTS_DIR / f"{task}_{mask}_reliability.png")
    (config.RESULTS_DIR / f"{task}_{mask}_calibration.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["control", "hard"], default="hard")
    ap.add_argument("--mask", choices=["none", "refs", "keywords"], default="keywords")
    args = ap.parse_args()
    res = run(args.task, args.mask)
    rows = {(m, k): v for m, r in res.items() for k, v in r.items()}
    print("Test set calibration (lower is better; calibrators fitted on val):")
    print(pd.DataFrame(rows).T.round(4).to_string())
    print(f"plot: results/{args.task}_{args.mask}_reliability.png")


if __name__ == "__main__":
    main()
