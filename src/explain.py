"""Step 4b: why does the model flag a post, and where does it go wrong?

Trains the TF-IDF + logistic regression model (same settings as src.baseline), calibrates it on val
with Platt scaling, and writes:
  models/<task>_<mask>_lr.joblib           model bundle used by the demo app
  results/<task>_<mask>_explanations.html  posts with each word coloured by its contribution
  results/<task>_<mask>_errors.md          false-positive rate by source subreddit, top terms

Word contributions are linear SHAP values: for a linear model with independent features the SHAP
value of word j is coef_j * (x_j - mean(x_j)), which is exact, so no `shap` package is needed.

    python -m src.explain --task hard --mask keywords
"""
import argparse
import html

import joblib
import numpy as np
import pandas as pd

from src import config
from src.baseline import fit_tfidf_lr, load_split
from src.build_dataset import clean_text
from src.calibrate import Platt
from src.metrics import best_threshold

MODELS_DIR = config.ROOT / "models"


class Explainer:
    """Everything the demo needs: cleaning, vectoriser, model, calibrator, threshold."""

    def __init__(self, vec, lr, platt, threshold, mask, mean_x):
        self.vec, self.lr, self.platt, self.threshold, self.mask = vec, lr, platt, threshold, mask
        self.mean_x = mean_x
        self.names = np.array(vec.get_feature_names_out())
        self.coef = lr.coef_.ravel()

    def prob(self, texts):
        raw = self.lr.predict_proba(self.vec.transform([clean_text(t, self.mask) for t in texts]))[:, 1]
        return self.platt.predict(raw)

    def contributions(self, text, top=12):
        """[(term, shap value)] for terms present in the post, biggest effect first."""
        x = self.vec.transform([clean_text(text, self.mask)])
        idx = x.indices
        phi = self.coef[idx] * (x.data - self.mean_x[idx])
        order = np.argsort(-np.abs(phi))[:top]
        return [(self.names[idx[i]], float(phi[i])) for i in order]


def build(task, mask):
    tr, va = load_split(task, mask, "train"), load_split(task, mask, "val")
    vec, lr = fit_tfidf_lr(tr["text"], tr["label"].values)
    raw_val = lr.predict_proba(vec.transform(va["text"]))[:, 1]
    platt = Platt().fit(raw_val, va["label"].values)
    thr = best_threshold(va["label"].values, platt.predict(raw_val))
    mean_x = np.asarray(vec.transform(tr["text"]).mean(axis=0)).ravel()
    return Explainer(vec, lr, platt, thr, mask, mean_x)


def _highlight(text, contribs):
    weights = {}
    for term, v in contribs:
        for w in term.split():
            weights[w] = weights.get(w, 0.0) + v
    scale = max((abs(v) for v in weights.values()), default=1.0) or 1.0
    out = []
    for w in text.split():
        v = weights.get(w.lower().strip(".,!?;:'\"()"), 0.0)
        a = min(abs(v) / scale, 1.0) * 0.6
        color = f"rgba(220,50,47,{a:.2f})" if v > 0 else f"rgba(38,139,210,{a:.2f})"
        out.append(f'<span style="background:{color}">{html.escape(w)}</span>' if v else html.escape(w))
    return " ".join(out)


def write_reports(exp, task, mask, n=8):
    te = load_split(task, mask, "test")
    p = exp.prob(te["text"].tolist())
    te = te.assign(prob=p, pred=(p >= exp.threshold).astype(int))
    groups = {
        "Correctly flagged (r/depression)": te[(te.label == 1) & (te.pred == 1)].nlargest(n, "prob"),
        "False alarms: flagged but from another subreddit": te[(te.label == 0) & (te.pred == 1)].nlargest(n, "prob"),
        "Missed: r/depression posts the model scored low": te[(te.label == 1) & (te.pred == 0)].nsmallest(n, "prob"),
    }
    parts = [f"<h1>Explanations: {task} / {mask}</h1>",
             "<p>Red words push towards r/depression, blue words away (linear SHAP values). "
             f"Threshold {exp.threshold:.2f} on calibrated probability.</p>"]
    for title, g in groups.items():
        parts.append(f"<h2>{html.escape(title)}</h2>")
        for _, r in g.iterrows():
            text = r.text if len(r.text) < 1200 else r.text[:1200] + " ..."
            c = exp.contributions(r.text, top=25)
            parts.append(f"<div style='border:1px solid #ccc;padding:8px;margin:8px 0'>"
                         f"<b>p = {r.prob:.2f}</b> · source r/{html.escape(r.subreddit)}<br>"
                         f"{_highlight(text, c)}</div>")
    page = "<html><meta charset='utf-8'><body style='font-family:sans-serif;max-width:900px'>" + \
        "".join(parts) + "</body></html>"
    (config.RESULTS_DIR / f"{task}_{mask}_explanations.html").write_text(page, encoding="utf-8")

    neg = te[te.label == 0]
    fp = neg.groupby("subreddit")["pred"].agg(["mean", "size"]).rename(
        columns={"mean": "false_positive_rate", "size": "posts"}).sort_values("false_positive_rate", ascending=False)
    pos = te[te.label == 1]
    order = np.argsort(exp.coef)
    md = [f"# Error analysis: {task} / {mask}", "",
          f"Recall on r/depression: {pos.pred.mean():.3f} ({len(pos)} posts)", "",
          "## False-positive rate by source subreddit", "", fp.round(3).to_markdown(), "",
          "## Strongest terms", "",
          "Towards depression: " + ", ".join(exp.names[order[::-1][:30]]), "",
          "Away from depression: " + ", ".join(exp.names[order[:30]])]
    (config.RESULTS_DIR / f"{task}_{mask}_errors.md").write_text("\n".join(md), encoding="utf-8")
    return fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["control", "hard"], default="hard")
    ap.add_argument("--mask", choices=["none", "refs", "keywords"], default="keywords")
    args = ap.parse_args()
    # Build through the imported module so the saved class is src.explain.Explainer, not
    # __main__.Explainer, otherwise app.py can't load the file.
    from src import explain as module
    exp = module.build(args.task, args.mask)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(exp, MODELS_DIR / f"{args.task}_{args.mask}_lr.joblib")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    fp = write_reports(exp, args.task, args.mask)
    print("False-positive rate by source subreddit (test):")
    print(fp.round(3).to_string())
    print(f"\nsaved models/{args.task}_{args.mask}_lr.joblib, "
          f"results/{args.task}_{args.mask}_explanations.html and _errors.md")


if __name__ == "__main__":
    main()
