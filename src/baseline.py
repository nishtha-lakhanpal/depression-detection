"""Step 1-2 baselines on the subreddit-labelled data.

Runs four things and writes results/<task>_<mask>_baseline.json:
  1. sentiment_only : TextBlob polarity as the score. How far does "sad" get you?
  2. tfidf_logreg   : TF-IDF word 1-2 grams + logistic regression
  3. tfidf_xgboost  : TF-IDF + XGBoost (the old model family, now on real labels)
  4. old_setup      : the original project. Labels = TextBlob polarity < 0, Bag-of-Words + XGBoost.
                      Shows the old 93% was agreement with TextBlob, not depression detection.

    python -m src.baseline --task control
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from textblob import TextBlob
from xgboost import XGBClassifier

from src import config
from src.metrics import best_threshold, report


def load_split(task, mask, split):
    return pd.read_parquet(config.PROC_DIR / f"{task}_{mask}_{split}.parquet")


def fit_tfidf_lr(texts, y, max_features=50000):
    """The TF-IDF + logistic regression model. Shared with src/explain.py and the demo app."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=max_features,
                          sublinear_tf=True, strip_accents="unicode")
    X = vec.fit_transform(texts)
    lr = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
    lr.fit(X, y)
    return vec, lr


def polarity(texts) -> np.ndarray:
    return np.array([TextBlob(t).sentiment.polarity for t in texts])


def xgb(seed, n_pos, n_neg, **kw):
    return XGBClassifier(n_estimators=600, learning_rate=0.1, max_depth=6, subsample=0.8,
                         colsample_bytree=0.5, tree_method="hist", eval_metric="aucpr",
                         early_stopping_rounds=40, scale_pos_weight=n_neg / max(n_pos, 1),
                         random_state=seed, n_jobs=-1, **kw)


def top_terms(vec, model, k=25):
    names = np.array(vec.get_feature_names_out())
    coef = model.coef_.ravel()
    order = np.argsort(coef)
    return {"depression": names[order[::-1][:k]].tolist(), "control": names[order[:k]].tolist()}


def run(task, mask, seed=config.SEED, max_features=50000, fast=False):
    tr, va, te = (load_split(task, mask, s) for s in ("train", "val", "test"))
    ytr, yva, yte = tr["label"].values, va["label"].values, te["label"].values
    out = {"task": task, "mask": mask,
           "sizes": {"train": len(tr), "val": len(va), "test": len(te)},
           "test_positive_rate": float(yte.mean())}
    t0 = time.time()

    # 1. sentiment only (lower polarity = more likely depressed)
    pol = {s: polarity(d["text"]) for s, d in (("train", tr), ("val", va), ("test", te))}
    thr = best_threshold(yva, -pol["val"])
    out["sentiment_only"] = report(yte, -pol["test"], thr)
    print(f"sentiment_only done ({time.time() - t0:.0f}s)")

    # 2. TF-IDF + logistic regression
    vec, lr = fit_tfidf_lr(tr["text"], ytr, max_features)
    Xtr, Xva, Xte = vec.transform(tr["text"]), vec.transform(va["text"]), vec.transform(te["text"])
    thr = best_threshold(yva, lr.predict_proba(Xva)[:, 1])
    out["tfidf_logreg"] = report(yte, lr.predict_proba(Xte)[:, 1], thr)
    out["top_terms"] = top_terms(vec, lr)
    print(f"tfidf_logreg done ({time.time() - t0:.0f}s)")
    # Test-set scores, so the transformer notebook can be compared post by post.
    config.RESULTS_DIR.mkdir(exist_ok=True)
    for split, y, X in (("val", yva, Xva), ("test", yte, Xte)):
        pd.DataFrame({"label": y, "sentiment_only": -pol[split],
                      "tfidf_logreg": lr.predict_proba(X)[:, 1]}).to_csv(
            config.RESULTS_DIR / f"{task}_{mask}_{split}_scores.csv", index=False)
    if fast:
        print("--fast: skipping XGBoost and the old setup (about 40 minutes on CPU)")
        return out

    # 3. TF-IDF + XGBoost
    m = xgb(seed, ytr.sum(), len(ytr) - ytr.sum())
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    thr = best_threshold(yva, m.predict_proba(Xva)[:, 1])
    out["tfidf_xgboost"] = report(yte, m.predict_proba(Xte)[:, 1], thr)
    out["tfidf_xgboost"]["best_iteration"] = int(m.best_iteration)
    print(f"tfidf_xgboost done ({time.time() - t0:.0f}s)")

    # 4. The original project: TextBlob labels + Bag-of-Words + XGBoost
    tb = {s: (pol[s] < 0).astype(int) for s in pol}
    bow = CountVectorizer(min_df=3, max_features=max_features)
    Btr, Bva, Bte = bow.fit_transform(tr["text"]), bow.transform(va["text"]), bow.transform(te["text"])
    old = xgb(seed, tb["train"].sum(), len(tb["train"]) - tb["train"].sum())
    old.fit(Btr, tb["train"], eval_set=[(Bva, tb["val"])], verbose=False)
    p_old = old.predict_proba(Bte)[:, 1]
    out["old_setup"] = {
        "accuracy_vs_textblob_labels": float(((p_old >= 0.5) == tb["test"]).mean()),
        "vs_real_labels": report(yte, p_old, 0.5),
        "textblob_says_negative_rate_in_depression": float(tb["test"][yte == 1].mean()),
        "textblob_says_negative_rate_in_control": float(tb["test"][yte == 0].mean()),
    }
    print(f"old_setup done ({time.time() - t0:.0f}s)")
    return out


def summary_table(out) -> pd.DataFrame:
    rows = {k: out[k] for k in ("sentiment_only", "tfidf_logreg", "tfidf_xgboost") if k in out}
    if "old_setup" in out:
        rows["old_setup (TextBlob labels)"] = out["old_setup"]["vs_real_labels"]
    cols = ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    return pd.DataFrame(rows).T[cols].astype(float).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["control", "hard"], default="control")
    ap.add_argument("--mask", choices=["none", "refs", "keywords"], default="refs")
    ap.add_argument("--fast", action="store_true", help="skip XGBoost and the old TextBlob setup")
    args = ap.parse_args()
    out = run(args.task, args.mask, fast=args.fast)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    stem = f"{args.task}_{args.mask}_baseline" + ("_fast" if args.fast else "")
    path = config.RESULTS_DIR / f"{stem}.json"
    path.write_text(json.dumps(out, indent=2))
    table = summary_table(out)
    (config.RESULTS_DIR / f"{stem}.md").write_text(table.to_markdown())
    print("\nTest set, depressed class (threshold picked on val):")
    print(table.to_string())
    if "old_setup" in out:
        o = out["old_setup"]
        print(f"\nOld setup agrees with TextBlob on {o['accuracy_vs_textblob_labels']:.1%} of test posts,")
        print(f"but its F1 for real r/depression posts is {o['vs_real_labels']['f1']:.3f}.")
        print(f"TextBlob calls {o['textblob_says_negative_rate_in_depression']:.0%} of r/depression posts "
              f"negative and {o['textblob_says_negative_rate_in_control']:.0%} of control posts negative.")
    print("\nTop depression terms:", ", ".join(out["top_terms"]["depression"][:15]))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
