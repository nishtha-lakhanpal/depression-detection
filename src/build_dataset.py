"""Step 1: turn the raw Zenodo CSVs into leak-safe train / val / test sets.

Label = which subreddit the post was written in (1 = r/depression), not a sentiment score.

Leak guards:
  * test set is a later time window (Jan-Apr 2020) than training (Jan-Apr 2018 and 2019)
  * no author appears in more than one split
  * exact duplicate posts are removed
  * mentions of subreddits ("r/depression", "this sub") are masked, so the model can't
    just read the label off the page

    python -m src.build_dataset --task control
    python -m src.build_dataset --task hard --mask keywords
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config

URL_RE = re.compile(r"https?://\S+|www\.\S+")
SUBREF_RE = re.compile(r"/?\br/\w+", re.I)
THIS_SUB_RE = re.compile(r"\b(this|the|that) sub(reddit)?\b", re.I)
KEYWORD_RE = re.compile(r"\b(depress\w*|suicid\w*)\b", re.I)
WS_RE = re.compile(r"\s+")
MAX_POSTS_PER_AUTHOR = 3


def _find_col(columns, *names):
    lower = {c.lower().strip(): c for c in columns}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def read_raw(path: Path, period: str, subreddit: str) -> pd.DataFrame:
    """Read only the 3-4 columns we need from a Zenodo CSV (they also hold ~350 feature columns)."""
    header = pd.read_csv(path, nrows=0).columns
    text_col = _find_col(header, "post", "text", "body", "selftext")
    author_col = _find_col(header, "author", "user", "username")
    date_col = _find_col(header, "date", "created_utc", "timestamp")
    if text_col is None:
        raise ValueError(f"{path.name}: no post/text column. Columns start with: {list(header[:12])}")
    cols = [c for c in (text_col, author_col, date_col) if c]
    df = pd.read_csv(path, usecols=cols, dtype=str, on_bad_lines="skip")
    df = df.rename(columns={text_col: "text"})
    df["author"] = df[author_col] if author_col else pd.NA
    df["date"] = df[date_col] if date_col else pd.NA
    df = df[["text", "author", "date"]]
    df["subreddit"] = subreddit
    df["period"] = period
    return df


def clean_text(s: str, mask: str = "refs") -> str:
    s = URL_RE.sub(" ", s)
    if mask in ("refs", "keywords"):
        s = SUBREF_RE.sub(" [sub] ", s)
        s = THIS_SUB_RE.sub(r"\1 [sub]", s)
    if mask == "keywords":
        s = KEYWORD_RE.sub(" ", s)
    return WS_RE.sub(" ", s).strip()


def clean(df: pd.DataFrame, mask: str) -> pd.DataFrame:
    df = df.dropna(subset=["text"])
    df = df[~df["text"].str.strip().isin(["[removed]", "[deleted]", ""])]
    df = df.assign(text=df["text"].map(lambda s: clean_text(s, mask)))
    df = df[df["text"].str.split().str.len() >= config.MIN_WORDS]
    key = df["text"].str.lower()
    df = df[~key.duplicated()]
    # Deleted/missing authors can't be grouped, so each gets its own id.
    df = df[df["author"] != "AutoModerator"]
    bad = df["author"].isna() | (df["author"] == "[deleted]")
    df.loc[bad, "author"] = [f"_anon_{i}" for i in range(int(bad.sum()))]
    return df


def cap_per_author(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Keep at most a few posts per author, so heavy posters don't dominate."""
    df = df.sample(frac=1.0, random_state=seed)
    return df[df.groupby("author").cumcount() < MAX_POSTS_PER_AUTHOR]


def sample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = []
    for (sub, _period), g in df.groupby(["subreddit", "period"]):
        cap = config.MAX_POSITIVE if sub in config.POSITIVE else config.MAX_PER_NEG_SUBREDDIT
        parts.append(g.sample(n=min(cap, len(g)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def load(raw_dir: Path, subreddits, periods) -> pd.DataFrame:
    frames, missing = [], []
    for sub in subreddits:
        for period in periods:
            path = raw_dir / config.file_name(sub, period)
            if path.exists():
                frames.append(read_raw(path, period, sub))
            else:
                missing.append(path.name)
    if missing:
        print(f"note: {len(missing)} files not found, skipped (e.g. {missing[:3]})")
    if not frames:
        raise FileNotFoundError(f"No CSVs in {raw_dir}. Run scripts/download_rmhd.py first.")
    return pd.concat(frames, ignore_index=True)


def build(task: str, mask: str, raw_dir: Path = config.RAW_DIR, out_dir: Path = config.PROC_DIR,
          seed: int = config.SEED) -> dict:
    negatives = config.CONTROL if task == "control" else config.OTHER_MH
    subs = config.POSITIVE + negatives
    df = load(raw_dir, subs, config.TRAIN_PERIODS + [config.TEST_PERIOD])
    df = clean(df, mask)
    df["label"] = df["subreddit"].isin(config.POSITIVE).astype(int)

    train_pool = df[df["period"].isin(config.TRAIN_PERIODS)]
    test = df[df["period"] == config.TEST_PERIOD]

    train_pool = sample(cap_per_author(train_pool, seed), seed)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_idx, va_idx = next(gss.split(train_pool, groups=train_pool["author"]))
    train, val = train_pool.iloc[tr_idx], train_pool.iloc[va_idx]

    seen = set(train_pool["author"])
    test = test[~test["author"].isin(seen)]
    test = sample(cap_per_author(test, seed), seed)

    assert not (set(train["author"]) & set(val["author"]))
    assert not (set(train_pool["author"]) & set(test["author"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part = part.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        part.to_parquet(out_dir / f"{task}_{mask}_{name}.parquet", index=False)
        stats[name] = {"rows": len(part), "positive_rate": round(float(part["label"].mean()), 3),
                       "authors": int(part["author"].nunique())}
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["control", "hard"], default="control")
    ap.add_argument("--mask", choices=["none", "refs", "keywords"], default="refs")
    args = ap.parse_args()
    stats = build(args.task, args.mask)
    print(pd.DataFrame(stats).T.to_string())
    print(f"saved to {config.PROC_DIR}")


if __name__ == "__main__":
    main()
