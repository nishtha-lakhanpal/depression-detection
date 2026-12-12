"""Write small fake CSVs in the Zenodo layout, so you can test the pipeline before downloading 2 GB.

    python scripts/make_synthetic.py --out data/synthetic
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

DEP = "hopeless empty tired numb worthless alone sleep cry nothing matters pointless exhausted".split()
NEG_MOOD = "angry annoyed bad terrible awful upset sad frustrated".split()
POS_MOOD = "great happy good love fun thanks awesome nice".split()
TOPIC = {s: [f"{s}word{i}" for i in range(12)] for s in config.CONTROL + config.OTHER_MH}
FILLER = "i the a to and my it is was that for on with this have just but so day week".split()


def make_post(rng, sub):
    words = list(rng.choice(FILLER, 18))
    if sub == "depression":
        words += list(rng.choice(DEP, rng.integers(2, 6)))
        words += list(rng.choice(POS_MOOD if rng.random() < 0.3 else NEG_MOOD, 2))
    else:
        words += list(rng.choice(TOPIC[sub], 4))
        words += list(rng.choice(NEG_MOOD if rng.random() < 0.4 else POS_MOOD, 2))
        if rng.random() < 0.1:
            words += list(rng.choice(DEP, 1))
    if rng.random() < 0.1:
        words += ["r/" + sub]
    rng.shuffle(words)
    return " ".join(words)


def main(out: Path, n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    for sub in config.POSITIVE + config.CONTROL + config.OTHER_MH:
        for period in config.TRAIN_PERIODS + [config.TEST_PERIOD]:
            k = n * 3 if sub == "depression" else n
            authors = [f"{sub}_{period}_u{i}" for i in rng.integers(0, k // 2, k)]
            authors[:5] = ["shared_user"] * 5  # same person in several periods/subreddits
            df = pd.DataFrame({
                "subreddit": sub, "author": authors, "date": f"{period}/01/01",
                "post": [make_post(rng, sub) for _ in range(k)],
                "automated_readability_index": rng.normal(size=k),
            })
            df.loc[0, "post"] = "[removed]"
            df.to_csv(out / config.file_name(sub, period), index=False)
    print(f"wrote fake CSVs to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=config.ROOT / "data" / "synthetic")
    main(ap.parse_args().out)
