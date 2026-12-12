import pandas as pd
import pytest

from scripts.make_synthetic import main as make_synthetic
from src import config
from src.build_dataset import build, clean_text


def test_masks_subreddit_mentions():
    s = clean_text("Long time lurker on r/depression and /r/Anxiety, this subreddit helps", "refs")
    assert "depression" not in s.lower() and "anxiety" not in s.lower()
    assert "[sub]" in s


def test_keyword_mask():
    s = clean_text("I feel so depressed and suicidal lately", "keywords")
    assert "depress" not in s and "suicid" not in s


def test_urls_removed():
    assert "http" not in clean_text("see https://example.com/x for more", "none")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    out = tmp_path_factory.mktemp("proc")
    make_synthetic(raw, n=60)
    stats = build("control", "refs", raw_dir=raw, out_dir=out)
    parts = {s: pd.read_parquet(out / f"control_refs_{s}.parquet") for s in ("train", "val", "test")}
    return stats, parts


def test_splits_are_author_disjoint(built):
    _, p = built
    tr, va, te = (set(p[s]["author"]) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_test_is_later_period(built):
    _, p = built
    assert set(p["test"]["period"]) == {config.TEST_PERIOD}
    assert set(p["train"]["period"]) <= set(config.TRAIN_PERIODS)


def test_no_removed_posts_or_subreddit_names(built):
    _, p = built
    allt = pd.concat(p.values())
    assert not allt["text"].str.contains(r"\[removed\]|r/", regex=True).any()
    assert allt["label"].isin([0, 1]).all()
    assert allt["text"].str.lower().is_unique


def test_both_classes_present(built):
    stats, _ = built
    for s in stats.values():
        assert 0 < s["positive_rate"] < 1
