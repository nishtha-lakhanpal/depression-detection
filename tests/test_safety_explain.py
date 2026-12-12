import numpy as np
import pandas as pd
import pytest

from src.safety import crisis_matches, needs_helpline


@pytest.mark.parametrize("text", [
    "I just want to kill myself", "thinking about ending it all tonight", "I'm suicidal",
    "everyone would be better off without me", "I don't want to wake up tomorrow",
])
def test_crisis_detected(text):
    assert needs_helpline(text)


@pytest.mark.parametrize("text", [
    "I killed it at the gym today", "this traffic is killing me", "the movie ending was sad",
])
def test_no_false_alarm_on_everyday_phrases(text):
    assert crisis_matches(text) == []


def test_explainer_end_to_end(tmp_path, monkeypatch):
    from scripts.make_synthetic import main as make_synthetic
    from src import build_dataset, config, explain

    raw, proc, res = tmp_path / "raw", tmp_path / "proc", tmp_path / "res"
    make_synthetic(raw, n=60)
    build_dataset.build("hard", "keywords", raw_dir=raw, out_dir=proc)
    monkeypatch.setattr(config, "PROC_DIR", proc)
    monkeypatch.setattr(config, "RESULTS_DIR", res)
    res.mkdir()
    exp = explain.build("hard", "keywords")
    p = exp.prob(["hopeless empty tired numb worthless alone nothing matters i the a to and my it is"])
    assert 0 <= p[0] <= 1 and p[0] > exp.threshold
    top = [t for t, v in exp.contributions("hopeless empty numb and the day", top=5)]
    assert "hopeless" in top
    fp = explain.write_reports(exp, "hard", "keywords")
    assert (res / "hard_keywords_explanations.html").exists()
    assert fp["false_positive_rate"].between(0, 1).all()


def test_calibration_improves_ece():
    from src.calibrate import Platt, ece
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    raw = 1 / (1 + np.exp(-(y * 2 - 1) * 4 - rng.normal(0, 2, 4000)))  # overconfident scores
    cal = Platt().fit(raw[:2000], y[:2000])
    assert ece(y[2000:], cal.predict(raw[2000:])) < ece(y[2000:], raw[2000:])
