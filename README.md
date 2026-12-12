# Depression detection from Reddit posts

Classifies whether a Reddit post was written in r/depression, using labels that come from the
community a post was written in, not from a sentiment score.

> **Not a diagnostic tool.** A subreddit label is a proxy: posting in r/depression is not a diagnosis,
> and many depressed people never post there. This is a research and learning project.

## Why the labels changed
The first version labelled posts with TextBlob polarity and trained XGBoost on those labels, reaching
93% accuracy. That measures how well XGBoost copies TextBlob, and sad is not the same as depressed.
`src/baseline.py` reruns that setup and scores it against real labels to show the gap.

## Data
[Reddit Mental Health Dataset](https://zenodo.org/records/3941387) (Low et al., 2020, JMIR),
public domain licence. Positive: r/depression. Controls: 11 non-mental-health subreddits
(`--task control`) or 14 other mental-health subreddits (`--task hard`).

Leak guards: test set is a later time window (2020 vs 2018-2019), no author is in two splits,
subreddit mentions are masked, duplicates and removed posts are dropped.

## Run
```bash
pip install -r requirements.txt
python scripts/download_rmhd.py --set core
python -m src.build_dataset --task control
python -m src.baseline --task control
pytest -q
```
Then `python -m src.calibrate`, `python -m src.explain` and `python app.py` for the demo, and `notebooks/finetune_transformer.ipynb` on Colab for the transformer (see STEPS.md, Day 5).

## Results

Test set: Jan-Apr 2020 posts from users never seen in training (36k posts, 42% r/depression).
Scores are for the depressed class, with the threshold picked on the validation set.

**r/depression vs 11 non-mental-health subreddits** (`--task control`)

| model | precision | recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- |
| TextBlob sentiment alone | 0.436 | 0.928 | 0.593 | 0.545 |
| Old setup: TextBlob labels + BoW + XGBoost | 0.588 | 0.504 | 0.543 | 0.617 |
| TF-IDF + XGBoost | 0.937 | 0.953 | 0.945 | 0.987 |
| TF-IDF + logistic regression | 0.929 | 0.966 | **0.947** | 0.989 |

The old setup agrees with TextBlob on 87.7% of test posts but finds only half of the real
r/depression posts. TextBlob calls just 46% of r/depression posts negative.

**Robustness** (TF-IDF + logistic regression, test F1 for the depressed class)

| setting | F1 | PR-AUC | sentiment-only F1 |
| --- | --- | --- | --- |
| control subreddits | 0.947 | 0.989 | 0.593 |
| control, "depress*"/"suicid*" deleted | 0.938 | 0.986 | 0.590 |
| other mental-health subreddits, words deleted (**hard**) | **0.766** | 0.823 | 0.539 |

Deleting the words people use to name their condition costs only 0.009 F1, so the model reads more
than the label word. Against other mental-health communities F1 drops to 0.766, which is the
honest "depression, not general distress" number. Sentiment alone is no better than flagging every
post there. Caveat: deleting a word can leave a trace bigram ("my is"), so the masked numbers are a
slight overestimate.

**Transformer** (hard setting: other mental-health subreddits, label words deleted)

| model | precision | recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- |
| TextBlob sentiment alone | 0.369 | 0.998 | 0.539 | 0.396 |
| TF-IDF + logistic regression | 0.697 | 0.848 | 0.766 | 0.823 |
| DistilRoBERTa (fine-tuned, 2 epochs, T4) | 0.765 | 0.871 | **0.814** | 0.878 |

DistilRoBERTa gains +0.049 F1 over TF-IDF (paired bootstrap 95% CI 0.044 to 0.053, 1,000 resamples
of the 40.6k test posts).

**Calibration** (TF-IDF + LR, hard setting, calibrators fitted on val): Platt scaling halves the
expected calibration error, from 0.061 to 0.032 (Brier 0.130 to 0.126), so a predicted 70% means
close to 70%.

**Where it gets confused** (false-positive rate by source subreddit): r/lonely 58%, r/mentalhealth
50%, r/bpd 24%, r/bipolarreddit 23%, down to r/healthanxiety 5%. The model mixes up depression with
loneliness and general mental-health talk, which overlap clinically too. It rarely confuses it with
health anxiety, ADHD or autism. See `results/hard_keywords_errors.md` and `_explanations.html`.

## Roadmap
- [x] Real labels and leak-safe splits
- [x] Baselines: sentiment only, TF-IDF + LR, TF-IDF + XGBoost, old TextBlob setup
- [x] Fine-tune DistilRoBERTa (`notebooks/finetune_transformer.ipynb`)
- [ ] MentalRoBERTa
- [x] Calibration (Platt / isotonic) and word-level explanations (linear SHAP), error analysis by subreddit
- [x] Safety: crisis-language check shows helpline info before any score; human review, never automatic action ([ETHICS.md](ETHICS.md))
- [x] Local Gradio demo (`python app.py`)
- Early detection was dropped: about 97% of users have a single post in this dataset, so there is no history to detect "early" from.
