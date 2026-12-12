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
Then `notebooks/finetune_transformer.ipynb` on Colab for the transformer (see STEPS.md, Day 5).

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

Harder settings (keywords masked, other mental-health subreddits as controls) and the transformer
results are in progress.

## Roadmap
- [x] Real labels and leak-safe splits
- [x] Baselines: sentiment only, TF-IDF + LR, TF-IDF + XGBoost, old TextBlob setup
- [ ] Fine-tune DistilRoBERTa / MentalRoBERTa (Colab notebook ready: `notebooks/finetune_transformer.ipynb`)
- [ ] Early detection from a user's first posts
- [ ] Explanations (SHAP) and calibration
- [ ] Safety: crisis language shows helpline info, human in the loop
