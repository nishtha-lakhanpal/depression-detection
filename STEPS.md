# Depression detection v2: step 1 (real labels) step by step

Windows, VS Code, PowerShell. Run every command from the repo root with the venv active
(`.venv\Scripts\activate`). CPU only is fine for this step; the transformer fine-tune comes next, on Colab.

**Why this step matters.** The old project labelled posts with TextBlob sentiment and then trained XGBoost
to predict those labels. 93% accuracy meant "XGBoost can copy TextBlob", not "XGBoost can spot
depression". Sad is not the same as depressed. Here the label is where the post was written:
r/depression (1) vs other subreddits (0), which has nothing to do with TextBlob.

---

## Day 0: setup (20 min)

1. **Folder and venv**
   ```powershell
   cd C:\Projects            # keep it outside OneDrive: the raw data is about 2 GB
   mkdir depression-detection; cd depression-detection
   python -m venv .venv
   .venv\Scripts\activate
   ```
   If your old project already has a GitHub repo, clone it here instead and move the old code into a
   `legacy\` folder, so the history shows the upgrade.
2. **Copy in** every file from the `depression_detection` folder (keep the folder layout:
   `src\`, `scripts\`, `tests\`, `.github\workflows\`).
3. **Install and test**
   ```powershell
   pip install -r requirements.txt
   pytest -q
   ```
   You should see `9 passed`. The tests build a tiny fake dataset, so no download is needed yet.
4. **GitHub** (skip if you cloned an existing repo): on github.com create `depression-detection`, Public,
   no README. Then:
   ```powershell
   git init; git branch -M main
   git remote add origin https://github.com/nishtha-lakhanpal/depression-detection.git
   git add .; git commit -m "Step 1 scaffold: subreddit labels, leak-safe splits, tests"
   git push -u origin main
   ```

---

## Day 1: get the data (30-60 min, mostly waiting)

Dataset: **Reddit Mental Health Dataset** (Low et al., 2020, JMIR), on Zenodo, public domain licence
(re-use also falls under Reddit's terms). Posts from 28 subreddits, with author and date.
https://zenodo.org/records/3941387

```powershell
python scripts\download_rmhd.py --set core
```
This downloads r/depression plus 11 non-mental-health subreddits for Jan-Apr 2018, 2019 and 2020
(about 1.9 GB into `data\raw\`). If it stops, run it again: finished files are skipped.

If the download is blocked, download the same files by hand from the Zenodo page (names look like
`depression_2019_features_tfidf_256.csv`) and drop them into `data\raw\`.

Optional, for the harder task (depression vs other mental-health subreddits, about 0.9 GB more):
```powershell
python scripts\download_rmhd.py --set hard
```

---

## Day 2: build the dataset (10 min)

```powershell
python -m src.build_dataset --task control
```
You should see a table with rows for `train`, `val`, `test`, a positive rate around 0.4, and
`saved to ...data\processed`.

What it does, so you can explain it in an interview:
- **Label** = subreddit. 1 = r/depression, 0 = control subreddits.
- **Test is later in time:** train on Jan-Apr 2018 and 2019, test on Jan-Apr 2020.
- **No user in two splits**, so the model can't win by recognising someone's writing style.
- **At most 3 posts per user**, so a few heavy posters don't dominate.
- **Masks subreddit mentions** ("r/depression", "this sub"), which would give the label away.
- Drops `[removed]` posts, duplicates, bots and posts under 20 words.

If it errors with "no post/text column", send me the column list it prints.

---

## Day 3: baselines (20-40 min on CPU)

```powershell
python -m src.baseline --task control
```
It prints a table for the test set, scored on the **depressed class** (precision, recall, F1, PR-AUC),
plus this check:

> Old setup agrees with TextBlob on ~9x% of test posts, but its F1 for real r/depression posts is ...

That sentence is the story of the upgrade: the old pipeline reproduces its high accuracy against
TextBlob, and the new numbers show what it actually catches.

Rows:
| row | what it is |
| --- | --- |
| `sentiment_only` | TextBlob polarity alone as a detector. How far "sad" gets you |
| `tfidf_logreg` | TF-IDF 1-2 grams + logistic regression |
| `tfidf_xgboost` | TF-IDF + XGBoost: your old model family, now on real labels |
| `old_setup (TextBlob labels)` | the original project, scored against real labels |

Results go to `results\control_refs_baseline.json` and `.md`. **Send me the printed output.**
It also prints the top "depression" words. If they look like giveaways (a subreddit name, a bot
phrase), tell me and we'll mask them.

Commit:
```powershell
git add .; git commit -m "Baselines on subreddit labels: sentiment, TF-IDF+LR, TF-IDF+XGBoost, old setup"; git push
```

---

## Day 4: the honest numbers (about 15 min on CPU)

Your first run showed the top "depression" words are *depression, depressed, suicide*. So part of
the 0.947 F1 comes from people naming their condition, and the control subreddits (fitness, jokes...)
are easy to tell apart by topic. These runs check both. `--fast` skips XGBoost and the old setup
(LogReg was as good, and those two took 40 minutes):

```powershell
python -m src.baseline --task control --fast
python -m src.build_dataset --task control --mask keywords
python -m src.baseline --task control --mask keywords --fast
python scripts\download_rmhd.py --set hard
python -m src.build_dataset --task hard --mask keywords
python -m src.baseline --task hard --mask keywords --fast
```
- The first line just re-saves the control scores for the Colab comparison. It writes to
  `*_baseline_fast.json`, so your full Day 3 results stay as they are.
- `--mask keywords` hides "depress*" and "suicid*". If F1 barely drops, the model reads more than labels.
- `--task hard` compares r/depression with anxiety, ADHD, lonely, PTSD and other mental-health
  subreddits. It needs the extra 0.9 GB download. Expect a clearly lower F1: this is the number that
  says "depression, not just distress".

**Send me the three printed tables.**

---

## Day 5: fine-tune a transformer on Colab (about 1 hour, mostly GPU time)

1. Zip the data and baseline scores for one setting (start with `hard` + `keywords`):
   ```powershell
   Compress-Archive -Force -DestinationPath processed.zip -Path data\processed\hard_keywords_*.parquet, results\hard_keywords_*_scores.csv
   ```
2. Open https://colab.research.google.com, **File > Upload notebook**, choose
   `notebooks\finetune_transformer.ipynb`.
3. **Runtime > Change runtime type > T4 GPU**.
4. In the first code cell set `TASK = "hard"` and `MASK = "keywords"`. Keep `MODEL_NAME = "distilroberta-base"` for the first run.
5. **Runtime > Run all**. Upload `processed.zip` when asked. About 15-20 min later a results zip downloads.
6. For MentalRoBERTa (a RoBERTa pre-trained on Reddit mental-health posts): accept its terms at
   https://huggingface.co/mental/mental-roberta-base, make a read token at
   https://huggingface.co/settings/tokens, set `MODEL_NAME = "mental/mental-roberta-base"`, and Run all
   again. It asks for the token. It takes about 40 min.

Put the downloaded zips' contents in `results\`, then **send me the printed tables**. The notebook
prints each model's test F1, plus the F1 gain over TF-IDF with a 95% interval, so we know if the
gain is real.

Commit:
```powershell
git add .; git commit -m "Keyword-masked and hard-control baselines; transformer fine-tune notebook"; git push
```

---

## Day 6: explanations and calibration (about 10 min on CPU)

Copy in: `src\calibrate.py`, `src\explain.py`, `src\safety.py`, `src\baseline.py`, `app.py`,
`ETHICS.md`, `requirements.txt`, `.gitignore`, `tests\test_safety_explain.py`,
`notebooks\finetune_transformer.ipynb`.

```powershell
cd C:\Projects\depression-detection
$py = ".venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pytest -q
& $py -m src.calibrate --task hard --mask keywords
& $py -m src.explain --task hard --mask keywords
```
- `pytest` should say `19 passed`.
- `calibrate` prints Brier score, ECE and log loss before and after calibration, and saves
  `results\hard_keywords_reliability.png`. Lower is better. ECE is the average gap between
  "the model says 70%" and "70% of those posts really are from r/depression".
- `explain` prints the false-positive rate per source subreddit (which communities get confused with
  depression), and saves `results\hard_keywords_explanations.html`. Open it in your browser: each
  word is coloured by how much it pushed the score up (red) or down (blue).

**Send me both printed tables.**

---

## Day 7: the demo (10 min)

```powershell
& $py app.py
```
Open http://127.0.0.1:7860 in your browser and try a few posts. Try one with crisis language
(for example "I want to end it all"): the helpline message must appear above the score.
Press Ctrl+C in PowerShell to stop it. Read `ETHICS.md`, as interviewers often ask about this.

Commit:
```powershell
git add .; git commit -m "Calibration, word-level explanations, safety check and Gradio demo"; git push
```

Optional: when you run MentalRoBERTa on Colab, the notebook now also saves val scores. Put its
results in `results\` and rerun `src.calibrate`: it will calibrate the transformer too.
