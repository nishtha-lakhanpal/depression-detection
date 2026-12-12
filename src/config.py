"""Paths and dataset settings for the depression detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"          # Zenodo CSVs go here
PROC_DIR = ROOT / "data" / "processed"   # train/val/test parquet files
RESULTS_DIR = ROOT / "results"

ZENODO_RECORD = "3941387"  # Reddit Mental Health Dataset (Low et al., 2020), PDDL licence
ZENODO_URL = "https://zenodo.org/records/" + ZENODO_RECORD + "/files/{name}?download=1"

POSITIVE = ["depression"]

# Not mental-health related: the easy control set.
CONTROL = ["conspiracy", "divorce", "fitness", "guns", "jokes", "legaladvice",
           "meditation", "parenting", "personalfinance", "relationships", "teaching"]

# Other mental-health communities: the hard control set. Tells "depressed" apart from
# "distressed in general". suicidewatch is left out of both sets because its posts
# overlap heavily with depression and would be noisy negatives.
OTHER_MH = ["addiction", "adhd", "alcoholism", "anxiety", "autism", "bipolarreddit", "bpd",
            "edanonymous", "healthanxiety", "lonely", "mentalhealth", "ptsd",
            "schizophrenia", "socialanxiety"]

# Zenodo file names use this capitalisation.
FILE_NAMES = {"edanonymous": "EDAnonymous", "covid19_support": "COVID19_support"}

TRAIN_PERIODS = ["2018", "2019"]   # Jan 1 - Apr 20 of each year
TEST_PERIOD = "post"               # Jan 1 - Apr 20, 2020: later in time than all training data

MIN_WORDS = 20
MAX_PER_NEG_SUBREDDIT = 2000   # per period, so no single control subreddit dominates
MAX_POSITIVE = 15000           # per period
SEED = 42


def file_name(subreddit: str, period: str) -> str:
    sub = FILE_NAMES.get(subreddit, subreddit)
    return f"{sub}_{period}_features_tfidf_256.csv"
