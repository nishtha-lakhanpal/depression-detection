"""Download the Reddit Mental Health Dataset CSVs from Zenodo into data/raw/.

    python scripts/download_rmhd.py --set core   # depression + 11 control subreddits (~1.9 GB)
    python scripts/download_rmhd.py --set hard   # + 14 other mental-health subreddits (~0.9 GB more)

Files that already exist are skipped, so you can stop and re-run it.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

MISSING = {("edanonymous", "2018")}  # not published on Zenodo


def wanted(which: str):
    subs = config.POSITIVE + config.CONTROL
    if which == "hard":
        subs = subs + config.OTHER_MH
    for sub in subs:
        for period in config.TRAIN_PERIODS + [config.TEST_PERIOD]:
            if (sub, period) not in MISSING:
                yield config.file_name(sub, period)


def download(name: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    url = config.ZENODO_URL.format(name=name)
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {name}: {done / total:6.1%}", end="", flush=True)
    tmp.replace(dest)
    print(f"\r  {name}: done ({done / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["core", "hard"], default="core")
    args = ap.parse_args()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    names = list(wanted(args.set))
    for i, name in enumerate(names, 1):
        dest = config.RAW_DIR / name
        if dest.exists():
            print(f"[{i}/{len(names)}] skip {name} (already there)")
            continue
        print(f"[{i}/{len(names)}] downloading {name}")
        download(name, dest)


if __name__ == "__main__":
    main()
