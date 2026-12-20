"""Download and extract the public PaySim CSV without bundling raw data in Git."""
import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/ealaxi/paysim1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/paysim_raw.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    archive = args.output.parent / "paysim1.zip"
    if not archive.exists():
        temp = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as response, temp.open("wb") as output:
            shutil.copyfileobj(response, output)
        temp.replace(archive)
    with zipfile.ZipFile(archive) as zipped:
        entries = [e for e in zipped.infolist() if e.filename.lower().endswith(".csv")]
        if len(entries) != 1:
            raise ValueError("Expected exactly one CSV in PaySim archive")
        with zipped.open(entries[0]) as source, args.output.open("wb") as output:
            shutil.copyfileobj(source, output)
    with archive.open("rb") as file:
        print("Archive SHA256:", hashlib.file_digest(file, "sha256").hexdigest())
    print(f"CSV extracted to {args.output}")


if __name__ == "__main__":
    main()
