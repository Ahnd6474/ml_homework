from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


COMPETITION = "umud-challenge-muscle-architecture-in-ultrasound-data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--competition", default=COMPETITION)
    parser.add_argument("--target-dir", default="data/raw")
    return parser.parse_args()


def ensure_kaggle_cli() -> None:
    if shutil.which("kaggle") is not None:
        return
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])


def main() -> None:
    args = parse_args()
    target_dir = Path(args.target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    ensure_kaggle_cli()

    command = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        args.competition,
        "-p",
        str(target_dir),
    ]
    subprocess.check_call(command)

    for archive in target_dir.glob("*.zip"):
        shutil.unpack_archive(str(archive), str(target_dir))

    print(f"Downloaded competition files to {target_dir.resolve()}")


if __name__ == "__main__":
    main()
