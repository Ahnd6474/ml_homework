from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    mt_pred = pd.read_csv(ROOT / "outputs" / "submission_mt" / "submission.csv")
    pa_fl_pred = pd.read_csv(ROOT / "outputs" / "submission_pa_fl" / "submission.csv")

    merged = pa_fl_pred.merge(mt_pred, on="image_id", how="inner")
    merged = merged[["image_id", "pa_deg", "fl_mm", "mt_mm"]]

    output_dir = ROOT / "outputs" / "final_submission"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "submission.csv"
    merged.to_csv(output_path, index=False, sep=";")
    print(f"Saved final submission to {output_path}")


if __name__ == "__main__":
    main()
