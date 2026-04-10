from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from umud_vit.data import infer_schema, load_dataframe, resolve_image_path
from umud_vit.utils import ensure_dir, save_json


def summarize_images(df: pd.DataFrame, image_column: str, image_dirs: list[str], limit: int) -> dict[str, float]:
    widths = []
    heights = []
    sampled = df[image_column].dropna().astype(str).head(limit)
    for path_value in sampled:
        try:
            image_path = resolve_image_path(path_value, image_dirs)
            with Image.open(image_path) as image:
                widths.append(image.width)
                heights.append(image.height)
        except FileNotFoundError:
            continue

    if not widths:
        return {"count": 0}

    return {
        "count": len(widths),
        "mean_width": float(sum(widths) / len(widths)),
        "mean_height": float(sum(heights) / len(heights)),
        "min_width": int(min(widths)),
        "max_width": int(max(widths)),
        "min_height": int(min(heights)),
        "max_height": int(max(heights)),
    }


def save_target_histograms(df: pd.DataFrame, target_columns: list[str], output_dir: Path) -> None:
    for column in target_columns:
        plt.figure(figsize=(6, 4))
        df[column].hist(bins=30)
        plt.title(f"{column} distribution")
        plt.xlabel(column)
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(output_dir / f"{column}_hist.png", dpi=150)
        plt.close()


def save_correlation_plot(df: pd.DataFrame, target_columns: list[str], output_dir: Path) -> None:
    if len(target_columns) < 2:
        return
    corr = df[target_columns].corr()
    plt.figure(figsize=(6, 5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(target_columns)), target_columns, rotation=45, ha="right")
    plt.yticks(range(len(target_columns)), target_columns)
    plt.colorbar()
    plt.title("Target Correlation")
    plt.tight_layout()
    plt.savefig(output_dir / "target_correlation.png", dpi=150)
    plt.close()


def run_eda(config: dict) -> None:
    data_config = config["data"]
    eda_config = config["eda"]
    output_dir = ensure_dir(eda_config["output_dir"])

    train_df = load_dataframe(data_config["train_csv"])
    schema = infer_schema(train_df, config)

    summary = {
        "num_rows": int(len(train_df)),
        "num_columns": int(len(train_df.columns)),
        "columns": list(train_df.columns),
        "missing_values": {key: int(value) for key, value in train_df.isna().sum().to_dict().items()},
        "target_summary": train_df[schema.target_columns].describe().to_dict(),
        "image_summary": summarize_images(
            train_df,
            image_column=schema.image_column,
            image_dirs=data_config["image_dirs"],
            limit=eda_config["max_images_to_profile"],
        ),
    }

    save_target_histograms(train_df, schema.target_columns, output_dir)
    save_correlation_plot(train_df, schema.target_columns, output_dir)
    save_json(summary, output_dir / "summary.json")

    markdown_lines = [
        "# EDA Summary",
        "",
        f"- Rows: {summary['num_rows']}",
        f"- Columns: {summary['num_columns']}",
        f"- Image column: {schema.image_column}",
        f"- ID column: {schema.id_column}",
        f"- Targets: {', '.join(schema.target_columns)}",
        "",
        "## Missing Values",
        "",
    ]
    for key, value in summary["missing_values"].items():
        markdown_lines.append(f"- {key}: {value}")

    (Path(output_dir) / "summary.md").write_text("\n".join(markdown_lines), encoding="utf-8")
    print(f"Saved EDA outputs to {output_dir}")
