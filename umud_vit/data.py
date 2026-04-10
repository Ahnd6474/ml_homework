from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_COLUMN_CANDIDATES = [
    "image_path",
    "frame_path",
    "filepath",
    "file_path",
    "path",
    "image",
    "filename",
]
ID_COLUMN_CANDIDATES = ["id", "sample_id", "frame_id"]


@dataclass
class DatasetSchema:
    image_column: str
    id_column: str
    target_columns: list[str]
    group_column: str | None


def infer_schema(df: pd.DataFrame, config: dict) -> DatasetSchema:
    data_config = config["data"]
    image_column = data_config.get("image_column")
    if image_column is None:
        image_column = next((col for col in IMAGE_COLUMN_CANDIDATES if col in df.columns), None)
    if image_column is None:
        raise ValueError("Could not infer image column. Set data.image_column in config.")

    id_column = data_config.get("id_column")
    if id_column is None:
        id_column = next((col for col in ID_COLUMN_CANDIDATES if col in df.columns), image_column)

    target_columns = list(data_config.get("target_columns") or [])
    if target_columns:
        target_columns = [col for col in target_columns if col in df.columns]
    if not target_columns:
        excluded = {image_column, id_column}
        group_column = data_config.get("group_column")
        if group_column:
            excluded.add(group_column)
        target_columns = [
            col
            for col in df.columns
            if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
        ]
    group_column = data_config.get("group_column")
    if group_column and group_column not in df.columns:
        group_column = None
    return DatasetSchema(
        image_column=image_column,
        id_column=id_column,
        target_columns=target_columns,
        group_column=group_column,
    )


def resolve_image_path(path_value: str, image_dirs: Iterable[str]) -> Path:
    candidate = Path(path_value)
    if candidate.is_file():
        return candidate
    for directory in image_dirs:
        resolved = Path(directory) / path_value
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Could not find image: {path_value}")


def build_transforms(config: dict, is_train: bool) -> transforms.Compose:
    aug = config["augmentation"]
    model = config["model"]
    image_size = model["image_size"]

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((aug["train_resize"], aug["train_resize"])),
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
                transforms.RandomHorizontalFlip(p=aug["horizontal_flip_prob"]),
                transforms.RandomAffine(
                    degrees=aug["rotation_degrees"],
                    translate=(aug["affine_translate"], aug["affine_translate"]),
                ),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((aug["eval_resize"], aug["eval_resize"])),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


class UltrasoundDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        schema: DatasetSchema,
        image_dirs: list[str],
        transform: transforms.Compose,
        grayscale_to_rgb: bool,
        target_mean: np.ndarray | None = None,
        target_std: np.ndarray | None = None,
        with_targets: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.schema = schema
        self.image_dirs = image_dirs
        self.transform = transform
        self.grayscale_to_rgb = grayscale_to_rgb
        self.target_mean = target_mean
        self.target_std = target_std
        self.with_targets = with_targets

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, index: int) -> torch.Tensor:
        row = self.df.iloc[index]
        image_path = resolve_image_path(str(row[self.schema.image_column]), self.image_dirs)
        image = Image.open(image_path)
        if self.grayscale_to_rgb:
            image = image.convert("RGB")
        return self.transform(image)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.df.iloc[index]
        sample = {
            "image": self._load_image(index),
            "id": str(row[self.schema.id_column]),
        }
        if self.with_targets:
            targets = row[self.schema.target_columns].to_numpy(dtype=np.float32)
            if self.target_mean is not None and self.target_std is not None:
                targets = (targets - self.target_mean) / self.target_std
            sample["targets"] = torch.tensor(targets, dtype=torch.float32)
        return sample


def load_dataframe(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path, sep=None, engine="python")


def create_folds(df: pd.DataFrame, schema: DatasetSchema, num_folds: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["fold"] = -1

    if schema.group_column and schema.group_column in df.columns:
        splitter = GroupKFold(n_splits=num_folds)
        groups = df[schema.group_column]
        split_iter = splitter.split(df, groups=groups)
    else:
        splitter = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(df)

    for fold_index, (_, valid_index) in enumerate(split_iter):
        df.loc[df.index[valid_index], "fold"] = fold_index
    return df


def compute_target_stats(df: pd.DataFrame, target_columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    mean = df[target_columns].mean().to_numpy(dtype=np.float32)
    std = df[target_columns].std(ddof=0).replace(0, 1.0).to_numpy(dtype=np.float32)
    return mean, std
