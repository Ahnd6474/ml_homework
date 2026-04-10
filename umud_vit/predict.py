from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from umud_vit.data import UltrasoundDataset, build_transforms, infer_schema, load_dataframe
from umud_vit.model import DeiTSmallRegressor
from umud_vit.utils import ensure_dir, get_device


def find_checkpoints(training_dir: Path) -> list[Path]:
    return sorted(training_dir.glob("fold_*/best.pt"))


def load_model(checkpoint_path: Path, model_config: dict, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    schema = checkpoint["schema"]
    model = DeiTSmallRegressor(
        model_name=model_config["name"],
        num_targets=len(schema["target_columns"]),
        dropout=model_config["dropout"],
        hidden_dim=model_config["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_with_tta(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    tta: int,
) -> np.ndarray:
    outputs = []
    for _ in range(max(1, tta)):
        fold_predictions = []
        for batch in tqdm(loader, desc="predict", leave=False):
            images = batch["image"].to(device)
            predictions = model(images).cpu().numpy()
            predictions = predictions * target_std + target_mean
            fold_predictions.append(predictions)
        outputs.append(np.concatenate(fold_predictions, axis=0))
    return np.mean(outputs, axis=0)


def run_prediction(config: dict) -> None:
    data_config = config["data"]
    inference = config["inference"]
    training_dir = Path(config["training"]["save_dir"])
    save_dir = ensure_dir(inference["save_dir"])
    device = get_device()

    test_df = load_dataframe(data_config["test_csv"])
    schema = infer_schema(test_df, config)

    dataset = UltrasoundDataset(
        df=test_df,
        schema=schema,
        image_dirs=data_config["image_dirs"],
        transform=build_transforms(config, is_train=False),
        grayscale_to_rgb=data_config["grayscale_to_rgb"],
        with_targets=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=inference["batch_size"],
        shuffle=False,
        num_workers=data_config["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    fold_predictions = []
    checkpoints = find_checkpoints(training_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {training_dir}")

    target_columns = None
    for checkpoint_path in checkpoints:
        model, checkpoint = load_model(checkpoint_path, config["model"], device)
        target_mean = np.array(checkpoint["target_mean"], dtype=np.float32)
        target_std = np.array(checkpoint["target_std"], dtype=np.float32)
        target_columns = checkpoint["schema"]["target_columns"]
        predictions = predict_with_tta(
            model=model,
            loader=loader,
            device=device,
            target_mean=target_mean,
            target_std=target_std,
            tta=inference["tta"],
        )
        fold_predictions.append(predictions)

    final_predictions = np.mean(fold_predictions, axis=0)
    submission = pd.DataFrame({schema.id_column: test_df[schema.id_column]})
    for idx, target_name in enumerate(target_columns or []):
        submission[target_name] = final_predictions[:, idx]

    output_path = save_dir / "submission.csv"
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}")
