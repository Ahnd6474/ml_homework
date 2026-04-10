from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from umud_vit.data import (
    UltrasoundDataset,
    build_transforms,
    compute_target_stats,
    create_folds,
    infer_schema,
    load_dataframe,
)
from umud_vit.metrics import regression_metrics
from umud_vit.model import DeiTSmallRegressor
from umud_vit.utils import ensure_dir, get_device, save_json, set_seed


def build_optimizer(model: nn.Module, config: dict) -> AdamW:
    training = config["training"]
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    return AdamW(
        [
            {"params": backbone_params, "lr": training["backbone_learning_rate"]},
            {"params": head_params, "lr": training["learning_rate"]},
        ],
        weight_decay=training["weight_decay"],
    )


def build_scheduler(optimizer: AdamW, num_epochs: int, warmup_epochs: int) -> LambdaLR:
    def schedule(step: int) -> float:
        if step < warmup_epochs:
            return float(step + 1) / max(1, warmup_epochs)
        progress = (step - warmup_epochs) / max(1, num_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=schedule)


def freeze_backbone(model: nn.Module, frozen: bool) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = not frozen


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> float:
    model.train()
    criterion = nn.SmoothL1Loss()
    losses = []

    for batch in tqdm(loader, desc="train", leave=False):
        images = batch["image"].to(device)
        targets = batch["targets"].to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            predictions = model(images)
            loss = criterion(predictions, targets)

        if scaler is not None and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    target_columns: list[str],
) -> dict[str, float]:
    model.eval()
    all_targets = []
    all_predictions = []

    for batch in tqdm(loader, desc="valid", leave=False):
        images = batch["image"].to(device)
        targets = batch["targets"].cpu().numpy()
        predictions = model(images).cpu().numpy()

        predictions = predictions * target_std + target_mean
        targets = targets * target_std + target_mean

        all_targets.append(targets)
        all_predictions.append(predictions)

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_predictions, axis=0)
    return regression_metrics(y_true, y_pred, target_columns)


def build_loader(dataset: UltrasoundDataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def save_checkpoint(path, model, metrics, schema, target_mean, target_std) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metrics": metrics,
            "schema": schema,
            "target_mean": target_mean.tolist(),
            "target_std": target_std.tolist(),
        },
        path,
    )


def run_training(config: dict) -> None:
    set_seed(config["seed"])
    device = get_device()
    data_config = config["data"]
    training = config["training"]
    model_config = config["model"]

    save_dir = ensure_dir(training["save_dir"])
    df = load_dataframe(data_config["train_csv"])
    schema = infer_schema(df, config)
    df = create_folds(df, schema, training["num_folds"], config["seed"])

    fold_results = []

    for fold in range(training["num_folds"]):
        train_df = df[df["fold"] != fold].reset_index(drop=True)
        valid_df = df[df["fold"] == fold].reset_index(drop=True)

        target_mean, target_std = compute_target_stats(train_df, schema.target_columns)

        train_dataset = UltrasoundDataset(
            df=train_df,
            schema=schema,
            image_dirs=data_config["image_dirs"],
            transform=build_transforms(config, is_train=True),
            grayscale_to_rgb=data_config["grayscale_to_rgb"],
            target_mean=target_mean,
            target_std=target_std,
            with_targets=True,
        )
        valid_dataset = UltrasoundDataset(
            df=valid_df,
            schema=schema,
            image_dirs=data_config["image_dirs"],
            transform=build_transforms(config, is_train=False),
            grayscale_to_rgb=data_config["grayscale_to_rgb"],
            target_mean=target_mean,
            target_std=target_std,
            with_targets=True,
        )

        train_loader = build_loader(
            train_dataset,
            batch_size=training["batch_size"],
            num_workers=data_config["num_workers"],
            shuffle=True,
        )
        valid_loader = build_loader(
            valid_dataset,
            batch_size=training["batch_size"],
            num_workers=data_config["num_workers"],
            shuffle=False,
        )

        model = DeiTSmallRegressor(
            model_name=model_config["name"],
            num_targets=len(schema.target_columns),
            dropout=model_config["dropout"],
            hidden_dim=model_config["hidden_dim"],
        ).to(device)
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(
            optimizer,
            num_epochs=training["num_epochs"],
            warmup_epochs=training["warmup_epochs"],
        )
        scaler = torch.amp.GradScaler(enabled=training["use_amp"] and device.type == "cuda")

        best_metric = float("inf")
        best_state = None
        best_metrics = None
        patience = 0

        for epoch in range(training["num_epochs"]):
            freeze_backbone(model, frozen=epoch < model_config["freeze_backbone_epochs"])
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=training["use_amp"],
                grad_clip_norm=training["grad_clip_norm"],
            )
            valid_metrics = validate(
                model=model,
                loader=valid_loader,
                device=device,
                target_mean=target_mean,
                target_std=target_std,
                target_columns=schema.target_columns,
            )
            valid_metrics["train_loss"] = train_loss
            valid_metrics["epoch"] = epoch + 1
            scheduler.step()

            score = valid_metrics[training["metric_name"]]
            if score < best_metric:
                best_metric = score
                best_state = copy.deepcopy(model.state_dict())
                best_metrics = dict(valid_metrics)
                patience = 0
            else:
                patience += 1

            if patience >= training["early_stopping_patience"]:
                break

        if best_state is None or best_metrics is None:
            raise RuntimeError(f"Training failed to produce a valid checkpoint for fold {fold}.")

        model.load_state_dict(best_state)
        fold_dir = ensure_dir(save_dir / f"fold_{fold}")
        save_checkpoint(
            fold_dir / "best.pt",
            model=model,
            metrics=best_metrics,
            schema={
                "image_column": schema.image_column,
                "id_column": schema.id_column,
                "target_columns": schema.target_columns,
                "group_column": schema.group_column,
            },
            target_mean=target_mean,
            target_std=target_std,
        )
        save_json(best_metrics, fold_dir / "metrics.json")
        fold_results.append({"fold": fold, **best_metrics})

    summary_df = pd.DataFrame(fold_results)
    summary = {
        "device": str(device),
        "config_path": config["config_path"],
        "mean_scores": {
            key: float(summary_df[key].mean())
            for key in summary_df.columns
            if key != "fold"
        },
        "folds": fold_results,
    }
    save_json(summary, save_dir / "summary.json")
    print(summary_df)
