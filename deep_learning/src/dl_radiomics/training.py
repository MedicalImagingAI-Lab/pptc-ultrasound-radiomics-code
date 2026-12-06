from __future__ import annotations

import copy
import csv
import ctypes
import gc
import json
import math
import os
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from .dataset import DualRegionDataset
from .metrics import multiclass_metrics
from .models import DualRegionMaskedPoolingModel, trainable_parameter_summary
from .reproducibility import (
    derived_seed,
    environment_snapshot,
    make_generator,
    seed_everything,
    seed_worker,
    write_json,
)
from .splits import audit_splits, load_assignment, load_manifest


def _windows_memory_snapshot() -> dict[str, float]:
    """Read physical and kernel-pool memory without localized perf counters."""
    if os.name != "nt":
        return {}

    size_t = ctypes.c_size_t

    class PerformanceInformation(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("CommitTotal", size_t),
            ("CommitLimit", size_t),
            ("CommitPeak", size_t),
            ("PhysicalTotal", size_t),
            ("PhysicalAvailable", size_t),
            ("SystemCache", size_t),
            ("KernelTotal", size_t),
            ("KernelPaged", size_t),
            ("KernelNonpaged", size_t),
            ("PageSize", size_t),
            ("HandleCount", ctypes.c_uint32),
            ("ProcessCount", ctypes.c_uint32),
            ("ThreadCount", ctypes.c_uint32),
        ]

    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
        return {}
    gib = float(1024**3)
    page_size = float(info.PageSize)
    return {
        "available_ram_gb": info.PhysicalAvailable * page_size / gib,
        "total_ram_gb": info.PhysicalTotal * page_size / gib,
        "commit_gb": info.CommitTotal * page_size / gib,
        "commit_limit_gb": info.CommitLimit * page_size / gib,
        "kernel_paged_pool_gb": info.KernelPaged * page_size / gib,
        "kernel_nonpaged_pool_gb": info.KernelNonpaged * page_size / gib,
    }


def _resource_snapshot(device: torch.device) -> dict[str, Any]:
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    record.update(_windows_memory_snapshot())
    try:
        import psutil

        process = psutil.Process()
        record["process_rss_gb"] = process.memory_info().rss / float(1024**3)
    except (ImportError, OSError):
        record["process_rss_gb"] = float("nan")
    if device.type == "cuda":
        record["cuda_allocated_gb"] = torch.cuda.memory_allocated(device) / float(1024**3)
        record["cuda_reserved_gb"] = torch.cuda.memory_reserved(device) / float(1024**3)
    else:
        record["cuda_allocated_gb"] = 0.0
        record["cuda_reserved_gb"] = 0.0
    return record


def _append_resource_log(
    path: Path,
    context: str,
    device: torch.device,
) -> dict[str, Any]:
    record = {"context": context, **_resource_snapshot(device)}
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_utc",
        "context",
        "process_rss_gb",
        "available_ram_gb",
        "total_ram_gb",
        "commit_gb",
        "commit_limit_gb",
        "kernel_paged_pool_gb",
        "kernel_nonpaged_pool_gb",
        "cuda_allocated_gb",
        "cuda_reserved_gb",
    ]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(record)
    return record


def _resource_guard(
    config: dict[str, Any],
    log_path: Path,
    context: str,
    device: torch.device,
) -> dict[str, Any]:
    record = _append_resource_log(log_path, context, device)
    print(
        "RESOURCE "
        f"context={context} "
        f"rss_gb={record.get('process_rss_gb', float('nan')):.3f} "
        f"available_gb={record.get('available_ram_gb', float('nan')):.3f} "
        f"nonpaged_gb={record.get('kernel_nonpaged_pool_gb', float('nan')):.3f} "
        f"cuda_reserved_gb={record.get('cuda_reserved_gb', 0.0):.3f}",
        flush=True,
    )
    guard = config.get("resource_guard", {})
    if not bool(guard.get("enabled", True)):
        return record
    minimum_available = float(guard.get("min_available_ram_gb", 2.0))
    maximum_nonpaged = float(guard.get("max_nonpaged_pool_gb", 6.0))
    available = record.get("available_ram_gb")
    nonpaged = record.get("kernel_nonpaged_pool_gb")
    problems: list[str] = []
    if available is not None and float(available) < minimum_available:
        problems.append(
            f"available RAM {float(available):.2f} GB < {minimum_available:.2f} GB"
        )
    if nonpaged is not None and float(nonpaged) > maximum_nonpaged:
        problems.append(
            f"nonpaged pool {float(nonpaged):.2f} GB > {maximum_nonpaged:.2f} GB"
        )
    if problems:
        raise MemoryError(
            "Resource guard stopped training before system exhaustion: " + "; ".join(problems)
        )
    return record


def _release_resources(device: torch.device) -> None:
    """Release Python, CUDA caching, and CUDA IPC resources between candidates."""
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize(device)
        except RuntimeError:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except RuntimeError:
            pass


def _device(device_text: str) -> torch.device:
    if device_text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    requested = torch.device(device_text)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment.")
    return requested


def _hyperparameter_candidates(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a validated compact grid; preserve legacy single-setting configs."""
    raw = config.get("hyperparameter_grid", {}).get("candidates")
    if not raw:
        return [{"id": "default", "training": {}, "model": {}}]
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    allowed_training = {
        "head_learning_rate",
        "backbone_learning_rate",
        "weight_decay",
        "batch_size",
        "label_smoothing",
    }
    allowed_model = {"dropout"}
    for item in raw:
        parameter_id = str(item["id"])
        if parameter_id in seen:
            raise ValueError(f"Duplicate hyperparameter id: {parameter_id}")
        seen.add(parameter_id)
        training_overrides = dict(item.get("training", {}))
        model_overrides = dict(item.get("model", {}))
        unknown_training = set(training_overrides) - allowed_training
        unknown_model = set(model_overrides) - allowed_model
        if unknown_training or unknown_model:
            raise ValueError(
                f"Unsupported hyperparameter keys for {parameter_id}: "
                f"training={sorted(unknown_training)}, model={sorted(unknown_model)}"
            )
        candidates.append(
            {
                "id": parameter_id,
                "training": training_overrides,
                "model": model_overrides,
            }
        )
    return candidates


def _config_for_hyperparameters(
    config: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    variant = copy.deepcopy(config)
    variant["training"].update(candidate.get("training", {}))
    variant.update(candidate.get("model", {}))
    return variant


def _candidate_name(backbone: str, parameter_id: str) -> str:
    return f"{backbone}__{parameter_id}"


def _choose_ranked_row(
    frame: pd.DataFrame, tolerance: float
) -> pd.Series:
    best_auc = float(frame["mean_inner_macro_ovr_auc"].max())
    eligible = frame.loc[
        frame["mean_inner_macro_ovr_auc"] >= best_auc - tolerance
    ].copy()
    return eligible.sort_values(
        ["mean_inner_log_loss", "parameter_id"], ascending=[True, True]
    ).iloc[0]


def _loader(
    frame: pd.DataFrame,
    input_root: Path,
    config: dict[str, Any],
    training: bool,
    seed: int,
) -> DataLoader:
    train_config = config["training"]
    dataset = DualRegionDataset(
        frame,
        input_root,
        augment_config=config["augmentation"] if training else None,
    )
    return DataLoader(
        dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=training,
        num_workers=int(train_config["num_workers"]),
        # Repeated short-lived loaders in nested CV can accumulate page-locked
        # allocations in the Windows CUDA driver. With num_workers=0, pinning
        # provides little benefit and is therefore opt-in.
        pin_memory=bool(train_config.get("pin_memory", False))
        and torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        persistent_workers=False,
    )


def _class_weights(frame: pd.DataFrame, labels: list[int]) -> torch.Tensor:
    counts = frame["target"].value_counts().to_dict()
    n = len(frame)
    weights = [n / (len(labels) * counts[label]) for label in labels]
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, Any]:
    model.eval()
    ids: list[str] = []
    targets: list[int] = []
    probabilities: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        lesion = batch["lesion_mask"].to(device, non_blocking=True)
        peri = batch["peri_mask"].to(device, non_blocking=True)
        output = model(image, lesion, peri)
        probability = torch.softmax(output["logits"], dim=1)
        ids.extend([str(value) for value in batch["ID"]])
        targets.extend(batch["target"].cpu().numpy().astype(int).tolist())
        probabilities.extend(probability.cpu().numpy())
        embeddings.extend(output["embedding"].cpu().numpy())
    return {
        "ID": ids,
        "target": np.asarray(targets, dtype=int),
        "probabilities": np.asarray(probabilities, dtype=float),
        "embeddings": np.asarray(embeddings, dtype=float),
    }


def _make_model(
    backbone: str, config: dict[str, Any], device: torch.device
) -> DualRegionMaskedPoolingModel:
    model = DualRegionMaskedPoolingModel(
        backbone_name=backbone,
        weights_root=Path(config["weights_root"]),
        num_classes=int(config["num_classes"]),
        bottleneck_dim=int(config["bottleneck_dim"]),
        dropout=float(config["dropout"]),
    )
    return model.to(device)


def _optimizer_and_scheduler(
    model: DualRegionMaskedPoolingModel,
    config: dict[str, Any],
    epochs: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    training = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameter_groups(
            backbone_learning_rate=float(training["backbone_learning_rate"]),
            head_learning_rate=float(training["head_learning_rate"]),
        ),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-7
    )
    return optimizer, scheduler


def _train_epoch(
    model: DualRegionMaskedPoolingModel,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    gradient_clip_norm: float,
    amp_enabled: bool,
) -> float:
    model.train()
    losses: list[float] = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        lesion = batch["lesion_mask"].to(device, non_blocking=True)
        peri = batch["peri_mask"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            output = model(image, lesion, peri)
            loss = criterion(output["logits"], target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def fit_with_validation(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    input_root: Path,
    config: dict[str, Any],
    backbone: str,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    seed_everything(seed)
    training = config["training"]
    labels = [int(x) for x in config["class_labels"]]
    model = _make_model(backbone, config, device)
    max_epochs = int(training["max_epochs"])
    optimizer, scheduler = _optimizer_and_scheduler(model, config, max_epochs)
    weights = (
        _class_weights(train_frame, labels).to(device)
        if bool(training["use_class_weights"])
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=float(training["label_smoothing"])
    )
    train_loader = _loader(train_frame, input_root, config, True, seed)
    validation_loader = _loader(
        validation_frame, input_root, config, False, derived_seed(seed, "validation")
    )
    amp_enabled = bool(training["amp"] and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_score = -math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []
    stale_epochs = 0
    for epoch in range(1, max_epochs + 1):
        train_loss = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            float(training["gradient_clip_norm"]),
            amp_enabled,
        )
        scheduler.step()
        prediction = predict(model, validation_loader, device)
        score = roc_auc_score(
            prediction["target"],
            prediction["probabilities"],
            labels=labels,
            multi_class="ovr",
            average="macro",
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_macro_ovr_auc": float(score),
                "backbone_learning_rate": float(optimizer.param_groups[0]["lr"]),
                "head_learning_rate": float(optimizer.param_groups[1]["lr"]),
            }
        )
        print(
            f"TRAIN backbone={backbone} seed={seed} epoch={epoch}/{max_epochs} "
            f"loss={train_loss:.6f} val_macro_ovr_auc={float(score):.6f}",
            flush=True,
        )
        if score > best_score + 1e-8:
            best_score = float(score)
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if (
            epoch >= int(training["min_epochs"])
            and stale_epochs >= int(training["early_stopping_patience"])
        ):
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    final_prediction = predict(model, validation_loader, device)
    return {
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "history": history,
        "prediction": final_prediction,
        "parameter_summary": trainable_parameter_summary(model),
    }


def fit_fixed_epochs(
    train_frame: pd.DataFrame,
    input_root: Path,
    config: dict[str, Any],
    backbone: str,
    seed: int,
    device: torch.device,
    epochs: int,
) -> tuple[DualRegionMaskedPoolingModel, list[dict[str, float | int]]]:
    seed_everything(seed)
    training = config["training"]
    labels = [int(x) for x in config["class_labels"]]
    model = _make_model(backbone, config, device)
    optimizer, scheduler = _optimizer_and_scheduler(model, config, epochs)
    weights = (
        _class_weights(train_frame, labels).to(device)
        if bool(training["use_class_weights"])
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=float(training["label_smoothing"])
    )
    loader = _loader(train_frame, input_root, config, True, seed)
    amp_enabled = bool(training["amp"] and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        loss = _train_epoch(
            model,
            loader,
            criterion,
            optimizer,
            scaler,
            device,
            float(training["gradient_clip_norm"]),
            amp_enabled,
        )
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": loss})
        print(
            f"REFIT backbone={backbone} seed={seed} epoch={epoch}/{epochs} loss={loss:.6f}",
            flush=True,
        )
    return model, history


def _prediction_frame(
    prediction: dict[str, Any], labels: list[int], prefix: str = ""
) -> pd.DataFrame:
    frame = pd.DataFrame({"ID": prediction["ID"], "target": prediction["target"]})
    for index, label in enumerate(labels):
        frame[f"{prefix}prob_class_{label}"] = prediction["probabilities"][:, index]
    return frame


def _embedding_frame(prediction: dict[str, Any], prefix: str = "DL") -> pd.DataFrame:
    frame = pd.DataFrame({"ID": prediction["ID"], "target": prediction["target"]})
    embeddings = prediction["embeddings"]
    for index in range(embeddings.shape[1]):
        frame[f"{prefix}_{index + 1:02d}"] = embeddings[:, index]
    return frame


def _checkpoint_payload(
    model: DualRegionMaskedPoolingModel,
    config: dict[str, Any],
    backbone: str,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "backbone": backbone,
        "epochs": epochs,
        "seed": seed,
        "class_labels": config["class_labels"],
        "bottleneck_dim": config["bottleneck_dim"],
        "input_specification": {
            "image": "224x224 RGB copy of grayscale ultrasound, ImageNet normalization",
            "lesion_mask": "224x224 binary mask",
            "peri1mm_mask": "224x224 binary 1-mm ring mask",
            "pooling": "separate area-downsampled mask-guided average pooling at stride 16",
        },
    }


def _run_inner_benchmark(
    pool_frame: pd.DataFrame,
    assignment_path: Path,
    output_dir: Path,
    input_root: Path,
    config: dict[str, Any],
    context: str,
    device: torch.device,
    resource_log_path: Path,
) -> dict[str, Any]:
    labels = [int(x) for x in config["class_labels"]]
    assignment = load_assignment(assignment_path, "inner_fold")
    pool = pool_frame.merge(
        assignment[["ID", "inner_fold"]], on="ID", validate="one_to_one"
    )
    if len(pool) != len(pool_frame):
        raise ValueError(f"Incomplete inner assignment in {context}")
    backbones = list(config["backbones"])
    parameter_candidates = _hyperparameter_candidates(config)
    candidate_lookup = {
        _candidate_name(backbone, str(candidate["id"])): (backbone, candidate)
        for backbone in backbones
        for candidate in parameter_candidates
    }
    fold_predictions: dict[int, dict[str, np.ndarray]] = {}
    fold_targets: dict[int, np.ndarray] = {}
    best_epochs: dict[str, list[int]] = {name: [] for name in candidate_lookup}
    parameter_summaries: dict[str, dict[str, int | float]] = {}

    for inner_fold in range(1, 6):
        train_frame = pool[pool["inner_fold"] != inner_fold].drop(columns="inner_fold")
        val_frame = pool[pool["inner_fold"] == inner_fold].drop(columns="inner_fold")
        fold_predictions[inner_fold] = {}
        for backbone in backbones:
            # Use common random numbers across hyperparameters within a backbone/fold.
            # This reduces selection noise without sharing information across folds.
            seed = derived_seed(int(config["seed"]), context, backbone, inner_fold)
            for candidate in parameter_candidates:
                parameter_id = str(candidate["id"])
                candidate_name = _candidate_name(backbone, parameter_id)
                variant_config = _config_for_hyperparameters(config, candidate)
                resource_context = (
                    f"{context}/inner_{inner_fold}/{backbone}/{parameter_id}"
                )
                _resource_guard(
                    config,
                    resource_log_path,
                    f"before/{resource_context}",
                    device,
                )
                print(
                    f"START context={context} inner_fold={inner_fold} "
                    f"backbone={backbone} parameter_id={parameter_id} "
                    f"train_n={len(train_frame)} validation_n={len(val_frame)} seed={seed}",
                    flush=True,
                )
                result = fit_with_validation(
                    train_frame,
                    val_frame,
                    input_root,
                    variant_config,
                    backbone,
                    seed,
                    device,
                )
                best_epochs[candidate_name].append(int(result["best_epoch"]))
                parameter_summaries[candidate_name] = result["parameter_summary"]
                fold_predictions[inner_fold][candidate_name] = result["prediction"][
                    "probabilities"
                ]
                fold_targets[inner_fold] = result["prediction"]["target"]
                candidate_dir = output_dir / backbone / parameter_id
                candidate_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(result["history"]).to_csv(
                    candidate_dir / f"inner_fold_{inner_fold}_history.csv", index=False
                )
                _prediction_frame(result["prediction"], labels).to_csv(
                    candidate_dir
                    / f"inner_fold_{inner_fold}_validation_probabilities.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
                metadata = {
                    "backbone": backbone,
                    "parameter_id": parameter_id,
                    "training_overrides": candidate.get("training", {}),
                    "model_overrides": candidate.get("model", {}),
                    "seed": seed,
                    "best_epoch": result["best_epoch"],
                    "best_validation_macro_ovr_auc": result["best_score"],
                    "train_n": len(train_frame),
                    "validation_n": len(val_frame),
                    "checkpoint_saved": False,
                    "checkpoint_note": "inner checkpoints are transient to limit storage; histories and predictions drive selection",
                }
                write_json(
                    candidate_dir / f"inner_fold_{inner_fold}_metadata.json", metadata
                )
                del result, variant_config
                _release_resources(device)
                _resource_guard(
                    config,
                    resource_log_path,
                    f"after/{resource_context}",
                    device,
                )

    details: list[dict[str, Any]] = []
    for candidate_name, (backbone, candidate) in candidate_lookup.items():
        fold_scores: list[float] = []
        fold_log_losses: list[float] = []
        for inner_fold in range(1, 6):
            probability = fold_predictions[inner_fold][candidate_name]
            probability = probability / probability.sum(axis=1, keepdims=True)
            target = fold_targets[inner_fold]
            fold_scores.append(
                float(
                    roc_auc_score(
                        target,
                        probability,
                        labels=labels,
                        multi_class="ovr",
                        average="macro",
                    )
                )
            )
            fold_log_losses.append(float(log_loss(target, probability, labels=labels)))
        details.append(
            {
                "candidate": candidate_name,
                "backbone": backbone,
                "parameter_id": str(candidate["id"]),
                "training_overrides_json": json.dumps(
                    candidate.get("training", {}), sort_keys=True
                ),
                "model_overrides_json": json.dumps(
                    candidate.get("model", {}), sort_keys=True
                ),
                **{
                    f"inner_fold_{i}_macro_ovr_auc": value
                    for i, value in enumerate(fold_scores, 1)
                },
                **{
                    f"inner_fold_{i}_log_loss": value
                    for i, value in enumerate(fold_log_losses, 1)
                },
                "mean_inner_macro_ovr_auc": float(np.mean(fold_scores)),
                "sd_inner_macro_ovr_auc": float(np.std(fold_scores, ddof=1)),
                "mean_inner_log_loss": float(np.mean(fold_log_losses)),
            }
        )

    detail_frame = pd.DataFrame(details)
    tolerance = float(config["selection"]["tie_tolerance"])
    selected_rows_by_backbone: dict[str, pd.Series] = {}
    for backbone in backbones:
        selected_rows_by_backbone[backbone] = _choose_ranked_row(
            detail_frame.loc[detail_frame["backbone"] == backbone], tolerance
        )
    backbone_selection = pd.DataFrame(
        [row.to_dict() for row in selected_rows_by_backbone.values()]
    )
    backbone_selection_for_rank = backbone_selection.copy()
    backbone_selection_for_rank["parameter_id"] = backbone_selection_for_rank[
        "candidate"
    ]
    selected_row = _choose_ranked_row(backbone_selection_for_rank, tolerance)
    selected_backbone = str(selected_row["backbone"])
    selected_parameter_id = str(
        selected_rows_by_backbone[selected_backbone]["parameter_id"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    detail_frame.sort_values(
        ["backbone", "mean_inner_macro_ovr_auc", "mean_inner_log_loss"],
        ascending=[True, False, True],
    ).to_csv(output_dir / "candidate_selection.csv", index=False)
    backbone_selection.sort_values(
        ["mean_inner_macro_ovr_auc", "mean_inner_log_loss"], ascending=[False, True]
    ).to_csv(output_dir / "backbone_selection.csv", index=False)

    selected_parameters_by_backbone: dict[str, dict[str, Any]] = {}
    refit_epochs_by_backbone: dict[str, int] = {}
    for backbone, row in selected_rows_by_backbone.items():
        parameter_id = str(row["parameter_id"])
        candidate_name = _candidate_name(backbone, parameter_id)
        _, candidate = candidate_lookup[candidate_name]
        selected_parameters_by_backbone[backbone] = copy.deepcopy(candidate)
        refit_epochs_by_backbone[backbone] = max(
            1, int(round(statistics.median(best_epochs[candidate_name])))
        )

    selection = {
        "selected_candidate": [selected_backbone],
        "selected_backbone": selected_backbone,
        "selected_parameter_id": selected_parameter_id,
        "selection_metric": "mean of 5 inner-fold macro one-vs-rest AUC values; mean multiclass log loss breaks tolerance ties",
        "selected_score": float(selected_row["mean_inner_macro_ovr_auc"]),
        "selected_mean_log_loss": float(selected_row["mean_inner_log_loss"]),
        "tie_tolerance": tolerance,
        "prefer_fewer_models_on_tie": True,
        "refit_epochs_by_backbone": refit_epochs_by_backbone,
        "inner_best_epochs_by_candidate": best_epochs,
        "selected_parameters_by_backbone": selected_parameters_by_backbone,
        "parameter_summaries": parameter_summaries,
    }
    write_json(output_dir / "selection.json", selection)
    return selection


def _save_prediction_bundle(
    output_dir: Path,
    stem: str,
    prediction: dict[str, Any],
    labels: list[int],
    embedding_prefix: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _prediction_frame(prediction, labels).to_csv(
        output_dir / f"{stem}_probabilities.csv", index=False, encoding="utf-8-sig"
    )
    _embedding_frame(prediction, embedding_prefix).to_csv(
        output_dir / f"{stem}_embeddings.csv", index=False, encoding="utf-8-sig"
    )


def _scientific_protocol(config: dict[str, Any]) -> dict[str, Any]:
    """Return fields that must match before previously completed folds are reused."""
    protocol = copy.deepcopy(config)
    protocol.pop("resource_guard", None)
    protocol.pop("expected_development_n", None)
    protocol.pop("expected_external_test_n", None)
    protocol.get("training", {}).pop("pin_memory", None)
    return protocol


def _load_completed_outer_fold(
    fold_dir: Path,
    backbones: list[str],
    labels: list[int],
    expected_ids: set[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    selection_path = fold_dir / "inner_selection" / "selection.json"
    metrics_path = fold_dir / "outer_validation_metrics.json"
    if not selection_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Fold completion markers are missing.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    predictions: dict[str, dict[str, Any]] = {}
    for backbone in backbones:
        model_dir = fold_dir / "outer_refit" / backbone
        probability_path = model_dir / "outer_validation_probabilities.csv"
        embedding_path = model_dir / "outer_validation_embeddings.csv"
        checkpoint_path = model_dir / "model.pt"
        hyperparameters_path = model_dir / "selected_hyperparameters.json"
        required = [
            probability_path,
            embedding_path,
            checkpoint_path,
            hyperparameters_path,
        ]
        if not all(path.exists() for path in required):
            raise FileNotFoundError(f"Incomplete saved artifacts for {backbone}.")
        probability_frame = pd.read_csv(probability_path, dtype={"ID": str})
        embedding_frame = pd.read_csv(embedding_path, dtype={"ID": str})
        observed_ids = set(probability_frame["ID"].astype(str))
        if observed_ids != expected_ids:
            raise ValueError(f"Saved fold IDs do not match the assigned validation IDs: {backbone}")
        if probability_frame["ID"].duplicated().any():
            raise ValueError(f"Duplicate IDs in saved probabilities: {backbone}")
        embedding_frame = embedding_frame.set_index("ID").loc[
            probability_frame["ID"].astype(str)
        ]
        probability_columns = [f"prob_class_{label}" for label in labels]
        embedding_columns = [
            column
            for column in embedding_frame.columns
            if column not in {"target"}
        ]
        predictions[backbone] = {
            "ID": probability_frame["ID"].astype(str).tolist(),
            "target": probability_frame["target"].to_numpy(dtype=int),
            "probabilities": probability_frame[probability_columns].to_numpy(dtype=float),
            "embeddings": embedding_frame[embedding_columns].to_numpy(dtype=float),
        }
    return selection, predictions, metrics


def _archive_incomplete_directory(path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = path.with_name(f"{path.name}_incomplete_{timestamp}")
    counter = 1
    while destination.exists():
        destination = path.with_name(f"{path.name}_incomplete_{timestamp}_{counter}")
        counter += 1
    shutil.move(str(path), str(destination))
    return destination


def run_nested_cv(
    config: dict[str, Any],
    run_name: str,
    device_text: str = "auto",
    resume: bool = False,
) -> Path:
    start = time.time()
    input_root = Path(config["input_root"])
    run_root = Path(config["output_root"]) / run_name
    existing_nonempty = run_root.exists() and any(run_root.iterdir())
    if existing_nonempty and not resume:
        raise FileExistsError(f"Run directory already exists and is non-empty: {run_root}")
    run_root.mkdir(parents=True, exist_ok=True)
    device = _device(device_text)
    labels = [int(x) for x in config["class_labels"]]
    seed_everything(int(config["seed"]))
    if existing_nonempty:
        snapshot_path = run_root / "config_snapshot.json"
        if not snapshot_path.exists():
            raise FileNotFoundError("Cannot resume without config_snapshot.json.")
        previous_config = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if _scientific_protocol(previous_config) != _scientific_protocol(config):
            raise ValueError(
                "Resume refused because the scientific model/training protocol changed."
            )
        write_json(
            run_root / f"resume_config_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            config,
        )
    else:
        write_json(run_root / "config_snapshot.json", config)
        write_json(run_root / "environment.json", environment_snapshot())
        write_json(run_root / "split_audit.json", audit_splits(input_root))

    resource_log_path = run_root / "resource_usage.csv"
    _resource_guard(config, resource_log_path, "run_start", device)

    manifest = load_manifest(input_root)
    development = manifest[manifest["cohort"] == "development"].copy()
    external = manifest[manifest["cohort"] == "external_test"].copy()
    outer_assignment = load_assignment(
        input_root / "splits" / "outer_fold_assignments.xlsx", "outer_fold"
    )
    development = development.drop(columns=["outer_fold"], errors="ignore").merge(
        outer_assignment[["ID", "outer_fold"]], on="ID", validate="one_to_one"
    )

    backbones = list(config["backbones"])
    oof_by_backbone: dict[str, list[dict[str, Any]]] = {name: [] for name in backbones}
    dynamic_oof: list[pd.DataFrame] = []
    outer_metrics: list[dict[str, Any]] = []
    outer_selections: list[dict[str, Any]] = []

    for outer_fold in range(1, 6):
        fold_dir = run_root / "outer_cv" / f"outer_fold_{outer_fold}"
        outer_train = development[development.outer_fold != outer_fold].drop(columns="outer_fold")
        outer_val = development[development.outer_fold == outer_fold].drop(columns="outer_fold")
        if resume and fold_dir.exists():
            try:
                selection, saved_predictions, metrics = _load_completed_outer_fold(
                    fold_dir,
                    backbones,
                    labels,
                    set(outer_val["ID"].astype(str)),
                )
                for backbone in backbones:
                    oof_by_backbone[backbone].append(saved_predictions[backbone])
                selected_backbone = str(selection["selected_backbone"])
                selected_parameter_id = str(selection["selected_parameter_id"])
                selected_prediction = saved_predictions[selected_backbone]
                selected_frame = _prediction_frame(selected_prediction, labels)
                selected_frame["outer_fold"] = outer_fold
                selected_frame["selected_candidate"] = selected_backbone
                selected_frame["selected_parameter_id"] = selected_parameter_id
                dynamic_oof.append(selected_frame)
                outer_metrics.append(metrics)
                outer_selections.append(
                    {
                        "outer_fold": outer_fold,
                        "selected_backbone": selected_backbone,
                        "selected_parameter_id": selected_parameter_id,
                        "selected_inner_macro_ovr_auc": selection["selected_score"],
                        "selected_inner_log_loss": selection["selected_mean_log_loss"],
                        "selected_parameters_by_backbone_json": json.dumps(
                            selection["selected_parameters_by_backbone"], sort_keys=True
                        ),
                    }
                )
                print(
                    f"RESUME reused completed outer_fold={outer_fold}/5 after artifact validation",
                    flush=True,
                )
                continue
            except (FileNotFoundError, KeyError, ValueError) as error:
                archived = _archive_incomplete_directory(fold_dir)
                print(
                    f"RESUME archived incomplete outer_fold={outer_fold} to {archived}: {error}",
                    flush=True,
                )

        print(f"START outer_fold={outer_fold}/5", flush=True)
        _resource_guard(
            config,
            resource_log_path,
            f"before/outer_fold_{outer_fold}",
            device,
        )
        selection = _run_inner_benchmark(
            pool_frame=outer_train,
            assignment_path=input_root
            / "splits"
            / "inner_splits"
            / f"outer_{outer_fold}_inner_assignments.xlsx",
            output_dir=fold_dir / "inner_selection",
            input_root=input_root,
            config=config,
            context=f"outer_{outer_fold}",
            device=device,
            resource_log_path=resource_log_path,
        )
        per_model_probabilities: dict[str, np.ndarray] = {}
        val_targets: np.ndarray | None = None
        val_ids: list[str] | None = None
        for backbone in backbones:
            selected_parameters = selection["selected_parameters_by_backbone"][backbone]
            variant_config = _config_for_hyperparameters(config, selected_parameters)
            epochs = int(selection["refit_epochs_by_backbone"][backbone])
            seed = derived_seed(int(config["seed"]), "outer_refit", outer_fold, backbone)
            print(
                f"START outer_refit fold={outer_fold} backbone={backbone} "
                f"parameter_id={selected_parameters['id']} epochs={epochs} seed={seed}",
                flush=True,
            )
            model, history = fit_fixed_epochs(
                outer_train,
                input_root,
                variant_config,
                backbone,
                seed,
                device,
                epochs,
            )
            val_loader = _loader(
                outer_val,
                input_root,
                variant_config,
                False,
                derived_seed(seed, "outer_validation"),
            )
            prediction = predict(model, val_loader, device)
            per_model_probabilities[backbone] = prediction["probabilities"]
            val_targets = prediction["target"]
            val_ids = prediction["ID"]
            oof_by_backbone[backbone].append(prediction)
            model_dir = fold_dir / "outer_refit" / backbone
            model_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history).to_csv(model_dir / "training_history.csv", index=False)
            torch.save(
                _checkpoint_payload(model, variant_config, backbone, epochs, seed),
                model_dir / "model.pt",
            )
            write_json(
                model_dir / "selected_hyperparameters.json",
                {
                    "outer_fold": outer_fold,
                    "backbone": backbone,
                    "parameter_id": selected_parameters["id"],
                    "training_overrides": selected_parameters.get("training", {}),
                    "model_overrides": selected_parameters.get("model", {}),
                    "refit_epochs": epochs,
                },
            )
            _save_prediction_bundle(
                model_dir,
                "outer_validation",
                prediction,
                labels,
                embedding_prefix=f"DL_{backbone}",
            )
            del model, val_loader, history, variant_config
            _release_resources(device)
            _resource_guard(
                config,
                resource_log_path,
                f"after/outer_{outer_fold}/refit/{backbone}",
                device,
            )

        selected_backbone = str(selection["selected_backbone"])
        selected_parameter_id = str(selection["selected_parameter_id"])
        selected_probability = per_model_probabilities[selected_backbone]
        assert val_targets is not None and val_ids is not None
        selected_prediction = {
            "ID": val_ids,
            "target": val_targets,
            "probabilities": selected_probability,
        }
        selected_frame = _prediction_frame(selected_prediction, labels)
        selected_frame["outer_fold"] = outer_fold
        selected_frame["selected_candidate"] = selected_backbone
        selected_frame["selected_parameter_id"] = selected_parameter_id
        dynamic_oof.append(selected_frame)
        metrics = multiclass_metrics(val_targets, selected_probability, labels)
        metrics.update(
            {
                "outer_fold": outer_fold,
                "selected_candidate": selected_backbone,
                "selected_parameter_id": selected_parameter_id,
                "outer_train_n": len(outer_train),
                "outer_validation_n": len(outer_val),
            }
        )
        outer_metrics.append(metrics)
        outer_selections.append(
            {
                "outer_fold": outer_fold,
                "selected_backbone": selected_backbone,
                "selected_parameter_id": selected_parameter_id,
                "selected_inner_macro_ovr_auc": selection["selected_score"],
                "selected_inner_log_loss": selection["selected_mean_log_loss"],
                "selected_parameters_by_backbone_json": json.dumps(
                    selection["selected_parameters_by_backbone"], sort_keys=True
                ),
            }
        )
        write_json(fold_dir / "outer_validation_metrics.json", metrics)
        _release_resources(device)
        _resource_guard(
            config,
            resource_log_path,
            f"after/outer_fold_{outer_fold}",
            device,
        )

    prediction_dir = run_root / "predictions"
    embedding_dir = run_root / "embeddings"
    metric_dir = run_root / "metrics"
    prediction_dir.mkdir(exist_ok=True)
    embedding_dir.mkdir(exist_ok=True)
    metric_dir.mkdir(exist_ok=True)

    dynamic_frame = pd.concat(dynamic_oof, ignore_index=True).sort_values("ID")
    dynamic_frame.to_csv(
        prediction_dir / "nested_selected_model_oof_probabilities.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dynamic_prob = dynamic_frame[[f"prob_class_{label}" for label in labels]].to_numpy()
    dynamic_metrics = multiclass_metrics(
        dynamic_frame.target.to_numpy(), dynamic_prob, labels
    )
    write_json(metric_dir / "nested_selected_model_pooled_oof_metrics.json", dynamic_metrics)

    outer_metric_rows = []
    for row in outer_metrics:
        outer_metric_rows.append(
            {
                key: value
                for key, value in row.items()
                if key not in {"confusion_matrix", "per_class_ovr"}
            }
        )
    pd.DataFrame(outer_metric_rows).to_csv(
        metric_dir / "outer_fold_metrics.csv", index=False
    )
    pd.DataFrame(outer_selections).to_csv(
        metric_dir / "outer_fold_selected_hyperparameters.csv", index=False
    )

    for backbone, pieces in oof_by_backbone.items():
        all_ids = sum((piece["ID"] for piece in pieces), [])
        all_targets = np.concatenate([piece["target"] for piece in pieces])
        all_probabilities = np.concatenate([piece["probabilities"] for piece in pieces])
        all_embeddings = np.concatenate([piece["embeddings"] for piece in pieces])
        order = np.argsort(np.asarray(all_ids))
        combined = {
            "ID": [all_ids[index] for index in order],
            "target": all_targets[order],
            "probabilities": all_probabilities[order],
            "embeddings": all_embeddings[order],
        }
        _prediction_frame(combined, labels).to_csv(
            prediction_dir / f"{backbone}_oof_probabilities.csv",
            index=False,
            encoding="utf-8-sig",
        )
        embedding_frame = _embedding_frame(combined, f"DL_{backbone}")
        embedding_frame.to_csv(
            embedding_dir / f"{backbone}_oof_embeddings_32d.csv",
            index=False,
            encoding="utf-8-sig",
        )
        write_json(
            metric_dir / f"{backbone}_pooled_oof_metrics.json",
            multiclass_metrics(all_targets[order], all_probabilities[order], labels),
        )

    # Full-development inner selection is separate from outer-CV performance estimation.
    final_dir = run_root / "locked_full_development_refit"
    if resume and final_dir.exists():
        final_metrics = final_dir / "external_test_selected_model_metrics.json"
        final_lock = final_dir / "locked_selected_model.json"
        if not (final_metrics.exists() and final_lock.exists()):
            archived = _archive_incomplete_directory(final_dir)
            print(
                f"RESUME archived incomplete full-development refit to {archived}",
                flush=True,
            )
    _resource_guard(
        config,
        resource_log_path,
        "before/full_development_selection",
        device,
    )
    final_selection = _run_inner_benchmark(
        pool_frame=development.drop(columns="outer_fold"),
        assignment_path=input_root
        / "splits"
        / "inner_splits"
        / "full_development_inner_assignments.xlsx",
        output_dir=final_dir / "inner_selection",
        input_root=input_root,
        config=config,
        context="full_development",
        device=device,
        resource_log_path=resource_log_path,
    )
    test_probabilities: dict[str, np.ndarray] = {}
    test_predictions: dict[str, dict[str, Any]] = {}
    test_targets: np.ndarray | None = None
    test_ids: list[str] | None = None
    for backbone in backbones:
        selected_parameters = final_selection["selected_parameters_by_backbone"][backbone]
        variant_config = _config_for_hyperparameters(config, selected_parameters)
        epochs = int(final_selection["refit_epochs_by_backbone"][backbone])
        seed = derived_seed(int(config["seed"]), "full_development_refit", backbone)
        print(
            f"START full_development_refit backbone={backbone} "
            f"parameter_id={selected_parameters['id']} epochs={epochs} seed={seed}",
            flush=True,
        )
        model, history = fit_fixed_epochs(
            development.drop(columns="outer_fold"),
            input_root,
            variant_config,
            backbone,
            seed,
            device,
            epochs,
        )
        test_loader = _loader(
            external,
            input_root,
            variant_config,
            False,
            derived_seed(seed, "external_test"),
        )
        prediction = predict(model, test_loader, device)
        test_probabilities[backbone] = prediction["probabilities"]
        test_predictions[backbone] = prediction
        test_targets = prediction["target"]
        test_ids = prediction["ID"]
        model_dir = final_dir / "models" / backbone
        model_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(model_dir / "training_history.csv", index=False)
        torch.save(
            _checkpoint_payload(model, variant_config, backbone, epochs, seed),
            model_dir / "model.pt",
        )
        write_json(
            model_dir / "selected_hyperparameters.json",
            {
                "backbone": backbone,
                "parameter_id": selected_parameters["id"],
                "training_overrides": selected_parameters.get("training", {}),
                "model_overrides": selected_parameters.get("model", {}),
                "refit_epochs": epochs,
            },
        )
        _save_prediction_bundle(
            model_dir,
            "external_test",
            prediction,
            labels,
            embedding_prefix=f"DL_{backbone}",
        )
        del model, test_loader, history, variant_config
        _release_resources(device)
        _resource_guard(
            config,
            resource_log_path,
            f"after/full_development_refit/{backbone}",
            device,
        )

    selected_final = str(final_selection["selected_backbone"])
    selected_parameter_id = str(final_selection["selected_parameter_id"])
    selected_test_probability = test_probabilities[selected_final]
    assert test_targets is not None and test_ids is not None
    locked_prediction = {
        "ID": test_ids,
        "target": test_targets,
        "probabilities": selected_test_probability,
    }
    _prediction_frame(locked_prediction, labels).to_csv(
        final_dir / "external_test_selected_model_probabilities.csv",
        index=False,
        encoding="utf-8-sig",
    )
    test_metrics = multiclass_metrics(test_targets, selected_test_probability, labels)
    test_metrics["selected_candidate"] = selected_final
    test_metrics["selected_parameter_id"] = selected_parameter_id
    write_json(final_dir / "external_test_selected_model_metrics.json", test_metrics)

    _embedding_frame(test_predictions[selected_final], f"DL_{selected_final}").to_csv(
        final_dir / "external_test_primary_embeddings_32d.csv",
        index=False,
        encoding="utf-8-sig",
    )
    selected_oof_embedding = embedding_dir / f"{selected_final}_oof_embeddings_32d.csv"
    shutil.copyfile(
        selected_oof_embedding, embedding_dir / "primary_oof_embeddings_32d.csv"
    )
    write_json(
        final_dir / "locked_selected_model.json",
        {
            "selected_backbone": selected_final,
            "selected_parameter_id": selected_parameter_id,
            "selected_hyperparameters": final_selection[
                "selected_parameters_by_backbone"
            ][selected_final],
            "checkpoint": str(final_dir / "models" / selected_final / "model.pt"),
            "selection_basis": final_selection["selection_metric"],
        },
    )

    write_json(
        run_root / "run_summary.json",
        {
            "status": "complete",
            "device": str(device),
            "runtime_seconds": time.time() - start,
            "nested_selected_oof_metric": dynamic_metrics,
            "locked_external_test_metric": test_metrics,
            "primary_embedding_backbone": selected_final,
            "primary_parameter_id": selected_parameter_id,
            "full_development_selected_parameters_by_backbone": final_selection[
                "selected_parameters_by_backbone"
            ],
            "embedding_note": "Primary embeddings follow the full-development inner-CV selected backbone. Use its fold-specific tuned 32D OOF table for development cases; do not use full-development apparent embeddings.",
        },
    )
    _release_resources(device)
    _resource_guard(config, resource_log_path, "run_complete", device)
    return run_root


def smoke_test(config: dict[str, Any], device_text: str = "auto") -> dict[str, Any]:
    device = _device(device_text)
    input_root = Path(config["input_root"])
    audit = audit_splits(input_root)
    manifest = load_manifest(input_root)
    sample = manifest.iloc[:2].copy()
    loader = _loader(sample, input_root, config, False, int(config["seed"]))
    batch = next(iter(loader))
    results: dict[str, Any] = {"split_audit": audit, "device": str(device), "models": {}}
    for backbone in config["backbones"]:
        model = _make_model(backbone, config, device)
        with torch.no_grad():
            output = model(
                batch["image"].to(device),
                batch["lesion_mask"].to(device),
                batch["peri_mask"].to(device),
            )
        results["models"][backbone] = {
            "logits_shape": list(output["logits"].shape),
            "embedding_shape": list(output["embedding"].shape),
            "feature_stride": 16,
            **trainable_parameter_summary(model),
        }
        del model
        _release_resources(device)
    del loader, batch
    _release_resources(device)
    return results
