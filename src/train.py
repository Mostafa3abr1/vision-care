"""Resumable 2-phase training script for multi-label retinal fundus classification.

Phase 1 ("head"):     backbone frozen (incl. BatchNorm stats), only the classifier head trains.
Phase 2 ("finetune"): whole network trains with a small, cosine-decayed learning rate.

Checkpoints + metrics are written after EVERY epoch (atomically) so a Colab
disconnect never corrupts or loses progress. Re-running the same command resumes.
"""

import argparse
import json
import math
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import FundusDataset, compute_pos_weights, get_transforms
from src.evaluate import evaluate_predictions, format_metrics_table
from src.models.efficientnet import FundusEfficientNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: str) -> None:
    """Write to a temp file first, then rename, so an interrupted write never corrupts `path`."""
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def atomic_json_dump(obj, path: str) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_path, path)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    is_train: bool,
    max_batches: int = 0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.train(is_train)
    total_loss = 0.0
    n_samples = 0
    all_targets, all_probs = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch_idx, (images, targets) in enumerate(loader):
            if max_batches > 0 and batch_idx >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits.float(), targets)  # loss in fp32 for stability

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            all_probs.append(torch.sigmoid(logits.float()).detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

            bs = images.size(0)
            total_loss += loss.item() * bs
            n_samples += bs

    avg_loss = total_loss / max(n_samples, 1)
    return avg_loss, np.vstack(all_targets), np.vstack(all_probs)


def lr_for_epoch(epoch: int, cfg: Dict) -> float:
    """Constant LR for the head phase; cosine decay over the fine-tune phase.

    Stateless (computed from the epoch index only), so it resumes correctly
    without storing a scheduler in the checkpoint.
    """
    head_epochs = cfg["train"]["head_epochs"]
    if epoch < head_epochs:
        return cfg["train"]["head_lr"]
    ft_epochs = max(cfg["train"]["finetune_epochs"], 1)
    k = epoch - head_epochs
    min_lr = cfg["train"]["finetune_lr"] * 0.01
    return min_lr + 0.5 * (cfg["train"]["finetune_lr"] - min_lr) * (1 + math.cos(math.pi * k / ft_epochs))


def train_fold(
    fold: int,
    cfg: Dict,
    checkpoint_dir: str,
    resume: bool = True,
    max_batches: int = 0,
) -> Dict:
    set_seed(cfg["data"]["random_seed"] + fold)
    os.makedirs(checkpoint_dir, exist_ok=True)

    dev_df = pd.read_csv(cfg["paths"]["dev_csv"])
    train_df = dev_df[dev_df["fold"] != fold].reset_index(drop=True)
    val_df = dev_df[dev_df["fold"] == fold].reset_index(drop=True)

    img_size = cfg["data"]["image_size"]
    train_ds = FundusDataset(train_df, transform=get_transforms(img_size, is_train=True))
    val_ds = FundusDataset(val_df, transform=get_transforms(img_size, is_train=False))

    bs = cfg["train"]["batch_size"]
    nw = cfg["train"]["num_workers"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin,
        drop_last=True, persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin,
        persistent_workers=nw > 0,
    )

    model = FundusEfficientNet(
        backbone=cfg["model"]["backbone"],
        num_classes=cfg["data"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
        drop_rate=cfg["model"]["drop_rate"],
    ).to(device)

    pos_weights = compute_pos_weights(train_df).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    use_amp = bool(cfg["train"]["use_amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    head_epochs = cfg["train"]["head_epochs"]
    total_epochs = head_epochs + cfg["train"]["finetune_epochs"]
    threshold = cfg["train"]["threshold"]

    last_ckpt = os.path.join(checkpoint_dir, f"last_fold{fold}.pt")
    best_ckpt = os.path.join(checkpoint_dir, f"best_fold{fold}.pt")
    metrics_path = os.path.join(checkpoint_dir, f"metrics_fold{fold}.json")

    start_epoch = 0
    best_auc = -1.0
    best_epoch = -1
    best_metrics: Dict = {}
    history: List[Dict] = []

    def make_optimizer(epoch_idx: int) -> torch.optim.Optimizer:
        """Build the optimizer for the phase that `epoch_idx` belongs to."""
        if epoch_idx < head_epochs:
            model.freeze_backbone()
            params = [p for p in model.parameters() if p.requires_grad]
        else:
            model.unfreeze_backbone()
            params = list(model.parameters())
        return torch.optim.AdamW(params, lr=lr_for_epoch(epoch_idx, cfg), weight_decay=cfg["train"]["weight_decay"])

    if resume and os.path.exists(last_ckpt):
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt["epoch"] + 1
        best_auc = ckpt.get("best_auc", -1.0)
        best_epoch = ckpt.get("best_epoch", -1)
        best_metrics = ckpt.get("best_metrics", {})
        history = ckpt.get("history", [])
        optimizer = make_optimizer(min(start_epoch, total_epochs - 1))
        # Only restore optimizer state if the saved epoch was in the same phase (same param groups)
        same_phase = (ckpt["epoch"] < head_epochs) == (start_epoch < head_epochs)
        if same_phase and start_epoch < total_epochs:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if use_amp and "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        if start_epoch >= total_epochs:
            print(f"[Fold {fold}] Already finished ({total_epochs} epochs). Skipping training.")
        else:
            print(f"[Fold {fold}] Resuming from epoch {start_epoch + 1}/{total_epochs} (best AUC={best_auc:.4f})")
    else:
        optimizer = make_optimizer(0)
        print(f"[Fold {fold}] Starting on {device} (AMP={use_amp}) | train={len(train_df)} val={len(val_df)} "
              f"| pos_weight={[round(w, 2) for w in pos_weights.tolist()]}")

    for epoch in range(start_epoch, total_epochs):
        if epoch == head_epochs and start_epoch < head_epochs:
            print(f"[Fold {fold}] Unfreezing backbone for fine-tuning")
            optimizer = make_optimizer(epoch)

        lr = lr_for_epoch(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        phase = "head" if epoch < head_epochs else "finetune"
        train_loss, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp, is_train=True, max_batches=max_batches
        )
        val_loss, y_true, y_prob = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, use_amp, is_train=False, max_batches=max_batches
        )

        val_metrics = evaluate_predictions(y_true, y_prob, cfg["data"]["class_names"], threshold=threshold)
        macro_auc = val_metrics["macro_auc_diseases"]
        score = -1.0 if np.isnan(macro_auc) else macro_auc

        history.append({
            "epoch": epoch, "phase": phase, "lr": lr,
            "train_loss": train_loss, "val_loss": val_loss, "val_metrics": val_metrics,
        })

        print(
            f"[Fold {fold} | Epoch {epoch+1:02d}/{total_epochs} ({phase}, lr={lr:.2e})] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"DR_AUC={val_metrics['DR']['roc_auc']:.4f} GL_AUC={val_metrics['Glaucoma']['roc_auc']:.4f} "
            f"Macro_AUC={macro_auc:.4f}"
        )

        if score > best_auc or not best_metrics:
            best_auc, best_epoch, best_metrics = score, epoch, val_metrics
            atomic_save(
                {
                    "fold": fold, "epoch": epoch, "model_state": model.state_dict(),
                    "best_auc": best_auc, "best_metrics": best_metrics, "config": cfg,
                    # Saved so Milestone 3 can tune thresholds on out-of-fold predictions
                    "val_filenames": val_df["filename"].tolist()[: len(y_prob)],
                    "val_probs": y_prob.tolist(), "val_targets": y_true.tolist(),
                },
                best_ckpt,
            )

        atomic_save(
            {
                "fold": fold, "epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
                "best_auc": best_auc, "best_epoch": best_epoch,
                "best_metrics": best_metrics, "history": history,
            },
            last_ckpt,
        )
        atomic_json_dump(
            {"fold": fold, "best_auc": best_auc, "best_epoch": best_epoch,
             "best_metrics": best_metrics, "history": history},
            metrics_path,
        )

    print(f"\n[Fold {fold}] Best validation results (epoch {best_epoch + 1}, Macro AUC={best_auc:.4f}):")
    if best_metrics:
        print(format_metrics_table(best_metrics))
    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientNet baseline on ODIR-5K folds.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--folds", type=int, nargs="+", default=[0], help="e.g. --folds 0  or  --folds 0 1 2 3 4")
    parser.add_argument("--checkpoint-dir", default=None, help="Override checkpoint directory (e.g. a Google Drive path)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing last_fold*.pt checkpoints")
    parser.add_argument("--max-batches", type=int, default=0, help="Limit batches per epoch (smoke test only)")
    parser.add_argument("--epochs", type=int, nargs=2, default=None, metavar=("HEAD", "FINETUNE"),
                        help="Override head/finetune epochs (smoke test only)")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.epochs:
        cfg["train"]["head_epochs"], cfg["train"]["finetune_epochs"] = args.epochs
    if args.num_workers is not None:
        cfg["train"]["num_workers"] = args.num_workers

    ckpt_dir = args.checkpoint_dir or cfg["paths"]["checkpoint_dir"]
    all_best = []
    for fold in args.folds:
        m = train_fold(fold, cfg, ckpt_dir, resume=not args.no_resume, max_batches=args.max_batches)
        if m:
            all_best.append(m)

    if len(all_best) > 1:
        print("\n=== Cross-Fold Validation Summary (mean ± std) ===")
        for name in ["DR", "Glaucoma"]:
            vals = {k: [m[name][k] for m in all_best] for k in ["roc_auc", "sensitivity", "specificity", "f1"]}
            print(f"{name:<9} " + " | ".join(f"{k}: {np.mean(v):.4f} ± {np.std(v):.4f}" for k, v in vals.items()))


if __name__ == "__main__":
    main()
