"""Out-of-fold (OOF) threshold tuning using saved best_fold*.pt checkpoints.

Reads `val_targets` and `val_probs` saved by src/train.py, compares default (0.50),
max-F1, and screening-target (e.g. sensitivity >= 0.80) thresholds, and saves
the selected per-class thresholds to `thresholds.json`.
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.evaluate import _binary_metrics, evaluate_predictions, format_metrics_table


def load_oof_predictions(checkpoint_dir: str) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Load out-of-fold targets and probabilities from best_fold*.pt files."""
    ckpt_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "best_fold*.pt")))
    if not ckpt_paths:
        raise FileNotFoundError(f"No best_fold*.pt files found in {checkpoint_dir}")

    all_targets, all_probs, folds = [], [], []
    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "val_targets" not in ckpt or "val_probs" not in ckpt:
            raise KeyError(f"{path} does not contain val_targets/val_probs")
        all_targets.append(np.asarray(ckpt["val_targets"], dtype=int))
        all_probs.append(np.asarray(ckpt["val_probs"], dtype=float))
        folds.append(int(ckpt.get("fold", -1)))

    return np.vstack(all_targets), np.vstack(all_probs), folds


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_sensitivity: float = 0.80,
) -> Dict:
    """Find best-F1 and screening-priority (sensitivity >= target) thresholds."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_f1_row = None
    best_screen_row = None

    for thr in thresholds:
        m = _binary_metrics(y_true, y_prob, threshold=float(thr))
        row = {"threshold": float(thr), **m}
        if best_f1_row is None or row["f1"] > best_f1_row["f1"]:
            best_f1_row = row
        # Among thresholds achieving >= target_sensitivity, pick highest specificity (highest threshold)
        if row["sensitivity"] >= target_sensitivity:
            if best_screen_row is None or row["specificity"] > best_screen_row["specificity"]:
                best_screen_row = row

    return {
        "default_0.50": {"threshold": 0.50, **_binary_metrics(y_true, y_prob, threshold=0.50)},
        "max_f1": best_f1_row,
        f"min_sens_{target_sensitivity:.2f}": best_screen_row or best_f1_row,
    }


def evaluate_with_per_class_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: List[float],
    class_names: List[str] = None,
) -> Dict:
    """Evaluate multi-label predictions using a separate threshold per disease."""
    return evaluate_predictions(y_true, y_prob, class_names, threshold=thresholds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune per-class thresholds on out-of-fold predictions.")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--target-sens", type=float, default=0.80, help="Minimum target sensitivity for screening mode")
    parser.add_argument(
        "--mode",
        choices=["screening", "max_f1"],
        default="screening",
        help="Which threshold strategy to save to thresholds.json",
    )
    args = parser.parse_args()

    y_true, y_prob, folds = load_oof_predictions(args.checkpoint_dir)
    print(f"Loaded OOF predictions from folds {folds}: {len(y_true)} total eyes")

    class_names = ["DR", "Glaucoma"]
    summary = {}
    chosen = []
    mode_key = f"min_sens_{args.target_sens:.2f}" if args.mode == "screening" else "max_f1"

    for idx, name in enumerate(class_names):
        res = sweep_thresholds(y_true[:, idx], y_prob[:, idx], target_sensitivity=args.target_sens)
        summary[name] = res
        chosen.append(res[mode_key]["threshold"])
        print(f"\n--- {name} Threshold Sweep ---")
        for label, m in res.items():
            print(
                f"  {label:<14} thr={m['threshold']:.2f} | "
                f"Sens={m['sensitivity']:.3f} Spec={m['specificity']:.3f} F1={m['f1']:.3f}"
            )

    print("\n=== OOF Table @ Default (0.50, 0.50) ===")
    print(format_metrics_table(evaluate_predictions(y_true, y_prob, class_names, threshold=0.50)))

    print(f"\n=== OOF Table @ Tuned ({args.mode}: DR={chosen[0]:.2f}, Glaucoma={chosen[1]:.2f}) ===")
    tuned_metrics = evaluate_with_per_class_thresholds(y_true, y_prob, chosen, class_names)
    print(format_metrics_table(tuned_metrics))

    out_path = os.path.join(args.checkpoint_dir, "thresholds.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "target_sensitivity": args.target_sens,
                "thresholds": {"DR": chosen[0], "Glaucoma": chosen[1]},
                "oof_metrics_tuned": tuned_metrics,
                "sweep": summary,
            },
            f,
            indent=2,
        )
    print(f"\nSaved tuned thresholds to {out_path}")


if __name__ == "__main__":
    main()
