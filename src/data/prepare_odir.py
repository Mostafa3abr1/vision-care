"""ODIR-5K label unification and patient-level stratified group splitting.

Reads archive/full_df.csv, parses per-eye diagnostic keywords directly from
Left-Diagnostic Keywords / Right-Diagnostic Keywords (avoiding the truncated
single-label `labels` column), maps to multi-label targets [dr, glaucoma],
excludes eyes whose sole finding is an unrelated disease, and creates:
  1. A locked patient-level test set (~14-15% of patients).
  2. 5-fold StratifiedGroupKFold splits (grouped by patient ID) on the dev set.
"""

import argparse
import os
import re
from typing import Dict, List, Tuple

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

# Exact lowercase keyword mappings (audited against all 60 unique keywords in full_df.csv)
DR_KEYWORDS = {
    "diabetic retinopathy",
    "mild nonproliferative retinopathy",
    "moderate non proliferative retinopathy",
    "severe nonproliferative retinopathy",
    "proliferative diabetic retinopathy",
    "severe proliferative diabetic retinopathy",
    "suspicious diabetic retinopathy",
    "suspected diabetic retinopathy",
    "suspected moderate non proliferative retinopathy",
}

GLAUCOMA_KEYWORDS = {
    "glaucoma",
    "suspected glaucoma",
}

# Non-pathological modifiers that may co-occur with "normal fundus"
BENIGN_NORMAL_MODIFIERS = {
    "normal fundus",
    "lens dust",
}


def extract_eye_keywords(row: pd.Series) -> str:
    """Return the diagnostic keyword string for the eye corresponding to `filename`."""
    fn = str(row["filename"])
    if "_left" in fn:
        return str(row["Left-Diagnostic Keywords"])
    if "_right" in fn:
        return str(row["Right-Diagnostic Keywords"])
    raise ValueError(f"Cannot determine eye side from filename: {fn}")


def parse_keywords(kw_str: str) -> List[str]:
    """Split keyword string on ASCII or full-width Chinese commas and normalize."""
    return [p.strip().lower() for p in re.split(r"[,，]", str(kw_str)) if p.strip()]


def map_eye_labels(kw_list: List[str]) -> Tuple[int, int, bool]:
    """Map an eye's keyword list to (dr, glaucoma, keep).

    Returns:
        dr: 1 if any DR keyword is present, else 0.
        glaucoma: 1 if any Glaucoma/suspected glaucoma keyword is present, else 0.
        keep: True if dr==1, glaucoma==1, or the eye is a clean Normal fundus.
              False if the eye only has unrelated diseases (cataract, AMD, myopia, etc.).
    """
    kw_set = set(kw_list)
    dr = int(bool(kw_set & DR_KEYWORDS))
    glaucoma = int(bool(kw_set & GLAUCOMA_KEYWORDS))

    if dr == 1 or glaucoma == 1:
        return dr, glaucoma, True

    # Normal only if "normal fundus" is present and no unrelated pathology is present
    if "normal fundus" in kw_set and kw_set.issubset(BENIGN_NORMAL_MODIFIERS):
        return 0, 0, True

    return 0, 0, False


def build_composite_class(dr: int, glaucoma: int) -> str:
    """Composite label used purely for stratified patient-level splitting."""
    if dr == 1 and glaucoma == 1:
        return "both"
    if dr == 1:
        return "dr"
    if glaucoma == 1:
        return "glaucoma"
    return "normal"


def resolve_image_path(filename: str, use_preprocessed: bool, cfg: Dict) -> str:
    """Resolve relative image path from config."""
    base_dir = (
        cfg["paths"]["preprocessed_images_dir"]
        if use_preprocessed
        else cfg["paths"]["raw_images_dir"]
    )
    return os.path.join(base_dir, filename).replace("\\", "/")


def prepare_odir(config_path: str = "configs/config.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_csv = cfg["paths"]["raw_csv"]
    processed_dir = cfg["paths"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    df = pd.read_csv(raw_csv)
    df["eye_side"] = df["filename"].apply(lambda x: "left" if "_left" in str(x) else "right")
    df["eye_keywords"] = df.apply(extract_eye_keywords, axis=1)
    df["parsed_keywords"] = df["eye_keywords"].apply(parse_keywords)

    mapped = df["parsed_keywords"].apply(map_eye_labels)
    df["dr"] = [m[0] for m in mapped]
    df["glaucoma"] = [m[1] for m in mapped]
    df["keep"] = [m[2] for m in mapped]

    total_rows = len(df)
    excluded_df = df[~df["keep"]].copy()
    kept_df = df[df["keep"]].copy().reset_index(drop=True)

    kept_df["composite_class"] = [
        build_composite_class(r.dr, r.glaucoma) for r in kept_df.itertuples(index=False)
    ]
    kept_df["image_path"] = kept_df["filename"].apply(
        lambda fn: resolve_image_path(fn, cfg["data"]["use_preprocessed"], cfg)
    )

    # Verify all image files exist
    missing = kept_df[~kept_df["image_path"].apply(os.path.exists)]
    if not missing.empty:
        raise FileNotFoundError(
            f"{len(missing)} image files missing, e.g.: {missing['image_path'].head(3).tolist()}"
        )

    seed = cfg["data"]["random_seed"]
    n_folds = cfg["data"]["n_folds"]

    # Step 1: Carve out a locked patient-level test set. One fold of a K-fold split is used as
    # the test set, with K = round(1 / test_size) (test_size=0.15 -> K=7 -> ~14.3% of patients).
    n_test_splits = max(2, round(1.0 / cfg["data"]["test_size"]))
    sgkf_test = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(
        sgkf_test.split(kept_df, kept_df["composite_class"], groups=kept_df["ID"])
    )

    test_df = kept_df.iloc[test_idx].copy().reset_index(drop=True)
    dev_df = kept_df.iloc[dev_idx].copy().reset_index(drop=True)

    # Step 2: Assign 5-fold StratifiedGroupKFold on the dev set
    sgkf_dev = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dev_df["fold"] = -1
    for fold, (_, val_idx) in enumerate(
        sgkf_dev.split(dev_df, dev_df["composite_class"], groups=dev_df["ID"])
    ):
        dev_df.loc[val_idx, "fold"] = fold

    # Assert zero patient ID overlap between dev and test, and across folds
    assert set(dev_df["ID"]).isdisjoint(set(test_df["ID"])), "Patient leakage between dev and test!"
    for fold in range(n_folds):
        val_ids = set(dev_df.loc[dev_df["fold"] == fold, "ID"])
        train_ids = set(dev_df.loc[dev_df["fold"] != fold, "ID"])
        assert val_ids.isdisjoint(train_ids), f"Patient leakage in fold {fold}!"

    # Select clean output columns
    out_cols = [
        "ID",
        "filename",
        "image_path",
        "eye_side",
        "Patient Age",
        "Patient Sex",
        "eye_keywords",
        "dr",
        "glaucoma",
        "composite_class",
    ]
    test_df[out_cols].to_csv(cfg["paths"]["test_csv"], index=False)
    dev_df[out_cols + ["fold"]].to_csv(cfg["paths"]["dev_csv"], index=False)

    kept_df["split"] = "dev"
    kept_df.loc[test_idx, "split"] = "test"
    kept_df[out_cols + ["split"]].to_csv(cfg["paths"]["splits_csv"], index=False)

    # Print summary report
    print("=== ODIR-5K Data Preparation Summary ===")
    print(f"Total rows in full_df.csv : {total_rows}")
    print(f"Excluded (unrelated only) : {len(excluded_df)}")
    print(f"Kept (Normal/DR/Glaucoma) : {len(kept_df)} (unique patients: {kept_df['ID'].nunique()})")
    print(f"Dev set                   : {len(dev_df)} eyes ({dev_df['ID'].nunique()} patients)")
    print(f"Locked Test set           : {len(test_df)} eyes ({test_df['ID'].nunique()} patients)")
    print("\nComposite class counts (Dev vs Test):")
    summary = pd.DataFrame(
        {
            "dev_eyes": dev_df["composite_class"].value_counts(),
            "test_eyes": test_df["composite_class"].value_counts(),
        }
    ).fillna(0).astype(int)
    summary["total_eyes"] = summary["dev_eyes"] + summary["test_eyes"]
    print(summary)

    print("\nPer-fold validation eye counts (Dev 5-fold StratifiedGroupKFold):")
    print(pd.crosstab(dev_df["fold"], dev_df["composite_class"], margins=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare ODIR-5K patient-level splits.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    prepare_odir(args.config)
