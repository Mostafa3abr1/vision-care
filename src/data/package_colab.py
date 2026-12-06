"""Package only the kept ODIR-5K images and split CSVs into a single zip for Google Drive/Colab."""

import argparse
import os
import zipfile
import pandas as pd
import yaml


def package_colab_data(
    config_path: str = "configs/config.yaml",
    output_zip: str = "vision_care_colab_data.zip",
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    splits_csv = cfg["paths"]["splits_csv"]
    dev_csv = cfg["paths"]["dev_csv"]
    test_csv = cfg["paths"]["test_csv"]

    df = pd.read_csv(splits_csv)
    image_paths = df["image_path"].unique().tolist()

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for csv_path in [splits_csv, dev_csv, test_csv]:
            zf.write(csv_path, arcname=csv_path.replace("\\", "/"))

        for img_path in image_paths:
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Missing image: {img_path}")
            zf.write(img_path, arcname=img_path.replace("\\", "/"))

    size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print(f"Created {output_zip}: {len(image_paths)} images + 3 CSVs ({size_mb:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package kept images and splits for Colab.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="vision_care_colab_data.zip")
    args = parser.parse_args()
    package_colab_data(args.config, args.output)
