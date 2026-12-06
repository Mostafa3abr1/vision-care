"""PyTorch Dataset, medically safe augmentations, and pos_weight calculation."""

from typing import Tuple
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.preprocess import preprocess_fundus

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class FundusPreprocess:
    """Picklable wrapper around `preprocess_fundus`.

    A plain class (instead of a lambda) so DataLoader workers can pickle it
    on Windows/macOS (spawn start method) as well as on Colab/Linux.
    """

    def __init__(self, image_size: int = 224):
        self.image_size = image_size

    def __call__(self, img: Image.Image) -> Image.Image:
        return preprocess_fundus(img, image_size=self.image_size)


def get_transforms(image_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Return transforms. The SAME `FundusPreprocess` step is used for train, eval and demo;
    training only adds mild, label-preserving augmentations on top of it."""
    ops = [FundusPreprocess(image_size)]
    if is_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),   # left/right eye mirror - preserves pathology
                transforms.RandomRotation(degrees=15),    # small camera rotation
                transforms.ColorJitter(brightness=0.1, contrast=0.1),  # mild exposure variation only
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def compute_pos_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute per-class pos_weight = neg_count / pos_count for BCEWithLogitsLoss."""
    weights = []
    for col in ["dr", "glaucoma"]:
        pos = float((df[col] == 1).sum())
        neg = float((df[col] == 0).sum())
        weights.append(neg / max(pos, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


class FundusDataset(Dataset):
    """Multi-label retinal fundus dataset returning (image_tensor, [dr, glaucoma])."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as img:
            img = img.convert("RGB")
            tensor = self.transform(img)
        target = torch.tensor([row["dr"], row["glaucoma"]], dtype=torch.float32)
        return tensor, target
