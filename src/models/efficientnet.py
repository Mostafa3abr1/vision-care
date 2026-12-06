"""ImageNet-pretrained EfficientNet baseline for multi-label fundus classification."""

import timm
import torch
import torch.nn as nn


class FundusEfficientNet(nn.Module):
    """EfficientNet backbone with a multi-label linear head (DR, Glaucoma)."""

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        num_classes: int = 2,
        pretrained: bool = True,
        drop_rate: float = 0.3,
    ):
        super().__init__()
        self.model = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
        self.backbone_frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def freeze_backbone(self) -> None:
        """Freeze all feature layers; keep only the classifier head trainable."""
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.get_classifier().parameters():
            param.requires_grad = True
        self.backbone_frozen = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all layers for end-to-end fine-tuning."""
        for param in self.model.parameters():
            param.requires_grad = True
        self.backbone_frozen = False

    def train(self, mode: bool = True) -> "FundusEfficientNet":
        """Keep BatchNorm layers in eval mode while the backbone is frozen.

        Otherwise BN running statistics would still drift during the
        "head only" phase even though the backbone weights are frozen.
        """
        super().train(mode)
        if mode and self.backbone_frozen:
            for m in self.model.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self
