"""Grad-CAM visual explanation and grounded coarse spatial summary.

Works for PyTorch modules (FundusEfficientNet) and precomputed feature/gradient
tensors (ExternalEyeModel), producing:
  1. A heatmap overlay PIL image.
  2. A factual, non-speculative spatial summary (central vs peripheral, quadrant
     focus, spread) in both Arabic and English — never inventing lesions.
"""

from typing import Dict, Tuple
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def compute_gradcam_from_activations(activations: np.ndarray, gradients: np.ndarray) -> np.ndarray:
    """Compute a normalized [0, 1] 2D Grad-CAM map from (C, H, W) activations & gradients."""
    weights = gradients.mean(axis=(1, 2), keepdims=True)  # (C, 1, 1)
    cam = (weights * activations).sum(axis=0)             # (H, W)
    cam = np.maximum(cam, 0.0)
    max_val = cam.max()
    if max_val > 1e-8:
        cam = cam / max_val
    return cam.astype(np.float32)


def pytorch_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    class_idx: int,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Run forward + backward on a PyTorch model and return (cam_2d, probs_1d)."""
    activations = []
    gradients = []

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        score = logits[0, class_idx]
        score.backward()
    finally:
        h1.remove()
        h2.remove()

    act = activations[0][0].cpu().numpy()   # (C, H, W)
    grad = gradients[0][0].cpu().numpy()    # (C, H, W)
    cam = compute_gradcam_from_activations(act, grad)
    probs = torch.sigmoid(logits[0]).detach().cpu()
    return cam, probs


def overlay_heatmap(image: Image.Image, cam_2d: np.ndarray, alpha: float = 0.42) -> Image.Image:
    """Resize 2D Grad-CAM [0, 1] to `image.size` and blend using the jet colormap."""
    w, h = image.size
    cam_img = Image.fromarray(np.uint8(np.clip(cam_2d, 0.0, 1.0) * 255)).resize(
        (w, h), resample=Image.Resampling.BILINEAR
    )
    cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0
    colored = matplotlib.colormaps["jet"](cam_norm)[..., :3]  # (H, W, 3) in [0, 1]
    base = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    blended = (1.0 - alpha) * base + alpha * colored
    return Image.fromarray(np.uint8(np.clip(blended * 255.0, 0, 255)))


def summarize_heatmap_region(cam_2d: np.ndarray) -> Dict[str, str]:
    """Describe where the top activation mass sits without claiming specific lesions."""
    h, w = cam_2d.shape
    if cam_2d.max() <= 1e-6:
        return {
            "zone_en": "diffuse / uniform across the image",
            "zone_ar": "موزع بشكل متساوٍ على كامل الصورة دون تركيز محدد",
            "spread_en": "diffuse",
            "spread_ar": "واسع غير متركز",
        }

    # Top 15% threshold of activation values
    thresh = float(np.quantile(cam_2d, 0.85))
    mask = cam_2d >= max(thresh, 0.5)
    if not mask.any():
        mask = cam_2d >= cam_2d.max() * 0.7

    ys, xs = np.nonzero(mask)
    weights = cam_2d[ys, xs]
    cy = float(np.average(ys / max(h - 1, 1), weights=weights))
    cx = float(np.average(xs / max(w - 1, 1), weights=weights))
    active_ratio = float((cam_2d >= 0.5).mean())

    # Radial distance from center (0.5, 0.5)
    dist = float(np.hypot(cx - 0.5, cy - 0.5))
    if dist < 0.16:
        zone_en = "the central region"
        zone_ar = "المنطقة المركزية من الصورة"
    else:
        v_en = "upper" if cy < 0.42 else ("lower" if cy > 0.58 else "mid")
        h_en = "left" if cx < 0.42 else ("right" if cx > 0.58 else "central")
        v_ar = "العلوي" if cy < 0.42 else ("السفلي" if cy > 0.58 else "الأوسط")
        h_ar = "الأيسر" if cx < 0.42 else ("الأيمن" if cx > 0.58 else "المركزي")
        zone_en = f"the {v_en}-{h_en} region"
        zone_ar = f"الجزء {v_ar} {h_ar} من الصورة"

    if active_ratio < 0.12:
        spread_en = "tightly focused"
        spread_ar = "تركيز بؤري محدد"
    elif active_ratio < 0.30:
        spread_en = "moderately localized"
        spread_ar = "تركيز متوسط الاتساع"
    else:
        spread_en = "broadly distributed"
        spread_ar = "انتشار واسع في عدة مناطق"

    return {
        "zone_en": zone_en,
        "zone_ar": zone_ar,
        "spread_en": spread_en,
        "spread_ar": spread_ar,
    }
