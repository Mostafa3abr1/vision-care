"""Loader and Grad-CAM wrapper for `best_eye_model.h5` (External Eye 4-class model).

Runs on Keras 3 with the PyTorch backend (`KERAS_BACKEND=torch`), so TensorFlow
is not required.

How loading works (and why it is done manually):
  The .h5 file was saved by Keras 2 (TensorFlow). We rebuild the same inference
  graph in Keras 3 (EfficientNetB0 backbone + GAP -> Dense(256) -> Dense(4)) and
  copy every weight by EXACT layer name + weight name. Loading is strict: any
  missing layer, missing weight or shape mismatch raises an error instead of
  silently leaving random weights.

  Two Keras-version differences are handled explicitly and then verified:
    1. The original backbone has an extra `rescaling_1` layer after `normalization`
       (Keras only adds it when built with ImageNet weights). It has no weights,
       so it would be silently missing. We fold its per-channel scale `s` into the
       normalization variance:  (x - m) / sqrt(v) * s  ==  (x - m) / sqrt(v / s^2).
    2. Keras 3 `Normalization` needs `finalize_state()` after `set_weights()`,
       otherwise it keeps its default mean=0 / variance=1.

Input contract: RGB image resized to 224x224, float32 in [0, 255]
(the model itself does /255 + ImageNet normalization internally).

Data-augmentation layers from training (flip/rotation/zoom) are inference no-ops
and are intentionally not rebuilt.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json
from typing import Dict, List, Optional, Tuple

import h5py
import keras
import numpy as np
import torch
from PIL import Image

from src.explain import compute_gradcam_from_activations

# Assumed class order = alphabetical (Keras `image_dataset_from_directory` default).
# NOT stored in the .h5 file - verify with known example images and override if needed.
DEFAULT_EXTERNAL_CLASSES = [
    {"en": "Cataract", "ar": "المياه البيضاء (Cataract)"},
    {"en": "Enophthalmos", "ar": "غؤور العين (Enophthalmos)"},
    {"en": "Eye Strain", "ar": "إجهاد العين (Eye Strain)"},
    {"en": "Proptosis", "ar": "جحوظ العين (Proptosis)"},
]

LOW_CONFIDENCE_THRESHOLD = 0.55  # below this top-class probability we flag "low confidence"


def _read_model_config(h5_file: h5py.File) -> Dict:
    raw = h5_file.attrs["model_config"]
    return json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)


def _layer_datasets(group: h5py.Group) -> Dict[str, np.ndarray]:
    """Map weight leaf name (e.g. 'kernel', 'moving_mean') -> array for one HDF5 layer group."""
    out = {}

    def _visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            leaf = name.split("/")[-1].split(":")[0]
            out[leaf] = obj[()]

    group.visititems(_visit)
    return out


# Keras 3 weight name -> accepted Keras 2 names (same shape/meaning, renamed between versions)
WEIGHT_NAME_ALIASES = {"kernel": ["kernel", "depthwise_kernel"]}


def _strict_set_weights(layer: keras.layers.Layer, group: h5py.Group) -> None:
    """Assign every weight of `layer` from `group` by exact weight name and shape."""
    available = _layer_datasets(group)
    values = []
    for w in layer.weights:
        w_name = w.name.split("/")[-1].split(":")[0]
        src_name = next((n for n in WEIGHT_NAME_ALIASES.get(w_name, [w_name]) if n in available), None)
        if src_name is None:
            raise KeyError(f"Layer '{layer.name}': weight '{w_name}' not found in h5 (has {list(available)})")
        arr = np.asarray(available[src_name])
        target_shape = tuple(w.shape)
        if arr.shape != target_shape:
            if arr.size == int(np.prod(target_shape)):  # e.g. scalar () vs (1,)
                arr = arr.reshape(target_shape)
            else:
                raise ValueError(f"Layer '{layer.name}' weight '{w_name}': h5 {arr.shape} != model {target_shape}")
        values.append(arr)
    layer.set_weights(values)


def _build_and_load(h5_path: str) -> Tuple[keras.Model, keras.Model]:
    """Rebuild the inference graph and strictly load all weights from `h5_path`.

    Returns:
        backbone: EfficientNetB0 features, (N, 224, 224, 3) in [0,255] -> (N, 7, 7, 1280)
        head:     GAP -> Dense(256, relu) -> Dense(4) LOGITS (softmax applied by caller)
    """
    backbone = keras.applications.EfficientNetB0(include_top=False, weights=None, input_shape=(224, 224, 3))

    feat_in = keras.Input(shape=(7, 7, 1280), name="feat_in")
    x = keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(feat_in)
    x = keras.layers.Dense(256, activation="relu", name="dense")(x)
    logits = keras.layers.Dense(4, activation=None, name="dense_1")(x)
    head = keras.Model(feat_in, logits, name="effnet_head")

    with h5py.File(h5_path, "r") as f:
        cfg = _read_model_config(f)
        top_layers = {l["name"]: l for l in cfg["config"]["layers"]}

        # Sanity-check the head architecture matches what we rebuilt
        if top_layers["dense_1"]["config"]["units"] != 4 or top_layers["dense"]["config"]["units"] != 256:
            raise ValueError("Unexpected head architecture in h5 (expected Dense(256) -> Dense(4)).")

        # Per-channel scale of the original `rescaling_1` layer (see module docstring)
        eff_layers = {l["name"]: l for l in top_layers["efficientnetb0"]["config"]["layers"]}
        rescale_1 = np.asarray(eff_layers["rescaling_1"]["config"]["scale"], dtype=np.float32) \
            if "rescaling_1" in eff_layers else np.ones(3, dtype=np.float32)

        mw = f["model_weights"]
        eff_grp = mw["efficientnetb0"]

        # 1) Backbone: every layer with weights must be loaded
        weighted = [l for l in backbone.layers if l.weights]
        for layer in weighted:
            if layer.name not in eff_grp:
                raise KeyError(f"Backbone layer '{layer.name}' missing from h5 file")
            _strict_set_weights(layer, eff_grp[layer.name])

        # 2) Head
        for name in ["dense", "dense_1"]:
            _strict_set_weights(head.get_layer(name), mw[name])

    # 3) Fold rescaling_1 into Normalization variance, then finalize Keras 3 state
    norm = backbone.get_layer("normalization")
    mean, var, count = [np.asarray(w) for w in norm.get_weights()]
    orig_mean, orig_var = mean.copy(), var.copy()
    norm.set_weights([mean, var / (rescale_1.reshape(var.shape) ** 2), count])
    norm.finalize_state()

    # 4) Verify the stem preprocessing numerically against the original formula
    probe = np.random.default_rng(0).uniform(0, 255, size=(1, 224, 224, 3)).astype(np.float32)
    stem_model = keras.Model(backbone.input, norm.output)
    got = keras.ops.convert_to_numpy(stem_model(probe, training=False))
    expected = ((probe / 255.0 - orig_mean.reshape(1, 1, 1, 3)) / np.sqrt(orig_var.reshape(1, 1, 1, 3))) \
        * rescale_1.reshape(1, 1, 1, 3)
    if not np.allclose(got, expected, atol=1e-3):
        raise RuntimeError(f"Input preprocessing check failed (max err {np.abs(got - expected).max():.4f})")

    return backbone, head


class ExternalEyeModel:
    """Inference + Grad-CAM wrapper around `best_eye_model.h5`."""

    def __init__(self, h5_path: str = "best_eye_model.h5", class_defs: Optional[List[Dict[str, str]]] = None):
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"External eye model not found: {h5_path}")
        self.h5_path = h5_path
        self.class_defs = class_defs or [dict(c) for c in DEFAULT_EXTERNAL_CLASSES]
        self.backbone, self.head = _build_and_load(h5_path)

    def predict_with_gradcam(self, image: Image.Image, target_idx: Optional[int] = None) -> Dict:
        """Run prediction + Grad-CAM on a single RGB external-eye image."""
        resized = image.convert("RGB").resize((224, 224), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)[None, ...]  # (1, 224, 224, 3), [0, 255]

        # Backbone forward without building an autograd graph (faster, less memory)
        with torch.no_grad():
            feats = self.backbone(arr, training=False)
        feats = torch.as_tensor(feats).detach().clone().requires_grad_(True)  # (1, 7, 7, 1280)

        logits = self.head(feats, training=False)  # (1, 4)
        probs = torch.softmax(logits[0].float(), dim=-1).detach().cpu().numpy()
        pred_idx = int(np.argmax(probs)) if target_idx is None else int(target_idx)

        # Gradient of the chosen class logit w.r.t. the last conv features (no param grads)
        (grads,) = torch.autograd.grad(logits[0, pred_idx], feats)

        act = np.transpose(feats.detach().cpu().numpy()[0], (2, 0, 1))  # (C, H, W)
        grad = np.transpose(grads.detach().cpu().numpy()[0], (2, 0, 1))
        cam_2d = compute_gradcam_from_activations(act, grad)

        n = len(self.class_defs)
        return {
            "pred_idx": pred_idx,
            "pred_en": self.class_defs[pred_idx]["en"],
            "pred_ar": self.class_defs[pred_idx]["ar"],
            "confidence": float(probs[pred_idx]),
            "probabilities": {self.class_defs[i]["ar"]: float(probs[i]) for i in range(n)},
            "probabilities_en": {self.class_defs[i]["en"]: float(probs[i]) for i in range(n)},
            "cam_2d": cam_2d,
            "low_confidence": bool(probs[pred_idx] < LOW_CONFIDENCE_THRESHOLD),
        }
