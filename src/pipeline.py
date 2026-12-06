"""Unified end-to-end inference pipeline for both Eye Screening models:

1. External Eye Model (`best_eye_model.h5` — Cataract, Enophthalmos, Eye Strain, Proptosis)
   -> Ready and active immediately.
2. Retinal Fundus Model (`best_fold*.pt` — Normal, Diabetic Retinopathy, Glaucoma)
   -> Automatically activates as soon as trained checkpoints are placed in
      `checkpoints_b2_384/` or `checkpoints/`.
"""

import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.data.dataset import get_transforms
from src.data.preprocess import preprocess_fundus
from src.explain import overlay_heatmap, pytorch_gradcam, summarize_heatmap_region
from src.models.efficientnet import FundusEfficientNet
from src.models.external_eye import DEFAULT_EXTERNAL_CLASSES, ExternalEyeModel
from src.report import generate_report, render_report_html

MAX_DISPLAY_SIDE = 1024  # large phone photos are downscaled for display/overlay only


def _limit_size(image: Image.Image, max_side: int = MAX_DISPLAY_SIDE) -> Image.Image:
    w, h = image.size
    scale = max_side / max(w, h)
    if scale >= 1.0:
        return image
    return image.resize((int(w * scale), int(h * scale)), resample=Image.Resampling.BILINEAR)


class UnifiedEyeScreeningPipeline:
    """Manages lazy loading and end-to-end execution for External Eye and Fundus models."""

    def __init__(
        self,
        external_h5_path: str = "best_eye_model.h5",
        fundus_ckpt_dirs: Optional[List[str]] = None,
    ):
        self.external_h5_path = external_h5_path
        self.fundus_ckpt_dirs = fundus_ckpt_dirs or ["checkpoints_b2_384", "checkpoints"]
        self._external_model: Optional[ExternalEyeModel] = None
        self._fundus_bundle: Optional[Dict] = None

    def get_external_model(self) -> ExternalEyeModel:
        if self._external_model is None:
            self._external_model = ExternalEyeModel(self.external_h5_path)
        return self._external_model

    def find_fundus_checkpoints(self) -> Tuple[Optional[str], List[str]]:
        """Return (ckpt_dir, list_of_best_fold_paths) if any trained fundus checkpoints exist."""
        for d in self.fundus_ckpt_dirs:
            if os.path.isdir(d):
                pts = sorted(glob.glob(os.path.join(d, "best_fold*.pt")))
                if pts:
                    return d, pts
        return None, []

    def _load_fundus_bundle(self) -> Optional[Dict]:
        if self._fundus_bundle is not None:
            return self._fundus_bundle

        ckpt_dir, ckpt_paths = self.find_fundus_checkpoints()
        if not ckpt_paths:
            return None

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = []
        cfg = None
        for p in ckpt_paths:
            ckpt = torch.load(p, map_location=device, weights_only=False)
            cfg = ckpt.get("config") or cfg
            backbone = cfg["model"]["backbone"] if cfg else "efficientnet_b2"
            m = FundusEfficientNet(backbone=backbone, num_classes=2, pretrained=False)
            m.load_state_dict(ckpt["model_state"])
            m.eval().to(device)
            models.append(m)

        img_size = cfg["data"]["image_size"] if cfg else 384
        thresholds = {"DR": 0.50, "Glaucoma": 0.50}
        thr_path = os.path.join(ckpt_dir, "thresholds.json")
        if os.path.exists(thr_path):
            with open(thr_path, "r", encoding="utf-8") as f:
                thresholds.update(json.load(f).get("thresholds", {}))

        self._fundus_bundle = {
            "ckpt_dir": ckpt_dir,
            "models": models,
            "image_size": img_size,
            "thresholds": thresholds,
            "device": device,
        }
        return self._fundus_bundle

    def analyze_external_eye(
        self,
        image: Image.Image,
        lang: str = "ar",
        provider: str = "template",
        api_key: Optional[str] = None,
        class_order_csv: Optional[str] = None,
    ) -> Tuple[Dict[str, float], Image.Image, str]:
        """Run External Eye classification + Grad-CAM + Arabic/English report."""
        ext_model = self.get_external_model()

        # Class order: use the user override if valid, otherwise ALWAYS reset to the default
        # (previously an old override stayed active after the textbox was cleared).
        ar_map = {c["en"].lower(): c["ar"] for c in DEFAULT_EXTERNAL_CLASSES}
        names = [x.strip() for x in (class_order_csv or "").split(",") if x.strip()]
        if len(names) == 4:
            ext_model.class_defs = [{"en": n, "ar": ar_map.get(n.lower(), n)} for n in names]
        else:
            ext_model.class_defs = [dict(c) for c in DEFAULT_EXTERNAL_CLASSES]

        image = _limit_size(image.convert("RGB"))
        res = ext_model.predict_with_gradcam(image)
        overlay = overlay_heatmap(image, res["cam_2d"])
        spatial = summarize_heatmap_region(res["cam_2d"])

        low_conf_ar = " (ثقة منخفضة — قد تكون العين سليمة أو الصورة غير واضحة)" if res["low_confidence"] else ""
        low_conf_en = " (Low confidence — eye may be healthy or image unclear)" if res["low_confidence"] else ""

        payload = {
            "mode_title_ar": "فحص العين الخارجي — External Eye",
            "mode_title_en": "External Eye Screening",
            "headline_ar": f"{res['pred_ar']} بنسبة ثقة `{res['confidence'] * 100:.1f}%`{low_conf_ar}",
            "headline_en": f"{res['pred_en']} with `{res['confidence'] * 100:.1f}%` confidence{low_conf_en}",
            "scores": res["probabilities"] if lang == "ar" else res["probabilities_en"],
            "spatial_summary": spatial,
            "model_note_ar": (
                "هذا النموذج مخصص لصور العين الخارجية فقط، ومُدرَّب على 4 حالات مرضية بدون فئة (عين سليمة / Normal)؛ "
                "لذلك سيختار أقرب فئة حتى لو كانت العين سليمة."
            ),
            "model_note_en": (
                "This model applies to external eye photos only and uses 4-class softmax without a 'Normal' class; "
                "it will always assign probability mass across these 4 conditions."
            ),
        }
        report_html = generate_report(payload, lang=lang, provider=provider, api_key=api_key)
        scores_ui = res["probabilities"] if lang == "ar" else res["probabilities_en"]
        return scores_ui, overlay, report_html

    def analyze_fundus(
        self,
        image: Image.Image,
        lang: str = "ar",
        provider: str = "template",
        api_key: Optional[str] = None,
    ) -> Tuple[Dict[str, float], Image.Image, str]:
        """Run Retinal Fundus multi-label ensemble + Grad-CAM + Arabic/English report."""
        bundle = self._load_fundus_bundle()
        if bundle is None:
            msg_ar = (
                "### نموذج فحص قاع العين قيد استكمال التدريب\n\n"
                "بمجرد انتهاء تدريب **EfficientNet-B2 @ 384** على Google Colab، نزّل ملفات "
                "`best_fold*.pt` و `thresholds.json` وضعها داخل فولدر `checkpoints_b2_384/` في المشروع، "
                "وسيعمل هذا القسم تلقائياً فوراً دون أي تعديل في الكود."
            )
            msg_en = (
                "### Retinal Fundus Model Awaiting Trained Checkpoints\n\n"
                "Once **EfficientNet-B2 @ 384** finishes training on Google Colab, place "
                "`best_fold*.pt` and `thresholds.json` inside `checkpoints_b2_384/` and this tab "
                "will work automatically."
            )
            return {}, image, render_report_html(msg_ar if lang == "ar" else msg_en, lang=lang)

        img_size = bundle["image_size"]
        device = bundle["device"]
        models = bundle["models"]
        thr_dr = bundle["thresholds"]["DR"]
        thr_gl = bundle["thresholds"]["Glaucoma"]

        # Standardized fundus preprocessing (identical to training/validation)
        prep_img = preprocess_fundus(image.convert("RGB"), image_size=img_size)
        tf = get_transforms(image_size=img_size, is_train=False)
        x = tf(image.convert("RGB")).unsqueeze(0).to(device)

        # Ensemble probabilities across all available folds
        with torch.no_grad():
            fold_probs = [torch.sigmoid(m(x))[0].cpu().numpy() for m in models]
        mean_probs = np.mean(fold_probs, axis=0)  # [p_dr, p_gl]
        p_dr, p_gl = float(mean_probs[0]), float(mean_probs[1])
        p_norm = float(min(1.0 - p_dr, 1.0 - p_gl))

        # Grad-CAM from the Fold-0 model's last conv layer (`conv_head`), explaining the
        # disease with the higher probability. (Probabilities above are the fold ensemble.)
        top_idx = 0 if p_dr >= p_gl else 1
        target_layer = models[0].model.conv_head
        cam_2d, _ = pytorch_gradcam(models[0], x, target_layer, class_idx=top_idx)
        overlay = overlay_heatmap(prep_img, cam_2d)
        spatial = summarize_heatmap_region(cam_2d)

        # Thresholds may be low (tuned for screening sensitivity), so always show the
        # probability next to the threshold to avoid a confusing "7% = positive" headline.
        pos_ar, pos_en = [], []
        if p_dr >= thr_dr:
            pos_ar.append(f"اعتلال الشبكية السكري (DR) — الاحتمال `{p_dr * 100:.1f}%` ≥ عتبة الفحص `{thr_dr * 100:.0f}%`")
            pos_en.append(f"Diabetic Retinopathy — probability `{p_dr * 100:.1f}%` ≥ screening threshold `{thr_dr * 100:.0f}%`")
        if p_gl >= thr_gl:
            pos_ar.append(f"اشتباه جلوكوما (Glaucoma) — الاحتمال `{p_gl * 100:.1f}%` ≥ عتبة الفحص `{thr_gl * 100:.0f}%`")
            pos_en.append(f"Suspected Glaucoma — probability `{p_gl * 100:.1f}%` ≥ screening threshold `{thr_gl * 100:.0f}%`")

        headline_ar = " + ".join(pos_ar) if pos_ar else "لا توجد مؤشرات لاعتلال الشبكية السكري أو الجلوكوما فوق عتبات الفحص (طبيعي مبدئياً)"
        headline_en = " + ".join(pos_en) if pos_en else "No DR or Glaucoma above screening thresholds (likely Normal)"

        scores_ar = {
            "اعتلال الشبكية السكري (DR)": p_dr,
            "اشتباه الجلوكوما (Glaucoma)": p_gl,
            "طبيعي / سليم (Normal)": p_norm,
        }
        scores_en = {
            "Diabetic Retinopathy (DR)": p_dr,
            "Glaucoma (Suspected)": p_gl,
            "Normal": p_norm,
        }
        scores = scores_ar if lang == "ar" else scores_en

        payload = {
            "mode_title_ar": f"فحص قاع العين الشبكي ({len(models)}-Fold Ensemble)",
            "mode_title_en": f"Retinal Fundus Screening ({len(models)}-Fold Ensemble)",
            "headline_ar": headline_ar,
            "headline_en": headline_en,
            "scores": scores,
            "spatial_summary": spatial,
            "model_note_ar": f"عتبات الفحص المفعّلة: DR ≥ {thr_dr:.2f} ، Glaucoma ≥ {thr_gl:.2f}.",
            "model_note_en": f"Active screening thresholds: DR ≥ {thr_dr:.2f}, Glaucoma ≥ {thr_gl:.2f}.",
        }
        report_html = generate_report(payload, lang=lang, provider=provider, api_key=api_key)
        return scores, overlay, report_html
