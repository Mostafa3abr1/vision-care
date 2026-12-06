"""Gradio Web Application for Unified Eye Screening PoC.

Supports TWO models side-by-side:
  1. External Eye Screening (`best_eye_model.h5` — active immediately):
     Cataract, Enophthalmos, Eye Strain, Proptosis + Grad-CAM + Arabic/English Report.
  2. Retinal Fundus Screening (`checkpoints_b2_384` / `checkpoints` — plug-and-play):
     Normal, Diabetic Retinopathy, Glaucoma + Grad-CAM + Arabic/English Report.

Run locally with:
    python app.py
"""

import gradio as gr
from PIL import Image

from src.pipeline import UnifiedEyeScreeningPipeline

pipeline = UnifiedEyeScreeningPipeline(external_h5_path="best_eye_model.h5")


def run_external(
    image: Image.Image,
    lang_choice: str,
    provider: str,
    api_key: str,
    class_order: str,
):
    if image is None:
        return {}, None, "<p style='color:#dc2626;'>يرجى رفع صورة للعين أولاً / Please upload an image first.</p>"
    lang = "ar" if "العربية" in lang_choice else "en"
    return pipeline.analyze_external_eye(
        image=image,
        lang=lang,
        provider=provider,
        api_key=api_key.strip() or None,
        class_order_csv=class_order,
    )


def run_fundus(
    image: Image.Image,
    lang_choice: str,
    provider: str,
    api_key: str,
):
    if image is None:
        return {}, None, "<p style='color:#dc2626;'>يرجى رفع صورة لقاع العين أولاً / Please upload a fundus image first.</p>"
    lang = "ar" if "العربية" in lang_choice else "en"
    return pipeline.analyze_fundus(
        image=image,
        lang=lang,
        provider=provider,
        api_key=api_key.strip() or None,
    )


def build_ui() -> gr.Blocks:
    ckpt_dir, ckpt_files = pipeline.find_fundus_checkpoints()
    fundus_status = (
        f"✅ جاهز ({len(ckpt_files)} ملفات في `{ckpt_dir}`)"
        if ckpt_files
        else "⏳ بانتظار وضع ملفات `best_fold*.pt` في `checkpoints_b2_384/` بعد انتهاء تدريب Colab"
    )

    with gr.Blocks(title="Vision Care — AI Eye Screening PoC") as demo:
        gr.Markdown(
            "# 👁️ نظام الفحص الذكي للعين — Vision Care AI PoC\n"
            "نظام تعليمي للفحص المبدئي يولّد **(1) التصنيف، (2) درجة الثقة، (3) التفسير البصري Grad-CAM، (4) تقريراً منظماً بالعربية أو الإنجليزية**."
        )

        with gr.Row():
            lang_choice = gr.Radio(
                choices=["العربية (Arabic)", "English"],
                value="العربية (Arabic)",
                label="لغة التقرير / Report Language",
            )
            provider = gr.Dropdown(
                choices=["template", "gemini", "openai"],
                value="template",
                label="مولّد التقرير / Report Engine (template = فوري بدون API)",
            )
            api_key = gr.Textbox(
                label="مفتاح API (اختياري لـ Gemini / OpenAI)",
                type="password",
                placeholder="اتركه فارغاً لاستخدام القالب الفوري...",
            )

        with gr.Tabs():
            # Tab 1: External Eye Model (Active right now!)
            with gr.TabItem("1️⃣ فحص العين الخارجي (External Eye — شغال الآن)"):
                gr.Markdown(
                    "**النموذج المفعّل:** `best_eye_model.h5` — يفحص **صور العين الخارجية** للكشف عن: "
                    "*المياه البيضاء (Cataract)، غؤور العين (Enophthalmos)، إجهاد العين (Eye Strain)، جحوظ العين (Proptosis)*."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        ext_input = gr.Image(type="pil", label="ارفع صورة العين الخارجية (External Eye Photo)")
                        with gr.Accordion("⚙️ إعداد ترتيب الفئات (اختياري)", open=False):
                            class_order = gr.Textbox(
                                value="Cataract, Enophthalmos, Eye Strain, Proptosis",
                                label="ترتيب الفئات الـ 4 في الموديل (مفصولة بفاصلة)",
                            )
                        ext_btn = gr.Button("🔍 تحليل الصورة وتوليد التقرير", variant="primary")
                    with gr.Column(scale=1):
                        ext_probs = gr.Label(num_top_classes=4, label="الاحتمالات / Confidence Scores")
                        ext_cam = gr.Image(type="pil", label="خريطة التركيز البصري (Grad-CAM)")
                ext_report = gr.HTML(label="التقرير الطبي المبدئي")

                ext_btn.click(
                    fn=run_external,
                    inputs=[ext_input, lang_choice, provider, api_key, class_order],
                    outputs=[ext_probs, ext_cam, ext_report],
                )

            # Tab 2: Retinal Fundus Model (Ready as soon as checkpoints are placed)
            with gr.TabItem("2️⃣ فحص قاع العين الشبكي (Retinal Fundus — DR & Glaucoma)"):
                gr.Markdown(
                    f"**حالة نموذج قاع العين:** {fundus_status}\n\n"
                    "يفحص **صور قاع العين (Color Fundus)** للكشف المتعدد عن: "
                    "*طبيعي (Normal)، اعتلال الشبكية السكري (DR)، واشتباه الجلوكوما (Glaucoma)*."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        fun_input = gr.Image(type="pil", label="ارفع صورة قاع العين (Fundus Image)")
                        fun_btn = gr.Button("🔍 تحليل قاع العين وتوليد التقرير", variant="primary")
                    with gr.Column(scale=1):
                        fun_probs = gr.Label(num_top_classes=3, label="الاحتمالات / Confidence Scores")
                        fun_cam = gr.Image(type="pil", label="خريطة التركيز البصري (Grad-CAM)")
                fun_report = gr.HTML(label="التقرير الطبي المبدئي")

                fun_btn.click(
                    fn=run_fundus,
                    inputs=[fun_input, lang_choice, provider, api_key],
                    outputs=[fun_probs, fun_cam, fun_report],
                )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(inbrowser=True)
