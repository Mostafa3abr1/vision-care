"""Provider-agnostic structured report generator (Arabic RTL + English LTR).

Supports:
  1. Built-in grounded template report (works offline immediately with zero API key).
  2. Optional LLM polishing (Gemini API or OpenAI-compatible API) strictly constrained
     to the classifier's outputs and coarse spatial heatmap summary, with zero
     unverified clinical/lesion claims and mandatory screening disclaimers.
"""

import json
import urllib.request
from typing import Dict, Optional


SYSTEM_PROMPT = """You are a careful medical-AI report writer for an educational eye-screening proof-of-concept.
STRICT RULES:
1. ONLY state the provided model type, predicted class(es), confidence percentages, and coarse heatmap focus region.
2. NEVER invent clinical lesions, measurements, or anatomical structures (e.g., do NOT mention cup-to-disc ratio, microaneurysms, hemorrhages, exudates, or intra-ocular pressure).
3. Clearly state that this output is an automated educational screening aid, NOT a medical diagnosis, and advise consulting an ophthalmologist.
4. If `model_notes` mentions a model limitation (e.g., no healthy/normal class in the external-eye model), include that warning clearly.
5. Write clearly in the requested language (`ar` = Modern Standard Arabic, `en` = English) using short structured sections.
"""


def _call_gemini(prompt: str, api_key: str, model: str = "gemini-2.5-flash") -> str:
    # API key goes in a header, not the URL, so it never ends up in logs/tracebacks
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai_compatible(
    prompt: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1/chat/completions",
) -> str:
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def build_template_report(payload: Dict, lang: str = "ar") -> str:
    """Deterministic, strictly grounded report in Arabic or English."""
    spatial = payload["spatial_summary"]
    probs_lines = "\n".join(
        f"- **{k}**: `{v * 100:.1f}%`" for k, v in payload["scores"].items()
    )

    if lang == "ar":
        note_html = (
            f"\n\n**ملاحظة هامة حول النموذج:** {payload['model_note_ar']}"
            if payload.get("model_note_ar")
            else ""
        )
        return (
            f"### تقرير الفحص الآلي المبدئي ({payload['mode_title_ar']})\n\n"
            f"**1. النتيجة المتوقعة:** {payload['headline_ar']}\n\n"
            f"**2. درجات الثقة (الاحتمالات):**\n{probs_lines}\n\n"
            f"**3. التفسير البصري (Grad-CAM):**\n"
            f"- ركّز النموذج أثناء اتخاذ القرار على **{spatial['zone_ar']}** بنمط **{spatial['spread_ar']}**.\n"
            f"- توضح الخريطة الحرارية المرفقة المناطق الأكثر تأثيراً في قرار الشبكة العصبية دون الجزم بوجود إصابات تشريحية بعينها."
            f"{note_html}\n\n"
            f"---\n"
            f"**تنبيه طبي وإخلاء مسؤولية:** هذه النتيجة صادرة عن نظام ذكاء اصطناعي لأغراض البحث والتعليم والفحص المبدئي فقط، "
            f"**وليست تشخيصاً طبياً معتمداً**. يُرجى مراجعة طبيب عيون مختص لإجراء الفحص الإكلينيكي اللازم."
        )

    note_en = (
        f"\n\n**Model Limitation Note:** {payload['model_note_en']}"
        if payload.get("model_note_en")
        else ""
    )
    return (
        f"### Automated Screening Report ({payload['mode_title_en']})\n\n"
        f"**1. Predicted Finding:** {payload['headline_en']}\n\n"
        f"**2. Confidence Scores:**\n{probs_lines}\n\n"
        f"**3. Visual Explanation (Grad-CAM):**\n"
        f"- Model attention concentrated on **{spatial['zone_en']}** ({spatial['spread_en']} activation).\n"
        f"- The attached heatmap reflects pixel-level model focus rather than confirmed anatomical lesions."
        f"{note_en}\n\n"
        f"---\n"
        f"**Screening Disclaimer:** This output is an educational AI screening aid and **not a clinical diagnosis**. "
        f"Please consult a qualified ophthalmologist for medical evaluation."
    )


def render_report_html(markdown_text: str, lang: str = "ar") -> str:
    """Wrap structured text into clean RTL (Arabic) or LTR (English) HTML."""
    import html
    import re

    direction = "rtl" if lang == "ar" else "ltr"
    align = "right" if lang == "ar" else "left"
    escaped = html.escape(markdown_text)
    escaped = re.sub(r"^### (.+)$", r"<h3 style='margin-top:0;color:#1e3a8a;'>\1</h3>", escaped, flags=re.M)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<code style='background:#e2e8f0;padding:1px 5px;border-radius:4px;'>\1</code>", escaped)
    escaped = escaped.replace("\n---\n", "<hr style='border:0;border-top:1px solid #cbd5e1;margin:12px 0;'>")
    escaped = escaped.replace("\n", "<br>")

    return (
        f"<div dir='{direction}' style='text-align:{align}; font-family: Tahoma, Segoe UI, Arial, sans-serif; "
        f"line-height:1.75; background:#f8fafc; color:#0f172a; border:1px solid #cbd5e1; "
        f"border-radius:10px; padding:18px;'>{escaped}</div>"
    )


def generate_report(
    payload: Dict,
    lang: str = "ar",
    provider: str = "template",
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """Generate structured HTML report using template (default) or LLM API."""
    if provider == "template" or not api_key:
        md = build_template_report(payload, lang=lang)
        return render_report_html(md, lang=lang)

    user_prompt = (
        f"Language: {'Arabic (Modern Standard Arabic)' if lang == 'ar' else 'English'}\n"
        f"Structured classifier & Grad-CAM data (JSON):\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        f"Write the structured screening report following all system rules."
    )
    try:
        if provider == "gemini":
            md = _call_gemini(user_prompt, api_key=api_key, model=model_name or "gemini-2.5-flash")
        elif provider == "openai":
            md = _call_openai_compatible(user_prompt, api_key=api_key, model=model_name or "gpt-4o-mini")
        else:
            md = build_template_report(payload, lang=lang)
    except Exception as exc:
        # Never echo raw exception text (could contain request details); show the type only
        md = build_template_report(payload, lang=lang) + f"\n\n*(LLM unavailable ({type(exc).__name__}); template report shown instead.)*"

    return render_report_html(md, lang=lang)
