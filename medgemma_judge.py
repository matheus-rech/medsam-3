"""
MedGemma Judge — LLM-as-a-judge for SAM3/MedSAM2 segmentation results.

Uses google/medgemma-1.5-4b-it via HuggingFace Inference API to critique
segmentation overlays and provide structured clinical feedback.

Requires:
  HF_TOKEN env var — HuggingFace token with MedGemma gating accepted
  pip install huggingface_hub

Usage:
  from medgemma_judge import judge_segmentation
  verdict = judge_segmentation(overlay_b64, pathology="hemorrhage", n_masks=2, confidence=78)
"""
from __future__ import annotations

import json
import os
import re

# ── Prompt template ───────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an expert neuroradiology AI assistant.
You evaluate AI-generated segmentation overlays on brain CT/MRI images.
Your role is to critique segmentation quality and provide structured clinical feedback.
Always respond with valid JSON only. Do not add prose outside the JSON object."""

_USER_TEMPLATE = """
Evaluate this brain {modality} image with an AI-generated segmentation overlay.

AI system reported:
- Pathology type: {pathology_label}
- Masks detected: {n_masks}
- AI confidence: {confidence}%
- Segmentation method: {method}

Assess the overlay and return exactly this JSON structure:

{{
  "verdict": "<plausible|unlikely|uncertain>",
  "clinical_concern": "<brief 1-sentence clinical concern or 'none'>",
  "anatomical_accuracy": "<correct|questionable|incorrect>",
  "false_positive_risk": "<low|medium|high>",
  "confidence_adjustment": <integer from -30 to +10>,
  "recommendation": "<1 sentence for the clinician>",
  "flags": []
}}

Use "flags" for specific issues, e.g. ["masks overlap midline", "edema not captured", "skull included"].
Respond only with the JSON object.
""".strip()


# ── Inference ─────────────────────────────────────────────────────────────────

def judge_segmentation(
    overlay_b64: str,
    pathology: str = "unknown",
    pathology_label: str | None = None,
    n_masks: int = 0,
    confidence: int = 0,
    method: str = "SAM3 (text-prompt)",
    modality: str = "CT",
    hf_token: str | None = None,
) -> dict:
    """
    Ask MedGemma to evaluate a segmentation overlay.

    Args:
        overlay_b64:      Base64 PNG — the rendered mask overlay returned by /api/segment
        pathology:        Pathology key, e.g. "hemorrhage"
        pathology_label:  Human-readable name, e.g. "Hemorrhage Detection" (defaults to pathology)
        n_masks:          Number of masks the AI detected
        confidence:       AI confidence 0-100
        method:           "SAM3 (text-prompt)" or "MedSAM2 (box-prompt)"
        modality:         "CT" or "MRI" (used for context, not verified)
        hf_token:         HuggingFace token (falls back to HF_TOKEN env var)

    Returns:
        {
            'verdict':              str  — plausible / unlikely / uncertain
            'clinical_concern':     str
            'anatomical_accuracy':  str  — correct / questionable / incorrect
            'false_positive_risk':  str  — low / medium / high
            'confidence_adjustment': int — suggested ± delta
            'recommendation':       str
            'flags':               list[str]
            'adjusted_confidence':  int  — original + adjustment, clamped 0-100
            'judge_model':          str
            'error':               str | None
        }
    """
    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        return _error_result("HF_TOKEN not set — cannot call MedGemma judge.")

    label = pathology_label or pathology.replace("_", " ").title()

    prompt = _USER_TEMPLATE.format(
        modality=modality,
        pathology_label=label,
        n_masks=n_masks,
        confidence=confidence,
        method=method,
    )

    try:
        from huggingface_hub import InferenceClient

        client = InferenceClient(
            model="google/medgemma-1.5-4b-it",
            token=token,
        )

        # Pass overlay as a data-URI image_url — standard for vision-LM via HF InferenceClient
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{overlay_b64}"
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            max_tokens=512,
            temperature=0.2,  # Low temperature for consistent structured output
        )

        raw = response.choices[0].message.content.strip()
        return _parse_verdict(raw, confidence)

    except Exception as e:
        err = str(e)
        # Helpful hint for the most common failure mode
        if "403" in err or "gated" in err.lower() or "access" in err.lower():
            err = "Access denied — accept MedGemma usage policy at hf.co/google/medgemma-1.5-4b-it"
        elif "404" in err or "not found" in err.lower():
            err = "MedGemma not available on serverless inference — try a dedicated endpoint"
        return _error_result(err)


def _parse_verdict(raw: str, original_confidence: int) -> dict:
    """Parse MedGemma's JSON response; fallback gracefully on malformed output."""
    # Extract JSON object even if surrounded by markdown fences
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return _error_result(f"MedGemma returned non-JSON: {raw[:200]}")

    try:
        data = json.loads(match.group())
    except json.JSONDecodeError as e:
        return _error_result(f"JSON parse error: {e} — raw: {raw[:200]}")

    adj = int(data.get("confidence_adjustment", 0))
    adjusted = max(0, min(100, original_confidence + adj))

    return {
        "verdict":               data.get("verdict", "uncertain"),
        "clinical_concern":      data.get("clinical_concern", ""),
        "anatomical_accuracy":   data.get("anatomical_accuracy", "uncertain"),
        "false_positive_risk":   data.get("false_positive_risk", "medium"),
        "confidence_adjustment": adj,
        "recommendation":        data.get("recommendation", ""),
        "flags":                 data.get("flags", []),
        "adjusted_confidence":   adjusted,
        "judge_model":           "google/medgemma-1.5-4b-it",
        "error":                 None,
    }


def _error_result(msg: str) -> dict:
    return {
        "verdict":               "error",
        "clinical_concern":      msg,
        "anatomical_accuracy":   "unknown",
        "false_positive_risk":   "unknown",
        "confidence_adjustment": 0,
        "recommendation":        "MedGemma judge unavailable — rely on AI confidence only.",
        "flags":                 [],
        "adjusted_confidence":   0,
        "judge_model":           "google/medgemma-1.5-4b-it",
        "error":                 msg,
    }
