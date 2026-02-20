"""
MedSAM3 — Unified router combining SAM3 (text prompts) + MedSAM2 (box prompts).

Routing logic:
  text_segment(image, prompt) → SAM3  (open-vocabulary grounding, its strength)
  box_segment(image, box)     → MedSAM2 (SAM2ImagePredictor, precise box segmentation)

Each backend is a module-level singleton loaded lazily on first call.
"""
from __future__ import annotations

from PIL import Image


def text_segment(image: Image.Image, prompt: str) -> dict:
    """
    Text-prompt segmentation via SAM3.

    Args:
        image:  PIL RGB image
        prompt: Comma-separated class names, e.g. "intracerebral hemorrhage, blood"

    Returns:
        {'masks': np.ndarray (N, H, W), 'scores': np.ndarray (N,), 'boxes': np.ndarray (N, 4)}
    """
    from sam3_backend import get_backend
    backend = get_backend()
    state = backend.set_image(image)
    return backend.text_prompt(state, prompt)


def box_segment(image: Image.Image, box: list) -> dict:
    """
    Box-prompt segmentation via MedSAM2 (SAM2ImagePredictor).

    Args:
        image: PIL RGB image
        box:   [x1, y1, x2, y2] pixel coordinates

    Returns:
        {'masks': np.ndarray (N, H, W), 'scores': np.ndarray (N,), 'boxes': np.ndarray (1, 4)}
    """
    from medsam2_backend import get_backend
    backend = get_backend()
    return backend.segment_box(image, box)
