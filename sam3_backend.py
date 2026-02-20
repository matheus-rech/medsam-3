"""
SAM3 Backend — Singleton model manager for Meta's Segment Anything Model 3.

Handles:
- Device detection: CUDA → MPS (Apple Silicon) → CPU
- Lazy loading: model only loaded on first request (~3.2GB download on first run)
- Correct Sam3Processor API wrapping (actual Meta SAM3 v0.1.0)

Key API notes (from actual sam3 package):
- set_text_prompt(prompt, state) — text first, state second
- add_geometric_prompt(box, label, state) — box in normalized [cx, cy, w, h]
- Output state: masks (N,1,H,W) bool tensor, boxes (N,4) tensor, scores (N,) tensor

The model checkpoint auto-downloads from HuggingFace (facebook/sam3) on first
call to _ensure_loaded(). HF_TOKEN must be set in the environment.
"""

from PIL import Image
from typing import Optional
import numpy as np

_backend = None  # Module-level singleton


def _detect_device() -> str:
    """Detect best available device: CUDA → MPS (Apple Silicon) → CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except ImportError:
        return "cpu"  # torch not yet installed


def _tensor_to_numpy(t) -> Optional[np.ndarray]:
    """Convert a torch tensor to numpy, safely handling device and dtype."""
    if t is None:
        return None
    try:
        return t.detach().cpu().numpy()
    except Exception:
        return None


class _SAM3Backend:
    """Internal SAM3 model wrapper. Use get_backend() to obtain the singleton."""

    def __init__(self):
        self.model = None
        self.processor = None
        self.device = _detect_device()
        print(f"[SAM3Backend] Device: {self.device} (model not yet loaded)")

    def _ensure_loaded(self):
        """Lazy-load SAM3 model on first request (downloads ~3.2GB checkpoint once)."""
        if self.model is not None:
            return
        print("[SAM3Backend] Loading SAM3 model (first use — may download ~3.2GB)...")
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as e:
            raise ImportError(
                f"SAM3 not installed: {e}\n"
                "Install with: pip install git+https://github.com/facebookresearch/sam3.git"
            ) from e

        # SAM3 uses grid_sample with empty geometric prompts which crashes MPS
        # (PyTorch MPS internal assertion: "Placeholder tensor is empty!").
        # Force CPU for now — SAM3 is only fully validated on CUDA.
        if self.device == "mps":
            print("[SAM3Backend] MPS detected — SAM3 grid_sample is incompatible; using CPU")
            self.device = "cpu"

        build_device = "cuda" if self.device == "cuda" else "cpu"
        self.model = build_sam3_image_model(device=build_device, eval_mode=True)

        # Sam3Processor takes device as a separate arg
        # Lower confidence_threshold from 0.5 to 0.1: SAM3 grounding scores are
        # naturally in the 10-30% range for open-vocab medical prompts.
        self.processor = Sam3Processor(self.model, device=self.device, confidence_threshold=0.1)
        print(f"[SAM3Backend] Model loaded on {self.device}")

    def set_image(self, image: Image.Image) -> dict:
        """
        Encode image into SAM3 image embedding state.

        Args:
            image: PIL RGB image

        Returns:
            State dict to pass to prompt methods.
        """
        self._ensure_loaded()
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.processor.set_image(image)

    def text_prompt(self, state: dict, prompt: str) -> dict:
        """
        Segment using open-vocabulary text (comma-separated noun phrases).

        Returns state with 'masks' (N,1,H,W bool), 'boxes' (N,4), 'scores' (N,).
        """
        self._ensure_loaded()
        # Actual API: set_text_prompt(prompt, state) — prompt is first arg
        result = self.processor.set_text_prompt(prompt=prompt, state=state)
        return _standardise_output(result)

    def box_prompt(self, state: dict, box: list, label: bool = True) -> dict:
        """
        Segment using a bounding box prompt.

        Args:
            state: Image embedding state from set_image()
            box: [x1, y1, x2, y2] in pixel coordinates
            label: True=positive (include region), False=negative (exclude)

        Returns:
            State with 'masks', 'boxes', 'scores'.
        """
        self._ensure_loaded()
        orig_w = state.get("original_width", 1)
        orig_h = state.get("original_height", 1)

        x1, y1, x2, y2 = box
        # Sam3Processor expects normalized [cx, cy, w, h]
        cx = (x1 + x2) / 2.0 / orig_w
        cy = (y1 + y2) / 2.0 / orig_h
        w = abs(x2 - x1) / orig_w
        h = abs(y2 - y1) / orig_h

        result = self.processor.add_geometric_prompt(
            box=[cx, cy, w, h], label=label, state=state
        )
        return _standardise_output(result)

    def point_prompt(self, state: dict, points: list, labels: list) -> dict:
        """
        Segment using point prompts (approximated as tiny bounding boxes).

        Args:
            state: Image embedding state from set_image()
            points: [[x, y], ...] pixel coordinates
            labels: [1=positive, 0=negative, ...] per point

        Returns:
            State with 'masks', 'boxes', 'scores'.
        """
        self._ensure_loaded()
        orig_w = state.get("original_width", 1)
        orig_h = state.get("original_height", 1)
        point_size = 0.01  # 1% of image dimension as tiny box half-size

        for (x, y), lbl in zip(points, labels):
            cx = x / orig_w
            cy = y / orig_h
            result = self.processor.add_geometric_prompt(
                box=[cx, cy, point_size, point_size],
                label=bool(lbl),
                state=state,
            )
            state = result  # each call updates state in-place and re-runs inference

        return _standardise_output(state)


def _standardise_output(state: dict) -> dict:
    """
    Convert SAM3 state tensors to numpy arrays for downstream use.

    SAM3 returns:
        state["masks"]  → (N, 1, H, W) bool tensor
        state["boxes"]  → (N, 4) float tensor, pixel-coord xyxy
        state["scores"] → (N,) float tensor
    """
    masks_t = state.get("masks")
    boxes_t = state.get("boxes")
    scores_t = state.get("scores")

    # Squeeze the channel dim: (N,1,H,W) → (N,H,W)
    masks_np = _tensor_to_numpy(masks_t)
    if masks_np is not None and masks_np.ndim == 4:
        masks_np = masks_np[:, 0, :, :]  # drop channel dim

    state["masks"] = masks_np
    state["boxes"] = _tensor_to_numpy(boxes_t)
    state["scores"] = _tensor_to_numpy(scores_t)
    return state


def get_backend() -> _SAM3Backend:
    """
    Return the module-level SAM3 backend singleton.

    Creates the singleton on first call; model loads lazily on first prompt.
    """
    global _backend
    if _backend is None:
        _backend = _SAM3Backend()
    return _backend
