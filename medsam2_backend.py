"""
MedSAM2 Backend — SAM2ImagePredictor singleton for box-prompt medical segmentation.

Uses Meta's SAM2 library with the MedSAM2 fine-tuned checkpoint from wanglab/MedSAM2.
Falls back to SAM2.1-hiera-tiny (general) if the medical checkpoint is unavailable.

Device priority: MPS (Apple Silicon) → CPU.
SAM2 is MPS-compatible, unlike SAM3 which crashes with grid_sample on MPS.
"""
from __future__ import annotations

import os
import numpy as np
from PIL import Image

_backend: "_MedSAM2Backend | None" = None


def _detect_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except ImportError:
        return "cpu"


def _download_checkpoint() -> tuple[str, str]:
    """
    Download MedSAM2 checkpoint + matching config from HuggingFace.

    Primary:  wanglab/MedSAM2 — MedSAM2_latest.pt + configs/sam2.1_hiera_t512.yaml
              (~150 MB, fine-tuned on 455K medical volumes at 512x512)
    Fallback: facebook/sam2.1-hiera-tiny — general SAM2.1 tiny at 1024x1024

    Returns: (checkpoint_path, config_name) where config_name is passed to build_sam2()
    """
    chk_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
    os.makedirs(chk_dir, exist_ok=True)

    primary_ckpt = os.path.join(chk_dir, "MedSAM2_latest.pt")
    primary_cfg  = os.path.join(chk_dir, "sam2.1_hiera_t512.yaml")

    if os.path.exists(primary_ckpt) and os.path.exists(primary_cfg):
        print("[MedSAM2Backend] Found cached MedSAM2_latest.pt + sam2.1_hiera_t512.yaml")
        return primary_ckpt, primary_cfg

    fallback_ckpt = os.path.join(chk_dir, "sam2.1_hiera_tiny.pt")
    if os.path.exists(fallback_ckpt):
        print("[MedSAM2Backend] Found cached sam2.1_hiera_tiny.pt (fallback, 1024px config)")
        return fallback_ckpt, "sam2.1_hiera_t.yaml"

    try:
        from huggingface_hub import hf_hub_download
        print("[MedSAM2Backend] Downloading MedSAM2_latest.pt from wanglab/MedSAM2...")
        ckpt = hf_hub_download(
            repo_id="wanglab/MedSAM2",
            filename="MedSAM2_latest.pt",
            local_dir=chk_dir,
        )
        print("[MedSAM2Backend] Downloading sam2.1_hiera_t512.yaml config...")
        try:
            cfg_file = hf_hub_download(
                repo_id="wanglab/MedSAM2",
                filename="configs/sam2.1_hiera_t512.yaml",
                local_dir=chk_dir,
            )
        except Exception:
            # Config may be at root level in some repo versions
            cfg_file = hf_hub_download(
                repo_id="wanglab/MedSAM2",
                filename="sam2.1_hiera_t512.yaml",
                local_dir=chk_dir,
            )
        return ckpt, cfg_file
    except Exception as e:
        print(f"[MedSAM2Backend] MedSAM2 download failed ({e}), falling back to SAM2.1-hiera-tiny")
        try:
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download(
                repo_id="facebook/sam2.1-hiera-tiny",
                filename="sam2.1_hiera_tiny.pt",
                local_dir=chk_dir,
            )
            return ckpt, "sam2.1_hiera_t.yaml"
        except Exception as e2:
            raise RuntimeError(
                f"Failed to download both MedSAM2 and SAM2.1-hiera-tiny checkpoints: {e2}"
            )


class _MedSAM2Backend:
    def __init__(self) -> None:
        self.predictor = None
        self.device = _detect_device()
        print(f"[MedSAM2Backend] Device: {self.device} (model not yet loaded — lazy init)")

    def _ensure_loaded(self) -> None:
        if self.predictor is not None:
            return

        print("[MedSAM2Backend] Loading SAM2 model for box-prompt segmentation...")
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        checkpoint, config = _download_checkpoint()

        # Use the config matched to the checkpoint:
        # - MedSAM2_latest.pt -> sam2.1_hiera_t512.yaml (512x512, matching training resolution)
        # - Fallback sam2.1-hiera-tiny -> sam2.1_hiera_t.yaml (1024x1024, Meta's standard)
        model = build_sam2(config, checkpoint, device=self.device)
        self.predictor = SAM2ImagePredictor(model)
        print(f"[MedSAM2Backend] Ready on {self.device} ({os.path.basename(checkpoint)}, {os.path.basename(config) if os.path.isabs(config) else config})")

    def segment_box(self, image: Image.Image, box: list) -> dict:
        """
        Segment a region specified by a bounding-box prompt.

        Args:
            image: PIL RGB image (any size)
            box:   [x1, y1, x2, y2] in pixel coordinates

        Returns:
            {
                'masks':  np.ndarray (N, H, W) bool — segmentation masks
                'scores': np.ndarray (N,) float   — confidence scores
                'boxes':  np.ndarray (1, 4) float  — echoed box for _render_masks
            }
        """
        self._ensure_loaded()
        import torch

        np_img = np.array(image.convert("RGB"))
        box_np = np.array(box, dtype=np.float32)  # shape (4,)

        with torch.inference_mode():
            self.predictor.set_image(np_img)
            masks_raw, scores_raw, _ = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_np[None, :],      # (1, 4) — single box
                multimask_output=False,   # one mask per box
            )

        # SAM2ImagePredictor.predict() returns numpy when return_logits=False (default).
        # Shape: masks_raw is (1, H, W) bool, scores_raw is (1,) float.
        # Squeeze any extra leading dim that SAM2 may add.
        masks = np.atleast_3d(masks_raw)
        if masks.ndim == 4:          # (1, 1, H, W) → (1, H, W)
            masks = masks[:, 0]
        masks = masks.astype(bool)

        scores = np.asarray(scores_raw).flatten()  # always (N,)

        return {
            "masks": masks,
            "scores": scores,
            "boxes": box_np[None, :],  # (1, 4) — for _render_masks label pill
        }


def get_backend() -> _MedSAM2Backend:
    """Return the module-level MedSAM2 singleton (created on first call)."""
    global _backend
    if _backend is None:
        _backend = _MedSAM2Backend()
    return _backend
