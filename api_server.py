"""
SAM3 API Server — FastAPI backend for the glassmorphic HTML UI.

Serves clinical_ui_v2.html and provides SAM3 inference endpoints.

Usage:
    source venv/bin/activate
    python api_server.py
    # Opens http://localhost:8000
"""

import base64
import io
import os
import tempfile
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image

app = FastAPI(title="SAM3 Clinical API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-process image store (image_id → PIL Image) ────────────────────────────

class _BoundedImageStore:
    """LRU-bounded image store. Evicts oldest entry when maxsize is reached."""
    def __init__(self, maxsize: int = 50) -> None:
        self._store: OrderedDict[str, Image.Image] = OrderedDict()
        self._maxsize = maxsize

    def __setitem__(self, key: str, img: Image.Image) -> None:
        if key in self._store:
            del self._store[key]
        elif len(self._store) >= self._maxsize:
            self._store.popitem(last=False)  # evict oldest
        self._store[key] = img

    def get(self, key: str) -> "Image.Image | None":
        return self._store.get(key)

    def __len__(self) -> int:
        return len(self._store)

_image_store = _BoundedImageStore(maxsize=50)

MAX_PATHOLOGIES = 11  # number of defined PATHOLOGY_CONFIGS entries

HTML_PATH    = Path(__file__).parent / "clinical_ui_v2.html"
SAMPLE_DIR   = Path(__file__).parent / "sample_cases"

# Human-readable labels for sample files
_SAMPLE_LABELS = {
    "CT_s1_i0100_skull_base":  "Skull Base (i0100)",
    "CT_s1_i0150_hemorrhage":  "Hemorrhage (i0150)",
    "CT_s1_i0200_midventricle": "Mid-Ventricle (i0200)",
    "CT_s1_i0250_highcut":     "High Cut (i0250)",
    "CT_s1_i0300_vertex":      "Vertex (i0300)",
}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return HTML_PATH.read_text(encoding="utf-8")


@app.get("/api/samples")
async def list_samples():
    """
    Return all sample brain CT images with b64 previews.

    Each sample is pre-registered in the image store so callers can
    immediately pass its image_id to /api/segment without a separate upload.
    """
    if not SAMPLE_DIR.exists():
        return {"samples": []}

    samples = []
    for path in sorted(SAMPLE_DIR.glob("*.jpg")) + sorted(SAMPLE_DIR.glob("*.png")):  # type: ignore[operator]
        key = f"sample_{path.stem}"
        img = _image_store.get(key)
        if img is None:
            img = Image.open(path).convert("RGB")
            _image_store[key] = img

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        preview_b64 = base64.b64encode(buf.getvalue()).decode()

        samples.append({
            "image_id":    key,
            "name":        _SAMPLE_LABELS.get(path.stem, path.stem),
            "width":       img.width,
            "height":      img.height,
            "preview_b64": preview_b64,
        })

    return {"samples": samples}


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Accept a medical image upload.

    Handles DICOM / NIfTI via MedicalImageLoader; falls back to PIL for PNG/JPEG.

    Returns:
        {image_id, width, height, preview_b64}
    """
    data = await file.read()
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()

    # Load image
    pil_img: Image.Image
    try:
        if ext in (".dcm", ".nii", ".gz"):
            from clinical.dicom_loader import MedicalImageLoader
            tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
            try:
                tmp.write(data)
                tmp.close()
                loader = MedicalImageLoader()
                arr, _ = loader.load(tmp.name)
            finally:
                os.unlink(tmp.name)

            if arr is None:
                raise ValueError("Loader returned None")
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.shape[-1] == 4:
                arr = arr[:, :, :3]
            pil_img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        else:
            pil_img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        # Final fallback
        try:
            pil_img = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            raise HTTPException(400, f"Cannot decode image: {e}")

    image_id = str(uuid.uuid4())[:8]
    _image_store[image_id] = pil_img

    # Base64 preview (JPEG, compressed)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=80)
    preview_b64 = base64.b64encode(buf.getvalue()).decode()

    return {
        "image_id": image_id,
        "width": pil_img.width,
        "height": pil_img.height,
        "preview_b64": preview_b64,
    }


@app.post("/api/segment")
async def segment(body: dict):
    """
    Run SAM3 text-prompt segmentation.

    Body: {image_id: str, pathologies: [str, ...]}

    Returns per-pathology overlay images (base64 PNG) + confidence.
    """
    image_id = body.get("image_id")
    pathologies = (body.get("pathologies") or ["hemorrhage"])[:MAX_PATHOLOGIES]

    image = _image_store.get(image_id)
    if image is None:
        raise HTTPException(404, "Image not found — upload first.")

    from clinical.segmentation_service import PATHOLOGY_CONFIGS, _render_masks
    from sam3_backend import get_backend

    backend = get_backend()
    path_keys = list(PATHOLOGY_CONFIGS.keys())

    def _run_inference():
        results = []
        for key in pathologies:
            cfg = PATHOLOGY_CONFIGS.get(key)
            if cfg is None:
                continue

            prompt = ", ".join(cfg.classes[:4])
            state = backend.set_image(image)
            output = backend.text_prompt(state, prompt)

            masks = output.get("masks")
            scores = output.get("scores")

            n_masks = int(len(masks)) if masks is not None else 0
            avg_conf = float(np.mean(scores) * 100) if scores is not None and len(scores) > 0 else 0.0

            color_offset = path_keys.index(key) if key in path_keys else 0
            vis = _render_masks(image, masks, scores, color_offset=color_offset, label=cfg.name, boxes=output.get("boxes"))

            buf = io.BytesIO()
            vis.save(buf, format="PNG")
            overlay_b64 = base64.b64encode(buf.getvalue()).decode()

            results.append({
                "key": key,
                "label": cfg.name,
                "priority": cfg.clinical_priority,
                "n_masks": n_masks,
                "confidence": round(avg_conf),
                "overlay_b64": overlay_b64,
            })
        return results

    try:
        results = await run_in_threadpool(_run_inference)
    except Exception as e:
        raise HTTPException(503, f"Inference failed: {type(e).__name__}: {e}")

    return {"results": results}


@app.post("/api/segment-multi")
async def segment_multi(body: dict):
    """
    Run all selected pathologies in a single SAM3 pass.

    Body: {image_id: str, pathologies: [str, ...]}
    """
    image_id = body.get("image_id")
    pathologies = body.get("pathologies") or ["hemorrhage", "edema", "midline_shift"]

    image = _image_store.get(image_id)
    if image is None:
        raise HTTPException(404, "Image not found — upload first.")

    from clinical.segmentation_service import SegmentationService

    svc = SegmentationService()
    result = svc.multi_pathology_detection("", pathologies)

    # We already have the PIL image in the store — re-use it
    from clinical.segmentation_service import _render_masks
    masks = result.get("masks")
    scores = result.get("scores")
    vis = _render_masks(image, masks, scores)

    buf = io.BytesIO()
    vis.save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode()

    n_masks = int(len(masks)) if masks is not None else 0
    avg_conf = float(np.mean(scores) * 100) if scores is not None and len(scores) > 0 else 0.0

    return {
        "overlay_b64": overlay_b64,
        "n_masks": n_masks,
        "confidence": round(avg_conf),
        "prompt": result.get("combined_prompt", ""),
    }


@app.post("/api/segment-box")
async def segment_box(body: dict):
    """
    MedSAM2 box-prompt segmentation (MedSAM3 unified backend).

    Replaces the old SAM3 workaround with real SAM2ImagePredictor inference,
    giving precise mask boundaries for any user-drawn bounding box.

    Body:    {image_id: str, box: [x1, y1, x2, y2]}
    Returns: {overlay_b64: str, n_masks: int, confidence: int}
    """
    image_id = body.get("image_id")
    box = body.get("box", [])

    image = _image_store.get(image_id)
    if image is None:
        raise HTTPException(404, "Image not found — upload first.")
    if len(box) != 4:
        raise HTTPException(400, "box must be [x1, y1, x2, y2]")

    import medsam3_backend
    from clinical.segmentation_service import _render_masks

    def _run_inference():
        output = medsam3_backend.box_segment(image, box)
        masks = output.get("masks")
        scores = output.get("scores")
        boxes = output.get("boxes")
        vis = _render_masks(image, masks, scores, label="Box Region", boxes=boxes)
        buf = io.BytesIO()
        vis.save(buf, format="PNG")
        overlay_b64 = base64.b64encode(buf.getvalue()).decode()
        n_masks = int(len(masks)) if masks is not None else 0
        avg_conf = float(np.mean(scores) * 100) if scores is not None and len(scores) > 0 else 0.0
        return {"overlay_b64": overlay_b64, "n_masks": n_masks, "confidence": round(avg_conf)}

    try:
        return await run_in_threadpool(_run_inference)
    except Exception as e:
        raise HTTPException(503, f"Box inference failed: {type(e).__name__}: {e}")


@app.post("/api/judge")
async def judge_segmentation(body: dict):
    """
    MedGemma LLM-as-a-judge: critique a segmentation overlay.

    Body: {
        overlay_b64:   str   — base64 PNG of the rendered mask overlay
        pathology:     str   — pathology key, e.g. "hemorrhage"
        pathology_label: str — human label (optional)
        n_masks:       int
        confidence:    int   — 0-100
        method:        str   — "SAM3 (text-prompt)" or "MedSAM2 (box-prompt)"
        modality:      str   — "CT" or "MRI" (default "CT")
    }
    Returns: MedGemma verdict dict
    """
    overlay_b64 = body.get("overlay_b64", "")
    if not overlay_b64 or len(overlay_b64) < 100:
        raise HTTPException(400, "overlay_b64 is required and must be a non-empty base64 PNG string.")

    # Reject payloads that are implausibly large (>20 MB decoded ≈ 27 MB base64)
    if len(overlay_b64) > 27_000_000:
        raise HTTPException(413, "overlay_b64 too large (max ~20 MB decoded).")

    from medgemma_judge import judge_segmentation as _judge

    try:
        result = await run_in_threadpool(
            _judge,
            overlay_b64=overlay_b64,
            pathology=body.get("pathology", "unknown"),
            pathology_label=body.get("pathology_label"),
            n_masks=int(body.get("n_masks", 0)),
            confidence=int(body.get("confidence", 0)),
            method=body.get("method", "SAM3 (text-prompt)"),
            modality=body.get("modality", "CT"),
        )
    except Exception as e:
        raise HTTPException(503, f"Judge failed: {type(e).__name__}: {e}")

    return result


@app.post("/api/agent")
async def agent_mode(body: dict):
    """
    SAM3 Agent Mode: MLLM + SAM3 reasoning loop.

    Body: {image_id: str, query: str}
    """
    image_id = body.get("image_id")
    query = body.get("query", "").strip()

    image = _image_store.get(image_id)
    if image is None:
        raise HTTPException(404, "Image not found — upload first.")
    if not query:
        raise HTTPException(400, "query is required")

    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        raise HTTPException(400, "OPENROUTER_API_KEY not set — required for agent mode.")

    from sam3_agent import agent_segment
    from clinical.segmentation_service import _render_masks

    def _run_agent():
        result = agent_segment(image, query, openrouter_key)
        masks = result.get("masks")
        scores = result.get("scores")
        vis = _render_masks(image, masks, scores)
        buf = io.BytesIO()
        vis.save(buf, format="PNG")
        overlay_b64 = base64.b64encode(buf.getvalue()).decode()
        n_masks = int(len(masks)) if masks is not None else 0
        avg_conf = float(np.mean(scores) * 100) if scores is not None and len(scores) > 0 else 0.0
        return {
            "overlay_b64": overlay_b64,
            "best_concept": result.get("best_concept", ""),
            "iterations": result.get("iterations", 0),
            "n_masks": n_masks,
            "confidence": round(avg_conf),
        }

    try:
        return await run_in_threadpool(_run_agent)
    except Exception as e:
        raise HTTPException(503, f"Agent failed: {type(e).__name__}: {e}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    import webbrowser, threading, time

    def _open():
        time.sleep(1.5)
        webbrowser.open("http://localhost:8000")

    threading.Thread(target=_open, daemon=True).start()
    print("\n SAM3 Clinical Imaging Suite")
    print(" URL: http://localhost:8000")
    print(" Ctrl+C to stop\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
