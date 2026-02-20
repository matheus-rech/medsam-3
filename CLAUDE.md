# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AI-powered neurosurgical clinical imaging suite. Combines three segmentation backends (SAM3, MedSAM2, MedGemma judge) with clinical calculators (GCS, ICH Score, Hunt & Hess, Fisher, mRS, ABC/2) served through a single-page glassmorphic HTML UI via FastAPI.

**Status**: Working (v0.3.0, 2026-02-20)
**Python**: 3.12.8 (pyenv-managed, venv at `./venv`)
**Primary entry point**: `python api_server.py` → http://localhost:8000
**Legacy entry point**: `python clinical_ui.py` → http://127.0.0.1:7860 (Gradio)

## Commands

```bash
# Setup (first time or --fresh to recreate venv)
./setup.sh
./setup.sh --fresh

# Run the FastAPI server (primary UI)
source venv/bin/activate
python api_server.py

# Run tests
source venv/bin/activate
pytest tests/ -v

# Run a single test file
pytest tests/test_clinical_scoring.py -v

# Lint
ruff check .

# Verify imports after changes
python -c "from clinical.clinical_scoring import ClinicalScoring; print(ClinicalScoring.calculate_gcs(4,5,6))"
```

## Architecture

```
api_server.py               ← FastAPI server; serves clinical_ui_v2.html at /
clinical_ui_v2.html         ← Glassmorphic SPA (all JS inline, no build step)

Segmentation backends (all singletons, lazy-loaded):
  sam3_backend.py           ← SAM3 text-prompt (open-vocabulary, CPU-only)
  medsam2_backend.py        ← MedSAM2 box-prompt (SAM2ImagePredictor, MPS/CPU)
  medsam3_backend.py        ← Router: text→SAM3, box→MedSAM2
  medgemma_judge.py         ← LLM-as-a-judge via HuggingFace InferenceClient
  sam3_agent.py             ← MLLM reasoning loop (OpenRouter + SAM3)

clinical/
  segmentation_service.py   ← 11 pathology configs, _render_masks()
  dicom_loader.py           ← DICOM/NIfTI/standard image loading
  measurement_tools.py      ← ICH volume ABC/2, midline shift, Evans index
  clinical_scoring.py       ← GCS, ICH Score, Hunt & Hess, Fisher, mRS

tests/                      ← pytest; no tests for api_server or backends yet
samples/                    ← DICOM CT, DICOM MR, NIfTI, synthetic PNG
sample_cases/               ← 5 real brain CT JPEGs for Load Sample UI (s0001 series)
```

## API Endpoints

| Method | Path | Backend | Description |
|--------|------|---------|-------------|
| GET | `/` | — | Serves `clinical_ui_v2.html` |
| GET | `/api/samples` | — | Returns 5 pre-loaded CT slices with previews; auto-registers in store |
| POST | `/api/upload` | — | Accepts DICOM/NIfTI/PNG; returns `{image_id, preview_b64}` |
| POST | `/api/segment` | SAM3 | Text-prompt per pathology; returns per-pathology overlays |
| POST | `/api/segment-box` | MedSAM2 | Box prompt `[x1,y1,x2,y2]`; returns overlay |
| POST | `/api/segment-multi` | SAM3 | All selected pathologies in one pass |
| POST | `/api/judge` | MedGemma | Critiques overlay; returns structured verdict JSON |
| POST | `/api/agent` | SAM3+OpenRouter | MLLM reasoning loop for complex queries |

Images are held in `_BoundedImageStore` (LRU, maxsize=50, in-process). Every upload gets an 8-char UUID `image_id`; sample images use `sample_<filename>` keys.

## Segmentation Backend Details

### SAM3 (`sam3_backend.py`)
- **Installs from**: `pip install git+https://github.com/facebookresearch/sam3.git`
- **Checkpoint**: ~3.2GB from `facebook/sam3` on HuggingFace (auto-downloaded on first call)
- **Device**: CUDA or CPU only — MPS crashes on `grid_sample` with empty geometric prompts; the backend auto-falls-back to CPU even on Apple Silicon
- **confidence_threshold=0.1**: SAM3 medical scores are naturally low (10-30%); 0.5 default returns nothing
- **Prompt API quirk**: `set_text_prompt(prompt, state)` — prompt is first arg, state is second (reversed from what the docs suggest)
- **Output**: `_standardise_output()` squeezes `(N,1,H,W) → (N,H,W)` masks and converts tensors to numpy

### MedSAM2 (`medsam2_backend.py`)
- **Installs from**: `pip install git+https://github.com/facebookresearch/sam2.git` (Meta's package, already in venv)
- **Checkpoint**: ~150MB `MedSAM2_latest.pt` from `wanglab/MedSAM2` (auto-downloaded on first `segment_box()` call); falls back to SAM2.1-hiera-tiny (~38MB)
- **Config**: `sam2.1_hiera_t512.yaml` downloaded alongside checkpoint from `wanglab/MedSAM2` (512×512 training resolution — do NOT use Meta's default `sam2.1_hiera_t.yaml` which is 1024px)
- **Device**: MPS or CPU (SAM2 is MPS-compatible, unlike SAM3)
- **Box format**: `np.array([x1,y1,x2,y2], dtype=float32)` passed as `[None, :]` for single-box batch
- Checkpoints cached in `./checkpoints/`

### MedGemma Judge (`medgemma_judge.py`)
- **Model**: `google/medgemma-1.5-4b-it` via HuggingFace `InferenceClient`
- **Requires**: `HF_TOKEN` with MedGemma gating accepted at hf.co/google/medgemma-1.5-4b-it
- **Not on free serverless endpoint** — routes through HuggingFace Inference Providers (Replicate, Together, etc.). Free tier: $0.10/month credits; PRO: $2/month
- Returns structured JSON: `{verdict, anatomical_accuracy, false_positive_risk, confidence_adjustment, recommendation, flags}`

### MedSAM3 Router (`medsam3_backend.py`)
Thin dispatcher only — no state of its own:
```python
text_segment(image, prompt)  →  sam3_backend.get_backend()
box_segment(image, box)      →  medsam2_backend.get_backend()
```

## Key Design Decisions

### Lazy Imports (do not revert)
`dicom_loader.py` and `segmentation_service.py` use `_get_pydicom()`, `_get_nibabel()`, `_get_workflow()` helpers to defer heavy library loading. This reduced import time from 11.27s to 0.27s.

### ABC/2 Volume Formula
`measurement_tools.py` uses `volume_ml = (A_mm × B_mm × C_mm) / 2000`. Division by 2000 = 2×1000 converts mm³ to mL. Matches Kothari 1996. Do not change to `/2`.

### `_render_masks` signature
```python
_render_masks(image, masks, scores, alpha=0.45, color_offset=0, label=None, boxes=None)
```
`masks` must be `(N, H, W)` bool numpy. `boxes` is `(N, 4)` xyxy for label pills. Always pass `label=` for text overlays.

### HTML DOM safety
`clinical_ui_v2.html` never uses `.innerHTML` with API-returned data. All dynamic content uses `_el()` helper + `.textContent`. The `initBoxMode` and MedGemma judge sections enforce this.

### Image store lifecycle
`_image_store` is an in-process dict; images are lost on server restart. The 8-char UUID `image_id` is the only reference passed between upload and inference calls.

## Environment Variables

| Variable | Required for | Notes |
|----------|-------------|-------|
| `HF_TOKEN` | SAM3 download, MedGemma judge | facebook/sam3 ~3.2GB, wanglab/MedSAM2 ~150MB |
| `OPENROUTER_API_KEY` | Agent mode only | `google/gemini-flash-1.5` via OpenRouter |

Both stored in `~/.zshrc`. Run `./setup.sh` to verify they are set.

## Known Limitations

- SAM3 forced to CPU even on Apple Silicon (MPS grid_sample bug)
- MedSAM2 trained at 512×512; uses `sam2.1_hiera_t512.yaml` (correct). The standard SAM2 1024px config would cause shape mismatches.
- `_image_store` is not persisted; multi-worker deployments will lose images
- MedGemma not on free HF serverless tier; requires Inference Providers billing
- Midline shift auto-detection uses Canny heuristic (not deep learning)
- Research/educational use only — not HIPAA compliant
