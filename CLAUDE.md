# SAM3 — Neurosurgical Clinical Imaging Suite

## Project Overview

AI-powered clinical imaging tool for neurosurgery built on the SAM3/Roboflow inference SDK. Combines AI pathology segmentation with clinical measurement calculators and scoring systems via a Gradio web UI.

**Status**: Working (v0.2.0, 2026-02-16)
**Python**: 3.12.8 (pyenv-managed, venv at `./venv`)
**UI Framework**: Gradio 6.5.1
**Entry point**: `python clinical_ui.py` → http://127.0.0.1:7860

## Architecture

```
clinical_ui.py              ← Gradio web interface (main entry)
minimal_clinical_ui.py      ← Lightweight calculator-only UI (fallback)
run_workflow.py             ← SAM3/Roboflow workflow runner

clinical/
├── __init__.py
├── dicom_loader.py         ← DICOM/NIfTI/standard image loading (lazy imports)
├── segmentation_service.py ← AI pathology detection (11 configs, lazy imports)
├── measurement_tools.py    ← ICH volume ABC/2, midline shift, Evans index
└── clinical_scoring.py     ← GCS, ICH Score, Hunt & Hess, Fisher, mRS

samples/                    ← Test data (DICOM CT, DICOM MR, NIfTI, synthetic PNG)

tests/
├── __init__.py
├── test_clinical_scoring.py  ← GCS, ICH Score, Hunt & Hess, Fisher, mRS tests
├── test_measurement_tools.py ← ABC/2, Evans Index, midline shift, volume tests
└── test_dicom_loader.py      ← DICOM, NIfTI, PNG loading tests
```

## Key Design Decisions

### Lazy Imports (IMPORTANT — do not revert)
`dicom_loader.py` and `segmentation_service.py` use lazy import pattern (`_get_pydicom()`, `_get_nibabel()`, `_get_workflow()`) to defer heavy library loading from startup to first use. This reduced import time from 11.27s to 0.27s. DO NOT move these back to module-level imports.

### ABC/2 Volume Formula
`measurement_tools.py` uses `volume_ml = (A_mm × B_mm × C_mm) / 2000` (not `/2`). The division by 2000 = 2 × 1000 converts from mm³ to mL. This matches Kothari 1996 when inputs are in mm.

### API Keys — Environment Variables Only
- `OPENROUTER_API_KEY` — required for AI pathology detection
- `ROBOFLOW_API_KEY` — required for SAM3 workflow
- Both read from env vars. NEVER hardcode keys in source files.
- Keys stored in user's `~/.zshrc`

## Roboflow Workflow

- **Workspace**: mmr-kuayv
- **Workflow ID**: playground-seg-preview-pcs
- **API URL**: https://serverless.roboflow.com
- **Output**: Base64 JPEG visualization with labeled segmentation masks

## Pathology Detection Configs (11 total)

| Key | Name | Priority | Classes |
|-----|------|----------|---------|
| hemorrhage | Hemorrhage Detection | Emergency | ICH, blood, hematoma, acute bleed |
| ich | Intracerebral Hemorrhage | Emergency | ICH, parenchymal hemorrhage |
| sdh | Subdural Hematoma | Emergency | SDH, subdural collection |
| edh | Epidural Hematoma | Emergency | EDH, epidural hemorrhage |
| tumor | Brain Tumor | Urgent | tumor, glioma, meningioma, mass, neoplasm |
| glioma | Glioma | Urgent | glioma, GBM, astrocytoma |
| meningioma | Meningioma | Urgent | meningioma, extra-axial, dural-based |
| edema | Cerebral Edema | Urgent | vasogenic edema, brain swelling |
| stroke | Ischemic Stroke | Emergency | infarct, hypodensity, acute ischemia |
| hydrocephalus | Hydrocephalus | Urgent | enlarged ventricles, ventricular dilatation |
| midline_shift | Mass Effect | Emergency | midline shift, herniation |

## Clinical Scoring Reference

- **GCS**: Teasdale & Jennett 1974. Score 3-15. Mild ≥14, Moderate 9-13, Severe ≤8.
- **ICH Score**: Hemphill 2001. Score 0-6. Components: GCS, volume, IVH, location, age.
- **Hunt & Hess**: Hunt & Hess 1968. Grade 1-5 for SAH.
- **Fisher Grade**: Fisher 1980. Grade 1-4 for vasospasm risk.
- **mRS**: Score 0-6 for stroke outcomes.

## Development Notes

- Gradio 6.x: `theme` parameter goes in `launch()`, not `Blocks()`
- `load_and_display_image()` handles Gradio's File component output (tmp file path)
- Segmentation returns `{'config', 'raw_result', 'status'}` — `raw_result` is a list with `label_visualization` (base64 JPEG)
- Measurement `ClinicalMeasurements(pixel_spacing_mm=(x,y))` — pass spacing from DICOM metadata for mm-accurate measurements
- All scoring functions return `ScoreResult` dataclass; use `format_score_report()` for display

## Testing

```bash
# Full test suite
source venv/bin/activate
pytest tests/ -v

# Quick self-test
./setup.sh

# Manual verification
source venv/bin/activate
python -c "from clinical.clinical_scoring import ClinicalScoring; print(ClinicalScoring.calculate_gcs(4,5,6))"
```

## Known Limitations

- Midline shift auto-detection uses simplified Canny-based heuristic, not deep learning
- Sample DICOM files are small test images (128x128, 64x64), not clinical resolution
- Multi-pathology detection calls API sequentially (no batching)
- No HIPAA compliance — research/educational use only

## Dependencies (critical)

| Package | Version | Purpose |
|---------|---------|---------|
| gradio | 6.5.1 | Web UI |
| inference-sdk | 0.64.4 | Roboflow SAM3 workflow |
| opencv-python | 4.10.0.84 | Image processing |
| pydicom | 3.0.1 | DICOM loading |
| nibabel | 5.3.3 | NIfTI loading |
| supervision | 0.27.0 | Detection visualization |
| numpy | 2.3.5 | Array ops |
| pandas | 2.2.3 | Data handling |
| simpleitk | 2.5.0 | Advanced medical imaging |
| scikit-image | 0.24.0 | Image analysis |
| plotly | 5.24.1 | Interactive charts |

## Backup

A full copy (excluding venv) is maintained at: `/Users/matheusrech/Downloads/SAM3-backup/`
To restore: copy back and run `./setup.sh --fresh`
