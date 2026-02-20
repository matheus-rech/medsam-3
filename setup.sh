#!/bin/bash
# SAM3 Neurosurgical Clinical Imaging Suite — Setup Script
# Usage: ./setup.sh [--fresh]
#   --fresh: Recreate venv from scratch

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo " SAM3 Clinical Imaging Suite — Setup"
echo "=========================================="

# --- Python version check ---
REQUIRED_PYTHON="3.12"

# Initialize pyenv if available (scripts don't inherit shell shims)
if command -v pyenv &>/dev/null; then
    eval "$(pyenv init -)"
    if pyenv versions --bare 2>/dev/null | grep -q "^3\.12"; then
        pyenv shell 3.12.8 2>/dev/null || pyenv shell 3.12 2>/dev/null || true
    fi
fi

if command -v python3 &>/dev/null; then
    PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    echo "Python: $PY_VERSION"
    if [[ "$PY_VERSION" != "$REQUIRED_PYTHON" ]]; then
        echo ""
        echo "ERROR: Python $REQUIRED_PYTHON required, got $PY_VERSION"
        echo "  inference-sdk requires Python <3.13"
        echo ""
        echo "  Fix: pyenv install 3.12.8 && pyenv local 3.12.8"
        echo "  Then re-run: ./setup.sh"
        exit 1
    fi
else
    echo "Error: python3 not found"
    exit 1
fi

# --- Virtual environment ---
if [[ "${1:-}" == "--fresh" ]] && [[ -d "venv" ]]; then
    echo ""
    echo "Removing existing venv..."
    rm -rf venv
fi

if [[ ! -d "venv" ]]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating venv..."
source venv/bin/activate

# --- Dependencies ---
echo ""
echo "Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

# --- Verify critical imports ---
echo ""
echo "Verifying imports..."
python3 -c "
import sys
failures = []
for mod in ['gradio', 'cv2', 'numpy', 'pydicom', 'nibabel', 'inference_sdk', 'supervision', 'pandas']:
    try:
        __import__(mod)
    except ImportError:
        failures.append(mod)
if failures:
    print(f'Missing: {failures}')
    sys.exit(1)
print('All critical packages OK')
"

# --- API keys check ---
echo ""
echo "Checking API keys..."
missing_keys=0

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "  OPENROUTER_API_KEY: NOT SET"
    echo "    -> Add to ~/.zshrc: export OPENROUTER_API_KEY=\"sk-or-v1-...\""
    echo "    -> Get from: https://openrouter.ai/"
    missing_keys=1
else
    echo "  OPENROUTER_API_KEY: set"
fi

if [[ -z "${ROBOFLOW_API_KEY:-}" ]]; then
    echo "  ROBOFLOW_API_KEY: NOT SET"
    echo "    -> Add to ~/.zshrc: export ROBOFLOW_API_KEY=\"...\""
    echo "    -> Get from: https://roboflow.com/"
    missing_keys=1
else
    echo "  ROBOFLOW_API_KEY: set"
fi

# --- Sample data ---
if [[ ! -d "samples" ]] || [[ ! -f "samples/CT_small.dcm" ]]; then
    echo ""
    echo "Generating sample data..."
    python3 -c "
import shutil, os
from pydicom.data import get_testdata_file
import nibabel as nib

os.makedirs('samples', exist_ok=True)

# DICOM samples
for name in ['CT_small.dcm', 'MR_small.dcm']:
    src = get_testdata_file(name)
    shutil.copy2(src, f'samples/{name}')

# NIfTI samples
nib_data = os.path.join(os.path.dirname(nib.__file__), 'tests', 'data')
for name in ['anatomical.nii', 'example4d.nii.gz']:
    shutil.copy2(os.path.join(nib_data, name), f'samples/{name}')

# Synthetic brain CT
import cv2, numpy as np
img = np.zeros((512, 512), dtype=np.uint8)
cv2.ellipse(img, (256, 256), (220, 240), 0, 0, 360, 200, -1)
cv2.ellipse(img, (256, 256), (200, 220), 0, 0, 360, 40, -1)
cv2.ellipse(img, (256, 256), (195, 215), 0, 0, 360, 50, -1)
cv2.ellipse(img, (220, 240), (15, 40), -10, 0, 360, 30, -1)
cv2.ellipse(img, (292, 240), (15, 40), 10, 0, 360, 30, -1)
cv2.ellipse(img, (330, 230), (35, 25), 15, 0, 360, 180, -1)
noise = np.random.normal(0, 3, img.shape).astype(np.int16)
img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
cv2.imwrite('samples/synthetic_brain_ct.png', img)
print('Sample data ready')
"
fi

# --- Quick self-test ---
echo ""
echo "Running self-test..."
python3 -c "
from clinical.dicom_loader import MedicalImageLoader
from clinical.segmentation_service import PATHOLOGY_CONFIGS
from clinical.measurement_tools import ClinicalMeasurements
from clinical.clinical_scoring import ClinicalScoring

# Verify scoring
s = ClinicalScoring()
assert s.calculate_gcs(4,5,6).total_score == 15
assert s.ich_score(15, 10, False, False, 50).total_score == 0

# Verify volume (ABC/2 with mm inputs)
m = ClinicalMeasurements()
v = m.calculate_hemorrhage_volume_abc2(40, 30, 30)
assert abs(v.value - 18.0) < 0.01, f'Volume bug: {v.value}'

# Verify image loading
loader = MedicalImageLoader()
img, meta = loader.load('samples/CT_small.dcm')
assert img is not None and meta['modality'] == 'CT'

print(f'Self-test passed ({len(PATHOLOGY_CONFIGS)} pathology configs)')
"

# --- Done ---
echo ""
echo "=========================================="
echo " Setup Complete!"
echo "=========================================="
echo ""
echo " Launch UI:    python clinical_ui.py"
echo " URL:          http://127.0.0.1:7860"
echo ""
if [[ $missing_keys -eq 1 ]]; then
    echo " Warning: Some API keys are missing."
    echo " The UI will work for scoring/measurements,"
    echo " but AI pathology detection requires both keys."
    echo ""
fi
