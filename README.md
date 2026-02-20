# SAM3 - Inference SDK Environment

Python environment setup for Roboflow's inference-sdk.

## Environment Details

- **Python Version**: 3.12.8 (managed by pyenv)
- **inference-sdk**: 0.64.4
- **OpenCV**: 4.10.0.84
- **Supervision**: 0.27.0

## Setup Instructions

### 1. Activate the Virtual Environment

```bash
# Always activate the venv before working
source venv/bin/activate
```

### 2. Set Your Roboflow API Key

```bash
export ROBOFLOW_API_KEY='your_api_key_here'
```

Get your API key from: https://roboflow.com/

### 3. Set Your OpenRouter API Key (for workflows)

```bash
export OPENROUTER_API_KEY='your_openrouter_key_here'
```

Get your API key from: https://openrouter.ai/

### 4. Run the Demo

```bash
python demo_inference.py
```

## Running Your Workflow

### Command Line Usage

```bash
# Activate environment
source venv/bin/activate

# Set OpenRouter API key
export OPENROUTER_API_KEY='your_key_here'

# Run workflow on an image with default classes
python run_workflow.py your_image.jpg

# Run with custom classes
python run_workflow.py your_image.jpg person,car,dog,cat
```

### Programmatic Usage

```python
from run_workflow import run_segmentation_workflow
import os

# Set API key
os.environ["OPENROUTER_API_KEY"] = "your_key"

# Run workflow
result = run_segmentation_workflow(
    image_path="image.jpg",
    classes=["person", "car", "bicycle"]
)

print(result)
```

## Quick Start Example

```python
from inference_sdk import InferenceHTTPClient
import supervision as sv
import cv2

# Initialize client
client = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="YOUR_API_KEY"
)

# Run inference
result = client.infer("image.jpg", model_id="yolov8n-640")

# Process with supervision
detections = sv.Detections.from_inference(result)

# Visualize
image = cv2.imread("image.jpg")
annotated = sv.BoundingBoxAnnotator().annotate(image, detections)
cv2.imwrite("output.jpg", annotated)
```

## Key Features

- **Object Detection**: Run YOLO and other models on images/video
- **Supervision Integration**: Built-in visualization and tracking
- **Computer Vision**: Full OpenCV support for image processing
- **Async Support**: aiohttp for asynchronous inference

## Common Commands

```bash
# Install new packages
pip install package_name

# Update requirements.txt
pip freeze > requirements.txt

# Deactivate environment
deactivate

# Check installed packages
pip list
```

## Troubleshooting

### Python Version Issues
This project uses Python 3.12.8 via pyenv. If you encounter version conflicts:

```bash
# Verify correct Python version
python --version  # Should show 3.12.8

# If not, reinitialize pyenv
eval "$(pyenv init -)"
```

### Module Import Errors
Make sure the virtual environment is activated:
```bash
source venv/bin/activate
```

## Resources

- [Roboflow Inference SDK Docs](https://inference.roboflow.com/)
- [Supervision Library](https://supervision.roboflow.com/)
- [OpenCV Documentation](https://docs.opencv.org/)

## Project Structure

```
SAM3/
├── venv/                 # Virtual environment (Python 3.12.8)
├── .python-version       # Pyenv local version file
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variables template
├── demo_inference.py     # Basic inference demo
├── run_workflow.py       # Workflow runner (your main script)
├── example_usage.py      # Programmatic usage examples
└── README.md            # This file
```

## Workflow Details

**Workspace**: mmr-kuayv
**Workflow ID**: playground-seg-preview-pcs
**API URL**: https://serverless.roboflow.com
**Purpose**: Segmentation preview with custom classes

The workflow requires:
- An input image
- List of classes to segment
- OpenRouter API key (for the model backend)
