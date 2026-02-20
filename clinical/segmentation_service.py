"""
Neurosurgical Pathology Segmentation Service

Provides automated segmentation for common neurosurgical pathologies:
- Intracerebral hemorrhage (ICH)
- Subdural hematoma (SDH)
- Epidural hematoma (EDH)
- Brain tumors (glioma, meningioma, metastasis)
- Cerebral edema
- Ischemic stroke
- Hydrocephalus

Wraps the SAM3 workflow with neurosurgery-specific class definitions.
"""

import os
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

# Lazy-loaded to avoid 3+ second startup delay from inference_sdk
_run_segmentation_workflow = None


def _get_workflow():
    """Lazy-load run_segmentation_workflow on first use."""
    global _run_segmentation_workflow
    if _run_segmentation_workflow is None:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from run_workflow import run_segmentation_workflow
        _run_segmentation_workflow = run_segmentation_workflow
    return _run_segmentation_workflow


@dataclass
class PathologyConfig:
    """Configuration for pathology detection."""
    name: str
    classes: List[str]
    description: str
    clinical_priority: str  # "Emergency", "Urgent", "Routine"


# Predefined neurosurgical pathology configurations
PATHOLOGY_CONFIGS = {
    'hemorrhage': PathologyConfig(
        name="Hemorrhage Detection",
        classes=["intracerebral hemorrhage", "blood", "hematoma", "acute bleed"],
        description="Detect all types of intracranial hemorrhage",
        clinical_priority="Emergency"
    ),
    'ich': PathologyConfig(
        name="Intracerebral Hemorrhage",
        classes=["intracerebral hemorrhage", "brain parenchymal hemorrhage", "ich"],
        description="Intraparenchymal brain hemorrhage",
        clinical_priority="Emergency"
    ),
    'sdh': PathologyConfig(
        name="Subdural Hematoma",
        classes=["subdural hematoma", "subdural collection", "sdh"],
        description="Subdural hemorrhage/collection",
        clinical_priority="Emergency"
    ),
    'edh': PathologyConfig(
        name="Epidural Hematoma",
        classes=["epidural hematoma", "epidural hemorrhage", "edh"],
        description="Epidural hemorrhage (biconvex)",
        clinical_priority="Emergency"
    ),
    'tumor': PathologyConfig(
        name="Brain Tumor",
        classes=["brain tumor", "glioma", "meningioma", "mass lesion", "neoplasm"],
        description="Brain mass/tumor detection",
        clinical_priority="Urgent"
    ),
    'glioma': PathologyConfig(
        name="Glioma",
        classes=["glioma", "glioblastoma", "astrocytoma", "high-grade glioma"],
        description="Glial tumor detection",
        clinical_priority="Urgent"
    ),
    'meningioma': PathologyConfig(
        name="Meningioma",
        classes=["meningioma", "extra-axial tumor", "dural-based mass"],
        description="Meningioma detection",
        clinical_priority="Urgent"
    ),
    'edema': PathologyConfig(
        name="Cerebral Edema",
        classes=["cerebral edema", "vasogenic edema", "brain swelling", "white matter edema"],
        description="Peritumoral or traumatic edema",
        clinical_priority="Urgent"
    ),
    'stroke': PathologyConfig(
        name="Ischemic Stroke",
        classes=["ischemic stroke", "infarct", "hypodensity", "acute ischemia"],
        description="Acute ischemic stroke detection",
        clinical_priority="Emergency"
    ),
    'hydrocephalus': PathologyConfig(
        name="Hydrocephalus",
        classes=["hydrocephalus", "enlarged ventricles", "ventricular dilatation"],
        description="Ventricular enlargement",
        clinical_priority="Urgent"
    ),
    'midline_shift': PathologyConfig(
        name="Mass Effect",
        classes=["midline shift", "mass effect", "herniation", "brain displacement"],
        description="Mass effect and midline shift",
        clinical_priority="Emergency"
    )
}


class SegmentationService:
    """
    Neurosurgical pathology segmentation service.

    Provides high-level interface for pathology detection using SAM3 workflow.
    """

    def __init__(self, openrouter_api_key: Optional[str] = None):
        """
        Initialize segmentation service.

        Args:
            openrouter_api_key: OpenRouter API key (or set OPENROUTER_API_KEY env var)
        """
        self.api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY environment variable."
            )

    def segment_pathology(
        self,
        image_path: str,
        pathology_type: str = 'hemorrhage',
        custom_classes: Optional[List[str]] = None
    ) -> Dict:
        """
        Segment specified pathology in medical image.

        Args:
            image_path: Path to medical image
            pathology_type: Pathology type (key from PATHOLOGY_CONFIGS) or 'custom'
            custom_classes: Custom class list (used if pathology_type='custom')

        Returns:
            Dict containing:
                - 'mask': Segmentation mask (numpy array)
                - 'visualization': Annotated image
                - 'config': Pathology configuration used
                - 'raw_result': Raw workflow result
        """
        # Get pathology configuration
        if custom_classes:
            classes = custom_classes
            config = PathologyConfig(
                name="Custom Segmentation",
                classes=custom_classes,
                description="User-defined classes",
                clinical_priority="Routine"
            )
        elif pathology_type in PATHOLOGY_CONFIGS:
            config = PATHOLOGY_CONFIGS[pathology_type]
            classes = config.classes
        else:
            raise ValueError(
                f"Unknown pathology type: {pathology_type}. "
                f"Available: {list(PATHOLOGY_CONFIGS.keys())}"
            )

        print(f"\n🔬 Segmenting: {config.name}")
        print(f"   Priority: {config.clinical_priority}")
        print(f"   Classes: {', '.join(classes[:3])}...")

        # Run SAM3 workflow
        try:
            workflow_fn = _get_workflow()
            result = workflow_fn(
                image_path=image_path,
                classes=classes,
                openrouter_api_key=self.api_key
            )

            # Extract segmentation mask and visualization
            # Note: Actual structure depends on workflow output
            # This is a template - adjust based on actual workflow response

            return {
                'config': config,
                'raw_result': result,
                'status': 'success'
            }

        except Exception as e:
            print(f"❌ Segmentation failed: {e}")
            return {
                'config': config,
                'error': str(e),
                'status': 'failed'
            }

    def multi_pathology_detection(
        self,
        image_path: str,
        pathologies: List[str] = None
    ) -> Dict[str, Dict]:
        """
        Run multiple pathology detections on same image.

        Useful for comprehensive evaluation (e.g., detect hemorrhage, edema, and mass effect).

        Args:
            image_path: Path to medical image
            pathologies: List of pathology types to detect
                        Default: ['hemorrhage', 'edema', 'midline_shift']

        Returns:
            Dict mapping pathology name to segmentation result
        """
        if pathologies is None:
            pathologies = ['hemorrhage', 'edema', 'midline_shift']

        results = {}

        for pathology in pathologies:
            print(f"\n{'='*60}")
            print(f"Running detection: {pathology}")
            print(f"{'='*60}")

            result = self.segment_pathology(image_path, pathology)
            results[pathology] = result

        return results

    @staticmethod
    def get_available_pathologies() -> Dict[str, PathologyConfig]:
        """Get all available pathology configurations."""
        return PATHOLOGY_CONFIGS

    @staticmethod
    def extract_mask_from_result(result: Dict) -> Optional[np.ndarray]:
        """
        Extract visualization image from workflow result.

        The Roboflow workflow returns results with a 'label_visualization'
        field containing a base64-encoded JPEG image.

        Args:
            result: Workflow result dict (from segment_pathology)

        Returns:
            Decoded image as numpy array (RGB), or None if extraction fails
        """
        import base64

        if result.get('status') != 'success':
            return None

        raw = result.get('raw_result')
        if not raw or not isinstance(raw, list) or len(raw) == 0:
            return None

        # Roboflow workflow returns list of results
        first_result = raw[0]
        viz_b64 = first_result.get('label_visualization')
        if not viz_b64:
            return None

        try:
            img_bytes = base64.b64decode(viz_b64)
            img_array = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
        except Exception:
            return None

    @staticmethod
    def visualize_segmentation(
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (255, 0, 0)
    ) -> np.ndarray:
        """
        Overlay segmentation mask on image.

        Args:
            image: Original image (RGB)
            mask: Binary mask
            alpha: Transparency (0-1)
            color: Overlay color (R,G,B)

        Returns:
            Annotated image
        """
        overlay = image.copy()

        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color

        # Blend with original image
        annotated = cv2.addWeighted(overlay, 1-alpha, colored_mask, alpha, 0)

        # Draw contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(annotated, contours, -1, color, 2)

        return annotated


# Convenience functions
def quick_hemorrhage_detection(image_path: str) -> Dict:
    """
    Quick hemorrhage detection on CT/MRI.

    Usage:
        result = quick_hemorrhage_detection('ct_scan.dcm')
    """
    service = SegmentationService()
    return service.segment_pathology(image_path, 'hemorrhage')


def quick_tumor_detection(image_path: str) -> Dict:
    """
    Quick tumor detection on MRI.

    Usage:
        result = quick_tumor_detection('mri_brain.dcm')
    """
    service = SegmentationService()
    return service.segment_pathology(image_path, 'tumor')
