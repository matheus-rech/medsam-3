"""
Neurosurgical Pathology Segmentation Service

Provides automated segmentation for common neurosurgical pathologies using
Meta's SAM3 (Segment Anything Model 3) as the inference backend.

Supported pathologies:
- Intracerebral hemorrhage (ICH)
- Subdural hematoma (SDH)
- Epidural hematoma (EDH)
- Brain tumors (glioma, meningioma, metastasis)
- Cerebral edema
- Ischemic stroke
- Hydrocephalus
- Mass effect / midline shift
"""

import os
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from PIL import Image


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

# Distinct colors (RGB) for up to 11 simultaneous mask overlays
_MASK_COLORS = [
    (255, 50,  50),   # red
    (50,  200, 50),   # green
    (50,  100, 255),  # blue
    (255, 200, 50),   # yellow
    (200, 50,  255),  # purple
    (50,  220, 220),  # cyan
    (255, 130, 50),   # orange
    (180, 255, 50),   # lime
    (255, 50,  200),  # pink
    (50,  180, 255),  # sky
    (200, 180, 50),   # gold
]


def _open_as_pil(image_path: str) -> Image.Image:
    """
    Load a medical image as a PIL RGB Image.

    Handles DICOM / NIfTI via MedicalImageLoader, standard images via PIL.
    """
    ext = str(image_path).lower()
    if ext.endswith('.dcm') or ext.endswith('.nii') or ext.endswith('.nii.gz'):
        from clinical.dicom_loader import MedicalImageLoader
        loader = MedicalImageLoader()
        arr, _ = loader.load(image_path)
        if arr is None:
            raise ValueError(f"Could not load medical image: {image_path}")
        # arr is uint8 H×W or H×W×3
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return Image.fromarray(arr.astype(np.uint8), mode='RGB')
    else:
        img = Image.open(image_path)
        return img.convert('RGB')


def _render_masks(
    image: Image.Image,
    masks: Optional[np.ndarray],
    scores: Optional[np.ndarray],
    alpha: float = 0.45,
    color_offset: int = 0,
    label: Optional[str] = None,
    boxes: Optional[np.ndarray] = None,
) -> Image.Image:
    """
    Overlay SAM3 segmentation masks on the original image.

    Args:
        image: Original PIL RGB image
        masks: np.ndarray of shape (N, H, W) — boolean or float masks
        scores: np.ndarray of shape (N,) — confidence scores
        alpha: Mask transparency (0=invisible, 1=opaque)
        color_offset: Starting color index in _MASK_COLORS (for multi-pathology)
        label: Disease name to display on the mask pill (e.g. "Hemorrhage Detection").
               When None, no label pill is drawn (backward-compatible).
        boxes: np.ndarray of shape (N, 4) with xyxy pixel coordinates from SAM3.
               When provided, a bounding box is drawn around each mask and the
               pill is anchored at its top-left corner.  Falls back to contour-
               derived bounding rect when None or when a specific row is all-zero.

    Returns:
        PIL Image with colored mask overlays, bounding contours, and (when
        label is given) per-mask confidence pills.
    """
    img_arr = np.array(image).astype(np.float32)
    result = img_arr.copy()

    if masks is None or len(masks) == 0:
        return image

    for i, mask in enumerate(masks):
        color = _MASK_COLORS[(i + color_offset) % len(_MASK_COLORS)]
        binary = (mask > 0.5).astype(np.uint8)

        # Colored fill
        overlay = np.zeros_like(img_arr)
        overlay[binary == 1] = color
        result = result * (1 - alpha) + overlay * alpha

        # Contour outline
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result_uint8 = np.clip(result, 0, 255).astype(np.uint8)
        cv2.drawContours(result_uint8, contours, -1, color, 2)
        result = result_uint8.astype(np.float32)

        # ── Label pill (only when a disease name was supplied) ────────────────
        if label is None:
            continue

        # --- Determine bounding box for this mask ----------------------------
        bx1, by1, bx2, by2 = None, None, None, None

        if boxes is not None:
            try:
                box_arr = np.asarray(boxes)
                if box_arr.ndim == 2 and i < len(box_arr):
                    row = box_arr[i]
                    # Accept only non-degenerate boxes (all four coords present)
                    if row is not None and len(row) == 4 and (row != 0).any():
                        bx1, by1, bx2, by2 = (
                            int(round(row[0])), int(round(row[1])),
                            int(round(row[2])), int(round(row[3])),
                        )
            except Exception:
                pass  # Fall through to contour-based fallback

        if bx1 is None:
            # Fallback: derive bbox from the binary mask itself
            ys, xs = np.where(binary)
            if len(xs) == 0:
                continue  # Empty mask — nothing to annotate
            bx1, by1 = int(xs.min()), int(ys.min())
            bx2, by2 = int(xs.max()), int(ys.max())

        # Clamp to image bounds
        H, W = result_uint8.shape[:2]
        bx1 = max(0, min(bx1, W - 1))
        by1 = max(0, min(by1, H - 1))
        bx2 = max(0, min(bx2, W - 1))
        by2 = max(0, min(by2, H - 1))

        # Draw the bounding box in the mask color (thin 1-px border)
        cv2.rectangle(result_uint8, (bx1, by1), (bx2, by2), color, 1)
        result = result_uint8.astype(np.float32)

        # --- Build label text ------------------------------------------------
        # Shorten the disease name to the first word for brevity on small images
        short_name = label if label else "Region"
        conf_pct = ""
        if scores is not None:
            try:
                sc = float(np.asarray(scores).flat[i])
                conf_pct = f" {int(round(sc * 100))}%"
            except (IndexError, TypeError, ValueError):
                pass
        pill_text = f"{short_name}{conf_pct}"

        # --- Measure text to size the pill -----------------------------------
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(pill_text, font, font_scale, thickness)

        pad_x, pad_y = 4, 3
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2 + baseline

        # Pill top-left anchored at the bounding-box top-left corner; shift up
        # by the pill height so the pill sits just above the box edge.
        px1 = bx1
        py1 = max(0, by1 - pill_h)  # above the box; clamp to image top
        px2 = min(W - 1, px1 + pill_w)
        py2 = min(H - 1, py1 + pill_h)

        # If the pill would be pushed off the top, place it inside the box instead
        if py1 == 0 and by1 == 0:
            py1 = by1
            py2 = min(H - 1, py1 + pill_h)

        # --- Draw semi-transparent pill background ---------------------------
        pill_alpha = 0.80
        roi = result_uint8[py1:py2, px1:px2].astype(np.float32)
        pill_bg = np.full_like(roi, color, dtype=np.float32)
        blended = roi * (1.0 - pill_alpha) + pill_bg * pill_alpha
        result_uint8[py1:py2, px1:px2] = np.clip(blended, 0, 255).astype(np.uint8)

        # --- Draw white text on top of the pill ------------------------------
        text_x = px1 + pad_x
        text_y = py1 + pad_y + th  # OpenCV baseline is bottom-left
        cv2.putText(
            result_uint8, pill_text,
            (text_x, text_y),
            font, font_scale,
            (255, 255, 255),  # white
            thickness,
            cv2.LINE_AA,
        )

        result = result_uint8.astype(np.float32)

    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode='RGB')


class SegmentationService:
    """
    Neurosurgical pathology segmentation service backed by Meta SAM3.

    The SAM3 model loads lazily on first inference call.
    No API key is required for basic segmentation (only HF_TOKEN for model download).
    OPENROUTER_API_KEY is only required for agent_segment() calls.
    """

    def __init__(self, openrouter_api_key: Optional[str] = None):
        """
        Initialize segmentation service.

        Args:
            openrouter_api_key: OpenRouter API key for agent mode
                                (or set OPENROUTER_API_KEY env var)
        """
        self.openrouter_api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        # SAM3 backend is a singleton — model loads on first inference
        from sam3_backend import get_backend
        self._backend = get_backend()

    def segment_pathology(
        self,
        image_path: str,
        pathology_type: str = 'hemorrhage',
        custom_classes: Optional[List[str]] = None
    ) -> Dict:
        """
        Segment specified pathology using SAM3 text prompt.

        Args:
            image_path: Path to medical image (DICOM, NIfTI, PNG, JPEG)
            pathology_type: Key from PATHOLOGY_CONFIGS or 'custom'
            custom_classes: Class names used when pathology_type='custom'

        Returns:
            {
                'config': PathologyConfig,
                'masks': np.ndarray (N, H, W),
                'boxes': np.ndarray (N, 4),
                'scores': np.ndarray (N,),
                'visualization': PIL Image with mask overlays,
                'status': 'success' | 'failed',
                'error': str (only on failure),
            }
        """
        if custom_classes:
            config = PathologyConfig(
                name="Custom Segmentation",
                classes=custom_classes,
                description="User-defined classes",
                clinical_priority="Routine"
            )
            classes = custom_classes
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
        print(f"   Prompt: {', '.join(classes[:4])}")

        try:
            image = _open_as_pil(image_path)
            state = self._backend.set_image(image)
            prompt = ", ".join(classes[:4])  # SAM3 handles up to ~4 concepts well
            output = self._backend.text_prompt(state, prompt)

            vis = _render_masks(image, output.get("masks"), output.get("scores"))

            return {
                'config': config,
                'masks': output.get('masks'),
                'boxes': output.get('boxes'),
                'scores': output.get('scores'),
                'visualization': vis,
                'status': 'success',
            }

        except Exception as e:
            print(f"❌ Segmentation failed: {e}")
            return {
                'config': config,
                'error': str(e),
                'status': 'failed',
            }

    def segment_with_box(
        self,
        image_path: str,
        box: List[float],
        obj_id: int = 1
    ) -> Dict:
        """
        Segment a region specified by a bounding box prompt.

        Args:
            image_path: Path to medical image
            box: [x1, y1, x2, y2] in pixel coordinates
            obj_id: Object ID (default 1)

        Returns:
            {'masks': np.ndarray, 'visualization': PIL Image, 'status': str}
        """
        try:
            image = _open_as_pil(image_path)
            state = self._backend.set_image(image)
            output = self._backend.box_prompt(state, box, obj_id)
            vis = _render_masks(image, output.get("masks"), output.get("scores"))
            return {
                'masks': output.get('masks'),
                'boxes': output.get('boxes'),
                'scores': output.get('scores'),
                'visualization': vis,
                'status': 'success',
            }
        except Exception as e:
            print(f"❌ Box segmentation failed: {e}")
            return {'error': str(e), 'status': 'failed'}

    def segment_with_points(
        self,
        image_path: str,
        points: List[List[float]],
        labels: List[int],
        obj_id: int = 1
    ) -> Dict:
        """
        Segment using interactive point prompts.

        Args:
            image_path: Path to medical image
            points: [[x, y], ...] in pixel coordinates
            labels: [1=positive/include, 0=negative/exclude, ...] per point
            obj_id: Object ID (default 1)

        Returns:
            {'masks': np.ndarray, 'visualization': PIL Image, 'status': str}
        """
        try:
            image = _open_as_pil(image_path)
            state = self._backend.set_image(image)
            output = self._backend.point_prompt(state, points, labels, obj_id)
            vis = _render_masks(image, output.get("masks"), output.get("scores"))
            return {
                'masks': output.get('masks'),
                'boxes': output.get('boxes'),
                'scores': output.get('scores'),
                'visualization': vis,
                'status': 'success',
            }
        except Exception as e:
            print(f"❌ Point segmentation failed: {e}")
            return {'error': str(e), 'status': 'failed'}

    def multi_pathology_detection(
        self,
        image_path: str,
        pathologies: List[str] = None
    ) -> Dict:
        """
        Detect multiple pathologies in a single SAM3 forward pass.

        Collects class names from all requested pathologies, deduplicates them,
        and submits as one comma-separated text prompt for efficiency.

        Args:
            image_path: Path to medical image
            pathologies: List of pathology keys (default: hemorrhage, edema, midline_shift)

        Returns:
            {
                'pathologies': list,
                'combined_prompt': str,
                'masks': np.ndarray (N, H, W),
                'boxes': np.ndarray (N, 4),
                'scores': np.ndarray (N,),
                'visualization': PIL Image,
                'status': str,
            }
        """
        if pathologies is None:
            pathologies = ['hemorrhage', 'edema', 'midline_shift']

        # Collect all class names across pathologies (deduplicated, ordered)
        all_classes: List[str] = []
        for key in pathologies:
            cfg = PATHOLOGY_CONFIGS.get(key)
            if cfg:
                for cls in cfg.classes[:2]:  # Top 2 classes per pathology
                    if cls not in all_classes:
                        all_classes.append(cls)

        combined_prompt = ", ".join(all_classes)
        print(f"\n🔬 Multi-pathology detection ({len(pathologies)} types, 1 SAM3 pass)")
        print(f"   Prompt: {combined_prompt}")

        try:
            image = _open_as_pil(image_path)
            state = self._backend.set_image(image)
            output = self._backend.text_prompt(state, combined_prompt)
            vis = _render_masks(image, output.get("masks"), output.get("scores"))
            return {
                'pathologies': pathologies,
                'combined_prompt': combined_prompt,
                'masks': output.get('masks'),
                'boxes': output.get('boxes'),
                'scores': output.get('scores'),
                'visualization': vis,
                'status': 'success',
            }
        except Exception as e:
            print(f"❌ Multi-pathology detection failed: {e}")
            return {
                'pathologies': pathologies,
                'combined_prompt': combined_prompt,
                'error': str(e),
                'status': 'failed',
            }

    @staticmethod
    def get_available_pathologies() -> Dict[str, PathologyConfig]:
        """Get all available pathology configurations."""
        return PATHOLOGY_CONFIGS

    @staticmethod
    def visualize_segmentation(
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (255, 0, 0)
    ) -> np.ndarray:
        """
        Overlay a single segmentation mask on image (legacy helper).

        Args:
            image: Original image (RGB numpy array)
            mask: Binary mask (H, W)
            alpha: Transparency (0-1)
            color: Overlay color (R, G, B)

        Returns:
            Annotated numpy array (RGB)
        """
        overlay = image.copy().astype(np.float32)
        colored_mask = np.zeros_like(image, dtype=np.float32)
        colored_mask[mask > 0] = color
        annotated = overlay * (1 - alpha) + colored_mask * alpha
        annotated = np.clip(annotated, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(annotated, contours, -1, color, 2)
        return annotated


# Convenience functions
def quick_hemorrhage_detection(image_path: str) -> Dict:
    """Quick hemorrhage detection on CT/MRI using SAM3."""
    service = SegmentationService()
    return service.segment_pathology(image_path, 'hemorrhage')


def quick_tumor_detection(image_path: str) -> Dict:
    """Quick tumor detection on MRI using SAM3."""
    service = SegmentationService()
    return service.segment_pathology(image_path, 'tumor')
