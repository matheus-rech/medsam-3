"""
DICOM/Medical Image Loader

Handles loading and preprocessing of medical images from various formats:
- DICOM files (.dcm)
- NIfTI files (.nii, .nii.gz)
- Standard images (.jpg, .png) for testing

Future: Integration with DICOM-MCP for PACS connectivity
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict
import cv2

# Lazy-loaded at first use to avoid 7+ second startup delay
_pydicom = None
_nibabel = None
DICOM_AVAILABLE = None  # Determined on first access
NIFTI_AVAILABLE = None


def _get_pydicom():
    """Lazy-load pydicom on first use."""
    global _pydicom, DICOM_AVAILABLE
    if DICOM_AVAILABLE is None:
        try:
            import pydicom
            _pydicom = pydicom
            DICOM_AVAILABLE = True
        except ImportError:
            DICOM_AVAILABLE = False
    return _pydicom


def _get_nibabel():
    """Lazy-load nibabel on first use."""
    global _nibabel, NIFTI_AVAILABLE
    if NIFTI_AVAILABLE is None:
        try:
            import nibabel
            _nibabel = nibabel
            NIFTI_AVAILABLE = True
        except ImportError:
            NIFTI_AVAILABLE = False
    return _nibabel


class MedicalImageLoader:
    """
    Unified loader for medical imaging formats.

    Supports:
    - DICOM (.dcm)
    - NIfTI (.nii, .nii.gz)
    - Standard images (.jpg, .png, .tif)
    """

    def __init__(self):
        self.image_data = None
        self.metadata = {}
        self.original_shape = None
        self.pixel_spacing = None

    def load(self, file_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Load medical image from file.

        Args:
            file_path: Path to image file

        Returns:
            Tuple of (image_array, metadata_dict)
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Determine file type and load accordingly
        suffix = path.suffix.lower()

        if suffix == '.dcm':
            return self._load_dicom(file_path)
        elif suffix in ['.nii', '.gz']:
            return self._load_nifti(file_path)
        elif suffix in ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp']:
            return self._load_standard_image(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    def _load_dicom(self, file_path: str) -> Tuple[np.ndarray, Dict]:
        """Load DICOM file."""
        pydicom = _get_pydicom()
        if pydicom is None:
            raise RuntimeError("pydicom not installed. Run: pip install pydicom")

        ds = pydicom.dcmread(file_path)

        # Extract pixel data
        image = ds.pixel_array

        # Apply window/level if available
        if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
            window_center = ds.WindowCenter
            window_width = ds.WindowWidth

            # Handle multiple window values
            if isinstance(window_center, pydicom.multival.MultiValue):
                window_center = float(window_center[0])
            if isinstance(window_width, pydicom.multival.MultiValue):
                window_width = float(window_width[0])

            # Apply windowing
            image = self._apply_window(image, window_center, window_width)

        # Normalize to 0-255
        image = self._normalize_image(image)

        # Extract metadata
        metadata = {
            'modality': getattr(ds, 'Modality', 'Unknown'),
            'patient_id': getattr(ds, 'PatientID', 'Unknown'),
            'study_date': getattr(ds, 'StudyDate', 'Unknown'),
            'series_description': getattr(ds, 'SeriesDescription', 'Unknown'),
            'pixel_spacing': getattr(ds, 'PixelSpacing', None),
            'slice_thickness': getattr(ds, 'SliceThickness', None),
            'rows': ds.Rows,
            'columns': ds.Columns,
            'file_type': 'DICOM'
        }

        self.pixel_spacing = metadata['pixel_spacing']
        self.metadata = metadata
        self.image_data = image
        self.original_shape = image.shape

        return image, metadata

    def _load_nifti(self, file_path: str) -> Tuple[np.ndarray, Dict]:
        """Load NIfTI file."""
        nib = _get_nibabel()
        if nib is None:
            raise RuntimeError("nibabel not installed. Run: pip install nibabel")

        nii = nib.load(file_path)
        image = nii.get_fdata()

        # Take middle slice if 3D volume
        if len(image.shape) == 3:
            middle_slice = image.shape[2] // 2
            image = image[:, :, middle_slice]

        # Normalize to 0-255
        image = self._normalize_image(image)

        # Extract metadata
        header = nii.header
        metadata = {
            'modality': 'MRI/CT',  # NIfTI doesn't store modality
            'pixel_spacing': header.get_zooms()[:2],
            'slice_thickness': header.get_zooms()[2] if len(header.get_zooms()) > 2 else None,
            'dimensions': image.shape,
            'file_type': 'NIfTI'
        }

        self.pixel_spacing = metadata['pixel_spacing']
        self.metadata = metadata
        self.image_data = image
        self.original_shape = image.shape

        return image, metadata

    def _load_standard_image(self, file_path: str) -> Tuple[np.ndarray, Dict]:
        """Load standard image formats (JPG, PNG, etc.)."""
        image = cv2.imread(str(file_path))

        if image is None:
            raise ValueError(f"Failed to load image: {file_path}")

        # Convert BGR to RGB
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        metadata = {
            'modality': 'Photo',
            'file_type': 'Standard Image',
            'dimensions': image.shape[:2],
            'pixel_spacing': None
        }

        self.metadata = metadata
        self.image_data = image
        self.original_shape = image.shape

        return image, metadata

    @staticmethod
    def _apply_window(image: np.ndarray, center: float, width: float) -> np.ndarray:
        """Apply window/level to image."""
        img_min = center - width / 2
        img_max = center + width / 2

        windowed = np.clip(image, img_min, img_max)
        return windowed

    @staticmethod
    def _normalize_image(image: np.ndarray) -> np.ndarray:
        """Normalize image to 0-255 range."""
        if image.dtype == np.uint8:
            return image

        # Normalize to 0-1 then scale to 0-255
        img_min = image.min()
        img_max = image.max()

        if img_max > img_min:
            normalized = (image - img_min) / (img_max - img_min)
            normalized = (normalized * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(image, dtype=np.uint8)

        return normalized

    def get_pixel_spacing_mm(self) -> Optional[Tuple[float, float]]:
        """Get pixel spacing in millimeters."""
        if self.pixel_spacing:
            return tuple(float(x) for x in self.pixel_spacing)
        return None


# Convenience functions
def load_medical_image(file_path: str) -> Tuple[np.ndarray, Dict]:
    """
    Quick loader for medical images.

    Usage:
        image, metadata = load_medical_image('scan.dcm')
    """
    loader = MedicalImageLoader()
    return loader.load(file_path)


def is_dicom_file(file_path: str) -> bool:
    """Check if file is a DICOM file."""
    try:
        pydicom = _get_pydicom()
        if pydicom is None:
            return False
        pydicom.dcmread(file_path, stop_before_pixels=True)
        return True
    except Exception:
        return False
