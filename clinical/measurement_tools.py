"""
Clinical Measurement Tools for Neurosurgery

Provides automated measurements for clinical decision-making:
- Hemorrhage volume (ABC/2 method, segmentation-based)
- Midline shift measurement
- Tumor volume calculation
- Lesion dimensions
- Hydrocephalus metrics (Evans index)
"""

import numpy as np
import cv2
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class MeasurementResult:
    """Container for measurement results."""
    name: str
    value: float
    unit: str
    method: str
    confidence: str = "High"
    clinical_significance: str = ""


class ClinicalMeasurements:
    """
    Clinical measurement calculator for neurosurgical imaging.

    Handles:
    - Volume calculations (ABC/2, segmentation-based)
    - Linear measurements (midline shift, diameter)
    - Clinical indices (Evans index)
    """

    def __init__(self, pixel_spacing_mm: Optional[Tuple[float, float]] = None):
        """
        Initialize measurement tools.

        Args:
            pixel_spacing_mm: Pixel spacing in mm (x, y). If None, measurements in pixels.
        """
        self.pixel_spacing = pixel_spacing_mm
        self.measurements = []

    def calculate_hemorrhage_volume_abc2(
        self,
        length_mm: float,
        width_mm: float,
        height_mm: float
    ) -> MeasurementResult:
        """
        Calculate ICH volume using ABC/2 method.

        Formula: Volume = (A × B × C) / 2
        Where:
            A = largest diameter on largest slice
            B = perpendicular diameter on same slice
            C = number of slices × slice thickness

        Args:
            length_mm: Length in mm (A)
            width_mm: Width in mm (B)
            height_mm: Height in mm (C)

        Returns:
            MeasurementResult with volume in mL

        Raises:
            ValueError: If any dimension is not positive
        """
        if length_mm <= 0 or width_mm <= 0 or height_mm <= 0:
            raise ValueError(
                f"All dimensions must be positive, got length={length_mm}, "
                f"width={width_mm}, height={height_mm}"
            )

        # ABC/2 with mm inputs: result is mm³, convert to mL (1 mL = 1000 mm³)
        volume_ml = (length_mm * width_mm * height_mm) / 2000

        # Clinical significance
        if volume_ml < 30:
            significance = "Small hemorrhage. Consider conservative management."
        elif volume_ml < 60:
            significance = "Moderate hemorrhage. Close monitoring required."
        else:
            significance = "Large hemorrhage. Consider surgical evacuation."

        result = MeasurementResult(
            name="ICH Volume (ABC/2)",
            value=round(volume_ml, 2),
            unit="mL",
            method="ABC/2 Method",
            clinical_significance=significance
        )

        self.measurements.append(result)
        return result

    def calculate_volume_from_segmentation(
        self,
        mask: np.ndarray,
        slice_thickness_mm: float = 5.0
    ) -> MeasurementResult:
        """
        Calculate volume from segmentation mask.

        Args:
            mask: Binary segmentation mask
            slice_thickness_mm: Slice thickness in mm

        Returns:
            MeasurementResult with volume in mL
        """
        if slice_thickness_mm <= 0:
            raise ValueError(f"Slice thickness must be positive, got {slice_thickness_mm}")
        if self.pixel_spacing is None:
            raise ValueError("Pixel spacing required for volume calculation")

        # Count pixels in mask
        pixel_count = np.sum(mask > 0)

        # Calculate area in mm²
        pixel_area_mm2 = self.pixel_spacing[0] * self.pixel_spacing[1]
        area_mm2 = pixel_count * pixel_area_mm2

        # Calculate volume in mm³ (assuming single slice)
        volume_mm3 = area_mm2 * slice_thickness_mm

        # Convert to mL (1 mL = 1000 mm³)
        volume_ml = volume_mm3 / 1000

        result = MeasurementResult(
            name="Lesion Volume (Segmentation)",
            value=round(volume_ml, 2),
            unit="mL",
            method="Segmentation-based"
        )

        self.measurements.append(result)
        return result

    def measure_midline_shift(
        self,
        image: np.ndarray,
        auto_detect: bool = True
    ) -> Optional[MeasurementResult]:
        """
        Measure midline shift on axial CT/MRI.

        Midline shift >5mm suggests mass effect requiring intervention.

        Args:
            image: Input image (grayscale or RGB)
            auto_detect: Attempt automatic detection

        Returns:
            MeasurementResult with shift in mm, or None if detection fails
        """
        if not auto_detect:
            return None

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Find vertical midline (simplified approach)
        height, width = gray.shape
        theoretical_midline = width // 2

        # Edge detection to find brain structures
        edges = cv2.Canny(gray, 50, 150)

        # Find actual midline structures (falx cerebri)
        # This is a simplified heuristic - real implementation would use deep learning
        center_region = edges[:, theoretical_midline-20:theoretical_midline+20]
        y_coords, x_coords = np.where(center_region > 0)

        if len(x_coords) == 0:
            return None

        # Estimate actual midline
        actual_midline = theoretical_midline + np.median(x_coords) - 20

        # Calculate shift in pixels
        shift_pixels = abs(actual_midline - theoretical_midline)

        # Convert to mm if pixel spacing available
        if self.pixel_spacing:
            shift_mm = shift_pixels * self.pixel_spacing[0]
        else:
            shift_mm = shift_pixels

        # Clinical significance
        if shift_mm < 3:
            significance = "No significant midline shift."
            confidence = "Medium"
        elif shift_mm < 5:
            significance = "Minimal midline shift. Monitor closely."
            confidence = "Medium"
        elif shift_mm < 10:
            significance = "Moderate midline shift. Consider intervention."
            confidence = "Medium"
        else:
            significance = "Severe midline shift. Urgent intervention likely needed."
            confidence = "Low"  # Needs clinical confirmation

        result = MeasurementResult(
            name="Midline Shift",
            value=round(shift_mm, 1),
            unit="mm" if self.pixel_spacing else "pixels",
            method="Auto-detection (simplified)",
            confidence=confidence,
            clinical_significance=significance
        )

        self.measurements.append(result)
        return result

    def measure_lesion_dimensions(
        self,
        mask: np.ndarray
    ) -> Dict[str, MeasurementResult]:
        """
        Measure maximum lesion dimensions.

        Args:
            mask: Binary segmentation mask

        Returns:
            Dict with 'max_diameter', 'min_diameter', 'area'
        """
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            return {}

        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)

        # Fit ellipse to get dimensions
        if len(largest_contour) >= 5:
            ellipse = cv2.fitEllipse(largest_contour)
            (center, (width, height), angle) = ellipse

            # Convert to mm if pixel spacing available
            if self.pixel_spacing:
                max_diam_mm = max(width, height) * np.mean(self.pixel_spacing)
                min_diam_mm = min(width, height) * np.mean(self.pixel_spacing)
                unit = "mm"
            else:
                max_diam_mm = max(width, height)
                min_diam_mm = min(width, height)
                unit = "pixels"

            # Calculate area
            area = cv2.contourArea(largest_contour)
            if self.pixel_spacing:
                area_mm2 = area * self.pixel_spacing[0] * self.pixel_spacing[1]
                area_unit = "mm²"
            else:
                area_mm2 = area
                area_unit = "pixels²"

            results = {
                'max_diameter': MeasurementResult(
                    name="Maximum Diameter",
                    value=round(max_diam_mm, 1),
                    unit=unit,
                    method="Ellipse fitting"
                ),
                'min_diameter': MeasurementResult(
                    name="Minimum Diameter",
                    value=round(min_diam_mm, 1),
                    unit=unit,
                    method="Ellipse fitting"
                ),
                'area': MeasurementResult(
                    name="Lesion Area",
                    value=round(area_mm2, 1),
                    unit=area_unit,
                    method="Contour area"
                )
            }

            for result in results.values():
                self.measurements.append(result)

            return results

        return {}

    def calculate_evans_index(
        self,
        frontal_horn_width_mm: float,
        inner_table_width_mm: float
    ) -> MeasurementResult:
        """
        Calculate Evans Index for hydrocephalus assessment.

        Evans Index = Maximum width of frontal horns / Maximum inner table diameter
        Normal: <0.30
        Hydrocephalus: >0.30

        Args:
            frontal_horn_width_mm: Maximum width of frontal horns
            inner_table_width_mm: Maximum inner table diameter

        Returns:
            MeasurementResult with Evans Index

        Raises:
            ValueError: If measurements are not positive, or frontal horn >= inner table
        """
        if frontal_horn_width_mm <= 0 or inner_table_width_mm <= 0:
            raise ValueError(
                f"Measurements must be positive, got frontal_horn={frontal_horn_width_mm}, "
                f"inner_table={inner_table_width_mm}"
            )
        if frontal_horn_width_mm >= inner_table_width_mm:
            raise ValueError(
                f"Frontal horn width ({frontal_horn_width_mm}) must be less than "
                f"inner table width ({inner_table_width_mm})"
            )

        evans_index = frontal_horn_width_mm / inner_table_width_mm

        if evans_index < 0.30:
            significance = "Normal. No hydrocephalus."
        elif evans_index < 0.35:
            significance = "Borderline. Clinical correlation needed."
        else:
            significance = "Suggestive of hydrocephalus. Consider CSF diversion."

        result = MeasurementResult(
            name="Evans Index",
            value=round(evans_index, 3),
            unit="ratio",
            method="Manual measurement",
            clinical_significance=significance
        )

        self.measurements.append(result)
        return result

    def get_all_measurements(self) -> List[MeasurementResult]:
        """Get all measurements performed."""
        return self.measurements

    def format_report(self) -> str:
        """Format measurements as clinical report."""
        if not self.measurements:
            return "No measurements recorded."

        report = "=" * 60 + "\n"
        report += "CLINICAL MEASUREMENTS REPORT\n"
        report += "=" * 60 + "\n\n"

        for i, measurement in enumerate(self.measurements, 1):
            report += f"{i}. {measurement.name}\n"
            report += f"   Value: {measurement.value} {measurement.unit}\n"
            report += f"   Method: {measurement.method}\n"
            report += f"   Confidence: {measurement.confidence}\n"

            if measurement.clinical_significance:
                report += f"   Clinical Significance: {measurement.clinical_significance}\n"

            report += "\n"

        return report


# Convenience functions
def calculate_ich_volume(length_mm: float, width_mm: float, slices: int,
                         slice_thickness_mm: float) -> float:
    """
    Quick ICH volume calculation using ABC/2 method.

    Args:
        length_mm: Maximum diameter on largest slice
        width_mm: Perpendicular diameter
        slices: Number of slices containing hemorrhage
        slice_thickness_mm: CT slice thickness

    Returns:
        Volume in mL
    """
    height_mm = slices * slice_thickness_mm
    return (length_mm * width_mm * height_mm) / 2000
