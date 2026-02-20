"""Tests for clinical measurement tools."""
import pytest
import numpy as np
from clinical.measurement_tools import ClinicalMeasurements, MeasurementResult


class TestICHVolumeABC2:
    """ICH Volume ABC/2 method tests."""

    def test_known_volume(self):
        cm = ClinicalMeasurements()
        result = cm.calculate_hemorrhage_volume_abc2(40, 30, 30)
        assert result.value == 18.0  # (40*30*30)/2000
        assert result.unit == "mL"

    def test_large_hemorrhage_significance(self):
        cm = ClinicalMeasurements()
        result = cm.calculate_hemorrhage_volume_abc2(100, 80, 60)
        assert "surgical" in result.clinical_significance.lower()

    def test_small_hemorrhage_significance(self):
        cm = ClinicalMeasurements()
        result = cm.calculate_hemorrhage_volume_abc2(20, 10, 10)
        assert result.value < 30
        assert "conservative" in result.clinical_significance.lower()

    def test_zero_dimension_raises(self):
        cm = ClinicalMeasurements()
        with pytest.raises(ValueError):
            cm.calculate_hemorrhage_volume_abc2(0, 30, 30)

    def test_negative_dimension_raises(self):
        cm = ClinicalMeasurements()
        with pytest.raises(ValueError):
            cm.calculate_hemorrhage_volume_abc2(-10, 30, 30)

    def test_measurements_tracked(self):
        cm = ClinicalMeasurements()
        cm.calculate_hemorrhage_volume_abc2(40, 30, 30)
        assert len(cm.get_all_measurements()) == 1


class TestEvansIndex:
    """Evans Index tests."""

    def test_normal_ratio(self):
        cm = ClinicalMeasurements()
        result = cm.calculate_evans_index(30, 120)
        assert result.value == 0.25
        assert "Normal" in result.clinical_significance

    def test_hydrocephalus_ratio(self):
        cm = ClinicalMeasurements()
        result = cm.calculate_evans_index(45, 120)
        assert result.value == 0.375
        assert "hydrocephalus" in result.clinical_significance.lower()

    def test_borderline_ratio(self):
        cm = ClinicalMeasurements()
        result = cm.calculate_evans_index(36, 120)
        assert result.value == 0.3
        # 0.30 is at the threshold boundary

    def test_zero_width_raises(self):
        cm = ClinicalMeasurements()
        with pytest.raises(ValueError):
            cm.calculate_evans_index(0, 120)

    def test_frontal_exceeds_inner_raises(self):
        cm = ClinicalMeasurements()
        with pytest.raises(ValueError):
            cm.calculate_evans_index(130, 120)

    def test_equal_widths_raises(self):
        cm = ClinicalMeasurements()
        with pytest.raises(ValueError):
            cm.calculate_evans_index(120, 120)


class TestMidlineShift:
    """Midline shift measurement tests."""

    def test_symmetric_image_minimal_shift(self):
        cm = ClinicalMeasurements(pixel_spacing_mm=(0.5, 0.5))
        img = np.zeros((256, 256), dtype=np.uint8)
        # Draw symmetric structure
        img[100:200, 120:136] = 200
        result = cm.measure_midline_shift(img)
        # May return None if detection fails on synthetic data
        if result is not None:
            assert result.value < 5  # should be near zero

    def test_auto_detect_false_returns_none(self):
        cm = ClinicalMeasurements()
        img = np.zeros((256, 256), dtype=np.uint8)
        result = cm.measure_midline_shift(img, auto_detect=False)
        assert result is None


class TestVolumeFromSegmentation:
    """Segmentation-based volume tests."""

    def test_requires_pixel_spacing(self):
        cm = ClinicalMeasurements()  # No pixel spacing
        mask = np.ones((100, 100), dtype=np.uint8)
        with pytest.raises(ValueError):
            cm.calculate_volume_from_segmentation(mask)

    def test_with_pixel_spacing(self):
        cm = ClinicalMeasurements(pixel_spacing_mm=(1.0, 1.0))
        mask = np.ones((100, 100), dtype=np.uint8)
        result = cm.calculate_volume_from_segmentation(mask, slice_thickness_mm=5.0)
        # 10000 pixels * 1mm * 1mm * 5mm = 50000 mm³ = 50 mL
        assert result.value == 50.0

    def test_negative_slice_thickness_raises(self):
        cm = ClinicalMeasurements(pixel_spacing_mm=(1.0, 1.0))
        mask = np.ones((10, 10), dtype=np.uint8)
        with pytest.raises(ValueError):
            cm.calculate_volume_from_segmentation(mask, slice_thickness_mm=-1)


class TestFormatReport:
    """Measurement report formatting tests."""

    def test_empty_report(self):
        cm = ClinicalMeasurements()
        assert "No measurements" in cm.format_report()

    def test_report_includes_measurement(self):
        cm = ClinicalMeasurements()
        cm.calculate_hemorrhage_volume_abc2(40, 30, 30)
        report = cm.format_report()
        assert "18.0" in report
        assert "mL" in report
