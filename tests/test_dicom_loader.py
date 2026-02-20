"""Tests for medical image loading."""
import pytest
import numpy as np
import os
from clinical.dicom_loader import MedicalImageLoader


SAMPLES_DIR = os.path.join(os.path.dirname(__file__), '..', 'samples')


class TestDICOMLoading:
    """DICOM image loading tests."""

    def test_load_ct(self):
        loader = MedicalImageLoader()
        img, meta = loader.load(os.path.join(SAMPLES_DIR, 'CT_small.dcm'))
        assert img is not None
        assert isinstance(img, np.ndarray)
        assert meta['modality'] == 'CT'

    def test_load_mr(self):
        loader = MedicalImageLoader()
        img, meta = loader.load(os.path.join(SAMPLES_DIR, 'MR_small.dcm'))
        assert img is not None
        assert meta['modality'] == 'MR'


class TestNIfTILoading:
    """NIfTI image loading tests."""

    def test_load_nifti(self):
        loader = MedicalImageLoader()
        img, meta = loader.load(os.path.join(SAMPLES_DIR, 'anatomical.nii'))
        assert img is not None
        assert isinstance(img, np.ndarray)


class TestPNGLoading:
    """Standard image loading tests."""

    def test_load_png(self):
        loader = MedicalImageLoader()
        img, meta = loader.load(os.path.join(SAMPLES_DIR, 'synthetic_brain_ct.png'))
        assert img is not None
        assert isinstance(img, np.ndarray)


class TestErrorHandling:
    """Error handling tests."""

    def test_missing_file_raises(self):
        loader = MedicalImageLoader()
        with pytest.raises(FileNotFoundError):
            loader.load('/nonexistent/path.dcm')

    def test_unsupported_format_raises(self):
        loader = MedicalImageLoader()
        # requirements.txt exists but has unsupported extension
        test_file = os.path.join(SAMPLES_DIR, '..', 'requirements.txt')
        with pytest.raises(ValueError, match="Unsupported file format"):
            loader.load(test_file)
