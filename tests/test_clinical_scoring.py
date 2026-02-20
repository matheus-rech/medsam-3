"""Tests for clinical scoring systems."""
import pytest
from clinical.clinical_scoring import ClinicalScoring, ScoreResult, format_score_report


class TestGCS:
    """Glasgow Coma Scale tests."""

    def test_maximum_score(self):
        result = ClinicalScoring.calculate_gcs(4, 5, 6)
        assert result.total_score == 15
        assert result.severity == "Mild"

    def test_minimum_score(self):
        result = ClinicalScoring.calculate_gcs(1, 1, 1)
        assert result.total_score == 3
        assert result.severity == "Severe"

    def test_moderate_boundary(self):
        result = ClinicalScoring.calculate_gcs(3, 3, 3)
        assert result.total_score == 9
        assert result.severity == "Moderate"

    def test_mild_boundary(self):
        result = ClinicalScoring.calculate_gcs(4, 5, 5)
        assert result.total_score == 14
        assert result.severity == "Mild"

    def test_components_stored(self):
        result = ClinicalScoring.calculate_gcs(2, 3, 4)
        assert result.components["Eye Opening"] == 2
        assert result.components["Verbal Response"] == 3
        assert result.components["Motor Response"] == 4

    def test_returns_score_result(self):
        result = ClinicalScoring.calculate_gcs(4, 5, 6)
        assert isinstance(result, ScoreResult)
        assert result.score_name == "Glasgow Coma Scale (GCS)"
        assert result.max_score == 15

    @pytest.mark.parametrize("eye,verbal,motor", [
        (0, 5, 6), (5, 5, 6),    # eye out of range
        (4, 0, 6), (4, 6, 6),    # verbal out of range
        (4, 5, 0), (4, 5, 7),    # motor out of range
    ])
    def test_invalid_inputs_raise(self, eye, verbal, motor):
        with pytest.raises(ValueError):
            ClinicalScoring.calculate_gcs(eye, verbal, motor)


class TestICHScore:
    """ICH Score tests."""

    def test_zero_score(self):
        result = ClinicalScoring.ich_score(gcs=15, volume_ml=10,
                                            ivh_present=False, infratentorial=False, age=50)
        assert result.total_score == 0
        assert result.severity == "Low Risk"

    def test_maximum_score(self):
        result = ClinicalScoring.ich_score(gcs=3, volume_ml=50,
                                            ivh_present=True, infratentorial=True, age=85)
        assert result.total_score == 6

    def test_gcs_component_thresholds(self):
        # GCS 3-4 = 2 points
        r1 = ClinicalScoring.ich_score(3, 10, False, False, 50)
        assert r1.components["GCS"] == 2
        # GCS 5-12 = 1 point
        r2 = ClinicalScoring.ich_score(5, 10, False, False, 50)
        assert r2.components["GCS"] == 1
        # GCS 13-15 = 0 points
        r3 = ClinicalScoring.ich_score(13, 10, False, False, 50)
        assert r3.components["GCS"] == 0

    def test_volume_threshold(self):
        r_below = ClinicalScoring.ich_score(15, 29.9, False, False, 50)
        assert r_below.components["Volume ≥30mL"] == 0
        r_above = ClinicalScoring.ich_score(15, 30, False, False, 50)
        assert r_above.components["Volume ≥30mL"] == 1

    def test_invalid_gcs_raises(self):
        with pytest.raises(ValueError):
            ClinicalScoring.ich_score(2, 10, False, False, 50)

    def test_negative_volume_raises(self):
        with pytest.raises(ValueError):
            ClinicalScoring.ich_score(15, -1, False, False, 50)

    def test_negative_age_raises(self):
        with pytest.raises(ValueError):
            ClinicalScoring.ich_score(15, 10, False, False, -1)


class TestHuntHess:
    """Hunt & Hess Scale tests."""

    @pytest.mark.parametrize("grade,expected_severity", [
        (1, "Mild"), (2, "Mild"), (3, "Moderate"),
        (4, "Severe"), (5, "Critical"),
    ])
    def test_all_grades(self, grade, expected_severity):
        result = ClinicalScoring.calculate_hunt_hess(grade)
        assert result.total_score == grade
        assert result.severity == expected_severity

    def test_invalid_grade_raises(self):
        with pytest.raises(ValueError):
            ClinicalScoring.calculate_hunt_hess(0)
        with pytest.raises(ValueError):
            ClinicalScoring.calculate_hunt_hess(6)


class TestFisherGrade:
    """Fisher Grade tests."""

    @pytest.mark.parametrize("grade", [1, 2, 3, 4])
    def test_valid_grades(self, grade):
        result = ClinicalScoring.calculate_fisher_grade(grade)
        assert result.total_score == grade
        assert result.max_score == 4

    def test_invalid_grade_raises(self):
        with pytest.raises(ValueError):
            ClinicalScoring.calculate_fisher_grade(0)
        with pytest.raises(ValueError):
            ClinicalScoring.calculate_fisher_grade(5)


class TestModifiedRankin:
    """Modified Rankin Scale tests."""

    @pytest.mark.parametrize("score", range(7))
    def test_all_valid_scores(self, score):
        result = ClinicalScoring.calculate_modified_rankin(score)
        assert result.total_score == score
        assert result.max_score == 6

    def test_invalid_score_raises(self):
        with pytest.raises(ValueError):
            ClinicalScoring.calculate_modified_rankin(-1)
        with pytest.raises(ValueError):
            ClinicalScoring.calculate_modified_rankin(7)


class TestFormatScoreReport:
    """Score report formatting tests."""

    def test_format_includes_score(self):
        result = ClinicalScoring.calculate_gcs(4, 5, 6)
        report = format_score_report(result)
        assert "15/15" in report
        assert "Glasgow Coma Scale" in report
