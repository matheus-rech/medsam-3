"""
Clinical Scoring Systems for Neurosurgery

Provides clinical scoring calculators:
- Glasgow Coma Scale (GCS)
- NIH Stroke Scale (NIHSS)
- Modified Rankin Scale (mRS)
- Hunt & Hess Scale (SAH)
- Fisher Grade (SAH)
- World Federation of Neurosurgical Societies (WFNS)

Future: Integration with Clinico-Surgeon-Agent MCP for automated scoring
"""

from typing import Dict, Optional
from dataclasses import dataclass
from enum import Enum


@dataclass
class ScoreResult:
    """Container for clinical score results."""
    score_name: str
    total_score: int
    max_score: int
    interpretation: str
    severity: str  # "Mild", "Moderate", "Severe"
    components: Dict[str, int]


class GCSComponent(Enum):
    """Glasgow Coma Scale components."""
    EYE_OPENING = {
        "Spontaneous": 4,
        "To speech": 3,
        "To pain": 2,
        "None": 1
    }
    VERBAL_RESPONSE = {
        "Oriented": 5,
        "Confused": 4,
        "Inappropriate words": 3,
        "Incomprehensible sounds": 2,
        "None": 1
    }
    MOTOR_RESPONSE = {
        "Obeys commands": 6,
        "Localizes pain": 5,
        "Withdraws from pain": 4,
        "Flexion to pain": 3,
        "Extension to pain": 2,
        "None": 1
    }


class ClinicalScoring:
    """
    Clinical scoring calculator for neurosurgical patients.

    Note: These are reference implementations. For production use,
    consider integrating with Clinico-Surgeon-Agent MCP for validated scoring.
    """

    @staticmethod
    def calculate_gcs(eye: int, verbal: int, motor: int) -> ScoreResult:
        """
        Calculate Glasgow Coma Scale.

        Args:
            eye: Eye opening (1-4)
            verbal: Verbal response (1-5)
            motor: Motor response (1-6)

        Returns:
            ScoreResult with GCS total and interpretation

        Raises:
            ValueError: If any component is out of valid range
        """
        if not (1 <= eye <= 4):
            raise ValueError(f"Eye opening must be 1-4, got {eye}")
        if not (1 <= verbal <= 5):
            raise ValueError(f"Verbal response must be 1-5, got {verbal}")
        if not (1 <= motor <= 6):
            raise ValueError(f"Motor response must be 1-6, got {motor}")

        total = eye + verbal + motor

        # Interpretation
        if total >= 14:
            severity = "Mild"
            interpretation = "Mild head injury. Good prognosis."
        elif total >= 9:
            severity = "Moderate"
            interpretation = "Moderate head injury. Monitor closely."
        else:
            severity = "Severe"
            interpretation = "Severe head injury. Critical intervention needed."

        return ScoreResult(
            score_name="Glasgow Coma Scale (GCS)",
            total_score=total,
            max_score=15,
            interpretation=interpretation,
            severity=severity,
            components={
                "Eye Opening": eye,
                "Verbal Response": verbal,
                "Motor Response": motor
            }
        )

    @staticmethod
    def calculate_hunt_hess(grade: int) -> ScoreResult:
        """
        Hunt & Hess Scale for subarachnoid hemorrhage.

        Grades:
        1: Asymptomatic or mild headache
        2: Moderate-severe headache, nuchal rigidity, no deficit except CN palsy
        3: Drowsy/confused, mild focal deficit
        4: Stuporous, moderate-severe hemiparesis
        5: Deep coma, decerebrate posturing, moribund

        Args:
            grade: Hunt & Hess grade (1-5)

        Returns:
            ScoreResult

        Raises:
            ValueError: If grade is out of valid range
        """
        if not (1 <= grade <= 5):
            raise ValueError(f"Hunt & Hess grade must be 1-5, got {grade}")

        interpretations = {
            1: "Asymptomatic or mild headache. Excellent prognosis.",
            2: "Moderate-severe headache, nuchal rigidity. Good prognosis.",
            3: "Drowsy/confused, mild focal deficit. Fair prognosis.",
            4: "Stuporous, moderate-severe deficit. Poor prognosis.",
            5: "Deep coma, moribund. Very poor prognosis."
        }

        severities = {
            1: "Mild",
            2: "Mild",
            3: "Moderate",
            4: "Severe",
            5: "Critical"
        }

        return ScoreResult(
            score_name="Hunt & Hess Scale",
            total_score=grade,
            max_score=5,
            interpretation=interpretations.get(grade, "Invalid grade"),
            severity=severities.get(grade, "Unknown"),
            components={"Grade": grade}
        )

    @staticmethod
    def calculate_fisher_grade(grade: int) -> ScoreResult:
        """
        Fisher Grade for SAH on CT (vasospasm risk).

        Grades:
        1: No blood detected
        2: Diffuse thin SAH (<1mm)
        3: Localized clot and/or thick SAH (>1mm)
        4: Diffuse or no SAH, with IVH or parenchymal extension

        Args:
            grade: Fisher grade (1-4)

        Returns:
            ScoreResult

        Raises:
            ValueError: If grade is out of valid range
        """
        if not (1 <= grade <= 4):
            raise ValueError(f"Fisher grade must be 1-4, got {grade}")

        interpretations = {
            1: "No blood detected. Minimal vasospasm risk.",
            2: "Diffuse thin SAH. Low vasospasm risk (20%).",
            3: "Thick SAH. High vasospasm risk (>70%).",
            4: "IVH or parenchymal extension. Moderate vasospasm risk."
        }

        vasospasm_risk = {
            1: "Minimal",
            2: "Low (20%)",
            3: "High (>70%)",
            4: "Moderate"
        }

        return ScoreResult(
            score_name="Fisher Grade",
            total_score=grade,
            max_score=4,
            interpretation=interpretations.get(grade, "Invalid grade"),
            severity=vasospasm_risk.get(grade, "Unknown"),
            components={"Grade": grade, "Vasospasm Risk": vasospasm_risk.get(grade, "Unknown")}
        )

    @staticmethod
    def calculate_modified_rankin(score: int) -> ScoreResult:
        """
        Modified Rankin Scale (mRS) for stroke outcomes.

        Scores:
        0: No symptoms
        1: No significant disability despite symptoms
        2: Slight disability; unable to carry out all previous activities
        3: Moderate disability; requires some help
        4: Moderately severe disability; unable to walk without assistance
        5: Severe disability; bedridden, incontinent
        6: Dead

        Args:
            score: mRS score (0-6)

        Returns:
            ScoreResult

        Raises:
            ValueError: If score is out of valid range
        """
        if not (0 <= score <= 6):
            raise ValueError(f"mRS score must be 0-6, got {score}")

        interpretations = {
            0: "No symptoms at all.",
            1: "No significant disability despite symptoms.",
            2: "Slight disability; unable to carry out all previous activities.",
            3: "Moderate disability; requires some help.",
            4: "Moderately severe disability; unable to walk without assistance.",
            5: "Severe disability; bedridden, incontinent.",
            6: "Dead."
        }

        severities = {
            0: "None",
            1: "Minimal",
            2: "Mild",
            3: "Moderate",
            4: "Moderately Severe",
            5: "Severe",
            6: "Death"
        }

        return ScoreResult(
            score_name="Modified Rankin Scale (mRS)",
            total_score=score,
            max_score=6,
            interpretation=interpretations.get(score, "Invalid score"),
            severity=severities.get(score, "Unknown"),
            components={"mRS": score}
        )

    @staticmethod
    def ich_score(
        gcs: int,
        volume_ml: float,
        ivh_present: bool,
        infratentorial: bool,
        age: int
    ) -> ScoreResult:
        """
        ICH Score for intracerebral hemorrhage prognosis.

        Components:
        - GCS: 3-4 (2 points), 5-12 (1 point), 13-15 (0 points)
        - Volume: ≥30 mL (1 point)
        - IVH: Present (1 point)
        - Infratentorial: Yes (1 point)
        - Age: ≥80 years (1 point)

        Total 0-6 points. Higher score = worse prognosis.

        Args:
            gcs: GCS score
            volume_ml: ICH volume in mL
            ivh_present: Intraventricular hemorrhage present
            infratentorial: Infratentorial location
            age: Patient age

        Returns:
            ScoreResult with 30-day mortality prediction

        Raises:
            ValueError: If GCS, volume, or age is out of valid range
        """
        if not (3 <= gcs <= 15):
            raise ValueError(f"GCS must be 3-15, got {gcs}")
        if volume_ml < 0:
            raise ValueError(f"Volume must be non-negative, got {volume_ml}")
        if age < 0:
            raise ValueError(f"Age must be non-negative, got {age}")

        score = 0
        components = {}

        # GCS component
        if gcs <= 4:
            score += 2
            components["GCS"] = 2
        elif gcs <= 12:
            score += 1
            components["GCS"] = 1
        else:
            components["GCS"] = 0

        # Volume component
        if volume_ml >= 30:
            score += 1
            components["Volume ≥30mL"] = 1
        else:
            components["Volume ≥30mL"] = 0

        # IVH component
        if ivh_present:
            score += 1
            components["IVH"] = 1
        else:
            components["IVH"] = 0

        # Location component
        if infratentorial:
            score += 1
            components["Infratentorial"] = 1
        else:
            components["Infratentorial"] = 0

        # Age component
        if age >= 80:
            score += 1
            components["Age ≥80"] = 1
        else:
            components["Age ≥80"] = 0

        # Mortality predictions (approximate)
        mortality_30day = {
            0: "0%",
            1: "13%",
            2: "26%",
            3: "72%",
            4: "97%",
            5: "100%",
            6: "100%"
        }

        interpretation = f"30-day mortality: {mortality_30day.get(score, 'Unknown')}"

        if score <= 1:
            severity = "Low Risk"
        elif score <= 3:
            severity = "Moderate Risk"
        else:
            severity = "High Risk"

        return ScoreResult(
            score_name="ICH Score",
            total_score=score,
            max_score=6,
            interpretation=interpretation,
            severity=severity,
            components=components
        )


# Convenience functions
def quick_gcs(eye: int, verbal: int, motor: int) -> int:
    """Quick GCS calculation. Returns total score."""
    return eye + verbal + motor


def format_score_report(score_result: ScoreResult) -> str:
    """Format score result as clinical report."""
    report = "=" * 60 + "\n"
    report += f"{score_result.score_name}\n"
    report += "=" * 60 + "\n"
    report += f"Total Score: {score_result.total_score}/{score_result.max_score}\n"
    report += f"Severity: {score_result.severity}\n"
    report += f"Interpretation: {score_result.interpretation}\n"
    report += "\nComponents:\n"
    for component, value in score_result.components.items():
        report += f"  - {component}: {value}\n"
    report += "=" * 60 + "\n"
    return report
