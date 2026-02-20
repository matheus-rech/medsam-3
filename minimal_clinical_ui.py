#!/usr/bin/env python3
"""
Minimal Neurosurgical Clinical Calculator

Simplified version without complex imports to test Gradio functionality.
Includes core clinical calculations useful for neurosurgery.
"""

import gradio as gr

# ========== Clinical Scoring Functions ==========

def calculate_gcs(eye: int, verbal: int, motor: int) -> str:
    """Calculate Glasgow Coma Scale."""
    total = eye + verbal + motor

    if total >= 14:
        severity = "Mild"
        interpretation = "Mild head injury. Good prognosis."
    elif total >= 9:
        severity = "Moderate"
        interpretation = "Moderate head injury. Monitor closely."
    else:
        severity = "Severe"
        interpretation = "Severe head injury. Critical intervention needed."

    report = f"""
═══════════════════════════════════════════
GLASGOW COMA SCALE (GCS)
═══════════════════════════════════════════
Total Score: {total}/15
Severity: {severity}

Components:
  • Eye Opening: {eye}/4
  • Verbal Response: {verbal}/5
  • Motor Response: {motor}/6

Interpretation:
{interpretation}
═══════════════════════════════════════════
    """
    return report


def calculate_ich_volume(length_mm: float, width_mm: float, slices: int, thickness_mm: float) -> str:
    """Calculate ICH volume using ABC/2 method."""
    height_mm = slices * thickness_mm
    volume_ml = (length_mm * width_mm * height_mm) / 2

    if volume_ml < 30:
        significance = "Small hemorrhage. Consider conservative management."
    elif volume_ml < 60:
        significance = "Moderate hemorrhage. Close monitoring required."
    else:
        significance = "Large hemorrhage. Consider surgical evacuation."

    report = f"""
═══════════════════════════════════════════
ICH VOLUME (ABC/2 METHOD)
═══════════════════════════════════════════
Volume: {volume_ml:.2f} mL

Measurements:
  • Length (A): {length_mm} mm
  • Width (B): {width_mm} mm
  • Height (C): {height_mm} mm ({slices} slices × {thickness_mm} mm)

Formula: (A × B × C) / 2

Clinical Significance:
{significance}
═══════════════════════════════════════════
    """
    return report


def calculate_ich_score(gcs: int, volume_ml: float, ivh_present: bool,
                        infratentorial: bool, age: int) -> str:
    """Calculate ICH Score for prognosis."""
    score = 0
    components = []

    # GCS component
    if gcs <= 4:
        score += 2
        components.append("GCS ≤4: 2 points")
    elif gcs <= 12:
        score += 1
        components.append("GCS 5-12: 1 point")
    else:
        components.append("GCS ≥13: 0 points")

    # Volume component
    if volume_ml >= 30:
        score += 1
        components.append("Volume ≥30 mL: 1 point")
    else:
        components.append("Volume <30 mL: 0 points")

    # IVH component
    if ivh_present:
        score += 1
        components.append("IVH present: 1 point")
    else:
        components.append("No IVH: 0 points")

    # Location component
    if infratentorial:
        score += 1
        components.append("Infratentorial: 1 point")
    else:
        components.append("Supratentorial: 0 points")

    # Age component
    if age >= 80:
        score += 1
        components.append("Age ≥80: 1 point")
    else:
        components.append("Age <80: 0 points")

    # Mortality predictions
    mortality_map = {
        0: "0%",
        1: "13%",
        2: "26%",
        3: "72%",
        4: "97%",
        5: "100%",
        6: "100%"
    }

    mortality = mortality_map.get(score, "Unknown")

    if score <= 1:
        risk = "Low Risk"
    elif score <= 3:
        risk = "Moderate Risk"
    else:
        risk = "High Risk"

    report = f"""
═══════════════════════════════════════════
ICH SCORE (PROGNOSIS)
═══════════════════════════════════════════
Total Score: {score}/6
Risk Category: {risk}
Predicted 30-day Mortality: {mortality}

Components:
"""
    for component in components:
        report += f"  • {component}\n"

    report += """
═══════════════════════════════════════════

Reference: Hemphill JC, et al. Stroke. 2001;32:891-897.
    """
    return report


def calculate_hunt_hess(grade: int) -> str:
    """Hunt & Hess Scale for SAH."""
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

    interpretation = interpretations.get(int(grade), "Invalid grade")
    severity = severities.get(int(grade), "Unknown")

    report = f"""
═══════════════════════════════════════════
HUNT & HESS SCALE
═══════════════════════════════════════════
Grade: {int(grade)}/5
Severity: {severity}

Interpretation:
{interpretation}
═══════════════════════════════════════════
    """
    return report


def calculate_fisher_grade(grade: int) -> str:
    """Fisher Grade for SAH."""
    interpretations = {
        1: "No blood detected. Minimal vasospasm risk.",
        2: "Diffuse thin SAH (<1mm). Low vasospasm risk (20%).",
        3: "Thick SAH (>1mm). High vasospasm risk (>70%).",
        4: "IVH or parenchymal extension. Moderate vasospasm risk."
    }

    interpretation = interpretations.get(int(grade), "Invalid grade")

    report = f"""
═══════════════════════════════════════════
FISHER GRADE (VASOSPASM RISK)
═══════════════════════════════════════════
Grade: {int(grade)}/4

Interpretation:
{interpretation}
═══════════════════════════════════════════
    """
    return report


# ========== Build Gradio Interface ==========

def build_interface():
    """Build the minimal clinical calculator interface."""

    with gr.Blocks(
        title="Neurosurgical Clinical Calculator",
        theme=gr.themes.Soft()
    ) as app:
        gr.Markdown("""
        # 🧠 Neurosurgical Clinical Calculator
        ## Quick Clinical Scoring and Measurements

        **Minimal version for testing - Full UI available when imports are resolved**

        ---
        """)

        # GCS Calculator
        with gr.Tab("📊 Glasgow Coma Scale"):
            gr.Markdown("""
            ### Glasgow Coma Scale (GCS) Calculator
            Assess level of consciousness after head injury.
            """)

            with gr.Row():
                with gr.Column():
                    gcs_eye = gr.Slider(
                        minimum=1, maximum=4, value=4, step=1,
                        label="Eye Opening",
                        info="4=Spontaneous, 3=To speech, 2=To pain, 1=None"
                    )
                    gcs_verbal = gr.Slider(
                        minimum=1, maximum=5, value=5, step=1,
                        label="Verbal Response",
                        info="5=Oriented, 4=Confused, 3=Words, 2=Sounds, 1=None"
                    )
                    gcs_motor = gr.Slider(
                        minimum=1, maximum=6, value=6, step=1,
                        label="Motor Response",
                        info="6=Obeys, 5=Localizes, 4=Withdraws, 3=Flexion, 2=Extension, 1=None"
                    )
                    gcs_calc_btn = gr.Button("Calculate GCS", variant="primary")

                with gr.Column():
                    gcs_output = gr.Textbox(
                        label="GCS Result",
                        lines=15,
                        interactive=False
                    )

            gcs_calc_btn.click(
                fn=calculate_gcs,
                inputs=[gcs_eye, gcs_verbal, gcs_motor],
                outputs=[gcs_output]
            )

        # ICH Volume Calculator
        with gr.Tab("📏 ICH Volume (ABC/2)"):
            gr.Markdown("""
            ### ICH Volume Calculator
            Calculate intracerebral hemorrhage volume using the ABC/2 method.
            """)

            with gr.Row():
                with gr.Column():
                    ich_length = gr.Number(value=40.0, label="Length (mm)", info="Largest diameter on largest slice")
                    ich_width = gr.Number(value=30.0, label="Width (mm)", info="Perpendicular to length")
                    ich_slices = gr.Number(value=6, precision=0, label="Number of Slices", info="Slices containing hemorrhage")
                    ich_thickness = gr.Number(value=5.0, label="Slice Thickness (mm)", info="CT slice thickness")
                    ich_calc_btn = gr.Button("Calculate Volume", variant="primary")

                with gr.Column():
                    ich_output = gr.Textbox(
                        label="Volume Result",
                        lines=15,
                        interactive=False
                    )

            ich_calc_btn.click(
                fn=calculate_ich_volume,
                inputs=[ich_length, ich_width, ich_slices, ich_thickness],
                outputs=[ich_output]
            )

        # ICH Score Calculator
        with gr.Tab("⚠️ ICH Score"):
            gr.Markdown("""
            ### ICH Score (Prognosis)
            Predict 30-day mortality for intracerebral hemorrhage.
            """)

            with gr.Row():
                with gr.Column():
                    score_gcs = gr.Slider(minimum=3, maximum=15, value=15, step=1, label="GCS Score")
                    score_volume = gr.Number(value=20.0, label="ICH Volume (mL)")
                    score_ivh = gr.Checkbox(label="Intraventricular Hemorrhage (IVH) Present", value=False)
                    score_infra = gr.Checkbox(label="Infratentorial Location", value=False)
                    score_age = gr.Number(value=60, precision=0, label="Patient Age (years)")
                    score_calc_btn = gr.Button("Calculate ICH Score", variant="primary")

                with gr.Column():
                    score_output = gr.Textbox(
                        label="ICH Score Result",
                        lines=18,
                        interactive=False
                    )

            score_calc_btn.click(
                fn=calculate_ich_score,
                inputs=[score_gcs, score_volume, score_ivh, score_infra, score_age],
                outputs=[score_output]
            )

        # Hunt & Hess Scale
        with gr.Tab("🩸 Hunt & Hess"):
            gr.Markdown("""
            ### Hunt & Hess Scale
            Grade subarachnoid hemorrhage severity.
            """)

            with gr.Row():
                with gr.Column():
                    hh_grade = gr.Slider(
                        minimum=1, maximum=5, value=1, step=1,
                        label="Hunt & Hess Grade",
                        info="1=Asymptomatic, 2=Headache/nuchal rigidity, 3=Drowsy, 4=Stuporous, 5=Coma"
                    )
                    hh_calc_btn = gr.Button("Calculate", variant="primary")

                with gr.Column():
                    hh_output = gr.Textbox(
                        label="Result",
                        lines=10,
                        interactive=False
                    )

            hh_calc_btn.click(
                fn=calculate_hunt_hess,
                inputs=[hh_grade],
                outputs=[hh_output]
            )

        # Fisher Grade
        with gr.Tab("🔬 Fisher Grade"):
            gr.Markdown("""
            ### Fisher Grade
            Assess vasospasm risk in SAH.
            """)

            with gr.Row():
                with gr.Column():
                    fisher_grade = gr.Slider(
                        minimum=1, maximum=4, value=1, step=1,
                        label="Fisher Grade",
                        info="1=No blood, 2=Thin SAH, 3=Thick SAH, 4=IVH/parenchymal"
                    )
                    fisher_calc_btn = gr.Button("Calculate", variant="primary")

                with gr.Column():
                    fisher_output = gr.Textbox(
                        label="Result",
                        lines=10,
                        interactive=False
                    )

            fisher_calc_btn.click(
                fn=calculate_fisher_grade,
                inputs=[fisher_grade],
                outputs=[fisher_output]
            )

        # About
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
            ## About This Calculator

            **Minimal Clinical Calculator v0.1.0**

            This is a simplified version of the full Neurosurgical Clinical Imaging Suite.
            It provides essential clinical scoring and measurement tools without complex dependencies.

            ### Available Calculators:
            - **Glasgow Coma Scale (GCS)**: Neurological assessment
            - **ICH Volume (ABC/2)**: Hemorrhage volume calculation
            - **ICH Score**: Prognosis predictor for ICH
            - **Hunt & Hess**: SAH severity grading
            - **Fisher Grade**: Vasospasm risk assessment

            ### Safety Notice:
            ⚠️ **For educational and research purposes only.**
            All clinical decisions must be made by qualified medical professionals.

            ### Full Version Features (Coming Soon):
            - DICOM/NIfTI image loading
            - AI-powered pathology detection
            - Advanced measurements
            - Automated report generation
            - Integration with DICOM-MCP and Clinico-Surgeon-Agent

            ---
            *Built with Gradio for SAM3 Platform*
            """)

    return app


def main():
    """Launch the minimal clinical calculator."""
    print("=" * 60)
    print("Neurosurgical Clinical Calculator")
    print("Minimal Version - Testing Gradio")
    print("=" * 60)

    app = build_interface()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()
