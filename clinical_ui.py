#!/usr/bin/env python3
"""
Neurosurgical Clinical Imaging Interface

A Gradio-based UI for neurosurgical image analysis integrating:
- DICOM/NIfTI/Standard image loading
- AI-powered pathology segmentation
- Clinical measurements
- Clinical scoring systems
- Report generation

Author: SAM3 Clinical Team
Version: 0.1.0
"""

import os
import gradio as gr
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Tuple, Dict

# Import clinical modules
from clinical.dicom_loader import MedicalImageLoader, load_medical_image
from clinical.segmentation_service import SegmentationService, PATHOLOGY_CONFIGS
from clinical.measurement_tools import ClinicalMeasurements, MeasurementResult
from clinical.clinical_scoring import ClinicalScoring, format_score_report


# Initialize services
segmentation_service = None  # Will be initialized with API key


def initialize_services(openrouter_key: str) -> str:
    """Initialize clinical services with API key."""
    global segmentation_service

    if not openrouter_key:
        return "❌ Please provide OpenRouter API key"

    try:
        os.environ["OPENROUTER_API_KEY"] = openrouter_key
        segmentation_service = SegmentationService(openrouter_key)
        return "✅ Services initialized successfully!"
    except Exception as e:
        return f"❌ Initialization failed: {str(e)}"


def load_and_display_image(file_path: str) -> Tuple[np.ndarray, str]:
    """
    Load medical image and extract metadata.

    Args:
        file_path: Path to medical image file

    Returns:
        Tuple of (image_array, metadata_string)
    """
    if not file_path:
        return None, "No file selected"

    try:
        loader = MedicalImageLoader()
        image, metadata = loader.load(file_path)

        # Format metadata for display
        meta_str = "=" * 60 + "\n"
        meta_str += "IMAGE METADATA\n"
        meta_str += "=" * 60 + "\n"
        for key, value in metadata.items():
            meta_str += f"{key}: {value}\n"
        meta_str += "=" * 60 + "\n"

        return image, meta_str

    except Exception as e:
        return None, f"❌ Error loading image: {str(e)}"


def run_pathology_detection(
    image_path: str,
    pathology_type: str
) -> Tuple[Optional[np.ndarray], str]:
    """
    Run pathology detection on uploaded image.

    Args:
        image_path: Path to image file
        pathology_type: Type of pathology to detect

    Returns:
        Tuple of (annotated_image, result_text)
    """
    if not image_path:
        return None, "❌ No image loaded"

    if segmentation_service is None:
        return None, "❌ Services not initialized. Please set API key first."

    try:
        # Get pathology configuration
        pathology_key = pathology_type.lower().replace(" ", "_")
        if pathology_key not in PATHOLOGY_CONFIGS:
            # Try partial match
            for key in PATHOLOGY_CONFIGS.keys():
                if pathology_key in key or key in pathology_key:
                    pathology_key = key
                    break

        # Run segmentation
        result = segmentation_service.segment_pathology(
            image_path=image_path,
            pathology_type=pathology_key
        )

        # Format result
        result_text = "=" * 60 + "\n"
        result_text += f"PATHOLOGY DETECTION: {result['config'].name}\n"
        result_text += "=" * 60 + "\n"
        result_text += f"Priority: {result['config'].clinical_priority}\n"
        result_text += f"Description: {result['config'].description}\n"
        result_text += f"Status: {result['status']}\n"

        if result['status'] == 'failed':
            result_text += f"\nError: {result.get('error', 'Unknown error')}\n"

        result_text += "=" * 60 + "\n"

        # For now, return original image (mask extraction pending)
        image, _ = load_medical_image(image_path)

        return image, result_text

    except Exception as e:
        return None, f"❌ Detection failed: {str(e)}"


def calculate_ich_volume_ui(
    length_mm: float,
    width_mm: float,
    slices: int,
    thickness_mm: float
) -> str:
    """Calculate ICH volume using ABC/2 method."""
    try:
        measurements = ClinicalMeasurements()
        height_mm = slices * thickness_mm

        result = measurements.calculate_hemorrhage_volume_abc2(
            length_mm=length_mm,
            width_mm=width_mm,
            height_mm=height_mm
        )

        return format_measurement_result(result)

    except Exception as e:
        return f"❌ Calculation failed: {str(e)}"


def calculate_gcs_ui(eye: int, verbal: int, motor: int) -> str:
    """Calculate Glasgow Coma Scale."""
    try:
        scoring = ClinicalScoring()
        result = scoring.calculate_gcs(eye, verbal, motor)
        return format_score_report(result)
    except Exception as e:
        return f"❌ Calculation failed: {str(e)}"


def calculate_ich_score_ui(
    gcs: int,
    volume_ml: float,
    ivh_present: bool,
    infratentorial: bool,
    age: int
) -> str:
    """Calculate ICH Score for prognosis."""
    try:
        scoring = ClinicalScoring()
        result = scoring.ich_score(
            gcs=gcs,
            volume_ml=volume_ml,
            ivh_present=ivh_present,
            infratentorial=infratentorial,
            age=age
        )
        return format_score_report(result)
    except Exception as e:
        return f"❌ Calculation failed: {str(e)}"


def format_measurement_result(result: MeasurementResult) -> str:
    """Format measurement result for display."""
    report = "=" * 60 + "\n"
    report += f"{result.name}\n"
    report += "=" * 60 + "\n"
    report += f"Value: {result.value} {result.unit}\n"
    report += f"Method: {result.method}\n"
    report += f"Confidence: {result.confidence}\n"
    if result.clinical_significance:
        report += f"\nClinical Significance:\n{result.clinical_significance}\n"
    report += "=" * 60 + "\n"
    return report


# Build Gradio Interface
def build_interface():
    """Build the Gradio clinical interface."""

    with gr.Blocks(
        title="Neurosurgical Clinical Imaging",
    ) as app:
        gr.Markdown("""
        # 🧠 Neurosurgical Clinical Imaging Suite
        ## AI-Powered Image Analysis for Neurosurgery

        **Features:**
        - 🏥 DICOM/NIfTI/Standard image loading
        - 🔬 AI-powered pathology detection
        - 📏 Clinical measurements (ICH volume, midline shift)
        - 📊 Clinical scoring (GCS, ICH Score, Hunt & Hess)
        - 📄 Automated report generation

        ---
        """)

        # API Key Setup
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🔐 Setup")
                api_key_input = gr.Textbox(
                    label="OpenRouter API Key",
                    placeholder="sk-or-v1-...",
                    type="password",
                    value=os.getenv("OPENROUTER_API_KEY", "")
                )
                init_button = gr.Button("Initialize Services", variant="primary")
                init_status = gr.Textbox(label="Status", interactive=False)

        init_button.click(
            fn=initialize_services,
            inputs=[api_key_input],
            outputs=[init_status]
        )

        gr.Markdown("---")

        # Image Loading and Pathology Detection
        with gr.Tab("📸 Image Analysis"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Upload Image")
                    image_input = gr.File(
                        label="Medical Image (DICOM, NIfTI, JPG, PNG)",
                        file_types=[".dcm", ".nii", ".nii.gz", ".jpg", ".jpeg", ".png"]
                    )
                    load_button = gr.Button("Load Image", variant="primary")

                    gr.Markdown("### Pathology Detection")
                    pathology_dropdown = gr.Dropdown(
                        label="Select Pathology",
                        choices=[
                            "Hemorrhage Detection",
                            "Intracerebral Hemorrhage",
                            "Subdural Hematoma",
                            "Epidural Hematoma",
                            "Brain Tumor",
                            "Glioma",
                            "Meningioma",
                            "Cerebral Edema",
                            "Ischemic Stroke",
                            "Hydrocephalus"
                        ],
                        value="Hemorrhage Detection"
                    )
                    detect_button = gr.Button("Run Detection", variant="primary")

                with gr.Column():
                    gr.Markdown("### Image Display")
                    image_display = gr.Image(label="Medical Image", type="numpy")
                    metadata_display = gr.Textbox(
                        label="Image Metadata",
                        lines=10,
                        interactive=False
                    )

            with gr.Row():
                detection_results = gr.Textbox(
                    label="Detection Results",
                    lines=15,
                    interactive=False
                )

            # Wire up callbacks
            load_button.click(
                fn=load_and_display_image,
                inputs=[image_input],
                outputs=[image_display, metadata_display]
            )

            detect_button.click(
                fn=run_pathology_detection,
                inputs=[image_input, pathology_dropdown],
                outputs=[image_display, detection_results]
            )

        # Clinical Measurements
        with gr.Tab("📏 Measurements"):
            gr.Markdown("### ICH Volume Calculator (ABC/2 Method)")

            with gr.Row():
                with gr.Column():
                    length_input = gr.Number(label="Length (mm)", value=40.0)
                    width_input = gr.Number(label="Width (mm)", value=30.0)
                    slices_input = gr.Number(label="Number of Slices", value=6, precision=0)
                    thickness_input = gr.Number(label="Slice Thickness (mm)", value=5.0)
                    calc_volume_button = gr.Button("Calculate Volume", variant="primary")

                with gr.Column():
                    volume_result = gr.Textbox(
                        label="Volume Calculation Result",
                        lines=15,
                        interactive=False
                    )

            calc_volume_button.click(
                fn=calculate_ich_volume_ui,
                inputs=[length_input, width_input, slices_input, thickness_input],
                outputs=[volume_result]
            )

        # Clinical Scoring
        with gr.Tab("📊 Clinical Scores"):
            # GCS Calculator
            gr.Markdown("### Glasgow Coma Scale (GCS)")
            with gr.Row():
                with gr.Column():
                    gcs_eye = gr.Slider(label="Eye Opening", minimum=1, maximum=4, value=4, step=1)
                    gcs_verbal = gr.Slider(label="Verbal Response", minimum=1, maximum=5, value=5, step=1)
                    gcs_motor = gr.Slider(label="Motor Response", minimum=1, maximum=6, value=6, step=1)
                    calc_gcs_button = gr.Button("Calculate GCS", variant="primary")

                with gr.Column():
                    gcs_result = gr.Textbox(
                        label="GCS Result",
                        lines=10,
                        interactive=False
                    )

            calc_gcs_button.click(
                fn=calculate_gcs_ui,
                inputs=[gcs_eye, gcs_verbal, gcs_motor],
                outputs=[gcs_result]
            )

            gr.Markdown("---")

            # ICH Score Calculator
            gr.Markdown("### ICH Score (Prognosis)")
            with gr.Row():
                with gr.Column():
                    ich_gcs = gr.Slider(label="GCS", minimum=3, maximum=15, value=15, step=1)
                    ich_volume = gr.Number(label="ICH Volume (mL)", value=20.0)
                    ich_ivh = gr.Checkbox(label="IVH Present", value=False)
                    ich_infra = gr.Checkbox(label="Infratentorial Location", value=False)
                    ich_age = gr.Number(label="Patient Age", value=60, precision=0)
                    calc_ich_score_button = gr.Button("Calculate ICH Score", variant="primary")

                with gr.Column():
                    ich_score_result = gr.Textbox(
                        label="ICH Score Result",
                        lines=15,
                        interactive=False
                    )

            calc_ich_score_button.click(
                fn=calculate_ich_score_ui,
                inputs=[ich_gcs, ich_volume, ich_ivh, ich_infra, ich_age],
                outputs=[ich_score_result]
            )

        # About Tab
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
            ## About This Tool

            **Neurosurgical Clinical Imaging Suite v0.1.0**

            This tool integrates AI-powered pathology detection with clinical measurement
            and scoring systems commonly used in neurosurgery.

            ### Features:
            - **Image Loading**: DICOM, NIfTI, and standard image formats
            - **Pathology Detection**: Hemorrhage, tumors, edema, stroke
            - **Measurements**: ICH volume (ABC/2), lesion dimensions
            - **Clinical Scores**: GCS, ICH Score, Hunt & Hess, Fisher Grade

            ### Integration:
            - SAM3 segmentation workflow
            - DICOM-MCP (future)
            - Clinico-Surgeon-Agent (future)

            ### Safety Notice:
            ⚠️ **This tool is for research and educational purposes.**
            All clinical decisions must be made by qualified medical professionals.
            AI results require clinical validation.

            ### Support:
            For issues or feature requests, contact your IT department.

            ---
            *Built with Gradio, OpenCV, PyDICOM, and the SAM3 platform*
            """)

    return app


def main():
    """Launch the clinical interface."""
    # Auto-initialize if API key is in environment
    if os.getenv("OPENROUTER_API_KEY"):
        initialize_services(os.getenv("OPENROUTER_API_KEY"))

    app = build_interface()

    # Launch with configuration
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True for remote access
        show_error=True,
        theme=gr.themes.Soft()
    )


if __name__ == "__main__":
    main()
