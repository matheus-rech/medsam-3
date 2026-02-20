#!/usr/bin/env python3
"""
Roboflow Workflow Runner - Playground Segmentation Preview

This script runs the 'playground-seg-preview-pcs' workflow on your images.
It uses the Roboflow inference SDK to process images with segmentation models.
"""

import os
import sys
from pathlib import Path
from inference_sdk import InferenceHTTPClient

def run_segmentation_workflow(
    image_path: str,
    classes: list[str] = None,
    openrouter_api_key: str = None
):
    """
    Run the playground segmentation preview workflow on an image.

    Args:
        image_path: Path to the image file to process
        classes: List of class names to segment (default: ["class1", "class2", "class3"])
        openrouter_api_key: OpenRouter API key (or set OPENROUTER_API_KEY env var)

    Returns:
        Workflow results dictionary
    """

    # Validate image path
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Default classes if not provided
    if classes is None:
        classes = ["class1", "class2", "class3"]

    # Get API keys from environment
    roboflow_key = os.getenv("ROBOFLOW_API_KEY", "")
    openrouter_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")

    if not roboflow_key:
        raise ValueError(
            "Roboflow API key required. Set ROBOFLOW_API_KEY environment variable."
        )

    if not openrouter_key:
        raise ValueError(
            "OpenRouter API key required. Set OPENROUTER_API_KEY environment variable "
            "or pass openrouter_api_key parameter."
        )

    print("=" * 60)
    print("Roboflow Workflow Runner")
    print("=" * 60)
    print(f"Image: {image_path}")
    print(f"Classes: {classes}")
    print(f"Workspace: mmr-kuayv")
    print(f"Workflow: playground-seg-preview-pcs")
    print("=" * 60)

    # Initialize client
    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=roboflow_key
    )

    # Run workflow
    print("\n🚀 Running workflow...")
    result = client.run_workflow(
        workspace_name="mmr-kuayv",
        workflow_id="playground-seg-preview-pcs",
        images={
            "image": image_path
        },
        parameters={
            "classes": classes,
            "model_api_key": openrouter_key
        },
        use_cache=True  # Cache workflow definition for 15 minutes
    )

    print("✅ Workflow completed successfully!\n")
    return result


def main():
    """Main entry point for command-line usage."""

    # Example usage
    if len(sys.argv) < 2:
        print("Usage: python run_workflow.py <image_path> [class1,class2,...]")
        print("\nExample:")
        print("  python run_workflow.py image.jpg")
        print("  python run_workflow.py image.jpg person,car,dog")
        print("\nEnvironment variables:")
        print("  OPENROUTER_API_KEY - Your OpenRouter API key (required)")
        sys.exit(1)

    # Parse arguments
    image_path = sys.argv[1]
    classes = None

    if len(sys.argv) >= 3:
        classes = sys.argv[2].split(',')

    # Run workflow
    try:
        result = run_segmentation_workflow(image_path, classes)

        # Pretty print results
        print("Results:")
        print("-" * 60)
        import json
        print(json.dumps(result, indent=2))

    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
