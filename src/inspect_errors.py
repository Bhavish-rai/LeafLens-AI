
import subprocess
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "PlantVillage"
REPORTS_DIR = ROOT / "reports"

ERRORS_CSV = REPORTS_DIR / "misclassified_predictions.csv"
OUTPUT_DIR = REPORTS_DIR / "error_inspection"

GRADCAM_SCRIPT = ROOT / "src" / "gradcam.py"

MODEL_KEYS = {
    "MobileNetV2": "mobilenetv2",
    "EfficientNetB0": "efficientnetb0",
}

EXAMPLES_PER_MODEL = 3


def load_errors():
    if not ERRORS_CSV.exists():
        raise FileNotFoundError(
            f"Error report not found: {ERRORS_CSV}\n"
            "Run python src/analyze_errors.py first."
        )

    df = pd.read_csv(ERRORS_CSV)

    required = {
        "image_path",
        "actual_class",
        "predicted_class",
        "confidence",
        "model",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing)}\n"
            f"Available columns: {list(df.columns)}"
        )

    df["confidence"] = pd.to_numeric(
        df["confidence"], errors="coerce"
    )

    return df


def resolve_image_path(relative_path):
    # The CSV paths look like raw/color/Class_Name/image.JPG.
    path = (DATA_DIR / str(relative_path)).resolve()

    # Prevent paths outside the dataset directory.
    if not path.is_relative_to(DATA_DIR.resolve()):
        raise ValueError(f"Invalid dataset image path: {relative_path}")

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    return path


def run_gradcam(model_name, image_path):
    model_key = MODEL_KEYS[model_name]

    # Match the output naming convention used by the existing Grad-CAM script.
    expected_output = (
        REPORTS_DIR
        / f"gradcam_{model_key}_{image_path.stem}.png"
    )

    command = [
        sys.executable,
        str(GRADCAM_SCRIPT),
        "--model",
        model_key,
        "--image",
        str(image_path),
    ]

    print(f"Generating Grad-CAM: {model_name} | {image_path.name}")

    subprocess.run(
        command,
        cwd=str(ROOT),
        check=True,
    )

    if not expected_output.exists():
        raise FileNotFoundError(
            "Grad-CAM completed, but the expected output was not found:\n"
            f"{expected_output}\n"
            "Check the output filename in src/gradcam.py."
        )

    return expected_output


def create_contact_sheet(examples):
    if not examples:
        print("No valid examples available for the visual report.")
        return

    rows = len(examples)
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(12, 5 * rows),
        squeeze=False,
    )

    for index, item in enumerate(examples):
        original_ax = axes[index][0]
        gradcam_ax = axes[index][1]

        with Image.open(item["image_path"]) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")

        with Image.open(item["gradcam_path"]) as image:
            heatmap = ImageOps.exif_transpose(image).convert("RGB")

        original_ax.imshow(original)
        original_ax.set_title("Original Leaf Image", fontsize=11)
        original_ax.axis("off")

        gradcam_ax.imshow(heatmap)
        gradcam_ax.set_title("Grad-CAM Explanation", fontsize=11)
        gradcam_ax.axis("off")

        confidence = item["confidence"]
        confidence_text = (
            f"{confidence:.2%}"
            if pd.notna(confidence)
            else "Unavailable"
        )

        fig.text(
            0.5,
            1 - (index + 0.94) / rows,
            (
                f"{item['model']} | "
                f"Actual: {item['actual_class']} | "
                f"Predicted: {item['predicted_class']} | "
                f"Confidence: {confidence_text}"
            ),
            ha="center",
            va="center",
            fontsize=9,
            wrap=True,
        )

    fig.suptitle(
        "LeafLens AI - High-Confidence Misclassification Analysis",
        fontsize=15,
        y=1.0,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    output_file = OUTPUT_DIR / "misclassification_gradcam_report.png"
    fig.savefig(output_file, dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(f"\nVisual report saved: {output_file}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not GRADCAM_SCRIPT.exists():
        raise FileNotFoundError(
            f"Grad-CAM script not found: {GRADCAM_SCRIPT}"
        )

    df = load_errors()
    examples = []

    print("=" * 60)
    print("LEAFLENS AI - VISUAL ERROR INSPECTION")
    print("=" * 60)

    for model_name, model_key in MODEL_KEYS.items():
        model_errors = df[df["model"] == model_name].copy()

        if model_errors.empty:
            print(f"\nNo errors found for {model_name}.")
            continue

        # Prioritize wrong predictions made with high confidence.
        model_errors = model_errors.sort_values(
            "confidence",
            ascending=False,
            na_position="last",
        ).head(EXAMPLES_PER_MODEL)

        print(f"\n{model_name}: inspecting {len(model_errors)} errors")

        for _, row in model_errors.iterrows():
            try:
                image_path = resolve_image_path(row["image_path"])
                gradcam_path = run_gradcam(model_name, image_path)

                examples.append({
                    "model": model_name,
                    "image_path": image_path,
                    "gradcam_path": gradcam_path,
                    "actual_class": row["actual_class"],
                    "predicted_class": row["predicted_class"],
                    "confidence": row["confidence"],
                })

            except (FileNotFoundError, subprocess.CalledProcessError,
                    ValueError) as exc:
                print(f"Skipped {row['image_path']}: {exc}")

    if examples:
        create_contact_sheet(examples)
    else:
        print(
            "\nNo visual examples were generated. "
            "Check the error messages above."
        )

    print("\nInspection completed.")
    print(f"Individual Grad-CAM images: {REPORTS_DIR}")
    print(f"Combined report: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
