"""
demo_pipeline.py — End-to-end demo for ct-lung-tumor-mpr-predict
=================================================================

Demonstrates the complete pipeline in a single runnable script.

Usage:
    cd <skill_dir>/scripts
    python3 demo_pipeline.py                  # full pipeline with test data
    python3 demo_pipeline.py --skip-extract   # skip feature extraction and use random inputs

Dependencies: torch, numpy, SimpleITK, radiomics (for feature extraction)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# ── Path setup ───────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent

sys.path.insert(0, str(SCRIPT_DIR))

from service import MPRPredictor  # noqa: E402


def separator(title: str = ""):
    print(f"\n{'=' * 60}")
    if title:
        print(f"  {title}")
        print(f"{'=' * 60}")
    print()


# ── Step 1: Feature Extraction ───────────────────────────────────────────────
def extract_features_from_nifti():
    """Extract radiomics features from CT NIfTI files using CTRadiomicsService."""
    separator("Step 1: Feature Extraction from CT NIfTI")

    import SimpleITK as sitk
    from feat_service import CTRadiomicsService

    data_dir = SKILL_DIR / "data"
    image_files = sorted(data_dir.glob("*IMG*.nii.gz"))
    mask_files = sorted(data_dir.glob("*MASK*.nii.gz"))

    if not image_files:
        print("No test NIfTI files found in data/, skipping extraction.")
        return {}

    svc = CTRadiomicsService()
    all_features = {}

    for img_path, msk_path in zip(image_files, mask_files):
        case_id = img_path.name.replace("_CT_EN_IMG.nii.gz", "")
        print(f"  Processing: {case_id}")
        print(f"    Image: {img_path.name}")
        print(f"    Mask:  {msk_path.name}")

        t0 = time.time()
        image = sitk.ReadImage(str(img_path))
        mask = sitk.ReadImage(str(msk_path))
        features = svc.process(image, mask)
        elapsed = time.time() - t0

        print(f"    Extracted {len(features)} features in {elapsed:.1f}s")

        # Strip "Radiomics@" prefix for prediction input
        bare = {k.replace("Radiomics@", ""): v for k, v in features.items()}
        all_features[case_id] = bare

    # Show a few sample feature values
    first_case = next(iter(all_features))
    sample = all_features[first_case]
    feat_names = list(sample.keys())
    print(f"\n  Sample features from {first_case}:")
    for name in feat_names[:5]:
        print(f"    {name}: {sample[name]:.6f}")
    print(f"    ... ({len(feat_names)} total)")

    return all_features


# ── Step 2: Prediction ──────────────────────────────────────────────────────
def predict_with_features(pre_features: dict, post_features: dict | None = None):
    """Run all prediction modes and print results."""
    separator("Step 2: Tumor MPR Prediction")

    model_dir = str(SKILL_DIR / "models")
    predictor = MPRPredictor(model_dir)
    print(f"  Loaded models: {predictor.available_models}")

    # --- 2a. Pre-treatment only ---
    print("\n  [Mode: pre] Pre-treatment radiomics only")
    prob_pre = predictor.predict_pre({"Radiomics": pre_features})
    print(f"    → Model: pre_rad_mlp")
    print(f"    → MPR probability: {prob_pre:.6f}")

    # --- 2b. Post-treatment only ---
    if post_features:
        print("\n  [Mode: post] Post-treatment radiomics only")
        prob_post = predictor.predict_post({"Radiomics": post_features})
        print(f"    → Model: post_rad_mlp")
        print(f"    → MPR probability: {prob_post:.6f}")

    # --- 2c. Fusion (pre + post) ---
    if post_features:
        print("\n  [Mode: fusion] Pre + Post early fusion")
        prob_fusion = predictor.predict_fusion({"Pre": pre_features, "Post": post_features})
        print(f"    → Model: pre_post_rad_early_fusion")
        print(f"    → MPR probability: {prob_fusion:.6f}")

    # --- 2d. Auto-detect ---
    print("\n  [Mode: auto] Auto-detect model from input keys")
    if post_features:
        auto_input = {"Pre": pre_features, "Post": post_features}
    else:
        auto_input = {"pre": pre_features}
    prob_auto, model_auto = predictor.predict(auto_input)
    print(f"    → Detected model: {model_auto}")
    print(f"    → MPR probability: {prob_auto:.6f}")

    # --- 2e. Batch prediction ---
    print("\n  [Batch] Predicting 3 samples at once")
    batch = [
        {"Radiomics": pre_features},
        {"Radiomics": pre_features},
        {"Radiomics": pre_features},
    ]
    probs = predictor.predict_batch_pre(batch)
    for i, p in enumerate(probs):
        print(f"    Sample {i + 1}: {p:.6f}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ct-lung-tumor-mpr-predict full pipeline demo")
    parser.add_argument(
        "--skip-extract", action="store_true",
        help="Skip feature extraction, use random features instead",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  ct-lung-tumor-mpr-predict — Full Pipeline Demo")
    print("=" * 60)

    if args.skip_extract:
        # Use random features for quick testing without radiomics/SimpleITK
        separator("Step 1: SKIPPED (using random features)")
        import numpy as np

        rng = np.random.RandomState(42)

        # Load feature names from model info to create a realistic demo
        import json

        info_path = SKILL_DIR / "models" / "pre_rad_mlp_info.json"
        with open(info_path) as f:
            info = json.load(f)
        # feature_names is {"Radiomics": ["Radiomics@original_...", ...]}
        full_names = list(info["feature_names"].values())[0]
        # Strip "Radiomics@" prefix for bare-name input
        feat_names = [n.split("@", 1)[1] for n in full_names]

        pre_features = {name: float(rng.randn()) for name in feat_names}
        post_features = {name: float(rng.randn()) for name in feat_names}

        print(f"  Generated {len(feat_names)} random features for pre & post")
        predict_with_features(pre_features, post_features)
    else:
        # Full pipeline: extract from NIfTI, then predict
        all_features = extract_features_from_nifti()

        if not all_features:
            print("\nNo features extracted. Use --skip-extract for random demo.")
            sys.exit(1)

        # Use first case as pre-treatment features
        cases = list(all_features.keys())
        pre_features = all_features[cases[0]]

        # If we have a second case, use it as simulated post-treatment
        post_features = all_features[cases[1]] if len(cases) > 1 else None

        predict_with_features(pre_features, post_features)

    separator("Done")
    print("  Pipeline completed successfully.")


if __name__ == "__main__":
    main()
