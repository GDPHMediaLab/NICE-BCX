"""
predict.py — Standalone CLI for ct-lung-tumor-mpr-predict.

All code and model weights live inside the skill directory:
    scripts/predict.py
    scripts/model.py
    scripts/inference.py
    scripts/service.py
    models/*.pt, *.json, *.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import SimpleITK as sitk

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SKILL_DIR = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _SCRIPT_DIR)

from feat_service import CTRadiomicsService
from service import MPRPredictor

PROTOCOL_VERSION = "ct-lung-skill-json-v1"


def _unwrap(data: dict) -> tuple[dict | None, dict | None]:
    pre = data.get("pre")
    post = data.get("post")
    if isinstance(pre, dict) or isinstance(post, dict):
        return pre, post
    return None, None


def _build_features(data: dict) -> dict:
    pre_feat, post_feat = _unwrap(data)
    if pre_feat is not None or post_feat is not None:
        features = {}
        if pre_feat is not None:
            features["Pre"] = pre_feat
        if post_feat is not None:
            features["Post"] = post_feat
        return features
    return data


def predict_single(
    predictor: MPRPredictor,
    mode: str,
    data: dict,
    availability: dict[str, str] | None = None,
) -> dict:
    result = predictor.predict_with_metadata(_build_features(data), mode=mode, availability=availability)
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode,
        "requested_mode": result["requested_mode"],
        "selected_model": result["selected_model"],
        "probability": round(result["probability"], 6) if result["probability"] is not None else None,
        "status": result["status"],
        "pre_available": result["pre_available"],
        "post_available": result["post_available"],
        "fusion_eligible": result["fusion_eligible"],
        "downgraded": result["downgraded"],
        "downgrade_reason": result["downgrade_reason"],
        "can_export_tumor_radiomics_score": result["can_export_tumor_radiomics_score"],
        "missing_inputs": result["missing_inputs"],
        "missing_input_labels": result.get("missing_input_labels", []),
        "next_questions": result["next_questions"],
        "message": result["message"],
        "result_level": result.get("result_level"),
        "result_level_label": result.get("result_level_label"),
        "usable_for_main_mpr": result.get("usable_for_main_mpr"),
        "has_paired_inputs": result.get("has_paired_inputs"),
        "can_be_more_complete": result.get("can_be_more_complete"),
    }
    payload["model"] = payload["selected_model"]
    return payload


def _error_payload(mode: str, message: str, missing_inputs: list[str] | None = None) -> dict:
    missing_inputs = missing_inputs or []
    labels = {
        "pre_radiomics": "pre-treatment tumor input",
        "post_radiomics": "post-treatment tumor input",
    }
    next_questions = []
    if "pre_radiomics" in missing_inputs:
        next_questions.append("Do you have pre-treatment tumor radiomics features or a pre-treatment CT+mask pair?")
    if "post_radiomics" in missing_inputs:
        next_questions.append("Do you have post-treatment tumor radiomics features or a post-treatment CT+mask pair?")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode,
        "requested_mode": mode,
        "selected_model": None,
        "probability": None,
        "status": "cannot_predict",
        "pre_available": False,
        "post_available": False,
        "fusion_eligible": False,
        "downgraded": False,
        "downgrade_reason": None,
        "can_export_tumor_radiomics_score": False,
        "missing_inputs": missing_inputs,
        "missing_input_labels": [labels.get(name, name) for name in missing_inputs],
        "next_questions": next_questions,
        "message": message,
        "result_level": None,
        "result_level_label": None,
        "usable_for_main_mpr": False,
        "has_paired_inputs": False,
        "can_be_more_complete": False,
        "model": None,
    }


def _validate_image_arg(path_value: str | None, role: str, kind: str) -> str | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"{role}-treatment {kind} file not found: {path}")
    return str(path)


def _extract_case_features(image_path: str, mask_path: str, extractor: CTRadiomicsService) -> dict:
    image = sitk.ReadImage(image_path)
    mask = sitk.ReadImage(mask_path)
    features = extractor.process(image, mask)
    if not features:
        raise ValueError(f"No tumor radiomics features could be extracted from image={image_path} mask={mask_path}.")
    return {key.removeprefix("Radiomics@"): value for key, value in features.items()}


def _load_image_pair_features(args: argparse.Namespace) -> tuple[dict | None, dict[str, str] | None]:
    pre_image = _validate_image_arg(args.pre_image, "pre", "image")
    pre_mask = _validate_image_arg(args.pre_mask, "pre", "mask")
    post_image = _validate_image_arg(args.post_image, "post", "image")
    post_mask = _validate_image_arg(args.post_mask, "post", "mask")

    if (pre_image is None) != (pre_mask is None):
        raise ValueError("Provide both --pre-image and --pre-mask together.")
    if (post_image is None) != (post_mask is None):
        raise ValueError("Provide both --post-image and --post-mask together.")

    if pre_image is None and post_image is None:
        return None, None

    availability = json.loads(args.availability) if args.availability else None
    extractor = CTRadiomicsService()
    data = {}
    if pre_image is not None and pre_mask is not None:
        data["pre"] = _extract_case_features(pre_image, pre_mask, extractor)
    if post_image is not None and post_mask is not None:
        data["post"] = _extract_case_features(post_image, post_mask, extractor)
    return data, availability


def predict_batch(
    predictor: MPRPredictor,
    mode: str,
    samples: list,
    availability: dict[str, str] | None = None,
) -> dict:
    results = [predict_single(predictor, mode, sample, availability=availability) for sample in samples]
    return {"mode": mode, "results": results}


def main():
    parser = argparse.ArgumentParser(description="ct-lung-tumor-mpr-predict CLI")
    parser.add_argument(
        "--mode", choices=["pre", "post", "fusion", "auto"],
        default="auto", help="Prediction mode (default: auto)",
    )
    parser.add_argument("--input", "-i", help="JSON feature input")
    parser.add_argument("--input-file", "-f", help="JSON feature input file")
    parser.add_argument("--batch", "-b", help="JSON array of inputs")
    parser.add_argument("--pre-image", help="Path to the pre-treatment CT image (.nii.gz)")
    parser.add_argument("--pre-mask", help="Path to the pre-treatment segmentation mask (.nii.gz)")
    parser.add_argument("--post-image", help="Path to the post-treatment CT image (.nii.gz)")
    parser.add_argument("--post-mask", help="Path to the post-treatment segmentation mask (.nii.gz)")
    parser.add_argument(
        "--availability",
        help='Optional JSON availability map, e.g. {"post": "unavailable"}',
    )
    parser.add_argument(
        "--model-dir", default=None,
        help="Models directory (default: <skill>/models)",
    )
    args = parser.parse_args()

    model_dir = args.model_dir or os.path.join(_SKILL_DIR, "models")
    predictor = MPRPredictor(model_dir)

    try:
        image_data, availability = _load_image_pair_features(args)
        if image_data is not None:
            result = predict_single(predictor, args.mode, image_data, availability=availability)
        else:
            availability = json.loads(args.availability) if args.availability else None
            if args.input_file:
                with open(args.input_file) as f:
                    data = json.load(f)
            elif args.input:
                data = json.loads(args.input)
            elif args.batch:
                data = json.loads(args.batch)
            elif not sys.stdin.isatty():
                data = json.load(sys.stdin)
            else:
                parser.print_help()
                sys.exit(1)

            if args.batch:
                result = predict_batch(predictor, args.mode, data, availability=availability)
            elif isinstance(data, list):
                result = predict_batch(predictor, args.mode, data, availability=availability)
            else:
                result = predict_single(predictor, args.mode, data, availability=availability)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        missing_inputs = []
        message = str(exc)
        if "pre-treatment" in message:
            missing_inputs.append("pre_radiomics")
        if "post-treatment" in message:
            missing_inputs.append("post_radiomics")
        result = _error_payload(args.mode, message, missing_inputs=missing_inputs)

    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
