"""
service.py — Programmatic API for radiomics MPR prediction.

Usage:
    from service import MPRPredictor

    predictor = MPRPredictor("models")
    prob = predictor.predict_pre({"Radiomics": pre_array})
    prob, model_name = predictor.predict({"Pre": pre, "Post": post})
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Tuple

import numpy as np

from inference import InferenceService

PRE_KEYS = {"Pre", "pre", "Pre@Radiomics", "pre_radiomics", "Radiomics"}
POST_KEYS = {"Post", "post", "Post@Radiomics", "post_radiomics"}
FUSION_MODEL = "pre_post_rad_early_fusion"
PRE_MODEL = "pre_rad_mlp"
POST_MODEL = "post_rad_mlp"

INPUT_LABELS = {
    "pre_radiomics": "pre-treatment tumor input",
    "post_radiomics": "post-treatment tumor input",
}

RESULT_LEVEL_LABELS = {
    "pre_only": "single-timepoint pre-treatment tumor result",
    "post_only": "single-timepoint post-treatment tumor result",
    "paired": "paired pre/post tumor radiomics result",
}


class MPRPredictor:
    def __init__(self, model_dir: str | None = None):
        if model_dir is None:
            skill_dir = os.path.dirname(os.path.dirname(__file__))
            model_dir = os.path.join(skill_dir, "models")
        self.model_dir = model_dir
        self._service = InferenceService(model_dir)

    def predict_pre(self, features: Dict[str, np.ndarray | list | dict]) -> float:
        return self._service.predict_pre(_to_arrays(features))

    def predict_post(self, features: Dict[str, np.ndarray | list | dict]) -> float:
        return self._service.predict_post(_to_arrays(features))

    def predict_fusion(self, features: Dict[str, np.ndarray | list | dict]) -> float:
        return self._service.predict_fusion(_to_arrays(features))

    def predict_batch_pre(self, samples: List[Dict[str, np.ndarray | list | dict]]) -> List[float]:
        return self._service.predict_batch_pre([_to_arrays(s) for s in samples])

    def predict_batch_post(self, samples: List[Dict[str, np.ndarray | list | dict]]) -> List[float]:
        return self._service.predict_batch_post([_to_arrays(s) for s in samples])

    def predict_batch_fusion(self, samples: List[Dict[str, np.ndarray | list | dict]]) -> List[float]:
        return self._service.predict_batch_fusion([_to_arrays(s) for s in samples])

    def predict(self, features: Dict[str, np.ndarray | list | dict]) -> Tuple[float, str]:
        result = self.predict_with_metadata(features, mode="auto")
        if result["status"] != "ok":
            raise ValueError(result["message"])
        return float(result["probability"]), str(result["selected_model"])

    def predict_with_metadata(
        self,
        features: Dict[str, np.ndarray | list | dict],
        mode: str = "auto",
        availability: Dict[str, str] | None = None,
    ) -> dict:
        arrs = _to_arrays(features)
        availability = availability or {}
        normalized_availability = {key.lower(): value for key, value in availability.items()}
        has_nested_modalities = self._has_nested_modalities(arrs)

        pre_presence = self._presence_state(arrs, normalized_availability, role="pre", has_nested_modalities=has_nested_modalities)
        post_presence = self._presence_state(arrs, normalized_availability, role="post", has_nested_modalities=has_nested_modalities)
        fusion_available = FUSION_MODEL in self.available_models
        pre_model_available = PRE_MODEL in self.available_models
        post_model_available = POST_MODEL in self.available_models

        if mode == "pre":
            result = self._predict_explicit_single(
                requested_mode="pre",
                selected_model=PRE_MODEL,
                present=pre_presence,
                model_available=pre_model_available,
                predict=lambda: self.predict_pre(self._extract_single_input(arrs, role="pre")),
                missing_hint="Provide pre-treatment tumor input.",
            )
            return self._attach_helper_metadata(result)

        if mode == "post":
            result = self._predict_explicit_single(
                requested_mode="post",
                selected_model=POST_MODEL,
                present=post_presence,
                model_available=post_model_available,
                predict=lambda: self.predict_post(self._extract_single_input(arrs, role="post")),
                missing_hint="Provide post-treatment tumor input.",
            )
            return self._attach_helper_metadata(result)

        if mode == "fusion":
            result = self._predict_fusion(arrs, pre_presence, post_presence, fusion_available)
            return self._attach_helper_metadata(result)

        if mode != "auto":
            raise ValueError(f"Unknown mode: {mode}")

        result = self._predict_auto(arrs, pre_presence, post_presence, fusion_available, pre_model_available, post_model_available)
        return self._attach_helper_metadata(result)

    @property
    def available_models(self) -> List[str]:
        return self._service.available_models

    def _predict_auto(
        self,
        arrs: Dict[str, np.ndarray | dict],
        pre_presence: dict,
        post_presence: dict,
        fusion_available: bool,
        pre_model_available: bool,
        post_model_available: bool,
    ) -> dict:
        if pre_presence["state"] == "present" and post_presence["state"] == "present":
            if not fusion_available:
                return self._cannot_predict(
                    requested_mode="auto",
                    pre_presence=pre_presence,
                    post_presence=post_presence,
                    message="Paired inputs are present, but the paired model is not available.",
                    missing_inputs=[],
                    downgrade_reason="The paired model files are not available.",
                    fusion_eligible=True,
                )
            prob = self.predict_fusion({"Pre": pre_presence["value"], "Post": post_presence["value"]})
            return self._ok_result(
                requested_mode="auto",
                selected_model=FUSION_MODEL,
                probability=prob,
                pre_presence=pre_presence,
                post_presence=post_presence,
                fusion_eligible=True,
                downgraded=False,
            )

        missing_unknown = self._missing_unknown_inputs(pre_presence, post_presence)
        if missing_unknown:
            return {
                "status": "needs_more_input",
                "requested_mode": "auto",
                "selected_model": None,
                "probability": None,
                "pre_available": pre_presence["state"] == "present",
                "post_available": post_presence["state"] == "present",
                "fusion_eligible": False,
                "downgraded": False,
                "downgrade_reason": None,
                "can_export_tumor_radiomics_score": False,
                "missing_inputs": missing_unknown,
                "next_questions": self._next_questions(missing_unknown),
                "message": f"Please confirm whether these tumor inputs are available: {', '.join(missing_unknown)}.",
            }

        if pre_presence["state"] == "present" and post_presence["state"] == "unavailable":
            if not pre_model_available:
                return self._cannot_predict(
                    requested_mode="auto",
                    pre_presence=pre_presence,
                    post_presence=post_presence,
                    message="Only pre-treatment tumor input is available, but the corresponding single-timepoint model is not available.",
                    missing_inputs=[],
                    downgrade_reason="The pre-only model files are not available.",
                    fusion_eligible=False,
                )
            prob = self.predict_pre({"Radiomics": pre_presence["value"]})
            return self._ok_result(
                requested_mode="auto",
                selected_model=PRE_MODEL,
                probability=prob,
                pre_presence=pre_presence,
                post_presence=post_presence,
                fusion_eligible=False,
                downgraded=True,
                downgrade_reason="The post-treatment tumor input was confirmed unavailable, so only the pre-treatment single-timepoint path could be used.",
            )

        if post_presence["state"] == "present" and pre_presence["state"] == "unavailable":
            if not post_model_available:
                return self._cannot_predict(
                    requested_mode="auto",
                    pre_presence=pre_presence,
                    post_presence=post_presence,
                    message="Only post-treatment tumor input is available, but the corresponding single-timepoint model is not available.",
                    missing_inputs=[],
                    downgrade_reason="The post-only model files are not available.",
                    fusion_eligible=False,
                )
            prob = self.predict_post({"Radiomics": post_presence["value"]})
            return self._ok_result(
                requested_mode="auto",
                selected_model=POST_MODEL,
                probability=prob,
                pre_presence=pre_presence,
                post_presence=post_presence,
                fusion_eligible=False,
                downgraded=True,
                downgrade_reason="The pre-treatment tumor input was confirmed unavailable, so only the post-treatment single-timepoint path could be used.",
            )

        return self._cannot_predict(
            requested_mode="auto",
            pre_presence=pre_presence,
            post_presence=post_presence,
            message="No usable tumor input is currently available for prediction.",
            missing_inputs=["pre_radiomics", "post_radiomics"],
            downgrade_reason=None,
            fusion_eligible=False,
        )

    def _predict_fusion(self, arrs: Dict[str, np.ndarray | dict], pre_presence: dict, post_presence: dict, fusion_available: bool) -> dict:
        missing_unknown = self._missing_unknown_inputs(pre_presence, post_presence)
        if missing_unknown:
            return {
                "status": "needs_more_input",
                "requested_mode": "fusion",
                "selected_model": None,
                "probability": None,
                "pre_available": pre_presence["state"] == "present",
                "post_available": post_presence["state"] == "present",
                "fusion_eligible": False,
                "downgraded": False,
                "downgrade_reason": None,
                "can_export_tumor_radiomics_score": False,
                "missing_inputs": missing_unknown,
                "next_questions": self._next_questions(missing_unknown),
                "message": "Paired prediction requires both pre-treatment and post-treatment tumor inputs.",
            }

        missing_confirmed = self._missing_unavailable_inputs(pre_presence, post_presence)
        if missing_confirmed:
            return self._cannot_predict(
                requested_mode="fusion",
                pre_presence=pre_presence,
                post_presence=post_presence,
                message="Paired prediction requires both pre-treatment and post-treatment tumor inputs.",
                missing_inputs=missing_confirmed,
                downgrade_reason="Paired prediction cannot run because one side has been confirmed unavailable.",
                fusion_eligible=False,
            )

        if not fusion_available:
            return self._cannot_predict(
                requested_mode="fusion",
                pre_presence=pre_presence,
                post_presence=post_presence,
                message="The paired tumor model is not available.",
                missing_inputs=[],
                downgrade_reason="The paired model files are not available.",
                fusion_eligible=True,
            )

        prob = self.predict_fusion({"Pre": pre_presence["value"], "Post": post_presence["value"]})
        return self._ok_result(
            requested_mode="fusion",
            selected_model=FUSION_MODEL,
            probability=prob,
            pre_presence=pre_presence,
            post_presence=post_presence,
            fusion_eligible=True,
            downgraded=False,
        )

    def _predict_explicit_single(
        self,
        requested_mode: str,
        selected_model: str,
        present: dict,
        model_available: bool,
        predict,
        missing_hint: str,
    ) -> dict:
        if present["state"] == "unknown":
            return {
                "status": "needs_more_input",
                "requested_mode": requested_mode,
                "selected_model": None,
                "probability": None,
                "pre_available": requested_mode == "pre" and present["state"] == "present",
                "post_available": requested_mode == "post" and present["state"] == "present",
                "fusion_eligible": False,
                "downgraded": False,
                "downgrade_reason": None,
                "can_export_tumor_radiomics_score": False,
                "missing_inputs": [f"{requested_mode}_radiomics"],
                "next_questions": [missing_hint],
                "message": missing_hint,
            }

        if present["state"] != "present":
            return self._cannot_predict(
                requested_mode=requested_mode,
                pre_presence=present if requested_mode == "pre" else self._absent_presence("pre"),
                post_presence=present if requested_mode == "post" else self._absent_presence("post"),
                message=missing_hint,
                missing_inputs=[f"{requested_mode}_radiomics"],
                downgrade_reason=None,
                fusion_eligible=False,
            )

        if not model_available:
            return self._cannot_predict(
                requested_mode=requested_mode,
                pre_presence=present if requested_mode == "pre" else self._absent_presence("pre"),
                post_presence=present if requested_mode == "post" else self._absent_presence("post"),
                message=f"The {requested_mode} single-timepoint model is not available.",
                missing_inputs=[],
                downgrade_reason=f"The {selected_model} model files are not available.",
                fusion_eligible=False,
            )

        prob = predict()
        return self._ok_result(
            requested_mode=requested_mode,
            selected_model=selected_model,
            probability=prob,
            pre_presence=present if requested_mode == "pre" else self._absent_presence("pre"),
            post_presence=present if requested_mode == "post" else self._absent_presence("post"),
            fusion_eligible=False,
            downgraded=False,
        )

    def _ok_result(
        self,
        requested_mode: str,
        selected_model: str,
        probability: float,
        pre_presence: dict,
        post_presence: dict,
        fusion_eligible: bool,
        downgraded: bool,
        downgrade_reason: str | None = None,
    ) -> dict:
        return {
            "status": "ok",
            "requested_mode": requested_mode,
            "selected_model": selected_model,
            "probability": float(probability),
            "pre_available": pre_presence["state"] == "present",
            "post_available": post_presence["state"] == "present",
            "fusion_eligible": fusion_eligible,
            "downgraded": downgraded,
            "downgrade_reason": downgrade_reason,
            "can_export_tumor_radiomics_score": selected_model == FUSION_MODEL,
            "missing_inputs": [],
            "next_questions": [],
            "message": None,
        }

    def _cannot_predict(
        self,
        requested_mode: str,
        pre_presence: dict,
        post_presence: dict,
        message: str,
        missing_inputs: list[str],
        downgrade_reason: str | None,
        fusion_eligible: bool,
    ) -> dict:
        return {
            "status": "cannot_predict",
            "requested_mode": requested_mode,
            "selected_model": None,
            "probability": None,
            "pre_available": pre_presence["state"] == "present",
            "post_available": post_presence["state"] == "present",
            "fusion_eligible": fusion_eligible,
            "downgraded": False,
            "downgrade_reason": downgrade_reason,
            "can_export_tumor_radiomics_score": False,
            "missing_inputs": missing_inputs,
            "next_questions": [],
            "message": message,
        }

    def _presence_state(
        self,
        arrs: Dict[str, np.ndarray | dict],
        availability: Dict[str, str],
        role: str,
        has_nested_modalities: bool,
    ) -> dict:
        aliases = PRE_KEYS if role == "pre" else POST_KEYS
        matched_key = next((key for key in arrs.keys() if key in aliases), None)
        if matched_key is not None:
            return {"role": role, "state": "present", "key": matched_key, "value": arrs[matched_key]}

        if not has_nested_modalities and role == "pre" and arrs:
            return {"role": role, "state": "present", "key": None, "value": arrs}

        availability_value = availability.get(role)
        if availability_value == "unavailable":
            return {"role": role, "state": "unavailable", "key": None, "value": None}
        return {"role": role, "state": "unknown", "key": None, "value": None}

    @staticmethod
    def _extract_single_input(arrs: Dict[str, np.ndarray | dict], role: str) -> Dict[str, np.ndarray | dict]:
        aliases = PRE_KEYS if role == "pre" else POST_KEYS
        matched_key = next((key for key in arrs.keys() if key in aliases), None)
        if matched_key is None:
            return {"Radiomics": arrs}
        return {"Radiomics": arrs[matched_key]}

    @staticmethod
    def _has_nested_modalities(arrs: Dict[str, np.ndarray | dict]) -> bool:
        modality_keys = PRE_KEYS | POST_KEYS
        return any(key in modality_keys for key in arrs.keys())

    @staticmethod
    def _missing_unknown_inputs(pre_presence: dict, post_presence: dict) -> list[str]:
        missing = []
        if pre_presence["state"] == "unknown":
            missing.append("pre_radiomics")
        if post_presence["state"] == "unknown":
            missing.append("post_radiomics")
        return missing

    @staticmethod
    def _missing_unavailable_inputs(pre_presence: dict, post_presence: dict) -> list[str]:
        missing = []
        if pre_presence["state"] == "unavailable":
            missing.append("pre_radiomics")
        if post_presence["state"] == "unavailable":
            missing.append("post_radiomics")
        return missing

    @staticmethod
    def _next_questions(missing_inputs: Iterable[str]) -> list[str]:
        prompts = []
        if "pre_radiomics" in missing_inputs:
            prompts.append("Do you have pre-treatment tumor radiomics features or a pre-treatment CT+mask pair?")
        if "post_radiomics" in missing_inputs:
            prompts.append("Do you have post-treatment tumor radiomics features or a post-treatment CT+mask pair?")
        return prompts

    @staticmethod
    def _absent_presence(role: str) -> dict:
        return {"role": role, "state": "unavailable", "key": None, "value": None}

    def _attach_helper_metadata(self, result: dict) -> dict:
        result_level = self._result_level(result)
        result["missing_input_labels"] = [INPUT_LABELS.get(name, name) for name in result.get("missing_inputs", [])]
        result["result_level"] = result_level
        result["result_level_label"] = RESULT_LEVEL_LABELS.get(result_level)
        result["usable_for_main_mpr"] = bool(result.get("can_export_tumor_radiomics_score"))
        result["has_paired_inputs"] = bool(result.get("pre_available") and result.get("post_available"))
        result["can_be_more_complete"] = self._can_be_more_complete(result)
        return result

    def _result_level(self, result: dict) -> str | None:
        selected_model = result.get("selected_model")
        if selected_model == FUSION_MODEL:
            return "paired"
        if selected_model == PRE_MODEL:
            return "pre_only"
        if selected_model == POST_MODEL:
            return "post_only"
        return None

    def _can_be_more_complete(self, result: dict) -> bool:
        return result.get("status") == "ok" and not result.get("can_export_tumor_radiomics_score", False)


def _to_arrays(data: dict) -> Dict[str, np.ndarray | dict]:
    out: Dict[str, np.ndarray | dict] = {}
    for k, v in data.items():
        if isinstance(v, dict):
            out[k] = v
        elif isinstance(v, np.ndarray):
            out[k] = v.astype(np.float32)
        else:
            out[k] = np.array(v, dtype=np.float32)
    return out


if __name__ == "__main__":
    rng = np.random.RandomState(42)
    predictor = MPRPredictor()
    print(f"Models: {predictor.available_models}")

    pre = rng.randn(100).astype(np.float32)
    post = rng.randn(100).astype(np.float32)

    print(predictor.predict_with_metadata({"Pre": pre, "Post": post}, mode="auto"))
    print(predictor.predict_with_metadata({"Pre": pre}, mode="auto"))
    print(predictor.predict_with_metadata({"Pre": pre}, mode="auto", availability={"post": "unavailable"}))
