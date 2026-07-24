import argparse
import json
import os
import sys
from typing import Iterable

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
PROTOCOL_VERSION = "ct-lung-skill-json-v1"

PUBLIC_TUMOR_SCORE = "tumor_radiomics_score"
LEGACY_TUMOR_SCORE = "fusion_score"

FEAT_A = ["sex", "age", "smoking_status", "types", "TPS_1"]
FEAT_B = ["pre_SMVI_group", "pre_VAVI_group", "pre_SAVI_group"]
FEAT_C = ["deltSMVI", "deltVAVI", "deltSAVI"]
FEAT_D = [LEGACY_TUMOR_SCORE]

FEATURE_GROUPS = {
    "A": FEAT_A,
    "B": FEAT_B,
    "C": FEAT_C,
    "D": FEAT_D,
}

MODEL_SPECS = {
    "CM": ("A", FEAT_A),
    "BCM": ("A+B", FEAT_A + FEAT_B),
    "DCM": ("A+B+C", FEAT_A + FEAT_B + FEAT_C),
    "CSM": ("A+B+C+D", FEAT_A + FEAT_B + FEAT_C + FEAT_D),
}
AUTO_FALLBACK = ["CSM", "DCM", "BCM", "CM"]

_PUBLIC_TO_INTERNAL = {PUBLIC_TUMOR_SCORE: LEGACY_TUMOR_SCORE}
_INTERNAL_TO_PUBLIC = {value: key for key, value in _PUBLIC_TO_INTERNAL.items()}

FIELD_LABELS = {
    "sex": "sex",
    "age": "age",
    "smoking_status": "smoking status",
    "types": "histology",
    "TPS_1": "PD-L1 status",
    "pre_SMVI_group": "pre-treatment SMVI group",
    "pre_VAVI_group": "pre-treatment VAVI group",
    "pre_SAVI_group": "pre-treatment SAVI group",
    "deltSMVI": "SMVI change value",
    "deltVAVI": "VAVI change value",
    "deltSAVI": "SAVI change value",
    PUBLIC_TUMOR_SCORE: "tumor radiomics score",
}

CATEGORY_META = {
    "baseline_clinical": {
        "groups": ["A"],
        "label": "baseline clinical information",
    },
    "pre_treatment_body_composition": {
        "groups": ["B"],
        "label": "pre-treatment body-composition group information",
    },
    "treatment_related_changes": {
        "groups": ["C"],
        "label": "treatment-related change values",
    },
    "tumor_radiomics": {
        "groups": ["D"],
        "label": "tumor radiomics score",
    },
}
CATEGORY_ORDER = list(CATEGORY_META.keys())

SCOPE_LABELS = {
    "basic": "baseline information",
    "baseline_plus_body_composition": "baseline information plus pre-treatment body-composition information",
    "with_change_values": "baseline information plus body-composition and change information",
    "full": "the most complete currently available information",
}

DFS_CUTPOINT = 2.290612
DFS_BLOCKED_REASON = "DFS requires the most complete MPR prediction result."
DFS_COEFFICIENTS = {
    "sex1": -0.4224,
    "age": 0.0027,
    "smoking_status1": 0.1197,
    "types2": 0.415,
    "types3": 0.7077,
    "TPS_11": -0.3476,
    "pre_SMVI_group1": 1.4002,
    "pre_VAVI_group1": -0.296,
    "pre_SAVI_group1": -0.683,
    "deltSMVI": -0.0127,
    "deltVAVI": -0.0067,
    "deltSAVI": 0.006,
    "fusion_score": 0.7495,
    "Pred_prob": -4.2682,
}


class ModelService:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.model_dir = model_dir
        self.pipelines: dict[str, Pipeline] = {}

    def load(self):
        for alias in MODEL_SPECS:
            path = os.path.join(self.model_dir, f"{alias}.joblib")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model '{alias}' not found at {path}. Run training first.")
            self.pipelines[alias] = joblib.load(path)
        return self

    def predict_proba(self, alias: str, data: dict, unavailable_features: Iterable[str] | None = None) -> float:
        result = self.predict_with_metadata(alias, data, unavailable_features=unavailable_features)
        if result["status"] != "ok":
            raise ValueError(result["message"])
        return float(result["probability"])

    def predict_with_metadata(
        self,
        alias: str,
        data: dict,
        unavailable_features: Iterable[str] | None = None,
    ) -> dict:
        normalized_data = self._normalize_input(data)
        unavailable = self._normalize_feature_names(unavailable_features or [])
        provided_keys = set(normalized_data.keys())
        candidate_models = [self._inspect_model(model_alias, provided_keys, unavailable) for model_alias in AUTO_FALLBACK]

        if alias == "auto":
            result = self._predict_auto(normalized_data, candidate_models)
            return self._attach_helper_metadata(result)

        if alias not in MODEL_SPECS:
            raise ValueError(f"Unknown model '{alias}'. Use: {list(MODEL_SPECS)} + ['auto']")
        if alias not in self.pipelines:
            raise RuntimeError(f"Model '{alias}' not loaded. Call .load() first.")

        candidate = next(item for item in candidate_models if item["model"] == alias)
        if candidate["eligible_now"]:
            probability = self._predict_alias(alias, normalized_data)
            result = self._ok_result(
                requested_model=alias,
                selected_model=alias,
                probability=probability,
                candidate_models=candidate_models,
                downgraded=False,
                data=normalized_data,
            )
            return self._attach_helper_metadata(result)

        result = self._blocked_result(alias, candidate, candidate_models)
        return self._attach_helper_metadata(result)

    def _predict_auto(self, data: dict, candidate_models: list[dict]) -> dict:
        cm_candidate = next(item for item in candidate_models if item["model"] == "CM")
        if not cm_candidate["eligible_now"]:
            missing = cm_candidate["missing_unknown_features"] or cm_candidate["missing_unavailable_features"]
            result = {
                "status": "needs_more_input" if cm_candidate["missing_unknown_features"] else "cannot_predict",
                "requested_model": "auto",
                "selected_model": None,
                "selected_feature_groups": None,
                "probability": None,
                "downgraded": False,
                "downgraded_from": None,
                "downgrade_reason": None,
                "candidate_models": candidate_models,
                "next_required_fields": missing,
                "next_questions": self._build_follow_up_questions(cm_candidate["missing_unknown_features"]),
                "message": self._format_missing_message(
                    cm_candidate,
                    unavailable_only=not cm_candidate["missing_unknown_features"],
                ),
            }
            result.update(self._empty_dfs_result(None))
            return result

        selected_index = next(index for index, candidate in enumerate(candidate_models) if candidate["eligible_now"])
        selected_candidate = candidate_models[selected_index]
        higher_candidates = candidate_models[:selected_index]
        higher_unknown_fields = self._merge_feature_lists(candidate["missing_unknown_features"] for candidate in higher_candidates)
        higher_unavailable = [candidate for candidate in higher_candidates if candidate["missing_unavailable_features"]]

        probability = self._predict_alias(selected_candidate["model"], data)
        blocked_only_by_unavailable = bool(higher_candidates) and not higher_unknown_fields
        return self._ok_result(
            requested_model="auto",
            selected_model=selected_candidate["model"],
            probability=probability,
            candidate_models=candidate_models,
            downgraded=blocked_only_by_unavailable,
            data=data,
            downgraded_from=AUTO_FALLBACK[0] if blocked_only_by_unavailable else None,
            downgrade_reason=self._format_downgrade_reason(higher_unavailable) if blocked_only_by_unavailable else None,
        )

    def _predict_alias(self, alias: str, data: dict) -> float:
        _, feats = MODEL_SPECS[alias]
        X = pd.DataFrame([{f: data[f] for f in feats}])
        return float(self.pipelines[alias].predict_proba(X)[:, 1][0])

    def _inspect_model(self, alias: str, provided_keys: set[str], unavailable: set[str]) -> dict:
        feature_groups, feats = MODEL_SPECS[alias]
        provided = [feat for feat in feats if feat in provided_keys]
        missing = [feat for feat in feats if feat not in provided_keys]
        missing_unavailable = [feat for feat in missing if feat in unavailable]
        missing_unknown = [feat for feat in missing if feat not in unavailable]

        return {
            "model": alias,
            "feature_groups": feature_groups,
            "required_features": self._publicize_feature_names(feats),
            "provided_features": self._publicize_feature_names(provided),
            "missing_features": self._publicize_feature_names(missing),
            "missing_unknown_features": self._publicize_feature_names(missing_unknown),
            "missing_unavailable_features": self._publicize_feature_names(missing_unavailable),
            "eligible_now": not missing,
            "blocker_type": self._blocker_type(missing_unknown, missing_unavailable),
        }

    def _empty_dfs_result(self, blocked_reason: str | None) -> dict:
        return {
            "dfs_available": False,
            "dfs_risk_score": None,
            "dfs_risk_group": None,
            "dfs_cutpoint": DFS_CUTPOINT,
            "dfs_blocked_reason": blocked_reason,
        }

    def _build_dfs_covariates(self, data: dict, pred_prob: float) -> dict:
        return {
            "sex1": data["sex"],
            "age": data["age"],
            "smoking_status1": 1 if data["smoking_status"] in {2, 3} else 0,
            "types2": 1 if data["types"] == 2 else 0,
            "types3": 1 if data["types"] == 3 else 0,
            "TPS_11": data["TPS_1"],
            "pre_SMVI_group1": data["pre_SMVI_group"],
            "pre_VAVI_group1": data["pre_VAVI_group"],
            "pre_SAVI_group1": data["pre_SAVI_group"],
            "deltSMVI": data["deltSMVI"],
            "deltVAVI": data["deltVAVI"],
            "deltSAVI": data["deltSAVI"],
            "fusion_score": data[LEGACY_TUMOR_SCORE],
            "Pred_prob": pred_prob,
        }

    def _build_dfs_result(self, data: dict, pred_prob: float, selected_model: str | None) -> dict:
        if selected_model != "CSM":
            return self._empty_dfs_result(DFS_BLOCKED_REASON if selected_model else None)

        covariates = self._build_dfs_covariates(data, pred_prob)
        risk_score = sum(DFS_COEFFICIENTS[key] * covariates[key] for key in DFS_COEFFICIENTS)
        risk_group = "low" if risk_score < DFS_CUTPOINT else "high"
        return {
            "dfs_available": True,
            "dfs_risk_score": float(risk_score),
            "dfs_risk_group": risk_group,
            "dfs_cutpoint": DFS_CUTPOINT,
            "dfs_blocked_reason": None,
        }

    def _ok_result(
        self,
        requested_model: str,
        selected_model: str,
        probability: float,
        candidate_models: list[dict],
        downgraded: bool,
        data: dict,
        downgraded_from: str | None = None,
        downgrade_reason: str | None = None,
    ) -> dict:
        result = {
            "status": "ok",
            "requested_model": requested_model,
            "selected_model": selected_model,
            "selected_feature_groups": MODEL_SPECS[selected_model][0],
            "probability": probability,
            "downgraded": downgraded,
            "downgraded_from": downgraded_from,
            "downgrade_reason": downgrade_reason,
            "candidate_models": candidate_models,
            "next_required_fields": [],
            "next_questions": [],
            "message": None,
        }
        result.update(self._build_dfs_result(data, probability, selected_model))
        return result

    def _blocked_result(self, requested_model: str, candidate: dict, candidate_models: list[dict]) -> dict:
        status = "needs_more_input" if candidate["missing_unknown_features"] else "cannot_predict"
        next_fields = candidate["missing_unknown_features"] or candidate["missing_unavailable_features"]
        result = {
            "status": status,
            "requested_model": requested_model,
            "selected_model": None,
            "selected_feature_groups": None,
            "probability": None,
            "downgraded": False,
            "downgraded_from": None,
            "downgrade_reason": None,
            "candidate_models": candidate_models,
            "next_required_fields": next_fields,
            "next_questions": self._build_follow_up_questions(candidate["missing_unknown_features"]),
            "message": self._format_missing_message(candidate, unavailable_only=status == "cannot_predict"),
        }
        result.update(self._empty_dfs_result(None))
        return result

    def _format_downgrade_reason(self, blocked_candidates: list[dict]) -> str:
        labels = []
        for candidate in blocked_candidates:
            labels.extend(self._category_labels(candidate["missing_unavailable_features"]))
        labels = self._dedupe(labels)
        if not labels:
            return "Some information needed for a more complete prediction has been confirmed unavailable."
        return f"Some information needed for a more complete prediction has been confirmed unavailable: {self._join(labels)}."

    def _format_missing_message(self, candidate: dict, unavailable_only: bool = False) -> str:
        missing = candidate["missing_unavailable_features"] if unavailable_only else candidate["missing_unknown_features"]
        categories = self._category_keys(missing)
        if "baseline_clinical" in categories:
            baseline_labels = [self._label(feature) for feature in missing if feature in self._publicize_feature_names(FEAT_A)]
            joined = self._join(baseline_labels)
            if unavailable_only:
                return f"The estimate still cannot start because these baseline clinical items are unavailable: {joined}."
            return f"The estimate cannot start yet. At minimum, these baseline clinical items are still needed: {joined}."

        category_labels = self._category_labels(missing)
        if not category_labels:
            return "More information is still needed before the estimate can continue."
        joined = self._join(category_labels)
        if unavailable_only:
            return f"Some information needed for a more complete prediction is unavailable: {joined}."
        return f"More information could enable a more complete estimate: {joined}."

    def _build_follow_up_questions(self, features: list[str]) -> list[str]:
        if not features:
            return []

        categories = self._category_keys(features)
        questions = []
        if "baseline_clinical" in categories:
            missing_a = [self._label(feature) for feature in features if feature in self._publicize_feature_names(FEAT_A)]
            questions.append(f"Please provide these baseline clinical items: {self._join(missing_a)}.")
        if "pre_treatment_body_composition" in categories:
            questions.append("Do you have pre-treatment body-composition group information?")
        if "treatment_related_changes" in categories:
            questions.append("Do you have treatment-related body-composition change values?")
        if "tumor_radiomics" in categories:
            questions.append("Do you already have a tumor radiomics score, or can it be obtained from paired pre- and post-treatment tumor inputs?")
        return questions

    def _attach_helper_metadata(self, result: dict) -> dict:
        next_fields = result.get("next_required_fields", [])
        next_categories = self._category_keys(next_fields)
        scope = self._prediction_scope(result.get("selected_model"))
        result["next_required_field_labels"] = [self._label(field) for field in next_fields]
        result["next_required_categories"] = next_categories
        result["next_required_category_labels"] = [CATEGORY_META[key]["label"] for key in next_categories]
        result["used_information_categories"] = self._used_information_categories(result.get("selected_model"))
        result["used_information_category_labels"] = [CATEGORY_META[key]["label"] for key in result["used_information_categories"]]
        result["prediction_scope"] = scope
        result["prediction_scope_label"] = SCOPE_LABELS[scope] if scope else None
        result["can_start_prediction"] = result["status"] == "ok"
        result["can_be_more_complete"] = self._has_more_complete_path(result)
        result["more_complete_missing_fields"] = self._more_complete_missing_fields(result)
        result["more_complete_missing_field_labels"] = [self._label(field) for field in result["more_complete_missing_fields"]]
        result["more_complete_missing_categories"] = self._category_keys(result["more_complete_missing_fields"])
        result["more_complete_missing_category_labels"] = [CATEGORY_META[key]["label"] for key in result["more_complete_missing_categories"]]
        return result

    def _has_more_complete_path(self, result: dict) -> bool:
        selected_model = result.get("selected_model")
        if result["status"] != "ok" or not selected_model:
            return False
        return selected_model != AUTO_FALLBACK[0]

    def _more_complete_missing_fields(self, result: dict) -> list[str]:
        selected_model = result.get("selected_model")
        if result.get("status") != "ok" or not selected_model:
            return []
        selected_index = AUTO_FALLBACK.index(selected_model)
        higher_candidates = result.get("candidate_models", [])[:selected_index]
        return self._merge_feature_lists(candidate["missing_features"] for candidate in higher_candidates)

    def _merge_feature_lists(self, iterables: Iterable[Iterable[str]]) -> list[str]:
        merged = []
        for iterable in iterables:
            for item in iterable:
                if item not in merged:
                    merged.append(item)
        return merged

    def _prediction_scope(self, selected_model: str | None) -> str | None:
        if selected_model == "CM":
            return "basic"
        if selected_model == "BCM":
            return "baseline_plus_body_composition"
        if selected_model == "DCM":
            return "with_change_values"
        if selected_model == "CSM":
            return "full"
        return None

    def _used_information_categories(self, selected_model: str | None) -> list[str]:
        if selected_model == "CM":
            return ["baseline_clinical"]
        if selected_model == "BCM":
            return ["baseline_clinical", "pre_treatment_body_composition"]
        if selected_model == "DCM":
            return ["baseline_clinical", "pre_treatment_body_composition", "treatment_related_changes"]
        if selected_model == "CSM":
            return [
                "baseline_clinical",
                "pre_treatment_body_composition",
                "treatment_related_changes",
                "tumor_radiomics",
            ]
        return []

    def _normalize_input(self, data: dict) -> dict:
        normalized = dict(data)
        if PUBLIC_TUMOR_SCORE in normalized and LEGACY_TUMOR_SCORE not in normalized:
            normalized[LEGACY_TUMOR_SCORE] = normalized[PUBLIC_TUMOR_SCORE]
        return normalized

    def _normalize_feature_names(self, feature_names: Iterable[str]) -> set[str]:
        return {self._to_internal_name(name) for name in feature_names}

    def _publicize_feature_names(self, feature_names: Iterable[str]) -> list[str]:
        return [self._to_public_name(name) for name in feature_names]

    def _to_internal_name(self, name: str) -> str:
        return _PUBLIC_TO_INTERNAL.get(name, name)

    def _to_public_name(self, name: str) -> str:
        return _INTERNAL_TO_PUBLIC.get(name, name)

    def _category_keys(self, features: Iterable[str]) -> list[str]:
        groups = set(self._feature_groups_for_public_features(features))
        out = []
        for key in CATEGORY_ORDER:
            if groups & set(CATEGORY_META[key]["groups"]):
                out.append(key)
        return out

    def _category_labels(self, features: Iterable[str]) -> list[str]:
        return [CATEGORY_META[key]["label"] for key in self._category_keys(features)]

    def _feature_groups_for_public_features(self, features: Iterable[str]) -> list[str]:
        internal = {self._to_internal_name(name) for name in features}
        groups = []
        for group_name, group_features in FEATURE_GROUPS.items():
            if internal & set(group_features):
                groups.append(group_name)
        return groups

    @staticmethod
    def _blocker_type(missing_unknown: list[str], missing_unavailable: list[str]) -> str | None:
        if missing_unknown and missing_unavailable:
            return "mixed"
        if missing_unknown:
            return "unknown"
        if missing_unavailable:
            return "unavailable"
        return None

    def _label(self, field_name: str) -> str:
        return FIELD_LABELS.get(field_name, field_name)

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        seen = []
        for item in items:
            if item not in seen:
                seen.append(item)
        return seen

    def _join(self, items: list[str]) -> str:
        return ", ".join(self._dedupe(items))


def _load_cli_data(args: argparse.Namespace):
    if args.input_file:
        with open(args.input_file) as f:
            return json.load(f)
    if args.input:
        return json.loads(args.input)
    if not sys.stdin.isatty():
        return json.load(sys.stdin)
    raise SystemExit("Provide --input, --input-file, or JSON via stdin.")


def main():
    parser = argparse.ArgumentParser(description="ct-lung-mpr-predict CLI")
    parser.add_argument(
        "--model",
        "--alias",
        dest="model",
        choices=["auto", "CM", "BCM", "DCM", "CSM"],
        default="auto",
        help="Prediction model alias (default: auto)",
    )
    parser.add_argument("--input", "-i", help="JSON feature input")
    parser.add_argument("--input-file", "-f", help="JSON feature input file")
    parser.add_argument(
        "--unavailable-features",
        help='Optional JSON array, e.g. ["tumor_radiomics_score"]',
    )
    args = parser.parse_args()

    data = _load_cli_data(args)
    unavailable_features = json.loads(args.unavailable_features) if args.unavailable_features else None

    svc = ModelService().load()
    result = svc.predict_with_metadata(args.model, data, unavailable_features=unavailable_features)
    payload = {"protocol_version": PROTOCOL_VERSION, **result}
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
