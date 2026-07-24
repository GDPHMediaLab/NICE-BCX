from __future__ import annotations

import argparse
import json
import sys
from typing import Iterable

PROTOCOL_VERSION = "ct-body-composition-type-json-v1"
METRICS = ["SMVI", "VAVI", "SAVI"]

FIELD_ALIASES = {
    "pre_VFVI": "pre_VAVI",
    "post_VFVI": "post_VAVI",
    "deltVFVI": "deltVAVI",
    "pre_VFVI_group": "pre_VAVI_group",
}

FIELD_LABELS = {
    "sex": "性别",
    "pre_SMVI": "治疗前 SMVI 基线值",
    "post_SMVI": "治疗后 SMVI 值",
    "deltSMVI": "SMVI 变化率",
    "pre_SMVI_group": "治疗前 SMVI 分组",
    "pre_VAVI": "治疗前 VAVI 基线值",
    "post_VAVI": "治疗后 VAVI 值",
    "deltVAVI": "VAVI 变化率",
    "pre_VAVI_group": "治疗前 VAVI 分组",
    "pre_SAVI": "治疗前 SAVI 基线值",
    "post_SAVI": "治疗后 SAVI 值",
    "deltSAVI": "SAVI 变化率",
    "pre_SAVI_group": "治疗前 SAVI 分组",
}

METRIC_META = {
    "SMVI": {
        "group_field": "pre_SMVI_group",
        "pre_field": "pre_SMVI",
        "post_field": "post_SMVI",
        "delta_field": "deltSMVI",
        "display_name": "SMVI",
    },
    "VAVI": {
        "group_field": "pre_VAVI_group",
        "pre_field": "pre_VAVI",
        "post_field": "post_VAVI",
        "delta_field": "deltVAVI",
        "display_name": "VAVI",
    },
    "SAVI": {
        "group_field": "pre_SAVI_group",
        "pre_field": "pre_SAVI",
        "post_field": "post_SAVI",
        "delta_field": "deltSAVI",
        "display_name": "SAVI",
    },
}

BASELINE_CUTOFFS = {
    "SMVI": {"male": 1249.0, "female": 967.0},
    "VAVI": {"male": 301.0, "female": 301.0},
    "SAVI": {"male": 982.0, "female": 1369.0},
}

CHANGE_RATE_CUTOFFS = {
    "SMVI": {"decrease_lt": -5.0, "increase_gt": 5.0},
    "VAVI": {"decrease_lt": -10.0, "increase_gt": 10.0},
    "SAVI": {"decrease_lt": -10.0, "increase_gt": 10.0},
}

TYPE_MAPPING = {
    ("below_cutoff", "decrease"): ("I", "Type I"),
    ("below_cutoff", "stable"): ("II", "Type II"),
    ("below_cutoff", "increase"): ("III", "Type III"),
    ("at_or_above_cutoff", "decrease"): ("IV", "Type IV"),
    ("at_or_above_cutoff", "stable"): ("V", "Type V"),
    ("at_or_above_cutoff", "increase"): ("VI", "Type VI"),
}

SEX_LABELS = {
    1: "male",
    0: "female",
    "1": "male",
    "0": "female",
    "male": "male",
    "female": "female",
    "man": "male",
    "woman": "female",
    "男": "male",
    "女": "female",
}


class BodyCompositionTypeService:
    def classify(self, data: dict, unavailable_features: Iterable[str] | None = None, metrics: Iterable[str] | None = None) -> dict:
        result = self.classify_with_metadata(data, unavailable_features=unavailable_features, metrics=metrics)
        return result["metric_results"]

    def classify_with_metadata(
        self,
        data: dict,
        unavailable_features: Iterable[str] | None = None,
        metrics: Iterable[str] | None = None,
    ) -> dict:
        normalized = self._normalize_input(data)
        unavailable = self._normalize_feature_names(unavailable_features or [])
        requested_metrics = self._normalize_metrics(metrics)

        metric_results = {}
        completed_metrics = []
        pending_metrics = []
        blocked_metrics = []
        next_required_fields = []

        for metric in requested_metrics:
            result = self._classify_metric(metric, normalized, unavailable)
            metric_results[metric] = result
            if result["status"] == "ok":
                completed_metrics.append(metric)
            elif result["status"] == "needs_more_input":
                pending_metrics.append(metric)
                next_required_fields.extend(result["missing_fields"])
            else:
                blocked_metrics.append(metric)

        status = self._resolve_overall_status(completed_metrics, pending_metrics, blocked_metrics)
        next_required_fields = self._dedupe(next_required_fields)
        next_required_field_labels = [FIELD_LABELS.get(field, field) for field in next_required_fields]

        return {
            "status": status,
            "message": self._build_message(status, completed_metrics, pending_metrics, blocked_metrics),
            "requested_metrics": requested_metrics,
            "completed_metrics": completed_metrics,
            "pending_metrics": pending_metrics,
            "blocked_metrics": blocked_metrics,
            "metric_results": metric_results,
            "next_required_fields": next_required_fields,
            "next_required_field_labels": next_required_field_labels,
            "next_questions": self._build_follow_up_questions(next_required_fields),
        }

    def _classify_metric(self, metric: str, data: dict, unavailable: set[str]) -> dict:
        meta = METRIC_META[metric]
        baseline = self._resolve_baseline(metric, data, unavailable)
        change = self._resolve_change(metric, data, unavailable)

        missing_fields = self._dedupe(baseline["missing_fields"] + change["missing_fields"])
        unavailable_fields = self._dedupe(baseline["unavailable_fields"] + change["unavailable_fields"])

        if missing_fields:
            return {
                "status": "needs_more_input",
                "metric": metric,
                "baseline_group": None,
                "baseline_group_code": None,
                "baseline_source": baseline["source"],
                "baseline_cutoff": baseline["cutoff"],
                "baseline_cutoff_basis": baseline["cutoff_basis"],
                "change_rate": change["change_rate"],
                "change_source": change["source"],
                "change_bucket": None,
                "type_code": None,
                "type_label": None,
                "missing_fields": missing_fields,
                "blocked_reason": None,
            }

        if unavailable_fields:
            return {
                "status": "cannot_classify",
                "metric": metric,
                "baseline_group": None,
                "baseline_group_code": None,
                "baseline_source": baseline["source"],
                "baseline_cutoff": baseline["cutoff"],
                "baseline_cutoff_basis": baseline["cutoff_basis"],
                "change_rate": change["change_rate"],
                "change_source": change["source"],
                "change_bucket": None,
                "type_code": None,
                "type_label": None,
                "missing_fields": [],
                "blocked_reason": f"{meta['display_name']} 所需信息已明确不可用：{', '.join(unavailable_fields)}",
            }

        change_bucket = self._bucket_change(metric, change["change_rate"])
        type_code, type_label = TYPE_MAPPING[(baseline["group"], change_bucket)]

        return {
            "status": "ok",
            "metric": metric,
            "baseline_group": baseline["group"],
            "baseline_group_code": 1 if baseline["group"] == "at_or_above_cutoff" else 0,
            "baseline_source": baseline["source"],
            "baseline_cutoff": baseline["cutoff"],
            "baseline_cutoff_basis": baseline["cutoff_basis"],
            "change_rate": change["change_rate"],
            "change_source": change["source"],
            "change_bucket": change_bucket,
            "type_code": type_code,
            "type_label": type_label,
            "missing_fields": [],
            "blocked_reason": None,
        }

    def _resolve_baseline(self, metric: str, data: dict, unavailable: set[str]) -> dict:
        meta = METRIC_META[metric]
        group_field = meta["group_field"]
        pre_field = meta["pre_field"]

        if group_field in data:
            group_value = int(data[group_field])
            return {
                "group": "at_or_above_cutoff" if group_value == 1 else "below_cutoff",
                "cutoff": None,
                "cutoff_basis": None,
                "source": "pre_group",
                "missing_fields": [],
                "unavailable_fields": [],
            }

        if group_field in unavailable:
            return self._baseline_unavailable_result(group_field)

        if pre_field in unavailable:
            return self._baseline_unavailable_result(pre_field)

        if pre_field not in data:
            missing = [pre_field]
            if "sex" not in data and "sex" not in unavailable:
                missing.append("sex")
            elif "sex" in unavailable:
                return self._baseline_unavailable_result("sex")
            return {
                "group": None,
                "cutoff": None,
                "cutoff_basis": None,
                "source": None,
                "missing_fields": missing,
                "unavailable_fields": [],
            }

        sex = self._normalize_sex(data.get("sex"))
        if sex is None:
            if "sex" in unavailable:
                return self._baseline_unavailable_result("sex")
            return {
                "group": None,
                "cutoff": None,
                "cutoff_basis": None,
                "source": None,
                "missing_fields": ["sex"],
                "unavailable_fields": [],
            }

        baseline_value = float(data[pre_field])
        cutoff = BASELINE_CUTOFFS[metric][sex]
        group = "at_or_above_cutoff" if baseline_value >= cutoff else "below_cutoff"
        return {
            "group": group,
            "cutoff": cutoff,
            "cutoff_basis": sex,
            "source": "pre_value",
            "missing_fields": [],
            "unavailable_fields": [],
        }

    def _resolve_change(self, metric: str, data: dict, unavailable: set[str]) -> dict:
        meta = METRIC_META[metric]
        delta_field = meta["delta_field"]
        pre_field = meta["pre_field"]
        post_field = meta["post_field"]

        if delta_field in data:
            return {
                "change_rate": float(data[delta_field]),
                "source": "delta",
                "missing_fields": [],
                "unavailable_fields": [],
            }

        if delta_field in unavailable:
            return {
                "change_rate": None,
                "source": None,
                "missing_fields": [],
                "unavailable_fields": [delta_field],
            }

        unavailable_fields = [field for field in [pre_field, post_field] if field in unavailable]
        if unavailable_fields:
            return {
                "change_rate": None,
                "source": None,
                "missing_fields": [],
                "unavailable_fields": unavailable_fields,
            }

        missing_fields = [field for field in [pre_field, post_field] if field not in data]
        if missing_fields:
            return {
                "change_rate": None,
                "source": None,
                "missing_fields": missing_fields,
                "unavailable_fields": [],
            }

        pre_value = float(data[pre_field])
        post_value = float(data[post_field])
        change_rate = self._compute_change_rate(pre_value, post_value)
        return {
            "change_rate": change_rate,
            "source": "pre_post",
            "missing_fields": [],
            "unavailable_fields": [],
        }

    def _compute_change_rate(self, pre_value: float, post_value: float) -> float:
        if pre_value == 0:
            raise ValueError("Baseline value cannot be zero when computing change rate.")
        return (post_value - pre_value) / pre_value * 100.0

    def _bucket_change(self, metric: str, change_rate: float) -> str:
        rule = CHANGE_RATE_CUTOFFS[metric]
        if change_rate < rule["decrease_lt"]:
            return "decrease"
        if change_rate > rule["increase_gt"]:
            return "increase"
        return "stable"

    def _normalize_input(self, data: dict) -> dict:
        normalized = {}
        for key, value in data.items():
            normalized[FIELD_ALIASES.get(key, key)] = value
        return normalized

    def _normalize_feature_names(self, names: Iterable[str]) -> set[str]:
        return {FIELD_ALIASES.get(name, name) for name in names}

    def _normalize_metrics(self, metrics: Iterable[str] | None) -> list[str]:
        if metrics is None:
            return list(METRICS)
        normalized = []
        for metric in metrics:
            upper_metric = metric.upper()
            if upper_metric not in METRICS:
                raise ValueError(f"Unknown metric '{metric}'. Use one of: {METRICS}")
            normalized.append(upper_metric)
        return self._dedupe(normalized)

    def _normalize_sex(self, value) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            value = value.strip().lower()
        return SEX_LABELS.get(value)

    def _resolve_overall_status(self, completed_metrics: list[str], pending_metrics: list[str], blocked_metrics: list[str]) -> str:
        if completed_metrics and not pending_metrics and not blocked_metrics:
            return "ok"
        if completed_metrics:
            return "partial_ok"
        if pending_metrics:
            return "needs_more_input"
        return "cannot_classify"

    def _build_message(self, status: str, completed_metrics: list[str], pending_metrics: list[str], blocked_metrics: list[str]) -> str:
        if status == "ok":
            return f"已完成 {', '.join(completed_metrics)} 的 Type 分型。"
        if status == "partial_ok":
            return f"已完成 {', '.join(completed_metrics)} 的 Type 分型；{', '.join(pending_metrics + blocked_metrics)} 仍需补充信息或当前不可分型。"
        if status == "needs_more_input":
            return "当前还不能完成分型，需要补充缺失信息。"
        return "当前不能完成分型，因为所需信息已明确不可用。"

    def _build_follow_up_questions(self, fields: list[str]) -> list[str]:
        if not fields:
            return []
        labels = [FIELD_LABELS.get(field, field) for field in fields]
        return ["若要继续分型，请补充以下信息：" + "、".join(labels)]

    def _baseline_unavailable_result(self, field: str) -> dict:
        return {
            "group": None,
            "cutoff": None,
            "cutoff_basis": None,
            "source": None,
            "missing_fields": [],
            "unavailable_fields": [field],
        }

    def _dedupe(self, items: Iterable[str]) -> list[str]:
        seen = set()
        result = []
        for item in items:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return result


def load_cli_data(args):
    if args.input_file:
        with open(args.input_file) as f:
            return json.load(f)
    if args.input:
        return json.loads(args.input)
    raise SystemExit("Provide --input or --input-file.")


def parse_args():
    parser = argparse.ArgumentParser(description="CT body composition type classification CLI")
    parser.add_argument("--input", "-i", help="JSON feature input")
    parser.add_argument("--input-file", "-f", help="JSON feature input file")
    parser.add_argument("--metrics", help="Comma-separated metrics, e.g. SMVI,VAVI")
    parser.add_argument("--unavailable-features", help='Optional JSON array, e.g. ["pre_SAVI"]')
    args = parser.parse_args()
    if args.input and args.input_file:
        raise ValueError("不能同时指定 --input 和 --input-file")
    return args


def main() -> int:
    args = parse_args()
    data = load_cli_data(args)
    metrics = args.metrics.split(",") if args.metrics else None
    unavailable_features = json.loads(args.unavailable_features) if args.unavailable_features else None
    service = BodyCompositionTypeService()
    result = service.classify_with_metadata(data, unavailable_features=unavailable_features, metrics=metrics)
    payload = {"protocol_version": PROTOCOL_VERSION, **result}
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
