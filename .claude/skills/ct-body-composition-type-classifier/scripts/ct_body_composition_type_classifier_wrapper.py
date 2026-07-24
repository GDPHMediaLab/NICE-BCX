#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


TASK_TYPE = "body_composition_type_classification"
SKILL_ID = "ct_body_composition_type_classifier"
SKILL_VERSION = "1.0.1"
MANIFEST_SCHEMA_VERSION = "medagent.skill_manifest.v1"
WRAPPER_NAME = "ct_body_composition_type_classifier_wrapper.py"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def manifest_base(patient_id: str, run_dir: Path, started_at: str, run_id: str, step_id: str, warnings: list[str]) -> dict:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "skill_id": SKILL_ID,
        "skill_version": SKILL_VERSION,
        "wrapper": WRAPPER_NAME,
        "patient_id": patient_id,
        "agent_id": "claude-code",
        "task_type": TASK_TYPE,
        "phase": "both",
        "run_id": run_id,
        "step_id": step_id,
        "run_dir": str(run_dir),
        "status": "running",
        "summary": "Body composition type classification is starting.",
        "errors": [],
        "warnings": warnings,
        "inputs": [],
        "outputs": [],
        "steps": [],
        "progress": {
            "total": 1,
            "completed": 0,
            "failed": 0,
            "current": "classification",
        },
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
    }


def first_row(csv_path: Path) -> dict[str, str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader, None)
    if not row:
        raise ValueError(f"Metrics CSV has no data rows: {csv_path}")
    return row


def find_number(row: dict[str, str], explicit_names: list[str], required_tokens: list[str]) -> float:
    for name in explicit_names:
        if name in row and str(row[name]).strip() != "":
            return float(row[name])

    lowered_tokens = [token.lower() for token in required_tokens]
    for key, value in row.items():
        normalized_key = key.lower()
        if all(token in normalized_key for token in lowered_tokens) and str(value).strip() != "":
            return float(value)
    raise KeyError(f"Cannot find metric column containing tokens: {required_tokens}")


def extract_index_features(pre_csv: Path, post_csv: Path, height_cm: float) -> dict:
    if height_cm <= 0:
        raise ValueError("height_cm must be positive to compute volume indices.")
    height_m2 = (height_cm / 100.0) ** 2
    pre = first_row(pre_csv)
    post = first_row(post_csv)

    pre_muscle = find_number(pre, ["SMVI", "pre_SMVI", "标签1-骨骼肌-Muscle (cm³)"], ["标签1", "muscle", "cm"])
    post_muscle = find_number(post, ["SMVI", "post_SMVI", "标签1-骨骼肌-Muscle (cm³)"], ["标签1", "muscle", "cm"])
    pre_vat = find_number(pre, ["VAVI", "VFVI", "pre_VAVI", "pre_VFVI", "标签3-内脏脂肪-VAT (cm³)"], ["标签3", "vat", "cm"])
    post_vat = find_number(post, ["VAVI", "VFVI", "post_VAVI", "post_VFVI", "标签3-内脏脂肪-VAT (cm³)"], ["标签3", "vat", "cm"])
    pre_sat = find_number(pre, ["SAVI", "pre_SAVI", "标签4-皮下脂肪-SAT (cm³)"], ["标签4", "sat", "cm"])
    post_sat = find_number(post, ["SAVI", "post_SAVI", "标签4-皮下脂肪-SAT (cm³)"], ["标签4", "sat", "cm"])

    return {
        "pre_SMVI": pre_muscle / height_m2,
        "post_SMVI": post_muscle / height_m2,
        "pre_VAVI": pre_vat / height_m2,
        "post_VAVI": post_vat / height_m2,
        "pre_SAVI": pre_sat / height_m2,
        "post_SAVI": post_sat / height_m2,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient-id", default="unknown")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--phase", choices=("pre", "post", "both"), default="both")
    parser.add_argument("--sex", required=True)
    parser.add_argument("--height-cm", required=True)
    parser.add_argument("--pre-metrics-csv", required=True)
    parser.add_argument("--post-metrics-csv", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    started_at = now()
    patient_id = args.patient_id or "unknown"
    run_id = args.run_id or (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + SKILL_ID)
    step_id = SKILL_ID
    manifest = manifest_base(patient_id, run_dir, started_at, run_id, step_id, [])
    write_json(run_dir / "manifest.json", manifest)

    try:
        sex = args.sex
        height_cm = args.height_cm
        if sex in (None, ""):
            raise ValueError("Missing --sex. Type classification requires sex.")
        if height_cm in (None, ""):
            raise ValueError("Missing --height-cm. Type classification requires height_cm.")

        pre_csv = Path(args.pre_metrics_csv).resolve()
        post_csv = Path(args.post_metrics_csv).resolve()
        if not pre_csv.is_file():
            raise FileNotFoundError(
                f"Missing --pre-metrics-csv file: {pre_csv}. "
                "Run ct_bodycomp_metrics_thoracic first."
            )
        if not post_csv.is_file():
            raise FileNotFoundError(
                f"Missing --post-metrics-csv file: {post_csv}. "
                "Run ct_bodycomp_metrics_thoracic first."
            )

        manifest["inputs"] = [
            {"role": "clinical_info", "fields": ["sex", "height_cm"], "source": "cli_arg"},
            {"role": "metrics_table", "phase": "pre", "path": str(pre_csv), "source": "cli_arg"},
            {"role": "metrics_table", "phase": "post", "path": str(post_csv), "source": "cli_arg"},
        ]
        manifest["steps"] = [{
            "id": "body_composition_type_classification",
            "status": "running",
            "summary": "Running body composition type classification.",
            "started_at": now(),
            "finished_at": None,
            "log_files": [],
        }]
        manifest["updated_at"] = now()
        write_json(run_dir / "manifest.json", manifest)

        features = {"sex": sex, **extract_index_features(pre_csv, post_csv, float(height_cm))}
        prepared_dir = run_dir / "_internal" / "prepared_inputs"
        prepared_dir.mkdir(parents=True, exist_ok=True)
        input_json = prepared_dir / "classifier_input.json"
        write_json(input_json, {
            "source": "ct_bodycomp_metrics_thoracic",
            "height_cm": float(height_cm),
            "features": features,
        })

        skill_root = Path(__file__).resolve().parent.parent
        native_script = skill_root / "scripts" / "run_classify.py"
        if not native_script.is_file():
            raise FileNotFoundError(f"Missing native script: {native_script}")
        cmd = [sys.executable, str(native_script), "--input", json.dumps(features, ensure_ascii=False)]

        stdout_log = logs_dir / "classification.stdout.log"
        stderr_log = logs_dir / "classification.stderr.log"
        command_log = logs_dir / "classification.command.json"
        command_log.write_text(json.dumps(cmd, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["steps"][0]["log_files"] = [
            str(stdout_log.relative_to(run_dir)),
            str(stderr_log.relative_to(run_dir)),
            str(command_log.relative_to(run_dir)),
        ]
        manifest["updated_at"] = now()
        write_json(run_dir / "manifest.json", manifest)

        result = subprocess.run(cmd, cwd=str(skill_root), text=True, capture_output=True)
        stdout_log.write_text(result.stdout or "", encoding="utf-8")
        stderr_log.write_text(result.stderr or "", encoding="utf-8")
        manifest["steps"][0]["last_log_at"] = now()
        manifest["steps"][0]["last_log_stream"] = "stdout" if result.stdout else "stderr"
        manifest["updated_at"] = now()
        write_json(run_dir / "manifest.json", manifest)

        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "run_classify.py failed")

        classifier_payload = json.loads(result.stdout)
        output_json = run_dir / "body_composition_type_classification.json"
        write_json(output_json, {
            "patient_id": patient_id,
            "source_features": features,
            "classification": classifier_payload,
        })

        classification_status = classifier_payload.get("status")
        if classification_status not in {"ok", "partial_ok"}:
            raise RuntimeError(f"Classification did not complete: {classification_status}")

        manifest["outputs"] = [{
            "role": "body_composition_type_classification",
            "path": output_json.name,
            "name": "Body composition Type classification JSON",
            "media_type": "application/json",
            "downloadable": True,
            "source_input_roles": ["clinical_info", "metrics_table"],
        }]
        manifest["steps"][0]["status"] = "success"
        manifest["steps"][0]["summary"] = "Body composition type classification completed."
        manifest["steps"][0]["finished_at"] = now()
        manifest["progress"]["completed"] = 1
        manifest["progress"]["current"] = None
        manifest["status"] = "success"
        manifest["summary"] = "Body composition type classification completed."
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        write_json(run_dir / "manifest.json", manifest)
        return 0
    except Exception as exc:
        if manifest.get("steps"):
            manifest["steps"][-1]["status"] = "failed"
            manifest["steps"][-1]["summary"] = "Body composition type classification failed."
            manifest["steps"][-1]["finished_at"] = now()
        manifest["status"] = "failed"
        manifest["summary"] = "Body composition type classification failed."
        manifest["errors"] = [str(exc)]
        manifest["progress"]["failed"] = 1
        manifest["progress"]["current"] = None
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        write_json(run_dir / "manifest.json", manifest)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
