#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SKILL_ID = "ct_lung_mpr_predict"
SKILL_VERSION = "1.0.1"
TASK_TYPE = "lung_mpr_dfs_predict"
WRAPPER_NAME = "ct_lung_mpr_predict_wrapper.py"
SCHEMA_VERSION = "medagent.skill_manifest.v1"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def extract_json_object(text: str) -> dict:
    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start == -1:
            break
        try:
            payload, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(payload, dict) and ("protocol_version" in payload or "status" in payload):
            candidates.append(payload)
        index = start + max(end, 1)
    if not candidates:
        raise ValueError("No JSON prediction object found in native script output.")
    return candidates[-1]


def norm_text(value) -> str:
    return str(value or "").strip().lower()


def encode_sex(value):
    text = norm_text(value)
    if text in {"male", "man", "m", "男", "1"}:
        return 1
    if text in {"female", "woman", "f", "女", "0"}:
        return 0
    return None


def encode_smoking(value):
    text = norm_text(value)
    if text in {"never", "从不吸烟", "不吸烟", "1"}:
        return 1
    if text in {"current", "吸烟中", "当前吸烟", "2"}:
        return 2
    if text in {"former", "曾吸烟", "既往吸烟", "3"}:
        return 3
    return None


def encode_pathology(value):
    text = norm_text(value)
    if "adeno" in text or "腺" in text or text == "1":
        return 1
    if "squamous" in text or "鳞" in text or text == "2":
        return 2
    if text and text not in {"unknown", "未知"}:
        return 3
    return None


def encode_pdl1(value):
    text = norm_text(value)
    if not text or text in {"unknown", "未知"}:
        return None
    if "high" in text or "positive" in text or "阳" in text or "高" in text or text == "1":
        return 1
    if "low" in text or "negative" in text or "阴" in text or "低" in text or text == "0":
        return 0
    match = re.search(r"\d+(?:\.\d+)?", text)
    if match:
        return 1 if float(match.group(0)) >= 1.0 else 0
    return None


def first_row(csv_path: Path) -> dict[str, str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle), None)
    if not row:
        raise ValueError(f"Metrics CSV has no data rows: {csv_path}")
    return row


def find_number(row: dict[str, str], explicit: list[str], tokens: list[str]) -> float:
    for name in explicit:
        value = row.get(name)
        if value not in (None, ""):
            return float(value)
    lowered = [token.lower() for token in tokens]
    for key, value in row.items():
        if value in (None, ""):
            continue
        key_lower = key.lower()
        if all(token in key_lower for token in lowered):
            return float(value)
    raise KeyError(f"Cannot find numeric column for tokens: {tokens}")


def add_bodycomp_features(features: dict, context: dict) -> list[str]:
    paths = context.get("paths") or {}
    clinical = context.get("clinical_info") or {}
    height_cm = clinical.get("height_cm")
    pre_csv = paths.get("body_composition_pre_metrics_csv")
    post_csv = paths.get("body_composition_post_metrics_csv")
    if not height_cm or not pre_csv or not post_csv:
        return ["pre_SMVI_group", "pre_VAVI_group", "pre_SAVI_group", "deltSMVI", "deltVAVI", "deltSAVI"]
    pre_path = Path(str(pre_csv)).resolve()
    post_path = Path(str(post_csv)).resolve()
    if not pre_path.is_file() or not post_path.is_file():
        return ["pre_SMVI_group", "pre_VAVI_group", "pre_SAVI_group", "deltSMVI", "deltVAVI", "deltSAVI"]
    height_m2 = (float(height_cm) / 100.0) ** 2
    pre = first_row(pre_path)
    post = first_row(post_path)
    pre_smvi = find_number(pre, ["SMVI", "标签1-骨骼肌-Muscle (cm³)"], ["标签1", "muscle", "cm"]) / height_m2
    post_smvi = find_number(post, ["SMVI", "标签1-骨骼肌-Muscle (cm³)"], ["标签1", "muscle", "cm"]) / height_m2
    pre_vavi = find_number(pre, ["VAVI", "VFVI", "标签3-内脏脂肪-VAT (cm³)"], ["标签3", "vat", "cm"]) / height_m2
    post_vavi = find_number(post, ["VAVI", "VFVI", "标签3-内脏脂肪-VAT (cm³)"], ["标签3", "vat", "cm"]) / height_m2
    pre_savi = find_number(pre, ["SAVI", "标签4-皮下脂肪-SAT (cm³)"], ["标签4", "sat", "cm"]) / height_m2
    post_savi = find_number(post, ["SAVI", "标签4-皮下脂肪-SAT (cm³)"], ["标签4", "sat", "cm"]) / height_m2
    features.update({
        "pre_SMVI_group": 1 if pre_smvi > 1090 else 0,
        "pre_VAVI_group": 1 if pre_vavi > 312 else 0,
        "pre_SAVI_group": 1 if pre_savi > 1020 else 0,
        "deltSMVI": (post_smvi - pre_smvi) / pre_smvi * 100.0,
        "deltVAVI": (post_vavi - pre_vavi) / pre_vavi * 100.0,
        "deltSAVI": (post_savi - pre_savi) / pre_savi * 100.0,
    })
    return []


def add_tumor_score(features: dict, context: dict) -> list[str]:
    path = (context.get("paths") or {}).get("tumor_radiomics_score_json")
    if not path or not Path(str(path)).is_file():
        return ["tumor_radiomics_score"]
    payload = load_json(Path(str(path)))
    if payload.get("status") == "ok" and payload.get("usable_for_main_mpr") and payload.get("probability") is not None:
        features["tumor_radiomics_score"] = float(payload["probability"])
        return []
    return ["tumor_radiomics_score"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient-id", default="unknown")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--sex")
    parser.add_argument("--age")
    parser.add_argument("--smoking-status")
    parser.add_argument("--pathology-type")
    parser.add_argument("--pd-l1-status")
    parser.add_argument("--height-cm")
    parser.add_argument("--pre-metrics-csv")
    parser.add_argument("--post-metrics-csv")
    parser.add_argument("--tumor-radiomics-score-json")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    started_at = now()
    run_id = args.run_id or (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + SKILL_ID)
    step_id = SKILL_ID
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "skill_id": SKILL_ID,
        "skill_version": SKILL_VERSION,
        "wrapper": WRAPPER_NAME,
        "patient_id": None,
        "agent_id": "claude-code",
        "task_type": TASK_TYPE,
        "phase": "both",
        "run_id": run_id,
        "step_id": step_id,
        "run_dir": str(run_dir),
        "status": "running",
        "summary": "Main MPR/DFS prediction is starting.",
        "errors": [],
        "warnings": [],
        "inputs": [],
        "outputs": [],
        "steps": [],
        "progress": {"total": 1, "completed": 0, "failed": 0, "current": "mpr_prediction"},
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
    }
    write_json(run_dir / "manifest.json", manifest)

    try:
        clinical = {
            "sex": args.sex,
            "age": args.age,
            "smoking_status": args.smoking_status,
            "pathology_type": args.pathology_type,
            "pd_l1_status": args.pd_l1_status,
            "height_cm": args.height_cm,
        }
        paths = {
            "body_composition_pre_metrics_csv": args.pre_metrics_csv,
            "body_composition_post_metrics_csv": args.post_metrics_csv,
            "tumor_radiomics_score_json": args.tumor_radiomics_score_json,
        }
        context = {"patient_id": args.patient_id or "unknown", "clinical_info": clinical, "paths": paths}
        clinical = context.get("clinical_info") or {}
        features: dict = {}
        unavailable: list[str] = []
        encoders = {
            "sex": encode_sex(clinical.get("sex")),
            "age": clinical.get("age"),
            "smoking_status": encode_smoking(clinical.get("smoking_status")),
            "types": encode_pathology(clinical.get("pathology_type")),
            "TPS_1": encode_pdl1(clinical.get("pd_l1_status")),
        }
        for key, value in encoders.items():
            if value is None or value == "":
                unavailable.append(key)
            else:
                features[key] = float(value) if key == "age" else int(value)
        unavailable.extend(add_bodycomp_features(features, context))
        unavailable.extend(add_tumor_score(features, context))
        unavailable = sorted(set(item for item in unavailable if item not in features))

        input_dir = run_dir / "_internal" / "prepared_inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        input_json = input_dir / "mpr_features.json"
        input_meta_json = input_dir / "mpr_features_metadata.json"
        write_json(input_json, features)
        write_json(input_meta_json, {"features": features, "unavailable_features": unavailable})

        manifest.update({
            "patient_id": context["patient_id"],
            "inputs": [{"role": "clinical_info", "path": "cli_args"}, {"role": "mpr_features", "path": str(input_json)}],
            "steps": [{
                "id": "main_mpr_dfs_predict",
                "status": "running",
                "summary": "Running main MPR/DFS prediction.",
                "started_at": now(),
                "finished_at": None,
                "log_files": [],
            }],
            "updated_at": now(),
        })
        write_json(run_dir / "manifest.json", manifest)

        native_script = Path(__file__).resolve().parent / "run_predict.py"
        cmd = [sys.executable, str(native_script), "--model", args.model, "--input-file", str(input_json)]
        if unavailable:
            cmd.extend(["--unavailable-features", json.dumps(unavailable, ensure_ascii=False)])

        stdout_log = logs_dir / "mpr.stdout.log"
        stderr_log = logs_dir / "mpr.stderr.log"
        command_log = logs_dir / "mpr.command.json"
        command_log.write_text(json.dumps(cmd, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["steps"][0]["log_files"] = [str(stdout_log.relative_to(run_dir)), str(stderr_log.relative_to(run_dir)), str(command_log.relative_to(run_dir))]
        write_json(run_dir / "manifest.json", manifest)

        result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent), text=True, capture_output=True)
        stdout_log.write_text(result.stdout or "", encoding="utf-8")
        stderr_log.write_text(result.stderr or "", encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"run_predict.py failed with return code {result.returncode}")
        payload = extract_json_object(result.stdout or "")
        output_path = run_dir / "mpr_dfs_prediction.json"
        write_json(output_path, {"patient_id": context["patient_id"], "features": features, "unavailable_features": unavailable, "prediction": payload})

        if payload.get("status") not in {"ok", "needs_more_input", "cannot_predict"}:
            raise RuntimeError(payload.get("message") or "MPR prediction did not return a recognized status.")
        manifest["outputs"] = [{
            "role": "mpr_probability",
            "path": output_path.name,
            "name": "MPR and DFS prediction JSON",
            "media_type": "application/json",
            "downloadable": True,
            "source_input_roles": ["clinical_info", "metrics_table", "tumor_radiomics_score_json"],
        }]
        manifest["steps"][0]["status"] = "success" if payload.get("status") == "ok" else "failed"
        manifest["steps"][0]["summary"] = payload.get("message") or "Main MPR/DFS prediction completed."
        manifest["steps"][0]["finished_at"] = now()
        manifest["progress"] = {"total": 1, "completed": 1 if payload.get("status") == "ok" else 0, "failed": 0 if payload.get("status") == "ok" else 1, "current": None}
        manifest["status"] = "success" if payload.get("status") == "ok" else "failed"
        manifest["summary"] = payload.get("message") or "Main MPR/DFS prediction completed."
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        if manifest["status"] == "failed":
            manifest["errors"] = payload.get("next_required_fields") or [manifest["summary"]]
        write_json(run_dir / "manifest.json", manifest)
        return 0 if manifest["status"] == "success" else 1
    except Exception as exc:
        if manifest.get("steps"):
            manifest["steps"][-1]["status"] = "failed"
            manifest["steps"][-1]["summary"] = "Main MPR/DFS prediction failed."
            manifest["steps"][-1]["finished_at"] = now()
        manifest["status"] = "failed"
        manifest["summary"] = "Main MPR/DFS prediction failed."
        manifest["errors"] = [str(exc)]
        manifest["progress"] = {"total": 1, "completed": 0, "failed": 1, "current": None}
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        write_json(run_dir / "manifest.json", manifest)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
