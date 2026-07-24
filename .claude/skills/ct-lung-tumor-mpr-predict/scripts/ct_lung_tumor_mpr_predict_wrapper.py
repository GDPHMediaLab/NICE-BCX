#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SKILL_ID = "ct_lung_tumor_mpr_predict"
SKILL_VERSION = "1.0.1"
TASK_TYPE = "lung_tumor_mpr_predict"
WRAPPER_NAME = "ct_lung_tumor_mpr_predict_wrapper.py"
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
        if isinstance(payload, dict) and ("status" in payload or "probability" in payload):
            candidates.append(payload)
        index = start + max(end, 1)
    if not candidates:
        raise ValueError("No JSON prediction object found in native script output.")
    return candidates[-1]


def manifest_base(patient_id: str, run_dir: Path, run_id: str, step_id: str, phase: str, started_at: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "skill_id": SKILL_ID,
        "skill_version": SKILL_VERSION,
        "wrapper": WRAPPER_NAME,
        "patient_id": patient_id,
        "agent_id": "claude-code",
        "task_type": TASK_TYPE,
        "phase": phase,
        "run_id": run_id,
        "step_id": step_id,
        "run_dir": str(run_dir),
        "status": "running",
        "summary": "Tumor radiomics MPR prediction is starting.",
        "errors": [],
        "warnings": [],
        "inputs": [],
        "outputs": [],
        "steps": [{
            "id": "tumor_radiomics_mpr_predict",
            "status": "pending",
            "summary": "",
            "started_at": None,
            "finished_at": None,
            "log_files": [],
        }],
        "progress": {"total": 1, "completed": 0, "failed": 0, "current": "tumor_radiomics"},
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient-id", default="unknown")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--phase", choices=("pre", "post", "both"), default="both")
    parser.add_argument("--pre-image")
    parser.add_argument("--pre-mask")
    parser.add_argument("--post-image")
    parser.add_argument("--post-mask")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    started_at = now()
    patient_id = args.patient_id or "unknown"
    run_id = args.run_id or (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + SKILL_ID)
    step_id = SKILL_ID
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "skill_id": SKILL_ID,
        "skill_version": SKILL_VERSION,
        "wrapper": WRAPPER_NAME,
        "patient_id": patient_id,
        "agent_id": "claude-code",
        "task_type": TASK_TYPE,
        "phase": args.phase,
        "run_id": run_id,
        "step_id": step_id,
        "run_dir": str(run_dir),
        "status": "running",
        "summary": "Tumor radiomics MPR prediction is starting.",
        "errors": [],
        "warnings": [],
        "inputs": [],
        "outputs": [],
        "steps": [],
        "progress": {"total": 1, "completed": 0, "failed": 0, "current": "tumor_radiomics"},
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
    }
    write_json(run_dir / "manifest.json", manifest)

    try:
        manifest = manifest_base(patient_id, run_dir, run_id, step_id, args.phase, started_at)

        cmd = [sys.executable, str(Path(__file__).resolve().parent / "run_mpr_predict.py"), "--mode", "auto"]
        inputs = []
        selected = ("pre", "post") if args.phase == "both" else (args.phase,)
        availability: dict[str, str] = {}
        for phase in selected:
            ct = getattr(args, f"{phase}_image")
            tumor = getattr(args, f"{phase}_mask")
            if ct and tumor:
                ct_path = Path(ct).resolve()
                tumor_path = Path(tumor).resolve()
                if not ct_path.is_file() or not tumor_path.is_file():
                    raise FileNotFoundError(f"{phase} CT or tumor mask does not exist.")
                cmd.extend([f"--{phase}-image", str(ct_path), f"--{phase}-mask", str(tumor_path)])
                inputs.extend([
                    {"role": "ct", "phase": phase, "path": str(ct_path), "source": "cli_arg"},
                    {"role": "tumor_mask", "phase": phase, "path": str(tumor_path), "source": "cli_arg"},
                ])
            else:
                availability[phase] = "unavailable"
        if not inputs:
            raise ValueError("Missing tumor CT/mask input pair.")
        if availability:
            cmd.extend(["--availability", json.dumps(availability, ensure_ascii=False)])

        manifest["inputs"] = inputs
        manifest["steps"][0]["status"] = "running"
        manifest["steps"][0]["summary"] = "Running tumor radiomics MPR prediction."
        manifest["steps"][0]["started_at"] = now()
        manifest["updated_at"] = now()
        write_json(run_dir / "manifest.json", manifest)

        stdout_log = logs_dir / "tumor_mpr.stdout.log"
        stderr_log = logs_dir / "tumor_mpr.stderr.log"
        command_log = logs_dir / "tumor_mpr.command.json"
        command_log.write_text(json.dumps(cmd, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["steps"][0]["log_files"] = [
            str(stdout_log.relative_to(run_dir)),
            str(stderr_log.relative_to(run_dir)),
            str(command_log.relative_to(run_dir)),
        ]
        manifest["updated_at"] = now()
        write_json(run_dir / "manifest.json", manifest)

        result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent), text=True, capture_output=True)
        stdout_log.write_text(result.stdout or "", encoding="utf-8")
        stderr_log.write_text(result.stderr or "", encoding="utf-8")
        manifest["steps"][0]["last_log_at"] = now()
        manifest["steps"][0]["last_log_stream"] = "stdout" if result.stdout else "stderr"
        if result.returncode != 0:
            raise RuntimeError(f"run_mpr_predict.py failed with return code {result.returncode}")

        payload = extract_json_object(result.stdout or "")
        output_path = run_dir / "tumor_radiomics_mpr_result.json"
        write_json(output_path, payload)
        if payload.get("status") != "ok":
            raise RuntimeError(payload.get("message") or "Tumor radiomics MPR prediction did not complete.")

        manifest["outputs"] = [{
            "role": "tumor_radiomics_score_json",
            "path": output_path.name,
            "name": "Tumor radiomics MPR result",
            "media_type": "application/json",
            "downloadable": True,
            "source_input_roles": ["ct", "tumor_mask"],
        }]
        manifest["steps"][0]["status"] = "success"
        manifest["steps"][0]["summary"] = "Tumor radiomics MPR prediction completed."
        manifest["steps"][0]["finished_at"] = now()
        manifest["progress"] = {"total": 1, "completed": 1, "failed": 0, "current": None}
        manifest["status"] = "success"
        manifest["summary"] = "Tumor radiomics MPR prediction completed."
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        write_json(run_dir / "manifest.json", manifest)
        return 0
    except Exception as exc:
        if manifest.get("steps"):
            manifest["steps"][-1]["status"] = "failed"
            manifest["steps"][-1]["summary"] = "Tumor radiomics MPR prediction failed."
            manifest["steps"][-1]["finished_at"] = now()
        manifest["status"] = "failed"
        manifest["summary"] = "Tumor radiomics MPR prediction failed."
        manifest["errors"] = [str(exc)]
        manifest["progress"] = {"total": 1, "completed": 0, "failed": 1, "current": None}
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        write_json(run_dir / "manifest.json", manifest)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
