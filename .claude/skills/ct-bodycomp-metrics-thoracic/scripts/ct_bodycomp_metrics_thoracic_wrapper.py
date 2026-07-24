#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path


TASK_TYPE = "body_composition_metrics"
SKILL_ID = "ct_bodycomp_metrics_thoracic"
SKILL_VERSION = "1.0.1"
MANIFEST_SCHEMA_VERSION = "medagent.skill_manifest.v1"
WRAPPER_NAME = "ct_bodycomp_metrics_thoracic_wrapper.py"
THORACIC_LEVELS = {f"T{i}" for i in range(1, 13)}


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def stream_pipe(pipe, log_path: Path, on_line) -> None:
    with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
        for line in iter(pipe.readline, ""):
            log_file.write(line)
            log_file.flush()
            on_line(line)
    pipe.close()


def run_streaming_command(
    cmd: list[str],
    cwd: Path,
    stdout_log: Path,
    stderr_log: Path,
    on_stdout_line,
    on_stderr_line,
) -> int:
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    stdout_log.write_text("", encoding="utf-8")
    stderr_log.write_text("", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1,
    )
    stdout_thread = threading.Thread(target=stream_pipe, args=(process.stdout, stdout_log, on_stdout_line), daemon=True)
    stderr_thread = threading.Thread(target=stream_pipe, args=(process.stderr, stderr_log, on_stderr_line), daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    return_code = process.wait()
    stdout_thread.join()
    stderr_thread.join()
    return return_code


def manifest_base(patient_id: str, run_dir: Path, started_at: str, run_id: str, step_id: str, phase: str, thoracic_start: str, thoracic_end: str) -> dict:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "skill_id": SKILL_ID,
        "skill_version": SKILL_VERSION,
        "wrapper": WRAPPER_NAME,
        "patient_id": patient_id,
        "agent_id": "claude-code",
        "task_type": TASK_TYPE,
        "phase": phase,
        "parameters": {
            "thoracic_start": thoracic_start,
            "thoracic_end": thoracic_end,
        },
        "run_id": run_id,
        "step_id": step_id,
        "run_dir": str(run_dir),
        "status": "running",
        "summary": "Thoracic body composition metrics are starting.",
        "errors": [],
        "warnings": [],
        "inputs": [],
        "outputs": [],
        "steps": [],
        "progress": {
            "total": 0,
            "completed": 0,
            "failed": 0,
            "current": None,
        },
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
    }


def normalize_thoracic_level(value: str, name: str) -> str:
    level = (value or "").strip().upper()
    if level not in THORACIC_LEVELS:
        raise ValueError(f"{name} must be one of T1-T12, received: {value}")
    return level


def thoracic_index(value: str) -> int:
    return int(value[1:])


def prepare_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def nifti_suffix(path: Path) -> str:
    return ".nii.gz" if path.name.endswith(".nii.gz") else ".nii"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient-id", default="unknown")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--phase", choices=("pre", "post", "both"), default="both")
    parser.add_argument("--thoracic-start", default="T1")
    parser.add_argument("--thoracic-end", default="T12")
    parser.add_argument("--pre-ct")
    parser.add_argument("--pre-body-composition-mask")
    parser.add_argument("--pre-spine-mask")
    parser.add_argument("--post-ct")
    parser.add_argument("--post-body-composition-mask")
    parser.add_argument("--post-spine-mask")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    thoracic_start = normalize_thoracic_level(args.thoracic_start, "--thoracic-start")
    thoracic_end = normalize_thoracic_level(args.thoracic_end, "--thoracic-end")
    if thoracic_index(thoracic_start) > thoracic_index(thoracic_end):
        raise ValueError("--thoracic-start must be less than or equal to --thoracic-end.")

    started_at = now()
    run_id = args.run_id or (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + SKILL_ID)
    step_id = SKILL_ID
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "skill_id": SKILL_ID,
        "skill_version": SKILL_VERSION,
        "wrapper": WRAPPER_NAME,
        "patient_id": None,
        "agent_id": "claude-code",
        "task_type": TASK_TYPE,
        "phase": args.phase,
        "parameters": {
            "thoracic_start": thoracic_start,
            "thoracic_end": thoracic_end,
        },
        "run_id": run_id,
        "step_id": step_id,
        "run_dir": str(run_dir),
        "status": "running",
        "summary": "Thoracic body composition metrics are starting.",
        "errors": [],
        "warnings": [],
        "inputs": [],
        "outputs": [],
        "steps": [],
        "progress": {
            "total": 0,
            "completed": 0,
            "failed": 0,
            "current": None,
        },
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
    }
    write_json(run_dir / "manifest.json", manifest)

    try:
        patient_id = args.patient_id or "unknown"
        manifest = manifest_base(patient_id, run_dir, started_at, run_id, step_id, args.phase, thoracic_start, thoracic_end)
        write_json(run_dir / "manifest.json", manifest)

        selected_phases = ("pre", "post") if args.phase == "both" else (args.phase,)
        phase_inputs = []
        for phase in selected_phases:
            ct = getattr(args, f"{phase}_ct")
            bc = getattr(args, f"{phase}_body_composition_mask")
            spine = getattr(args, f"{phase}_spine_mask")
            if ct and bc and spine:
                resolved = {
                    "ct": Path(ct).resolve(),
                    "body_composition_mask": Path(bc).resolve(),
                    "spine_mask": Path(spine).resolve(),
                }
                for role, path in resolved.items():
                    if not path.is_file():
                        raise FileNotFoundError(f"{phase} {role} does not exist: {path}")
                phase_inputs.append((phase, resolved))

        if not phase_inputs:
            raise ValueError(
                "No phase inputs provided. Supply --<phase>-ct, --<phase>-body-composition-mask, "
                "and --<phase>-spine-mask for at least one phase (pre or post)."
            )

        skill_root = Path(__file__).resolve().parent.parent
        native_script = skill_root / "scripts" / "run_ct_bodycomp_metrics_thoracic.py"
        if not native_script.is_file():
            raise FileNotFoundError(f"Missing native script: {native_script}")

        manifest["inputs"] = [
            {
                "role": role,
                "phase": phase,
                "path": str(path),
                "source": "cli_arg",
            }
            for phase, phase_paths in phase_inputs
            for role, path in phase_paths.items()
        ]
        manifest["steps"] = [
            {
                "id": f"{phase}_ct_bodycomp_metrics_thoracic",
                "phase": phase,
                "status": "pending",
                "summary": "",
                "started_at": None,
                "finished_at": None,
                "log_files": [],
            }
            for phase, _ in phase_inputs
        ]
        manifest["progress"] = {
            "total": len(phase_inputs),
            "completed": 0,
            "failed": 0,
            "current": None,
        }
        manifest["summary"] = "Thoracic body composition metrics are queued."
        manifest["updated_at"] = now()
        write_json(run_dir / "manifest.json", manifest)

        outputs = []
        for index, (phase, phase_paths) in enumerate(phase_inputs):
            manifest["status"] = "running"
            manifest["summary"] = f"Computing thoracic body composition metrics for {phase.upper()}."
            manifest["progress"]["current"] = phase
            manifest["steps"][index]["status"] = "running"
            manifest["steps"][index]["summary"] = f"Running {phase.upper()} thoracic metrics."
            manifest["steps"][index]["started_at"] = now()
            manifest["updated_at"] = now()
            write_json(run_dir / "manifest.json", manifest)

            prepared_root = run_dir / "_internal" / "prepared_inputs" / phase
            raw_dir = run_dir / "_internal" / "raw_outputs" / phase
            ct_dir = prepared_root / "ct"
            bodycomp_dir = prepared_root / "body_composition_mask"
            spine_dir = prepared_root / "spine_mask"
            raw_dir.mkdir(parents=True, exist_ok=True)
            common_name = f"{phase}{nifti_suffix(phase_paths['ct'])}"
            prepare_link(phase_paths["ct"], ct_dir / common_name)
            prepare_link(phase_paths["body_composition_mask"], bodycomp_dir / common_name)
            prepare_link(phase_paths["spine_mask"], spine_dir / common_name)

            native_python = Path(os.getenv("MEDIAGENT_METRICS_PYTHON", "/home/fetters/anaconda3/envs/nnunetv2/bin/python"))
            python_bin = str(native_python if native_python.is_file() else Path(sys.executable))
            cmd = [
                python_bin,
                str(native_script),
                "--ct-dir",
                str(ct_dir),
                "--mask-0-5-dir",
                str(bodycomp_dir),
                "--spine-mask-dir",
                str(spine_dir),
                "--output-dir",
                str(raw_dir),
                "--thoracic-start",
                thoracic_start,
                "--thoracic-end",
                thoracic_end,
            ]

            stdout_log = logs_dir / f"{phase}.stdout.log"
            stderr_log = logs_dir / f"{phase}.stderr.log"
            command_log = logs_dir / f"{phase}.command.json"
            command_log.write_text(json.dumps(cmd, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest["steps"][index]["log_files"] = [
                str(stdout_log.relative_to(run_dir)),
                str(stderr_log.relative_to(run_dir)),
                str(command_log.relative_to(run_dir)),
            ]
            manifest["steps"][index]["last_log_at"] = None
            manifest["updated_at"] = now()
            write_json(run_dir / "manifest.json", manifest)
            manifest_lock = threading.Lock()

            def mark_stdout_line(_line: str) -> None:
                with manifest_lock:
                    timestamp = now()
                    manifest["steps"][index]["last_log_at"] = timestamp
                    manifest["steps"][index]["last_log_stream"] = "stdout"
                    manifest["updated_at"] = timestamp
                    write_json(run_dir / "manifest.json", manifest)

            def mark_stderr_line(_line: str) -> None:
                with manifest_lock:
                    timestamp = now()
                    manifest["steps"][index]["last_log_at"] = timestamp
                    manifest["steps"][index]["last_log_stream"] = "stderr"
                    manifest["updated_at"] = timestamp
                    write_json(run_dir / "manifest.json", manifest)

            return_code = run_streaming_command(cmd, skill_root, stdout_log, stderr_log, mark_stdout_line, mark_stderr_line)
            if return_code != 0:
                manifest["steps"][index]["status"] = "failed"
                manifest["steps"][index]["summary"] = f"{phase.upper()} thoracic metrics failed."
                manifest["steps"][index]["finished_at"] = now()
                manifest["progress"]["failed"] += 1
                manifest["updated_at"] = now()
                write_json(run_dir / "manifest.json", manifest)
                raise RuntimeError(f"run_ct_bodycomp_metrics_thoracic.py failed for {phase} with return code {return_code}")

            raw_csv = raw_dir / "ct_bodycomp_metrics_thoracic.csv"
            raw_xlsx = raw_dir / "ct_bodycomp_metrics_thoracic.xlsx"
            if not raw_csv.is_file() or raw_csv.stat().st_size <= 0:
                raise FileNotFoundError(f"Expected CSV output not found or empty: {raw_csv}")
            if not raw_xlsx.is_file() or raw_xlsx.stat().st_size <= 0:
                raise FileNotFoundError(f"Expected XLSX output not found or empty: {raw_xlsx}")

            target_csv = run_dir / f"{phase}_body_composition_metrics.csv"
            target_xlsx = run_dir / f"{phase}_body_composition_metrics.xlsx"
            shutil.copy2(raw_csv, target_csv)
            shutil.copy2(raw_xlsx, target_xlsx)
            outputs.extend([
                {
                    "role": "metrics_table",
                    "phase": phase,
                    "path": target_csv.name,
                    "name": f"{phase.upper()} body composition metrics CSV",
                    "media_type": "text/csv",
                    "downloadable": True,
                    "source_input_roles": ["ct", "body_composition_mask", "spine_mask"],
                },
                {
                    "role": "metrics_report",
                    "phase": phase,
                    "path": target_xlsx.name,
                    "name": f"{phase.upper()} body composition metrics Excel",
                    "media_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    "downloadable": True,
                    "source_input_roles": ["ct", "body_composition_mask", "spine_mask"],
                },
            ])
            manifest["outputs"] = outputs
            manifest["steps"][index]["status"] = "success"
            manifest["steps"][index]["summary"] = f"{phase.upper()} thoracic metrics completed."
            manifest["steps"][index]["finished_at"] = now()
            manifest["progress"]["completed"] += 1
            manifest["progress"]["current"] = None
            manifest["updated_at"] = now()
            write_json(run_dir / "manifest.json", manifest)

        manifest["status"] = "success"
        manifest["summary"] = "Thoracic body composition metrics completed."
        manifest["outputs"] = outputs
        manifest["progress"]["current"] = None
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        write_json(run_dir / "manifest.json", manifest)
        return 0
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["summary"] = "Thoracic body composition metrics failed."
        manifest["errors"] = [str(exc)]
        manifest["progress"]["current"] = None
        manifest["finished_at"] = now()
        manifest["updated_at"] = manifest["finished_at"]
        write_json(run_dir / "manifest.json", manifest)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
