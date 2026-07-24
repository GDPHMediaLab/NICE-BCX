#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_mpr_predict.py — Entry point for ct-lung-tumor-mpr-predict skill.

All heavy dependencies (torch, SimpleITK, pyradiomics, etc.) are installed
into a .venv virtual environment and invoked via subprocess, so the parent
process only needs the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional


# ── Paths ────────────────────────────────────────────────────────────────────

def get_script_path() -> Path:
    return Path(__file__).resolve()


def get_skill_root() -> Path:
    return get_script_path().parent.parent


def get_venv_path() -> Path:
    return get_skill_root() / ".venv"


def get_venv_python() -> Path:
    venv_python = get_venv_path() / "bin" / "python"
    if sys.platform == "win32":
        venv_python = get_venv_path() / "Scripts" / "python.exe"
    return venv_python


def get_venv_pip() -> Path:
    venv_pip = get_venv_path() / "bin" / "pip"
    if sys.platform == "win32":
        venv_pip = get_venv_path() / "Scripts" / "pip.exe"
    return venv_pip


def get_predict_script() -> Path:
    """返回实际预测逻辑所在的脚本（子进程应调用此脚本）"""
    return get_skill_root() / "scripts" / "predict.py"


# ── Logging ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def log_step(title: str) -> None:
    log(f"==== {title} ====")


# ── Virtual environment ───────────────────────────────────────────────────────

def check_uv() -> bool:
    result = subprocess.run(
        ["which", "uv"], capture_output=True, text=True
    )
    if result.returncode != 0:
        log("错误：未找到 uv 命令。请确保已安装 uv。")
        return False
    return True


def init_venv() -> bool:
    venv_path = get_venv_path()
    venv_python = get_venv_python()

    log_step("初始化 Python 环境")

    if not check_uv():
        return False

    if venv_path.exists():
        log(".venv 已存在")
    else:
        # 优先使用 Python 3.9（最广泛的兼容性），其次 3.11
        log("创建 .venv 环境（优先 Python 3.9）...")
        ret = subprocess.run(
            ["uv", "venv", str(venv_path), "--python", "3.9"],
            capture_output=True, text=True
        ).returncode
        if ret != 0:
            log("Python 3.9 不可用，尝试 Python 3.11...")
            ret = subprocess.run(
                ["uv", "venv", str(venv_path), "--python", "3.11"],
                capture_output=True, text=True
            ).returncode
        if ret != 0:
            log("无法创建 .venv（Python 3.9/3.11 均不可用）")
            return False
        log(".venv 环境创建成功")

    log("安装依赖包到 .venv...")
    deps = [
        "numpy==1.26.4",
        "pyradiomics==3.1.0",
        "SimpleITK==2.3.1",
        "scipy==1.11.4",
        "scikit-image==0.21.0",
        "PyWavelets==1.5.0",
        "pandas==2.1.4",
        "scikit-learn==1.3.2",
        "joblib==1.3.2",
        "tqdm==4.66.4",
        "nibabel==5.2.1",
        "pyyaml==6.0.2",
        "torch>=1.6.0",
    ]
    ret = subprocess.run(
        ["uv", "pip", "install"] + deps + ["--python", str(venv_python)],
        capture_output=True, text=True
    )
    if ret != 0:
        log("uv pip install 返回非零，但仍做最终验证...")
        log(ret.stderr if hasattr(ret, 'stderr') else "")

    # 无论 uv pip install 返回码如何，都用 check_venv_ready() 做最终确认
    if check_venv_ready():
        log("依赖安装成功")
        return True
    else:
        log("环境验证失败：部分依赖可能未正确安装")
        return False


def check_venv_ready() -> bool:
    venv_python = get_venv_python()
    if not venv_python.exists():
        return False
    result = subprocess.run(
        [str(venv_python), "-c", "import torch; import SimpleITK; import radiomics"],
        capture_output=True, text=True
    )
    return result.returncode == 0


def ensure_venv() -> bool:
    if check_venv_ready():
        log(".venv 环境已就绪")
        return True
    return init_venv()


# ── Prediction subprocess ─────────────────────────────────────────────────────

def run_prediction(
    args: argparse.Namespace,
    venv_python: Path,
) -> dict:
    predict_script = get_predict_script()

    cmd = [
        str(venv_python),
        str(predict_script),
        "--mode", args.mode,
    ]

    if args.input:
        cmd += ["--input", args.input]
    if args.input_file:
        cmd += ["--input-file", args.input_file]
    if args.batch:
        cmd += ["--batch", args.batch]
    if args.pre_image:
        cmd += ["--pre-image", args.pre_image]
    if args.pre_mask:
        cmd += ["--pre-mask", args.pre_mask]
    if args.post_image:
        cmd += ["--post-image", args.post_image]
    if args.post_mask:
        cmd += ["--post-mask", args.post_mask]
    if args.availability:
        cmd += ["--availability", args.availability]
    if args.model_dir:
        cmd += ["--model-dir", args.model_dir]

    log_step("运行预测子进程")
    log("执行命令: " + " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    log(result.stdout)
    if result.stderr:
        log("STDERR: " + result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"预测子进程失败，返回码 {result.returncode}\n{result.stderr}"
        )

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"无法解析预测输出为 JSON: {e}\n{result.stdout}")


# ── Validation ───────────────────────────────────────────────────────────────

def validate_skill_layout() -> None:
    skill_root = get_skill_root()
    missing = []

    if not skill_root.exists():
        missing.append(f"skill 根目录不存在: {skill_root}")

    models_dir = skill_root / "models"
    if not models_dir.exists():
        missing.append(f"models 目录不存在: {models_dir}")

    # 检查必要的模型文件
    required_models = [
        "pre_rad_mlp.pt",
        "post_rad_mlp.pt",
        "pre_post_rad_early_fusion.pt",
    ]
    for m in required_models:
        if not (models_dir / m).exists():
            missing.append(f"缺少模型文件: {models_dir / m}")

    # 检查必要的脚本
    required_scripts = [
        "feat_service.py",
        "inference.py",
        "model.py",
        "service.py",
        "predict.py",
    ]
    scripts_dir = skill_root / "scripts"
    for s in required_scripts:
        if not (scripts_dir / s).exists():
            missing.append(f"缺少脚本文件: {scripts_dir / s}")

    if missing:
        raise FileNotFoundError(
            "skill 目录结构或模型资产不完整:\n- " + "\n- ".join(missing)
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="ct-lung-tumor-mpr-predict — CLI 入口（父进程）"
    )
    parser.add_argument(
        "--mode",
        choices=["pre", "post", "fusion", "auto"],
        default="auto",
        help="预测模式 (默认: auto)",
    )
    parser.add_argument("--input", "-i", help="JSON feature input")
    parser.add_argument("--input-file", "-f", help="JSON feature input file")
    parser.add_argument("--batch", "-b", help="JSON array of inputs")
    parser.add_argument("--pre-image", help="治疗前 CT 图像路径 (.nii.gz)")
    parser.add_argument("--pre-mask", help="治疗前分割 mask 路径 (.nii.gz)")
    parser.add_argument("--post-image", help="治疗后 CT 图像路径 (.nii.gz)")
    parser.add_argument("--post-mask", help="治疗后分割 mask 路径 (.nii.gz)")
    parser.add_argument(
        "--availability",
        help='可选的可用性映射，例如 {"post": "unavailable"}',
    )
    parser.add_argument(
        "--model-dir", default=None,
        help="模型目录 (默认: <skill>/models)",
    )
    parser.add_argument(
        "--skip-init",
        action="store_true",
        help="跳过环境初始化，直接运行（假设 .venv 已就绪）",
    )
    args = parser.parse_args()

    workspace = None

    try:
        if not args.skip_init:
            log_step("检查并初始化 Python 环境")
            if not ensure_venv():
                log("环境初始化失败")
                return 1

        log_step("校验 skill 目录")
        validate_skill_layout()

        venv_python = get_venv_python()

        result = run_prediction(args, venv_python)

        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return 0

    except Exception as e:
        log("脚本执行异常")
        log(str(e))
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)

        error_result = {
            "status": "error",
            "message": str(e),
            "traceback": tb,
        }
        json.dump(error_result, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return 1


if __name__ == "__main__":
    sys.exit(main())
