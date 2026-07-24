#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

PROTOCOL_VERSION = "ct-lung-skill-json-v1"


def get_script_path() -> Path:
    return Path(__file__).resolve()


def get_skill_root() -> Path:
    return get_script_path().parent.parent


def get_venv_path() -> Path:
    return get_skill_root() / ".venv"


def get_venv_python() -> Path:
    return get_venv_path() / "bin" / "python"


def log(message: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def log_step(title: str) -> None:
    log(f"==== {title} ====")


def run_command(cmd, cwd=None, env=None, timeout=None):
    result = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout
    )
    return result


def run_command_with_output(cmd, cwd=None, env=None):
    """执行命令并实时显示输出"""
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    for line in iter(process.stdout.readline, ""):
        if line:
            print(line.rstrip(), flush=True)
    process.wait()
    return process.returncode


def init_venv() -> bool:
    skill_root = get_skill_root()
    venv_path = get_venv_path()

    log_step("初始化 Python 环境")

    result = run_command(["which", "uv"])
    if result.returncode != 0:
        log("错误：未找到 uv 命令。请确保已安装 uv。")
        return False

    if not venv_path.exists():
        log("创建 .venv 环境...")
        log("正在执行: uv venv .venv --python 3.11.14")
        ret = run_command_with_output(["uv", "venv", str(venv_path), "--python", "3.11.14"])
        if ret != 0:
            log("创建 venv 失败")
            return False
        log(".venv 环境创建成功")
    else:
        log(".venv 已存在")

    venv_python = get_venv_python()

    log("安装依赖包...")
    log("正在执行: uv pip install (固定版本)")
    ret = run_command_with_output([
        "uv", "pip", "install",
        "numpy==2.2.6",
        "pandas==2.3.3",
        "scikit-learn==1.7.2",
        "scipy==1.16.3",
        "xgboost==3.2.0",
        "joblib",
        "--python", str(venv_python)
    ])
    if ret != 0:
        log("安装依赖包失败")
        return False
    log("依赖包安装成功")

    return True


def check_venv_ready() -> bool:
    venv_python = get_venv_python()
    if not venv_python.exists():
        return False
    result = run_command([str(venv_python), "-c", "import pandas; import sklearn; import xgboost; import joblib"])
    return result.returncode == 0


def ensure_venv() -> bool:
    if check_venv_ready():
        log(".venv 环境已就绪")
        return True
    return init_venv()


def validate_inputs(args):
    input_path = Path(args.input_file) if args.input_file else (Path(args.input) if args.input else None)

    if input_path and input_path.exists():
        if not input_path.is_file():
            raise ValueError(f"输入路径不是文件: {input_path}")
    return input_path


def load_cli_data(args):
    if args.input_file:
        with open(args.input_file) as f:
            return json.load(f)
    if args.input:
        return json.loads(args.input)
    if not sys.stdin.isatty():
        return json.load(sys.stdin)
    raise SystemExit("Provide --input, --input-file, or JSON via stdin.")


def run_prediction(venv_python: Path, model: str, data: dict, unavailable_features: list | None, input_path: Path | None) -> dict:
    service_script = get_skill_root() / "service.py"

    cmd = [str(venv_python), str(service_script), "--model", model]

    if input_path and input_path.exists():
        cmd.extend(["--input-file", str(input_path)])
    else:
        cmd.extend(["--input", json.dumps(data, ensure_ascii=False)])

    if unavailable_features:
        cmd.extend(["--unavailable-features", json.dumps(unavailable_features, ensure_ascii=False)])

    command_txt = " ".join(cmd)
    log_step("执行预测")
    log(f"执行命令: {command_txt}")
    log("=" * 60)

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        start_new_session=True,
    )

    output_lines = []

    for line in iter(process.stdout.readline, ""):
        if line:
            print(line, end="", flush=True)
            output_lines.append(line.rstrip())
    process.wait()

    log("=" * 60)
    log(f"预测进程已结束，返回码 = {process.returncode}")

    if process.returncode != 0:
        error_output = "\n".join(output_lines)
        raise RuntimeError(f"预测失败，返回码 {process.returncode}\n{error_output}")

    # 解析 JSON 输出
    # service.py 输出中可能混杂 sklearn InconsistentVersionWarning 等警告，
    # 找到 "protocol_version" 所在行（属于外层 JSON），回溯到其前的 "{" 开始解析。
    stdout_content = "\n".join(output_lines)

    result_json = None
    proto_pos = stdout_content.find('"protocol_version"')
    if proto_pos != -1:
        # 回溯找到离 "protocol_version" 最近的 "{"，即外层 JSON 起始
        json_start = stdout_content.rfind("{", 0, proto_pos)
        if json_start != -1:
            json_str = stdout_content[json_start:]
            try:
                result_json = json.loads(json_str)
            except json.JSONDecodeError:
                pass

    if result_json is None:
        raise RuntimeError("未能解析预测结果 JSON")

    return result_json


def parse_args():
    parser = argparse.ArgumentParser(
        description="CT Lung MPR Prediction CLI"
    )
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

    if args.input_file and args.input:
        raise ValueError("不能同时指定 --input 和 --input-file")

    return args


def main() -> int:
    args = parse_args()

    try:
        log_step("检查并初始化 Python 环境")
        if not ensure_venv():
            log("环境初始化失败")
            return 1

        venv_python = get_venv_python()

        input_path = validate_inputs(args)
        data = None if input_path and input_path.exists() else load_cli_data(args)
        unavailable_features = json.loads(args.unavailable_features) if args.unavailable_features else None

        result = run_prediction(venv_python, args.model, data, unavailable_features, input_path)

        payload = {"protocol_version": PROTOCOL_VERSION, **result}
        json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
        print()

        return 0

    except Exception as e:
        log("脚本执行异常。")
        log(str(e))
        traceback_text = traceback.format_exc()
        print(traceback_text, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
