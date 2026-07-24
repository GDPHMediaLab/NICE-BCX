#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROTOCOL_VERSION = "ct-body-composition-type-json-v1"


def get_script_path() -> Path:
    return Path(__file__).resolve()


def get_skill_root() -> Path:
    return get_script_path().parent.parent


def load_cli_data(args: list[str]) -> tuple[list[str], dict | None, Path | None]:
    forwarded = []
    input_path = None
    inline_input = None
    idx = 0
    while idx < len(args):
        arg = args[idx]
        forwarded.append(arg)
        if arg in {"--input", "-i"} and idx + 1 < len(args):
            inline_input = json.loads(args[idx + 1])
            forwarded.append(args[idx + 1])
            idx += 2
            continue
        if arg in {"--input-file", "-f"} and idx + 1 < len(args):
            input_path = Path(args[idx + 1])
            forwarded.append(args[idx + 1])
            idx += 2
            continue
        idx += 1
    return forwarded, inline_input, input_path


def main() -> int:
    forwarded, _, _ = load_cli_data(sys.argv[1:])
    service_script = get_skill_root() / "service.py"
    cmd = [sys.executable, str(service_script), *forwarded]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        sys.stdout.write(result.stdout)
    if result.returncode != 0 and result.stderr:
        sys.stderr.write(result.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
