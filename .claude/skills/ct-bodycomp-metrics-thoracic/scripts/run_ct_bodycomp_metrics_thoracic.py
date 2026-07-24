#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd

LABEL_NAMES = {
    0: ("背景（空气等）", "background"),
    1: ("骨骼肌", "Muscle"),
    2: ("肌间脂肪", "IMAT"),
    3: ("内脏脂肪", "VAT"),
    4: ("皮下脂肪", "SAT"),
    5: ("骨骼", "Bone"),
}


def _label_col(label: int, suffix: str) -> str:
    """生成带标签含义的列名，格式：标签X-中文名-英文名-suffix"""
    cn, en = LABEL_NAMES[label]
    return f"标签{label}-{cn}-{en} {suffix}"


def get_voxel_volume(nib_img: nib.Nifti1Image) -> float:
    """
    计算单个体素体积（mm³），基于 affine 推断 spacing。
    """
    affine = nib_img.affine
    x_spacing = np.linalg.norm(affine[:3, 0])
    y_spacing = np.linalg.norm(affine[:3, 1])
    z_spacing = np.linalg.norm(affine[:3, 2])
    return float(x_spacing * y_spacing * z_spacing)


def parse_thoracic_level(level: str) -> int:
    """
    将胸椎节段字符串解析为数字。

    例如：
        T1  -> 1
        T12 -> 12
    """
    if not isinstance(level, str):
        raise ValueError(f"胸椎节段必须是字符串，例如 T1 / T12，收到: {level}")

    level = level.strip().upper()
    if not level.startswith("T"):
        raise ValueError(f"胸椎节段格式错误，应为 T1~T12，收到: {level}")

    num_part = level[1:]
    if not num_part.isdigit():
        raise ValueError(f"胸椎节段格式错误，应为 T1~T12，收到: {level}")

    value = int(num_part)
    if not (1 <= value <= 12):
        raise ValueError(f"胸椎节段超出范围，应为 T1~T12，收到: {level}")

    return value


def thoracic_level_to_label(level: str) -> int:
    """
    将胸椎节段映射为脊柱 mask 中的标签值。

    固定映射关系：
        T1  -> 18
        T2  -> 17
        T3  -> 16
        T4  -> 15
        T5  -> 14
        T6  -> 13
        T7  -> 12
        T8  -> 11
        T9  -> 10
        T10 -> 9
        T11 -> 8
        T12 -> 7

    公式：
        label = 19 - thoracic_index
    """
    thoracic_idx = parse_thoracic_level(level)
    return 19 - thoracic_idx


def get_label_range_from_thoracic_range(
    thoracic_start: str,
    thoracic_end: str,
) -> Tuple[int, int, int, int]:
    """
    根据胸椎范围（如 T1~T12、T4~T10）得到对应标签范围。

    返回：
        start_idx: 起始胸椎编号（如 T4 -> 4）
        end_idx:   结束胸椎编号（如 T10 -> 10）
        min_label: 对应最小标签值
        max_label: 对应最大标签值
    """
    start_idx = parse_thoracic_level(thoracic_start)
    end_idx = parse_thoracic_level(thoracic_end)

    if start_idx > end_idx:
        raise ValueError(
            f"胸椎范围不合法：起始节段不能大于结束节段，收到 {thoracic_start} -> {thoracic_end}"
        )

    start_label = thoracic_level_to_label(thoracic_start)
    end_label = thoracic_level_to_label(thoracic_end)

    min_label = min(start_label, end_label)
    max_label = max(start_label, end_label)

    return start_idx, end_idx, min_label, max_label


def crop_z_axis_by_label_range(
    spine_mask_data: np.ndarray,
    min_label: int,
    max_label: int,
) -> Tuple[int, int]:
    """
    根据脊柱标签值范围确定 Z 轴裁剪范围。

    :param spine_mask_data: 脊柱 mask 数据，形状应为 (H, W, Z)
    :param min_label: 最小标签值
    :param max_label: 最大标签值
    :return: Z 轴起始索引、Z 轴结束索引

    若未找到目标标签范围，对应病例直接失败。
    """
    valid_slices: List[int] = []

    for z in range(spine_mask_data.shape[2]):
        slice_data = spine_mask_data[:, :, z]
        if np.any((slice_data >= min_label) & (slice_data <= max_label)):
            valid_slices.append(z)

    if not valid_slices:
        raise ValueError(
            f"未找到目标胸椎范围对应的脊柱标签切片，标签范围为 {min_label}~{max_label}"
        )

    z_start_idx = min(valid_slices)
    z_end_idx = max(valid_slices)
    return z_start_idx, z_end_idx


def calculate_all_metrics(
    ct_data: np.ndarray,
    mask_0_5_data: np.ndarray,
    voxel_volume: float,
) -> Dict[str, float]:
    """
    计算所有指标：
    1. 各标签体积（cm³）
    2. 各类体素/体积比值
    3. 各标签 HU 均值 / 标准差
    4. 复合指标
    """
    metrics: Dict[str, float] = {}
    voxel_count = {label: int(np.sum(mask_0_5_data == label)) for label in range(6)}

    # 1. 基础体积指标（cm³）
    for label in range(6):
        volume_cm3 = voxel_count[label] * voxel_volume / 1000.0
        metrics[_label_col(label, "(cm³)")] = volume_cm3

    # 2. 体素数量 / 体积比值
    metrics["标签2/标签3体素比值"] = (
        voxel_count[2] / voxel_count[3] if voxel_count[3] != 0 else np.nan
    )

    sum_2_4 = voxel_count[2] + voxel_count[4]
    metrics["标签2/(标签2+标签4)体素比值"] = (
        voxel_count[2] / sum_2_4 if sum_2_4 != 0 else np.nan
    )

    for label in [1, 2, 3, 4]:
        vol5 = metrics[_label_col(5, "(cm³)")]
        metrics[f"标签{label}/标签5体积比值"] = (
            metrics[_label_col(label, "(cm³)")] / vol5 if vol5 != 0 else np.nan
        )

    for label in [2, 3, 4]:
        metrics[f"标签{label}/标签1体素比值"] = (
            voxel_count[label] / voxel_count[1] if voxel_count[1] != 0 else np.nan
        )

    sum_2_4_vox = voxel_count[2] + voxel_count[4]
    metrics["标签3/(标签2+标签4)体素比值"] = (
        voxel_count[3] / sum_2_4_vox if sum_2_4_vox != 0 else np.nan
    )

    # 3. HU 均值 / 标准差
    for label in range(1, 6):
        label_mask = (mask_0_5_data == label)
        if voxel_count[label] > 0:
            hu_values = ct_data[label_mask]
            metrics[f"标签{label}HU均值"] = float(np.mean(hu_values))
            metrics[f"标签{label}HU标准差"] = float(np.std(hu_values))
        else:
            metrics[f"标签{label}HU均值"] = np.nan
            metrics[f"标签{label}HU标准差"] = np.nan

    # 4. 复合指标
    metrics["标签1体积×HU均值"] = (
        metrics[_label_col(1, "(cm³)")] * metrics["标签1HU均值"]
        if not np.isnan(metrics["标签1HU均值"])
        else np.nan
    )

    metrics["标签2+3+4体积总和(cm³)"] = (
        metrics[_label_col(2, "(cm³)")]
        + metrics[_label_col(3, "(cm³)")]
        + metrics[_label_col(4, "(cm³)")]
    )

    return metrics


def is_nifti_file(path: Path) -> bool:
    """
    判断文件是否为 .nii 或 .nii.gz
    """
    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def list_nifti_files(directory: Path) -> List[str]:
    """
    列出目录下所有 NIfTI 文件文件名（仅文件名，不含路径）。
    """
    if not directory.exists():
        raise FileNotFoundError(f"目录不存在：{directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"路径不是目录：{directory}")

    files = [p.name for p in directory.iterdir() if p.is_file() and is_nifti_file(p)]
    return sorted(files)


def check_same_shape(
    ct_data: np.ndarray,
    mask05_data: np.ndarray,
    spine_data: np.ndarray,
) -> None:
    """
    检查三份数据 shape 是否一致。
    """
    if ct_data.shape != mask05_data.shape or ct_data.shape != spine_data.shape:
        raise ValueError(
            f"shape 不一致：CT={ct_data.shape}, bodycomp={mask05_data.shape}, spine={spine_data.shape}"
        )


def check_affine_close(
    ct_img: nib.Nifti1Image,
    mask05_img: nib.Nifti1Image,
    spine_img: nib.Nifti1Image,
    atol: float = 1e-3,
    rtol: float = 1e-5,
) -> None:
    """
    检查三份图像 affine 是否近似一致。

    判定规则：
    - 使用 np.allclose 比较 affine
    - 允许少量浮点误差
    - 若超过容差，则判定为空间不一致并报错失败
    """
    ct_aff = ct_img.affine
    mask05_aff = mask05_img.affine
    spine_aff = spine_img.affine

    if not np.allclose(ct_aff, mask05_aff, atol=atol, rtol=rtol):
        raise ValueError(
            "CT 与 bodycomp mask 的 affine 不一致\n"
            f"CT affine:\n{ct_aff}\n"
            f"bodycomp affine:\n{mask05_aff}"
        )

    if not np.allclose(ct_aff, spine_aff, atol=atol, rtol=rtol):
        raise ValueError(
            "CT 与 spine mask 的 affine 不一致\n"
            f"CT affine:\n{ct_aff}\n"
            f"spine affine:\n{spine_aff}"
        )


def process_single_case(
    ct_path: Path,
    mask05_path: Path,
    spine_path: Path,
    thoracic_start: str,
    thoracic_end: str,
) -> Dict[str, float]:
    """
    处理单个病例，返回该病例全部指标。
    """
    ct_img = nib.load(str(ct_path))
    mask05_img = nib.load(str(mask05_path))
    spine_img = nib.load(str(spine_path))

    ct_data = ct_img.get_fdata()
    mask05_data = mask05_img.get_fdata().astype(np.int32)
    spine_data = spine_img.get_fdata().astype(np.int32)

    if ct_data.ndim != 3 or mask05_data.ndim != 3 or spine_data.ndim != 3:
        raise ValueError(
            f"只支持 3D NIfTI：CT ndim={ct_data.ndim}, bodycomp ndim={mask05_data.ndim}, spine ndim={spine_data.ndim}"
        )

    check_same_shape(ct_data, mask05_data, spine_data)
    check_affine_close(ct_img, mask05_img, spine_img)

    start_idx, end_idx, min_label, max_label = get_label_range_from_thoracic_range(
        thoracic_start=thoracic_start,
        thoracic_end=thoracic_end,
    )

    z_start, z_end = crop_z_axis_by_label_range(
        spine_mask_data=spine_data,
        min_label=min_label,
        max_label=max_label,
    )

    mask05_cropped = mask05_data[:, :, z_start:z_end + 1]
    ct_cropped = ct_data[:, :, z_start:z_end + 1]

    voxel_volume = get_voxel_volume(ct_img)
    metrics = calculate_all_metrics(ct_cropped, mask05_cropped, voxel_volume)

    metrics["文件名"] = ct_path.name
    metrics["胸椎起始"] = f"T{start_idx}"
    metrics["胸椎结束"] = f"T{end_idx}"
    metrics["对应最小标签"] = min_label
    metrics["对应最大标签"] = max_label
    metrics["Z起始索引"] = z_start
    metrics["Z结束索引"] = z_end

    return metrics


def build_output_paths(output_dir: Path) -> Tuple[Path, Path]:
    """
    在输出目录中构建固定输出文件路径。
    """
    xlsx_path = output_dir / "ct_bodycomp_metrics_thoracic.xlsx"
    csv_path = output_dir / "ct_bodycomp_metrics_thoracic.csv"
    return xlsx_path, csv_path


def process_all_files(
    ct_dir: Path,
    mask_0_5_dir: Path,
    spine_mask_dir: Path,
    output_dir: Path,
    thoracic_start: str,
    thoracic_end: str,
) -> int:
    """
    批量处理目录中所有病例，并同时输出 xlsx 与 csv。

    返回值：
        0 -> 全部成功
        1 -> 存在失败
    """
    ct_files = list_nifti_files(ct_dir)
    if not ct_files:
        print(f"[ERROR] CT 目录中未找到 .nii / .nii.gz 文件：{ct_dir}")
        return 1

    if not mask_0_5_dir.exists() or not mask_0_5_dir.is_dir():
        print(f"[ERROR] 体成分 mask 目录不存在或不是目录：{mask_0_5_dir}")
        return 1

    if not spine_mask_dir.exists() or not spine_mask_dir.is_dir():
        print(f"[ERROR] 脊柱 mask 目录不存在或不是目录：{spine_mask_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path, csv_path = build_output_paths(output_dir)

    all_results: List[Dict[str, float]] = []
    failed_cases: List[Tuple[str, str]] = []

    for file_name in ct_files:
        print(f"[INFO] 正在处理：{file_name}")

        ct_path = ct_dir / file_name
        mask05_path = mask_0_5_dir / file_name
        spine_path = spine_mask_dir / file_name

        try:
            for p in [ct_path, mask05_path, spine_path]:
                if not p.exists():
                    raise FileNotFoundError(f"文件缺失：{p}")

            metrics = process_single_case(
                ct_path=ct_path,
                mask05_path=mask05_path,
                spine_path=spine_path,
                thoracic_start=thoracic_start,
                thoracic_end=thoracic_end,
            )
            all_results.append(metrics)

        except Exception as e:
            error_msg = str(e)
            failed_cases.append((file_name, error_msg))
            print(f"[ERROR] 处理失败：{file_name} -> {error_msg}")

    if not all_results:
        print("[ERROR] 无有效数据可输出，未生成结果表")
        return 1

    df = pd.DataFrame(all_results)
    df = df.set_index("文件名")

    # 同时输出 xlsx 和 csv
    df.to_excel(xlsx_path, na_rep="NaN")
    df.to_csv(csv_path, encoding="utf-8-sig", na_rep="NaN")

    print(f"[INFO] 已生成 Excel：{xlsx_path}")
    print(f"[INFO] 已生成 CSV：{csv_path}")

    if failed_cases:
        print("\n[ERROR] 以下病例处理失败：")
        for case_name, reason in failed_cases:
            print(f"  - {case_name}: {reason}")
        print("\n[ERROR] 本次批处理存在失败病例，整体应判定为失败")
        return 1

    print("\n[INFO] 所有病例处理完成且全部成功，整体判定为成功")
    return 0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "根据胸椎节段范围（T1~T12）裁剪 CT / 体成分 mask，"
            "并批量计算体成分指标，同时输出 Excel 与 CSV 汇总表"
        )
    )
    parser.add_argument("--ct-dir", required=True, help="CT 原图目录")
    parser.add_argument("--mask-0-5-dir", required=True, help="体成分 mask 目录（标签 0~5）")
    parser.add_argument("--spine-mask-dir", required=True, help="脊柱 mask 目录（用于胸椎范围裁剪）")
    parser.add_argument("--output-dir", required=True, help="输出目录，脚本会同时生成 .xlsx 和 .csv")
    parser.add_argument(
        "--thoracic-start",
        default="T1",
        help="胸椎起始节段，默认 T1，例如 T1 / T4 / T8",
    )
    parser.add_argument(
        "--thoracic-end",
        default="T12",
        help="胸椎结束节段，默认 T12，例如 T12 / T10 / T6",
    )
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    exit_code = process_all_files(
        ct_dir=Path(args.ct_dir),
        mask_0_5_dir=Path(args.mask_0_5_dir),
        spine_mask_dir=Path(args.spine_mask_dir),
        output_dir=Path(args.output_dir),
        thoracic_start=args.thoracic_start,
        thoracic_end=args.thoracic_end,
    )

    sys.exit(exit_code)


if __name__ == "__main__":
    main()