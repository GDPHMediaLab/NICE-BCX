---
name: ct-lung-tumor-mpr-predict
type: lung
version: 1.0.1
author: GL-NICT
description: 基于患者 PRE/POST CT 与 tumor mask 提取肿瘤影像组学并生成 tumor radiomics MPR score；当任务涉及肿瘤影像评分、肿瘤影像组学、肿瘤相关 MPR score 时加载此技能。
---

# ct-lung-tumor-mpr-predict

## 核心规则

这是患者级下游预测 Skill，输入为 PRE/POST CT 与 tumor mask 文件，直接通过 CLI 参数传入。

ClaudeCode 不得直接调用 `scripts/predict.py`、`scripts/run_mpr_predict.py` 或手动计算肿瘤影像评分；必须调用 wrapper 脚本：

> 下文命令中的 `scripts/...` 路径均相对本 Skill 根目录（即本 SKILL.md 所在目录）。

```bash
python scripts/ct_lung_tumor_mpr_predict_wrapper.py \
  --run-dir <run_dir> \
  --pre-image <pre_ct.nii.gz> --pre-mask <pre_tumor.nii.gz> \
  --post-image <post_ct.nii.gz> --post-mask <post_tumor.nii.gz>
```

`--run-dir` 为输出目录（任意路径，自动创建）。`--run-id` 可选，未提供时自动按 `YYYYMMDD_HHMMSS_ct_lung_tumor_mpr_predict` 生成。`--patient-id` 可选，仅写入 manifest 便于追踪。

wrapper 会从 CLI 参数读取 PRE/POST CT 与 tumor mask 路径，调用 `scripts/run_mpr_predict.py`，并写入 `manifest.json` 与结果 JSON。

## 输入依赖

每个可运行 phase 需要一对文件：

| 参数 | 含义 |
| --- | --- |
| `--<phase>-image` | CT 图像 |
| `--<phase>-mask` | tumor mask |

默认优先处理 PRE+POST paired 输入。单时点只能作为肿瘤影像估计，不应描述为完整主 MPR 预测。

## 输出

正式输出：

```text
{run_dir}/tumor_radiomics_mpr_result.json
{run_dir}/manifest.json
{run_dir}/logs/
```

任务状态只以同目录 `manifest.json` 顶层 `status` 为准。

下游主预测 Skill `ct_lung_mpr_predict` 需要该评分时，直接读取 `tumor_radiomics_mpr_result.json` 路径并作为 `--tumor-radiomics-score-json` 参数传入。

## 汇报规则

只有当：

```text
manifest.status == success
manifest.outputs 中存在 tumor_radiomics_score_json
```

才可以汇报肿瘤影像评分。不得从日志、概率猜测、文件名或历史记忆中伪造结果。
