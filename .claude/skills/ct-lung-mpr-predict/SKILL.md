---
name: ct-lung-mpr-predict
type: lung
version: 1.0.1
author: MetaAI
description: 基于患者临床信息、体成分指标和肿瘤影像评分预测肺癌新辅助治疗 MPR 概率，并在完整信息可用时输出 DFS 风险；当任务涉及主 MPR/DFS 预测时加载此技能。
---

# ct-lung-mpr-predict

## 核心规则

这是患者级主预测 Skill。ClaudeCode 不得自己计算 MPR/DFS，不得直接调用 `scripts/run_predict.py`；必须调用 wrapper 脚本：

> 下文命令中的 `scripts/...` 路径均相对本 Skill 根目录（即本 SKILL.md 所在目录）。

```bash
python scripts/ct_lung_mpr_predict_wrapper.py \
  --run-dir <run_dir> \
  --sex male --age 73 --smoking-status current \
  --pathology-type squamous --pd-l1-status positive \
  --height-cm 170 \
  --pre-metrics-csv <pre_metrics.csv> \
  --post-metrics-csv <post_metrics.csv> \
  --tumor-radiomics-score-json <tumor_radiomics_mpr_result.json>
```

`--run-dir` 为输出目录（任意路径，自动创建）。`--run-id` 可选，未提供时自动按 `YYYYMMDD_HHMMSS_ct_lung_mpr_predict` 生成。`--patient-id` 可选。`--model` 默认 `auto`。

wrapper 会从 CLI 参数读取临床信息、体成分指标 CSV、肿瘤影像评分 JSON，生成模型输入并调用原始预测脚本。

## 前置依赖

最低需要患者基础临床信息：

| 参数 | 含义 | 示例值 |
| --- | --- | --- |
| `--sex` | 性别 | `male` / `female` |
| `--age` | 年龄 | `73` |
| `--smoking-status` | 吸烟状态 | `never` / `current` / `former` |
| `--pathology-type` | 病理类型 | `adeno` / `squamous` / 其它 |
| `--pd-l1-status` | PD-L1 | `positive` / `negative` / 数值 |

更完整预测还依赖（可选，缺失时作为 unknown 传入模型，不允许手工补值）：

| 参数 | 来源 |
| --- | --- |
| `--height-cm` | 临床信息 |
| `--pre-metrics-csv` / `--post-metrics-csv` | `ct_bodycomp_metrics_thoracic` 产出 |
| `--tumor-radiomics-score-json` | `ct_lung_tumor_mpr_predict` 产出 |

缺失信息时 wrapper 会把缺失字段作为 unavailable/unknown 传给模型服务。

## 输出

正式输出：

```text
{run_dir}/mpr_dfs_prediction.json
{run_dir}/manifest.json
{run_dir}/logs/
```

任务状态只看同目录 `manifest.json` 顶层 `status`。

只有 `manifest.status == success` 时，才能汇报 MPR 概率或 DFS 风险。失败时必须说明缺失信息或错误原因。
