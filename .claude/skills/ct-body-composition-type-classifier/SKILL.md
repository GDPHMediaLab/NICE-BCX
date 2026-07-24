---
name: ct-body-composition-type-classifier
type: analysis
version: 1.0.1
author: MetaAI
description: 基于患者性别、身高以及 PRE/POST 胸椎体成分指标 CSV，严格调用脚本输出 SMVI、VAVI/VFVI、SAVI 的 Type I-VI 分型；当任务涉及体成分分型、Type I-VI、SMVI/VAVI/SAVI 分型时加载此技能。
---

# ct-body-composition-type-classifier

## 核心规则

这是患者级下游规则计算 Skill，依赖 `ct_bodycomp_metrics_thoracic` 已经生成的 PRE/POST 指标 CSV。

本 Skill 是**脚本执行型 Type 分型 Skill**。ClaudeCode 只能负责任务编排、直接调用 wrapper 脚本、检查 `manifest.json`、读取脚本生成的 JSON 并汇报结果；不得自己计算、估算、编造或从 CSV/日志中手动推断 Type I-VI。

> 下文命令中的 `scripts/...` 路径均相对本 Skill 根目录（即本 SKILL.md 所在目录）。

直接调用 wrapper 脚本，不要直接调用 `scripts/run_classify.py`：

```bash
python scripts/ct_body_composition_type_classifier_wrapper.py \
  --run-dir <run_dir> \
  --sex male --height-cm 170 \
  --pre-metrics-csv <pre_metrics.csv> \
  --post-metrics-csv <post_metrics.csv>
```

`--run-dir` 为输出目录（任意路径，自动创建）。`--run-id` 可选，未提供时自动按 `YYYYMMDD_HHMMSS_ct_body_composition_type_classifier` 生成。`--patient-id` 可选。本 Skill 只支持 paired PRE/POST 分型，因此只支持 `--phase both`。

wrapper 会从 CLI 参数读取性别、身高、PRE/POST 指标 CSV，派生 SMVI/VAVI/SAVI 输入值并调用原始分类脚本，写入 `manifest.json`、日志和正式输出。

## 输入依赖

| 参数 | 含义 | 来源 |
| --- | --- | --- |
| `--sex` | 性别 | 临床信息 |
| `--height-cm` | 身高 (cm) | 临床信息 |
| `--pre-metrics-csv` | PRE 体成分指标 CSV | `ct_bodycomp_metrics_thoracic` 产出 |
| `--post-metrics-csv` | POST 体成分指标 CSV | `ct_bodycomp_metrics_thoracic` 产出 |

如果缺少 PRE/POST 体成分指标 CSV，应先运行 `ct_bodycomp_metrics_thoracic`，拿到产出的 CSV 路径后再作为参数传入。

## 指标派生

wrapper 从 `ct_bodycomp_metrics_thoracic` CSV 中读取：

```text
标签1-骨骼肌-Muscle (cm³)
标签3-内脏脂肪-VAT (cm³)
标签4-皮下脂肪-SAT (cm³)
```

并按患者身高换算：

```text
SMVI = Muscle volume cm³ / height_m²
VAVI = VAT volume cm³ / height_m²
SAVI = SAT volume cm³ / height_m²
```

其中 `VAVI` 与旧称 `VFVI` 视为同一概念，正式 JSON 中统一使用 `VAVI`。

## Type I-VI 判定规则

原始脚本按 sex-specific cutoff 和变化率阈值执行规则分型。

基线 cutoff：

| 指标 | 男性 cutoff | 女性 cutoff |
| --- | ---: | ---: |
| SMVI | 1249 | 967 |
| VAVI | 301 | 301 |
| SAVI | 982 | 1369 |

变化率：

```text
(post - pre) / pre * 100
```

变化分类：

| 指标 | decrease | stable | increase |
| --- | --- | --- | --- |
| SMVI | < -5% | -5% 到 5% | > 5% |
| VAVI | < -10% | -10% 到 10% | > 10% |
| SAVI | < -10% | -10% 到 10% | > 10% |

Type 映射：

| 基线类别 | 变化类别 | Type |
| --- | --- | --- |
| below cutoff | decrease | Type I |
| below cutoff | stable | Type II |
| below cutoff | increase | Type III |
| at/above cutoff | decrease | Type IV |
| at/above cutoff | stable | Type V |
| at/above cutoff | increase | Type VI |

## 输出规则

正式输出写入 `--run-dir`：

```text
{run_dir}/body_composition_type_classification.json
{run_dir}/manifest.json
{run_dir}/logs/
```

内部输入组织写入 `{run_dir}/_internal/`，只用于调试，不作为正式输出展示。

## manifest 规则

任务状态只以 `{run_dir}/manifest.json` 为准。

有效状态：`running` / `success` / `failed` / `cancelled`。

汇报结果时必须读取 `manifest.json`，并只依据 `manifest.outputs` 指向的正式 JSON 汇报分型结果。

## 成功判定

满足以下条件才算成功：

1. `manifest.status` 为 `success`。
2. `body_composition_type_classification.json` 存在且非空。
3. 原始分类脚本返回 `ok` 或 `partial_ok`。
4. 正式输出位于本次 `run_dir` 根目录。
5. 正式输出没有指向 `_internal`。

失败时不得伪造 Type，不得把任务描述为成功。
