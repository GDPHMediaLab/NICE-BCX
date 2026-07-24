---
name: ct-bodycomp-metrics-thoracic
type: analysis
version: 1.0.1
author: MetaAI
description: 基于患者 PRE/POST CT、体成分 mask 和脊柱 mask，按胸椎范围 T1-T12 或指定子区间计算体成分定量指标；当任务涉及体成分指标、SMVI/VFVI/SAVI、胸椎范围分析、CSV/XLSX 指标表时加载此技能。
---

# ct-bodycomp-metrics-thoracic

## 核心规则

这是患者级下游 Skill，依赖上游分割结果。

本 Skill 是**脚本执行型指标计算 Skill**。ClaudeCode 只能负责任务编排、直接调用 wrapper 脚本、检查 `manifest.json`、读取脚本生成的 CSV/XLSX 并汇报结果；不得自己计算、估算、编造或从日志中推断任何体成分指标。

所有标签体积、比例、HU 均值/标准差、SMVI/VFVI/SAVI 等指标值，必须来自本 Skill 生成的正式输出文件：

```text
{run_dir}/{phase}_body_composition_metrics.csv
{run_dir}/{phase}_body_composition_metrics.xlsx
```

如果 CSV/XLSX 不存在、为空、或 `manifest.status` 不是 `success`，必须报告任务未完成或失败，不得用人工阅读 CT/mask、日志文本、文件名或历史记忆补算指标。

> 下文命令中的 `scripts/...` 路径均相对本 Skill 根目录（即本 SKILL.md 所在目录）。

直接调用 wrapper 脚本，不要直接调用 `scripts/run_ct_bodycomp_metrics_thoracic.py`：

```bash
python scripts/ct_bodycomp_metrics_thoracic_wrapper.py \
  --run-dir <run_dir> \
  --pre-ct <pre_ct.nii.gz> \
  --pre-body-composition-mask <pre_bc.nii.gz> \
  --pre-spine-mask <pre_spine.nii.gz> \
  --post-ct <post_ct.nii.gz> \
  --post-body-composition-mask <post_bc.nii.gz> \
  --post-spine-mask <post_spine.nii.gz>
```

`--run-dir` 为输出目录（任意路径，自动创建）。`--run-id` 可选，未提供时自动按 `YYYYMMDD_HHMMSS_ct_bodycomp_metrics_thoracic` 生成。`--patient-id` 可选，仅写入 manifest 便于追踪。

wrapper 会：校验输入文件存在 → 整理同名输入目录并调用原始脚本 → 持续写入 `manifest.json`、日志和正式输出。

## 输入依赖

直接通过 CLI 参数传入，每个 phase 需要三个文件：

| 参数 | 含义 |
| --- | --- |
| `--<phase>-ct` | CT 图像 |
| `--<phase>-body-composition-mask` | 体成分分割 mask（标签 0-5） |
| `--<phase>-spine-mask` | 脊柱分割 mask（用于定位胸椎范围） |

`<phase>` 为 `pre` 或 `post`。如果缺少 body composition mask 或 spine mask，应先运行对应的上游分割 Skill，拿到文件路径后再作为参数传入。

胸椎范围默认 T1–T12，可用 `--thoracic-start` / `--thoracic-end` 指定子区间。

## 默认调用

默认处理 PRE 和 POST（`--phase both`）：

```bash
python scripts/ct_bodycomp_metrics_thoracic_wrapper.py \
  --run-dir <run_dir> \
  --pre-ct <pre_ct.nii.gz> --pre-body-composition-mask <pre_bc.nii.gz> --pre-spine-mask <pre_spine.nii.gz> \
  --post-ct <post_ct.nii.gz> --post-body-composition-mask <post_bc.nii.gz> --post-spine-mask <post_spine.nii.gz>
```

只处理单个 phase：

```bash
python scripts/ct_bodycomp_metrics_thoracic_wrapper.py \
  --run-dir <run_dir> --phase pre \
  --pre-ct <pre_ct.nii.gz> --pre-body-composition-mask <pre_bc.nii.gz> --pre-spine-mask <pre_spine.nii.gz>
```

指定胸椎范围：

```bash
python scripts/ct_bodycomp_metrics_thoracic_wrapper.py \
  --run-dir <run_dir> --thoracic-start T4 --thoracic-end T10 \
  --pre-ct ... --pre-body-composition-mask ... --pre-spine-mask ... \
  --post-ct ... --post-body-composition-mask ... --post-spine-mask ...
```

## 输出规则

正式输出写入 `--run-dir`：

```text
{run_dir}/pre_body_composition_metrics.csv
{run_dir}/pre_body_composition_metrics.xlsx
{run_dir}/post_body_composition_metrics.csv
{run_dir}/post_body_composition_metrics.xlsx
{run_dir}/manifest.json
{run_dir}/logs/
```

内部输入组织和原始脚本输出写入 `{run_dir}/_internal/`，只用于调试，不作为正式输出展示。

下游 Skill 需要这些指标时，直接读取上述 CSV 路径并作为参数传入：
- `ct_lung_mpr_predict`：`--pre-metrics-csv` / `--post-metrics-csv`
- `ct_body_composition_type_classifier`：`--pre-metrics-csv` / `--post-metrics-csv`

## manifest 规则

任务状态只以 `{run_dir}/manifest.json` 为准。

有效状态：`running` / `success` / `failed` / `cancelled`。

汇报结果时必须读取 `manifest.json`，并只依据 `manifest.outputs` 汇报正式结果。

## 指标内容

原始脚本在指定胸椎范围内计算：

1. 标签 0-5 体积。
2. 标签间体素/体积比值。
3. 标签 1-5 HU 均值和标准差。
4. 骨骼肌体积乘 HU 均值。
5. 总脂肪体积。

体成分标签：

| 标签 | 含义 | 英文 |
| --- | --- | --- |
| 0 | 背景 | background |
| 1 | 骨骼肌 | Muscle |
| 2 | 肌间脂肪 | IMAT |
| 3 | 内脏脂肪 | VAT |
| 4 | 皮下脂肪 | SAT |
| 5 | 骨骼 | Bone |

## 成功判定

满足以下条件才算成功：

1. `manifest.status` 为 `success`。
2. 对应 phase 的 CSV 和 XLSX 都存在。
3. 输出文件大小大于 0。
4. 正式输出位于本次 `run_dir` 根目录。
5. 正式输出没有指向 `_internal`。

失败时不得伪造指标表，不得把任务描述为成功。
