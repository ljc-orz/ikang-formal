# 1123推理结果统计与原始检验数据导出

[evaluate_indicators.py](evaluate_indicators.py) 用于读取 `infer.py` 生成的预测文件，
统计每个生理指标在三个数据集上的 AUROC。它会合并常规指标和 extra 指标的结果，
不需要重新运行模型，也不需要 GPU。

| 简称 | 数据集 | 推理文件中的 split |
| --- | --- | --- |
| tr | 训练集 | `train` |
| iv | 内部验证集 | `internal_validation` |
| ev | 外部验证集 | `external_validation` |

## 1. 准备预测结果

程序按以下目录结构读取数据，实际根目录由命令行参数指定：

```text
/dir/
├── resnet50/
│   └── no_usex/                       ← --main-root 指向这里
│       ├── dali_balanced_tr/
│       │   ├── alt/
│       │   │   ├── result_alt.train.seed-2026.pt
│       │   │   ├── result_alt.train.seed-2027.pt
│       │   │   └── ...
│       │   ├── bmi/
│       │   └── ...
│       ├── dali_balanced_iv/
│       │   ├── alt/
│       │   └── ...
│       └── dali_balanced_ev/
│           ├── alt/
│           └── ...
└── resnet50_extra/
    └── no_usex/                       ← --extra-root 指向这里
        ├── dali_balanced_tr/
        │   ├── ldl_c/
        │   ├── plt/
        │   ├── tc/
        │   ├── ua/
        │   └── urea/
        ├── dali_balanced_iv/
        │   └── ...
        └── dali_balanced_ev/
            └── ...
```

`--main-root` 和 `--extra-root` 指向三个 split 文件夹的**上一级**，不要直接指向
`dali_balanced_tr` 或 `alt`。程序自动发现指标子目录，无需手写16个指标名。

内部验证集和外部验证集的预测文件名分别类似：

```text
result_alt.internal_validation.seed-2026.pt
result_alt.external_validation.seed-2026.pt
```

## 2. 运行命令

在项目根目录、已安装项目依赖的 Python 环境中运行。将下方 `/dir/...` 替换为
存放真实结果的路径：

```bash
python dates/1123/evaluate_indicators.py \
  --main-root /dir/resnet50/no_usex \
  --extra-root /dir/resnet50_extra/no_usex \
  --output-dir /dir/auroc_results/resnet50_no_usex \
  --seeds seq 2026 2075
```

`seq 2026 2075` 包含首尾两个数，共50个 seed。程序会依次统计每个指标的
tr、iv、ev，并在终端打印 AUROC 汇总。

如果换成 RETFound，只需替换两个输入根目录和输出目录。不同骨干或实验应使用
不同的输出目录，避免覆盖之前的统计文件。

### 如果原始 Parquet 路径已经改变

推理文件主要保存 logits，真实标签需要从原始 Parquet 中读取。程序默认使用
`.pt` 中记录的 `source_parquet` 路径；若该路径在当前机器不可用，增加这两个参数：

```bash
python dates/1123/evaluate_indicators.py \
  --main-root /dir/resnet50/no_usex \
  --extra-root /dir/resnet50_extra/no_usex \
  --main-parquet /path/to/result_merged_wide_split_50000.parquet \
  --extra-parquet /path/to/result_merged_wide_split_50000_extra.parquet \
  --output-dir /dir/auroc_results/resnet50_no_usex \
  --seeds seq 2026 2075
```

两个 Parquet 可以不同，分别提供对应指标的 `result_*` 标签列。每个参数指定的
Parquet 都用于该组的 tr、iv、ev，因此应提供包含完整划分数据的文件。

标签通过 `source_row` 按 Parquet 的原始行位置读取。请使用生成对应 WebDataset
时的原始 Parquet，或内容及行顺序一致的副本；不要先筛选某个 split、排序或重排行。

## 3. 输出文件怎么看

输出目录包含三个文件：

```text
auroc_results/resnet50_no_usex/
├── indicator_auroc.csv
├── indicator_seed_auroc.csv
└── indicator_auroc.json
```

### 汇总表：indicator_auroc.csv

通常主要查看这个文件，每行是一个指标在一个数据集上的结果。如果有16个指标、
三个 split，共48行数据。

| 字段 | 含义 |
| --- | --- |
| `group` | 指标来自 `main` 还是 `extra` 根目录 |
| `indicator` | 指标名，例如 `alt`、`ldl_c` |
| `split_alias` | `tr`、`iv` 或 `ev` |
| `patients` | 预测结果中的患者数 |
| `labeled_patients` | 标签为0或1、实际参与 AUROC 计算的患者数 |
| `negative_patients` / `positive_patients` | 有效标签中的正常人数 / 异常人数 |
| `seed_count` | 参与统计的 seed 数量，例如50 |
| `auroc_mean` | 每个 seed 单独计算 AUROC 后的均值 |
| `auroc_std` | 每个 seed 的 AUROC 的样本标准差，反映推理稳定性 |
| `auroc_ci_low` / `auroc_ci_high` | 平均 AUROC 的95% t置信区间下界 / 上界 |
| `ensemble_auroc` | 先将所有 seed 的预测概率取平均，再计算一次 AUROC |

例如，若 `auroc_mean=0.7200`、`auroc_std=0.0100`，可以写作
“AUROC 为 `0.7200 ± 0.0100`”。95% CI 单独读取两个 `auroc_ci_*` 字段。

`auroc_mean` 和 `ensemble_auroc` 计算顺序不同，因此数值可能不同。

### 逐 seed 表：indicator_seed_auroc.csv

每行对应一个指标、一个 split、一个 seed，其中 `auroc` 是该次推理的 AUROC。
16个指标、三个 split、50个 seed 时，共2,400行数据。可用于查看异常 seed 或自行画图。

### 完整结果：indicator_auroc.json

包含上述两张表的数据，同时记录输入目录、标签来源 Parquet、所用 seed、眼别
和置信区间计算方法，方便后续程序读取。

## 4. 统计口径

默认 `--eye mean`，每位患者的预测分数按以下顺序计算：

1. 对左右眼各自的原始 logit 做 sigmoid，得到预测概率。
2. 在每个 seed 内，将左右眼概率取平均，得到患者级分数。
3. 每个 seed 单独计算 AUROC，随后汇总 Mean、Std 和95% CI。
4. 将各 seed 的患者级分数取平均，另算一次 `ensemble_auroc`。

标签为0表示正常，1表示异常；其他值和缺失标签不参与 AUROC 计算。
AUROC 不需要选择分类阈值。

Std 使用样本标准差（`ddof=1`），平均 AUROC 的95% CI计算为：

```text
mean ± t(0.975, n-1) × std / sqrt(n)
```

50个 seed 时，`n=50`，t分布自由度为49。这个区间描述固定患者集合上，由随机
推理 seed 带来的平均性能不确定性，不代表患者抽样的置信区间。

## 5. 其他参数和常见问题

| 参数 | 说明 |
| --- | --- |
| `--extra-root` | 可选；省略时只统计 main 根目录中的指标 |
| `--seeds 2026 2027 2030` | 只统计指定的 seed，至少两个 |
| 不传 `--seeds` | 使用全部 seed，要求所有指标和 split 的 seed 集合一致 |
| `--eye left` | 只使用左眼概率 |
| `--eye right` | 只使用右眼概率 |
| `--split-prefix other_name` | 将 split 文件夹名称改为 `other_name_tr/iv/ev` |
| `--help` | 查看全部命令行参数 |

程序发现以下情况会明确报错：

- **缺少预测文件或 seed 不一致**：补齐推理结果，或用 `--seeds` 显式指定所有任务
  都已完成的 seed；程序不会自动丢弃缺失 seed。
- **同组不同 split 的指标集合不同**：检查该组 tr、iv、ev 是否都完成了相同指标的推理。
- **main 和 extra 中存在同名指标**：两个根目录的指标应互不重复。
- **找不到原始 Parquet**：通过 `--main-parquet`、`--extra-parquet` 指定当前路径。
- **某个指标、某个 split 只有一类有效标签**：AUROC 无法定义，需要检查真实标签和
  数据划分。

同一个指标的三个 split 应来自相同 checkpoint，且使用相同的 `transform` 设置；
程序会检查这两项是否一致。不同指标可以使用各自的 checkpoint。

## 6. 为整体健康预测和 PCA 建立统一入口

单指标 AUROC 程序直接支持 main 和 extra 两组目录。后续的
`scripts/infer/run_health_pipeline.py` 每个 split 只接受一个预测根目录，可以先用
[link_prediction_dirs.py](link_prediction_dirs.py) 将两组指标组织到统一入口：

```bash
python dates/1123/link_prediction_dirs.py \
  --main-root /dir/resnet50/no_usex \
  --extra-root /dir/resnet50_extra/no_usex \
  --output-dir /dir/combined/resnet50_no_usex
```

三个路径都由参数指定。脚本使用 Python 标准库，无需 GPU，也不需要加载 PyTorch。
请在存放真实推理结果的机器上运行。输出结构为：

```text
/dir/combined/resnet50_no_usex/
├── dali_balanced_tr/
│   ├── alt -> /dir/resnet50/no_usex/dali_balanced_tr/alt
│   ├── bmi -> /dir/resnet50/no_usex/dali_balanced_tr/bmi
│   ├── ...
│   ├── ldl_c -> /dir/resnet50_extra/no_usex/dali_balanced_tr/ldl_c
│   └── ...
├── dali_balanced_iv/    # 同样包含两组的所有指标软链接
└── dali_balanced_ev/    # 同样包含两组的所有指标软链接
```

每个指标目录整体建立绝对路径软链接；不复制或改写原始 `.pt` 文件，新增文件也会
自动在统一入口中可见。16个指标、三个 split 时，共创建48个软链接。源目录需要
保留在原位置，否则链接会失效。

同一命令可以重复执行，已指向正确源目录的链接会被跳过。如果发现同名指标冲突、
输出位置已被其他文件占用、三个 split 的指标集合不同，或某指标目录没有对应 split
的推理文件，脚本会报错。它检查目录和文件名，不检查 seed 是否齐全或 `.pt` 内容；
后续聚合程序会进一步校验。

如果文件夹前缀不是 `dali_balanced`，增加 `--split-prefix 实际前缀`，输入和输出
都使用该前缀。

随后在 `scripts/infer/run_health_pipeline.py` 中设置：

```python
FIT_PREDICTIONS_DIR = Path("/dir/combined/resnet50_no_usex/dali_balanced_tr")
INTERNAL_PREDICTIONS_DIR = Path("/dir/combined/resnet50_no_usex/dali_balanced_iv")
EXTERNAL_PREDICTIONS_DIR = Path("/dir/combined/resnet50_no_usex/dali_balanced_ev")
OUTPUT_DIR = Path("/dir/health_pipeline_output/resnet50_no_usex")

INDICATORS = (
    "alt", "bmi", "fbg", "hb", "hba1c", "hct", "hdl_c",
    "rbc", "scr", "tg", "wbc", "ldl_c", "plt", "tc", "ua", "urea",
)
```

运行聚合、PCA、健康预测，再绘制三个集合的 PCA 图：

```bash
python scripts/infer/run_health_pipeline.py

python scripts/infer/plot_health_pipeline_pca.py \
  --health-pipeline-output /dir/health_pipeline_output/resnet50_no_usex
```

软链接只统一预测文件的目录入口，`.pt` 中记录的原始 Parquet 路径仍需可访问，
以便聚合时核对患者身份、训练健康诊断时读取真实标签。详细流程见
[docs/V1.md](../../docs/V1.md)。

## 7. 从数据库补回原始数值和参考范围

[export_continuous_values.py](export_continuous_values.py) 以原训练Parquet为患者清单，
从数据库读取16项原始数值、正常上下界和单位，另存为一份供分析使用的Parquet。
不需要重建WebDataset、重新训练或重新推理。

### 数据来源

| 指标 | 默认数据库表 | 原始字段 |
| --- | --- | --- |
| 原11项 | `datas.item_merged_wide` | `itemresult_alt`、`normallowvalue_alt`、`normalhighvalue_alt`、`itemindexresultunit_alt`等带指标后缀的字段 |
| LDL-C | `datas_in_progress.lab_item_ldl_c` | `itemresult`、`normallowvalue`、`normalhighvalue`、`itemindexresultunit` |
| PLT | `datas_in_progress.lab_item_plt` | 同上 |
| TC | `datas_in_progress.lab_item_tc` | 同上 |
| UA | `datas_in_progress.lab_item_ua` | 同上 |
| UREA | `datas_in_progress.lab_item_urea` | 同上 |

以 `datas.result_merged_wide_split_50000` 为数据库中的划分主表，用 `(uid, id)`
复合键关联所有原始表。实际导出的患者和顺序由 `--reference-parquet` 指定，
不会因为数据库返回顺序不同而改变。程序只执行 `SHOW COLUMNS` 和 `SELECT`，
不会运行建表、插入、删除或更新语句。

### 运行

在能访问MySQL的机器上，先确认脚本顶部 `DB_CONFIG` 的连接设置。它沿用项目
原有导出程序的连接方式；运行环境需要 pandas、PyArrow、NumPy及PyMySQL。
缺少MySQL驱动时安装：

```bash
python -m pip install PyMySQL
```

推荐同时提供当时训练使用的原11项Parquet和extra Parquet：

```bash
python dates/1123/export_continuous_values.py \
  --reference-parquet /path/to/result_merged_wide_split_50000.parquet \
  --extra-reference-parquet /path/to/result_merged_wide_split_50000_extra.parquet \
  --output /path/to/physiology_values_and_ranges.parquet \
  --batch-size 1000
```

两个参考Parquet应当包含完整的train、internal_validation和external_validation，
并保持生成WebDataset时的原始行序。`--reference-parquet` 必须是包含原11项
`result_*` 标签的那份文件；不要传入仅包含extra标签的文件作为主参考。

`--extra-reference-parquet` 可以省略；此时仍导出16项数值和范围，但只能与主参考
文件中已有的标签比较，不会将新算的extra标签伪装成当时训练使用的旧标签。

### 输出

```text
physiology_values_and_ranges.parquet
physiology_values_and_ranges.audit.json
physiology_values_and_ranges.label_issues.csv
```

Parquet保留原参考文件全部列，补入extra参考文件的旧标签，并新增：

| 字段示例 | 含义 |
| --- | --- |
| `source_row` | 主参考Parquet的原始行位置，从0开始；可与现有推理 `.pt` 对齐 |
| `itemresult_alt` | ALT真实连续数值 |
| `normallowvalue_alt` | 该条记录的ALT正常下界 |
| `normalhighvalue_alt` | 该条记录的ALT正常上界 |
| `itemindexresultunit_alt` | 原始单位，不进行单位换算 |
| `recomputed_result_alt` | 按当前值和范围重算的标签，独立于旧的 `result_alt` |
| `raw_record_found_wide` | 是否在原11项宽表中找到对应记录 |
| `raw_record_found_ldl_c`等 | 是否在对应extra表中找到记录 |
| `regdate_wide`、`regdate_ldl_c`等 | 各来源原样保存的 `regdate`；不能直接假定为准确的采血或拍照时间 |

16项均采用同样的数值、上下界、单位和重算标签命名方式。例如LDL-C输出为
`itemresult_ldl_c`、`normallowvalue_ldl_c`、`normalhighvalue_ldl_c`、
`itemindexresultunit_ldl_c`和`recomputed_result_ldl_c`。

重算时采用含边界的正常区间：`low <= value <= high` 为0，否则为1。
缺失、非数字、非有限值或 `low > high` 的记录不强行生成0/1，重算标签保留为空。
原始字段和旧标签不改写。

`audit.json` 汇总每项的缺失数量、无效范围、单位分布和新旧标签不一致数量。
`label_issues.csv` 列出标签不一致、上下界颠倒、非数字或非有限值的具体记录。
标签不一致会保留并报告，便于检查数据库是否更新过、字段是否对应或旧标签是否有误，
不会通过覆盖旧标签来掩盖差异。

### 行序和异常情况

- 主表缺少参考患者、关联表出现重复 `(uid, id)`，或两个参考Parquet的患者行序
  不一致时，程序会停止，避免错误关联患者。
- 某个原始检验表没有对应患者时，使用LEFT JOIN保留该患者，原始字段留空，并用
  `raw_record_found_*` 和audit统计明确标记；不会删除患者或缩短输出行数。
- 默认拒绝覆盖已有结果；明确需要更新导出文件时增加 `--overwrite`。
  即使启用该选项，也禁止将输出路径设为参考Parquet本身。

如果数据库或表名不同，可使用：

```text
--base-database datas
--base-table result_merged_wide_split_50000
--wide-table item_merged_wide
--extra-database datas_in_progress
```

extra表需要改名或增减时，可重复传入 `--item TABLE=result_INDICATOR`。
一旦指定 `--item`，就使用显式列表替换默认五项。例如只补回LDL-C和UA：

```text
--item lab_item_ldl_c=result_ldl_c --item lab_item_ua=result_ua
```

### 本地验证

测试使用模拟数据库，覆盖行序恢复、闭区间边界、缺失记录、单位保存、重复关联、
旧标签不一致和只读SQL，不连接真实MySQL。所有相关代码都在 `dates/1123/`：

```bash
python -m unittest discover -s dates/1123 -p 'test_export_continuous_values.py' -v
```
