# 患者真实标签数据

本目录中的两个 PyTorch 文件把热力图结果中的16个单指标真实标签合并为患者级
矩阵，并加入健康诊断结果中的患者整体健康标签：

- `internal_validation.pt`：内部验证集，对应
  `diagnosis/calibration_predictions.pt`；
- `external_validation.pt`：外部验证集，对应
  `diagnosis/test_predictions.pt`。

`.pt` 文件由 `data_prepare/merge_indicator_ground_truth.py` 生成。数据文件本身被
Git忽略，本文档保留在仓库中。

## 字段

| 字段 | 类型与形状 | 含义 |
|---|---|---|
| `format` | `str` | 文件格式标识，当前为 `patient-indicator-ground-truth-v1` |
| `split` | `str` | `internal_validation` 或 `external_validation` |
| `source_row` | `int64 [N]` | 患者在原始 Parquet 中的行号，也是本文件中的患者标识 |
| `labels` | `int8 [N, 16]` | 每位患者每个指标的真实标签；0为正常，1为异常 |
| `indicators` | `tuple[str, ...]` | `labels` 第二维对应的16个指标及其固定顺序 |
| `indicator_to_index` | `dict[str, int]` | 指标名到 `labels` 列号的映射 |
| `overall_health_label` | `int8 [N]` | 患者整体标签；全部16项为0时是0，任意一项为1时是1 |
| `overall_valid_label` | `bool [N]` | 整体标签是否有效；当前两个文件中均全部为 `True` |
| `age` | `int16 [N]` | 患者年龄 |
| `sex` | `uint8 [N]` | 原始性别0/1编码；文件不假设0/1对应的具体性别 |
| `label_encoding` | `dict` | 单指标标签0/1的含义 |
| `overall_label_encoding` | `dict` | 整体健康标签0/1的含义 |
| `sex_encoding` | `str` | 性别编码说明 |
| `source_files` | `dict[str, str]` | 每个指标标签所取自的热力图 `.pt` 文件 |
| `source_parquet_by_indicator` | `dict[str, str\|None]` | 各指标源文件记录的原始 Parquet 路径 |
| `overall_label_source_file` | `str` | `overall_health_label` 所取自的诊断结果文件 |

指标顺序为：

```text
result_alt, result_bmi, result_fbg, result_hb,
result_hba1c, result_hct, result_hdl_c, result_rbc,
result_scr, result_tg, result_wbc, result_ldl_c,
result_plt, result_tc, result_ua, result_urea
```

## 读取示例

```python
import torch

data = torch.load(
    "gt_data/internal_validation.pt",
    map_location="cpu",
    weights_only=True,
)

# 第一个患者的16项真实标签
patient_labels = dict(zip(data["indicators"], data["labels"][0].tolist()))

print("source_row:", int(data["source_row"][0]))
print("各指标标签:", patient_labels)
print("整体健康标签:", int(data["overall_health_label"][0]))
print("年龄:", int(data["age"][0]))
print("性别编码:", int(data["sex"][0]))
```

## 重新生成

在项目根目录运行：

```bash
python data_prepare/merge_indicator_ground_truth.py
```

生成时会验证：同一 split 的16个指标具有相同患者顺序、年龄和性别；ResNet与
RETFound中的真实标签一致；诊断文件与指标矩阵的 `source_row` 一致；患者整体
标签等于16项指标标签的逻辑“或”。
