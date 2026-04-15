# BioASQ BioNNE 语义重叠

这个子项目用于估计 `BioNNE` 训练集与测试集之间的语义重叠程度。它不是做字符串级完全重复统计，而是基于句向量相似度评估“是否存在高语义接近样本”。

## 方法概览

- 读取最终保留的 `Train.txt` 和 `Test.txt`
- 对文本做轻量清洗、停用词过滤和术语保留
- 使用句向量模型编码文本片段
- 计算测试样本与训练样本之间的最大余弦相似度
- 输出语义重叠统计、相似度分布图和报告文件

## 保留文件

- `test.py`：主脚本
- `Train.txt`：最终训练文本
- `Test.txt`：最终测试文本
- `reports/`：运行后生成的结果目录

## 运行

```bash
python "Bioasq-任务BioNNE_语义重叠/test.py"
```

## 输出

运行后会生成 `reports/`，包含：

- `summary.json`
- `summary.md`
- `overlap_breakdown.png`
- `score_distribution.png`
- `threshold_band_breakdown.png`

## 说明

这里只保留最终实验所需的数据和脚本，中间的数据合并与清洗目录已经移除。
