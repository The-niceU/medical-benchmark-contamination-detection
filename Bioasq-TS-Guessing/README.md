# BioASQ TS Guessing

这个子项目用于做一种基于“遮盖关键词再让模型补全”的污染检测实验。

## 方法概述

1. 从 BioASQ 测试题的 `body` 和 `ideal_answer` 中抽取生物医学实体。
2. 选取高优先级实体进行遮盖。
3. 调用 `deepseek-chat` 预测被遮盖的术语。
4. 用术语恢复质量估计 benchmark 可能存在的数据污染信号。

## 保留文件

- `main.py`：主入口
- `config.py`：实验参数
- `biobert_ner.py`：BioBERT 实体抽取
- `text_masking.py`：实体遮盖
- `gpt_client.py`：统一模型调用
- `analyzer.py`：相似度与污染分析
- `data_loader.py`：数据读取
- `7b_test.json`：运行所需测试集
- `污染报告.png`、`污染报告2.png`：历史实验图

## 运行

```bash
python "Bioasq-TS-Guessing/main.py"
```

或从仓库根目录使用：

```bash
python scripts/run_bioasq_ts_guessing.py
```

## 输出

运行后会在当前目录生成：

- `contamination_analysis_result.json`
- `reports/similarity_histogram.png`
- `reports/match_outcomes.png`
- `reports/source_breakdown.png`
- `reports/entity_type_similarity.png`
- `reports/metric_means.png`
- `reports/summary.md`
