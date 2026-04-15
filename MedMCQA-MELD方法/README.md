# MedMCQA MELD 方法

这个子项目实现了一个 MELD 风格的数据污染检测流程。

## 方法概述

1. 读取 `MedMCQA` 测试题。
2. 将题目切成前缀和后缀。
3. 让 `deepseek-chat` 根据前缀续写后半段。
4. 将模型生成结果与真实后缀做相似度比较。
5. 当相似度超过阈值时，将样本视作具有污染信号。

## 保留文件

- `main.py`：主入口
- `config.py`：参数配置
- `meld_detector.py`：检测流程
- `data_loader.py`：数据读取
- `utils.py`：切分与相似度工具
- `test.json`：运行所需测试集
- `污染检测报告/`：历史实验图

## 运行

```bash
python "MedMCQA-MELD方法/main.py"
```

或从仓库根目录使用：

```bash
python scripts/run_medmcqa_meld.py
```

## 输出

运行结果会写入 `results/` 目录，包括：

- `contamination_results.json`
- `analysis_summary.json`
- `combined_similarity_histogram.png`
- `metric_means.png`
- `subject_high_signal_rates.png`
- `suffix_length_vs_similarity.png`
- `summary.md`
