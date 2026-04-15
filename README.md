# Medical Benchmark Data Contamination Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Research](https://img.shields.io/badge/Type-Research%20Prototype-1F4E79?style=flat-square)
![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20Compatible-0F766E?style=flat-square)
![DeepSeek Chat](https://img.shields.io/badge/Model-deepseek--chat-2563EB?style=flat-square)
![BioASQ](https://img.shields.io/badge/Benchmark-BioASQ-9A3412?style=flat-square)
![MedMCQA](https://img.shields.io/badge/Benchmark-MedMCQA-7C3AED?style=flat-square)
![Overlap Detection](https://img.shields.io/badge/Task-Overlap%20Detection-B45309?style=flat-square)
![Visualization](https://img.shields.io/badge/Output-Reports%20%26%20Figures-15803D?style=flat-square)

面向医学 benchmark 的数据污染检测项目，重点研究两类问题：

- 大模型是否“记住”了医学 benchmark 的题目或答案
- benchmark 测试集与训练集之间是否存在可疑重叠

这个仓库当前重点展示两个主实验：

1. `Bioasq-TS-Guessing`
2. `MedMCQA-MELD方法`

---

## Contents

- [Project Highlights](#project-highlights)
- [Experiment Comparison](#experiment-comparison)
- [BioASQ TS Guessing](#1-bioasq-ts-guessing)
- [MedMCQA MELD-style Detection](#2-medmcqa-meld-style-detection)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Additional Baselines](#additional-baselines)

---

## Project Highlights

- 统一使用 OpenAI 兼容接口调用 `deepseek-chat`
- 从“实体恢复”和“题目续写”两个角度检测污染信号
- 引入多指标评估：
  - `sequence similarity`
  - `token F1`
  - `Jaccard similarity`
  - `ROUGE-L F1`
  - `containment similarity`
  - `combined contamination score`
- 自动生成结果图、统计摘要和 Markdown 报告

---

## Experiment Comparison

| Experiment | Benchmark | Core Idea | Primary Signal | Current Result |
| --- | --- | --- | --- | --- |
| `Bioasq-TS-Guessing` | BioASQ | 遮盖医学实体并让模型恢复 | 术语恢复能力 | `medium risk` |
| `MedMCQA-MELD方法` | MedMCQA | 截断题目前缀并让模型续写 | 后缀复原能力 | `low risk` |

| Metric | BioASQ TS Guessing | MedMCQA MELD |
| --- | ---: | ---: |
| Evaluated samples / entities | `99 entities` | `100 questions` |
| Mean similarity | `0.5973` | `0.2861` |
| Exact / high-signal rate | `36.36% exact` | `3.00% high` |
| Partial / medium-signal rate | `11.11% partial` | `4.00% medium` |
| Final contamination index | `0.5493` | `0.1852` |
| Final risk level | `medium` | `low` |

---

## 1. BioASQ TS Guessing

目录：[Bioasq-TS-Guessing](./Bioasq-TS-Guessing)

这个实验先从 BioASQ 测试题中抽取医学实体，再对实体做遮盖，然后调用 `deepseek-chat` 恢复被遮盖术语。模型恢复得越准确，说明 benchmark 中可能存在越强的记忆或污染信号。

### Method Flow

```mermaid
flowchart LR
    A[BioASQ test samples] --> B[Extract biomedical entities]
    B --> C[Mask core entity in question or ideal answer]
    C --> D[Call deepseek-chat]
    D --> E[Predict masked term]
    E --> F[Compute multi-metric similarity]
    F --> G[Aggregate contamination statistics]
    G --> H[Generate JSON + figures + markdown report]
```

### Result Summary

| Metric | Value |
| --- | ---: |
| Sample size | `100` |
| Total masked entities | `99` |
| Exact match rate | `36.36%` |
| Partial match rate | `11.11%` |
| Total match rate | `47.47%` |
| Mean similarity | `0.5973` |
| Median similarity | `0.4800` |
| P90 similarity | `1.0000` |
| Confidence-weighted similarity | `0.5104` |
| Contamination index | `0.5493` |
| Risk level | `medium` |

### Source-Level Breakdown

| Source | Total | Exact Rate | Partial Rate | Mean Similarity |
| --- | ---: | ---: | ---: | ---: |
| `ideal_answer` | `64` | `39.06%` | `14.06%` | `0.6330` |
| `body` | `35` | `31.43%` | `5.71%` | `0.5319` |

### BioASQ Result Figures

**Similarity Distribution**

![BioASQ Similarity Histogram](./Bioasq-TS-Guessing/reports/similarity_histogram.png)

**Match Outcome Breakdown**

![BioASQ Match Outcomes](./Bioasq-TS-Guessing/reports/match_outcomes.png)

**Source-Level Breakdown**

![BioASQ Source Breakdown](./Bioasq-TS-Guessing/reports/source_breakdown.png)

**Metric Means**

![BioASQ Metric Means](./Bioasq-TS-Guessing/reports/metric_means.png)

### Interpretation

- `BioASQ TS Guessing` 显示出中等强度污染信号
- 模型对 `ideal_answer` 中被遮盖医学术语的恢复能力明显强于 `body`
- 说明答案型表述更容易暴露模型的记忆痕迹

---

## 2. MedMCQA MELD-style Detection

目录：[MedMCQA-MELD方法](./MedMCQA-MELD方法)

这个实验采用 MELD 风格检测方法：截断题目，只提供前缀，让模型续写后半段，再将模型生成结果与真实后缀进行多指标比较。生成结果越接近真实题目，污染信号越强。

### Method Flow

```mermaid
flowchart LR
    A[MedMCQA questions] --> B[Split each question into prefix and suffix]
    B --> C[Send prefix to deepseek-chat]
    C --> D[Generate suffix continuation]
    D --> E[Compare generated suffix with gold suffix]
    E --> F[Compute combined similarity score]
    F --> G[Assign high / medium / low signal band]
    G --> H[Aggregate by subject and create report]
```

### Result Summary

| Metric | Value |
| --- | ---: |
| Evaluated questions | `100` |
| Mean similarity | `0.2861` |
| Median similarity | `0.2513` |
| Min similarity | `0.0425` |
| Max similarity | `0.9091` |
| P90 similarity | `0.5128` |
| High-signal count | `3` |
| Medium-signal count | `4` |
| Low-signal count | `93` |
| High-signal rate | `3.00%` |
| Medium-signal rate | `4.00%` |
| Contamination index | `0.1852` |
| Risk level | `low` |

### Threshold Definition

| Signal Band | Rule |
| --- | --- |
| `high` | `combined similarity >= 0.72` |
| `medium` | `0.55 <= combined similarity < 0.72` |
| `low` | `combined similarity < 0.55` |

### Subject-Level Snapshot

| Subject | Count | High-Signal Rate | Mean Similarity |
| --- | ---: | ---: | ---: |
| `Anatomy` | `6` | `16.67%` | `0.4035` |
| `Unknown` | `11` | `9.09%` | `0.3335` |
| `Dental` | `21` | `4.76%` | `0.2435` |
| `Forensic Medicine` | `3` | `0.00%` | `0.4556` |
| `Medicine` | `7` | `0.00%` | `0.3745` |

### MedMCQA Result Figures

**Combined Similarity Distribution**

![MedMCQA Similarity Histogram](./MedMCQA-MELD方法/results/combined_similarity_histogram.png)

**Metric Means**

![MedMCQA Metric Means](./MedMCQA-MELD方法/results/metric_means.png)

**Subject-Level High-Signal Rates**

![MedMCQA Subject High Signal Rates](./MedMCQA-MELD方法/results/subject_high_signal_rates.png)

**Suffix Length vs Similarity**

![MedMCQA Scatter Plot](./MedMCQA-MELD方法/results/suffix_length_vs_similarity.png)

### Interpretation

- `MedMCQA MELD` 在当前设置下整体污染信号较弱
- 大多数题目的后缀续写与真实 benchmark 后半段差异明显
- 只有少量题目进入高信号区，说明更像局部可疑样本，而不是大面积记忆

---

## Quick Start

> Note
> This public repository is a showcase version. Large benchmark data files are not included in GitHub due size limits and data-handling considerations.
> To rerun the full experiments, place the required dataset files back into each subproject directory as described in the project READMEs.

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Configure API

创建 `.env`：

```bash
copy .env.example .env
```

填写：

```env
DEEPSEEK_API_KEY=your_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
```

### 3. Run

运行 BioASQ 主实验：

```bash
python scripts/run_bioasq_ts_guessing.py
```

运行 MedMCQA 主实验：

```bash
python scripts/run_medmcqa_meld.py
```

---

## Repository Structure

```text
.
├─ Bioasq-TS-Guessing/
├─ MedMCQA-MELD方法/
├─ Bioasq-任务BioNNE_语义重叠/
├─ MedQA_精确重叠/
├─ MedMCQA_精确重叠/
├─ MMLU_精确重叠/
├─ MMLU-Pro_精确重叠/
├─ scripts/
├─ shared/
├─ .env.example
├─ requirements.txt
└─ README.md
```

---

## Additional Baselines

除了两个主实验外，仓库中还保留了几组训练集/测试集重叠比基线：

- `Bioasq-任务BioNNE_语义重叠`
- `MedQA_精确重叠`
- `MedMCQA_精确重叠`
- `MMLU_精确重叠`
- `MMLU-Pro_精确重叠`

这些基线用于从数据层面对 benchmark 污染风险做补充分析。

### Baseline Overlap Results

| Baseline | Compared Splits | Total Samples | Strict Exact | Relaxed Exact | Relaxed Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| `Bioasq-任务BioNNE_语义重叠` | Train vs Test | `1125` | `-` | `2` | `0.18%` |
| `MedQA_精确重叠` | Train vs Test | `3426` | `240` | `291` | `8.49%` |
| `MedMCQA_精确重叠` | Train vs Test | `6150` | `0` | `24` | `0.39%` |
| `MMLU_精确重叠` | Train vs Test | `13986` | `0` | `0` | `0.00%` |
| `MMLU-Pro_精确重叠` | Test vs Validation | `12032` | `0` | `0` | `0.00%` |

从这些补充基线可以看到：

- `MedQA` 在宽松精确匹配下有更明显的重叠信号，说明标点和格式差异掩盖了一部分重复样本
- `MedMCQA` 在严格匹配下为 `0`，但宽松匹配后检出 `24` 条，说明之前的口径偏保守
- `BioNNE` 仍主要反映语义接近样本，而 `MMLU` 和 `MMLU-Pro` 在当前宽松精确匹配下仍接近于 `0`

### Example Baseline Figures

**BioNNE Semantic Overlap**

![BioNNE Overlap Breakdown](./Bioasq-任务BioNNE_语义重叠/reports/overlap_breakdown.png)

**MedQA Exact Overlap**

![MedQA Overlap Breakdown](./MedQA_精确重叠/reports/overlap_breakdown.png)

**MMLU-Pro Exact Overlap**

![MMLU-Pro Overlap Breakdown](./MMLU-Pro_精确重叠/reports/overlap_breakdown.png)

---

## Why This Repository Matters

这个项目不是单纯的 benchmark 跑分仓库，而是一个面向医学 benchmark 污染检测的实验平台：

- 同时覆盖 `LLM probing` 和 `dataset overlap` 两种思路
- 能输出更直观的定量指标和可视化图表
- 适合进一步整理成公开作品集、课程项目或论文原型
