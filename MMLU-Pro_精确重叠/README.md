# MMLU-Pro 精确重叠

这个子项目用于统计 `MMLU-Pro` 测试集与验证集之间的精确重叠样本，并同时输出严格匹配与宽松匹配两套结果。

## 方法概览

- 读取最终保留的 CSV 文件
- 解析 `question` 与 `options`
- 保留严格精确匹配：仅做基础标准化后比较题干与有序选项
- 保留宽松精确匹配：加入 HTML / Unicode 归一化、标点清洗和选项顺序无关匹配
- 同时输出严格重叠数、宽松重叠数和新增检出的宽松样本

## 保留文件

- `test.py`：主脚本
- `test-00000-of-00001.csv`
- `validation-00000-of-00001.csv`
- `reports/`：运行后生成的结果目录

## 运行

```bash
python "MMLU-Pro_精确重叠/test.py"
```

## 输出

运行后会生成 `reports/`，包含 JSON 摘要、Markdown 摘要和基础可视化图。
