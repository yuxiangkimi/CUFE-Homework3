# CUFE-Homework3

## 1. 任务理解

实验要求从医生与病人的真实问答文本出发构建医疗知识图谱，并在此基础上实现自然语言问答。整个系统拆成两个阶段：

| 阶段 | 输入 | 输出 | 是否调用大模型 |
|---|---|---|---|
| 阶段一 知识图谱构建（离线） | 300 条医患问答 | 图谱（点/边）+ Schema 描述文件 | 是，**实体与关系抽取**用大模型 |
| 阶段二 图谱问答（在线） | 用户问题 + 图谱 | Cypher → 查询结果 → 自然语言回答 | 是，**Text2Cypher 生成**用大模型 |

三个用到大模型的位置：

1. 阶段一：`scripts/ner_llm.py`（实体抽取）、`scripts/re_llm.py`（关系抽取）
2. 阶段二：`t2c/generator.py`（自然语言 → Cypher）
3. 阶段二：`t2c/nlg.py`（查询结果 → 自然语言）



## 2. 数据集

### 2.1 数据来源

使用中文医疗对话数据集（天池 datasetId=90163）。该数据集由Toyhom提供，共 792,099 个问答对，覆盖男科、内科、妇产科、肿瘤科、儿科、外科 6 大方向，字段为 `department, title, ask, answer`，即**一条提问 + 一条医生回答**的对话单元。

本实验使用官方提供的 1000 条内科样例文件（`sample_IM5000-6000.csv`，GBK 编码，实际含 7,644 条问答）：

```bash
# 官方样例（3.3MB）：https://tianchi.aliyun.com/dataset/90163
# 同源镜像：https://github.com/Toyhom/Chinese-medical-dialogue-data
python scripts/load_dataset.py          # 清洗 + 分层抽样 -> data/qa_300.csv
```


<img width="685" height="632" alt="image" src="https://github.com/user-attachments/assets/138dbc69-4d66-4013-99cf-1d861fef0e90" />



