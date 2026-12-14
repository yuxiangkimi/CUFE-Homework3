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

### 2.2 清洗与抽样

清洗规则：问句少于 10 字或回答少于 60 字的丢弃；含"加微信/扫码/公众号"等引流话术的丢弃；回答为空壳套话的丢弃；按 `标题+问题` 归一化后去重。

结果：7,644 条 → 清洗去重后 7,213 条 → 按科室比例分层抽样 **300 条**（每科室至少 5 条，随机种子固定为 42，保证可复现）。

| 科室 | 原始 | 清洗后 | 抽样 |
|---|---:|---:|---:|
| 肝病科 | 3121 | 2949 | 120 |
| 消化科 | 1414 | 1332 | 52 |
| 神经科 | 1104 | 1041 | 40 |
| 心血管科 | 1080 | 1018 | 39 |
| 内分泌科 | 558 | 527 | 19 |
| 呼吸科 | 152 | 142 | 5 |
| 肾内科 | 80 | 75 | 5 |
| 感染科 | 45 | 43 | 5 |
| 血液科 | 40 | 38 | 5 |
| 普通内科 | 32 | 31 | 5 |
| 风湿免疫科 | 18 | 17 | 5 |
| **合计** | **7644** | **7213** | **300** |

抽样后平均问句 59.4 字、平均回答 158.1 字，是典型的"口语化主诉 + 医生建议"结构。


### 2.3 语料的真实困难

这批数据是网络问诊平台抓取后经过改写生成的，存在三类噪声，直接影响后面的抽取效果，也是本报告讨论部分的主要依据：

1. **语句不通顺**：如"需要有根据血糖水平以及病情来重新调整饮食"、"干细胞嫁接"（移植），实体边界模糊；
2. **医学术语错写**：如"叁片"（参片）、"眼交通不便症"（眼底动脉闭塞症）；
3. **回答里混入大量非医学内容**：饮食建议、情绪安抚、"祝您健康"等，容易被误抽成实体。


### 3  目录结构

```
zuoye3/
├── data/
│   ├── raw/sample_IM_5000-6000.csv   原始样例（不入库，见第 15 节）
│   ├── qa_300.csv                    300 条问答（qa_id, department, title, ask, answer, src_row）
│   ├── medical_dict_v2.csv           领域词典 560 条（term, type, canonical）
│   ├── normalization.csv             规范化规则 59 条（alias / drop）
│   ├── gold_entities_ref.csv         人工标注参考集 20 条
│   ├── demo_nodes.csv / demo_edges.csv  课堂演示图（8 点 6 边）
│   └── out/                          全部实验产出（CSV）
├── scripts/                          阶段一：连接、建图、抽取、融合、评估
├── t2c/                              阶段二：规则生成器、大模型生成器、校验、NLG、评测
├── backend/main.py                   FastAPI 服务
├── images/                           报告截图
└── README.md                         本报告
```


## 4. 阶段一 A：环境部署与连接验证

### 4.1 TuGraph 部署

本机通过 Docker 运行 TuGraph 4.5.2：

```bash
docker run -d --name tugraph -p 7070:7070 -p 7687:7687 -p 9090:9090 \
  tugraph/tugraph-runtime-centos7:latest
docker ps -a
```

- Web 控制台：`http://127.0.0.1:7070`
- Bolt 端口 7687、RPC 端口 9090 一并映射，便于后续用客户端直连

### 4.2 Python 客户端连接


```bash
python scripts/test_connection.py
```

<img width="852" height="586" alt="image" src="https://github.com/user-attachments/assets/8742a3ee-72b1-4637-bee6-5fb75001c5cf" />

实测输出：登录成功（JWT 长度 201）→ 列出 7 个图 → `RETURN 1+1 => 2`。



## 5. 阶段一 B：Schema 设计（四类实体、四类关系）

### 5.1 四类实体


| 实体 | 设立理由 | 在语料中的表现 |
|---|---|---|
| Disease 疾病 | 医患问答的核心话题，"我得了什么病""这个病怎么办" | 301 个，覆盖全部 11 个科室 |
| Symptom 症状 | 患者主诉的主要信息，也是医生判断的依据 | 295 个，"多饮、多尿、乏力、水肿"等 |
| Drug 药品 | 医生回答里最具体的治疗建议 | 269 个，含西药、中成药、中药 |
| Examination 检查 | 医生回答里最具体的诊断建议 | 145 个，"肝功能、胃镜、头颅CT"等 |

**没有把"科室"设为第五类实体**，理由有三点：

1. 科室是 `department` 字段里的**元数据**，不是从对话文本里抽出来的知识，用它建图等于"偷看"了结构化标签，与"从对话构建图谱"的要求相违背；
2. 科室只有 11 个取值，作为实体信息量极低，对问答没有帮助；
3. 对话里医生偶尔会提到"去消化科看看"，但表述极不稳定，抽取噪声大。

### 5.2 为什么是这四类关系（含疾病—疾病关系）

| 关系 | 方向 | 语义 | 条数 |
|---|---|---|---:|
| HAS_SYMPTOM | Disease → Symptom | 这种病会出现什么症状 | 372 |
| USES_DRUG | Disease → Drug | 这种病用什么药 | 354 |
| REQUIRES_EXAM | Disease → Examination | 这种病要做什么检查 | 167 |
| COMPLICATION | Disease → Disease | 疾病之间的并发/继发/合并关系 | 149 |

为了研究**疾病之间的关系**，`COMPLICATION` 就是为此设立的，方向约定为"原发病 → 并发症"，例如 `(糖尿病视网膜病变)-[:COMPLICATION]->(眼底动脉闭塞症)`。它填补了前三类关系"只能从疾病出发连到叶子节点"的结构缺陷，使图谱具备**两跳推理**能力（疾病 → 并发症 → 该并发症的症状），这也是后续改进方向。

三类正向关系都是"疾病 → 叶子"，加一类疾病—疾病关系后，图谱从星形变成有内部连边的网络：1009 个节点、1042 条边里，疾病节点之间承担了 149 条边。

### 5.3 属性设计

- 点属性：`id`（主键）、`name`、`description`
- 边属性：`qa_id`（来源问答编号，支持多条）、`evidence`（原文证据片段）、`scope`（`general` 普遍结论 / `case_specific` 情境性建议）

`qa_id` 与 `evidence` 是可追溯性的基础：任何一条关系都能回到原始问答，这也是第 8 节质量评分里"溯源能力 100%"的来源。

### 5.4 建 Schema 的 DDL

```bash
python scripts/init_schema.py medical_kg_300
```

```cypher
CALL db.createVertexLabel('Disease','id','id','INT64',false,'name','STRING',false,'description','STRING',true)
CALL db.createVertexLabel('Symptom','id','id','INT64',false,'name','STRING',false,'description','STRING',true)
CALL db.createVertexLabel('Drug','id','id','INT64',false,'name','STRING',false,'description','STRING',true)
CALL db.createVertexLabel('Examination','id','id','INT64',false,'name','STRING',false,'description','STRING',true)
CALL db.createEdgeLabel('HAS_SYMPTOM','[["Disease","Symptom"]]','qa_id','STRING',true,'evidence','STRING',true,'scope','STRING',true)
CALL db.createEdgeLabel('USES_DRUG','[["Disease","Drug"]]','qa_id','STRING',true,'evidence','STRING',true,'scope','STRING',true)
CALL db.createEdgeLabel('REQUIRES_EXAM','[["Disease","Examination"]]','qa_id','STRING',true,'evidence','STRING',true,'scope','STRING',true)
CALL db.createEdgeLabel('COMPLICATION','[["Disease","Disease"]]','qa_id','STRING',true,'evidence','STRING',true,'scope','STRING',true)
```

类型参数必须是**字符串字面量**（`'INT64'` 而非 `INT64`）；边约束必须是**内层带双引号的 JSON 字符串**。


## 6. 阶段一 C：知识抽取

### 6.1 领域词典（规则路线的基础）

```bash
python scripts/build_lexicon.py     # 560 条词条，30 条别名，配套生成 59 条规范化规则
```

| 类型 | 词条数 | 例子 |
|---|---:|---|
| Disease | 182 | 病毒性肝炎、肝硬化、胃食管反流、甲状腺结节 |
| Symptom | 136 | 乏力、多饮、黑便、下肢水肿 |
| Drug | 151 | 恩替卡韦、奥美拉唑、二甲双胍、莫沙必利 |
| Examination | 91 | 肝功能、胃镜、糖化血红蛋白、头颅CT |

词典由作者依据科室常识与语料观察手工整理，不使用大模型输出，以保证"规则 vs 大模型"的对比是干净的。词典里有意保留了 `血压`、`头痛`、`水肿`、`腹痛` 这类短词，它们会嵌在 `高血压`、`偏头痛`、`下肢水肿` 里，用来体现两种匹配策略的差异。


<img width="1257" height="244" alt="image" src="https://github.com/user-attachments/assets/12c2afc8-95ca-4f8b-b474-39bd582289ab" />

### 6.2 规则实体抽取：朴素匹配 vs 最长匹配

```bash
python scripts/ner_rule.py
```

- **策略 A 朴素匹配**：词典顺序扫描，所有命中位置全收，不处理重叠 → 1,948 次提及
- **策略 B 最长匹配**：长词优先 + 占用区间不可重叠 → 1,655 次提及

差出的 293 次提及几乎全是嵌套误抽（`高血压→血压`、`下肢水肿→水肿`），这正是设计短词陷阱的目的。


<img width="1077" height="221" alt="image" src="https://github.com/user-attachments/assets/ee680714-138a-4eeb-bcda-9e961962e87a" />




### 6.3 大模型实体抽取

```bash
python scripts/ner_llm.py      # DeepSeek，JSON 模式，6 并发，300 条约 4 分钟
```

Prompt 要点：只允许四类；只抽原文明确出现的片段；`normalized` 给出规范名；明确禁止抽科室、医院、称谓；输出 JSON。结果：2,238 次提及。






### 6.4 关系抽取：规则模板 vs 大模型

规则路线（`scripts/re_rule.py`）：同一分句内，疾病与目标实体之间出现触发词即判定关系。

| 关系 | 触发词 |
|---|---|
| HAS_SYMPTOM | 出现、伴有、表现、导致、引起、有、发生 |
| USES_DRUG | 服用、口服、使用、含服、首选、给予、用、吃 |
| REQUIRES_EXAM | 建议做、需要做、可以做、查、化验、复查 |
| COMPLICATION | 并发、合并、继发、引起、导致、发展为、伴发、不排除、警惕 |

大模型路线（`scripts/re_llm.py`）：把该问答已抽到的实体列表一起给模型，要求逐条判断并给出原文证据，禁止仅凭共现建关系。

| 路线 | 关系数 | 覆盖问答 | 症状 | 用药 | 检查 | 并发症 |
|---|---:|---:|---:|---:|---:|---:|
| 规则 | 102 | 58 / 300 | 43 | 18 | 29 | 12 |
| 大模型 | 1300 | 274 / 300 | 450 | 432 | 246 | 172 |

规则路线召回明显偏低（19% vs 91%），原因很直接：模板要求"疾病 + 触发词 + 目标实体"在同一分句内按顺序出现，而真实医生回答里大量的表述是"建议口服恩替卡韦抗病毒治疗"，触发词与实体顺序、分句都与模板不完全吻合。


<img width="1018" height="216" alt="image" src="https://github.com/user-attachments/assets/8f888d29-d01a-44ab-84f5-a87ec020df16" />

<img width="968" height="856" alt="image" src="https://github.com/user-attachments/assets/68d9b2dc-9a8b-48d4-bb67-cf2b97d5ca4b" />



### 6.5 实体抽取评测（含"用不用大模型"的第一处对照）

评测集：从 300 条中分层抽取 **20 条**（覆盖内分泌、呼吸等科室），由作者**逐条人工标注**，标注口径为"文本中明确出现、属于四类 Schema 的医学实体"，共 139 个实体；预测侧与参考侧都过同一套规范化规则。

| 方法 | 严格 P | 严格 R | 严格 F1 | 宽松 F1 |
|---|---:|---:|---:|---:|
| 词典朴素匹配 | 63.01% | 58.23% | 60.53% | 61.84% |
| 词典最长匹配 | 62.50% | 56.96% | 59.60% | 60.93% |
| 大模型 | 62.50% | 88.61% | 73.30% | 77.49% |
| 大模型 + 规范化 | **66.04%** | **88.61%** | **75.68%** | **78.92%** |

结论：**大模型把召回从 57% 拉到 89%**，代价是精确率下降——误抽里 33 个属于"过度抽取"（把 `饮食`、`甜食`、`补钙剂` 这类泛化词当药品），9 个属于"边界/别名差异"（`1型糖尿病` vs `糖尿病`）。规范化后处理把 F1 再提升 2.4 个百分点，说明别名归并与非实体过滤是必要的。

<img width="1036" height="775" alt="image" src="https://github.com/user-attachments/assets/86b5ea36-9dc1-4274-b6e1-04865272a2cf" />


## 7. 阶段一 D：知识融合与导入

```bash
python scripts/fuse_import.py --source hybrid    
```

融合五步：①实体规范化（别名归并、类型修正、非实体过滤）→ ②节点按 `(类型, 名称)` 去重 → ③关系校验（两端必须存在且类型符合 Schema、头必须是疾病、不允许自环、证据不能为空）→ ④边按 `(头, 关系, 尾)` 合并，`qa_id` 拼接 → ⑤导入 TuGraph。

300 条问答最终得到 1009 个节点 / 1042 条关系：

| 节点类型 | 数量 | 关系类型 | 数量 |
|---|---:|---|---:|
| Disease | 300 | HAS_SYMPTOM | 372 |
| Symptom | 295 | USES_DRUG | 354 |
| Drug | 269 | REQUIRES_EXAM | 167 |
| Examination | 145 | COMPLICATION | 149 |

**155 条关系被拒**，原因分布如下：

| 拒绝原因 | 条数 | 典型例子 |
|---|---:|---|
| 头实体类型与图谱不一致 | 73 | 大模型把"症状"当关系头 |
| 尾实体类型与图谱不一致 | 26 | `(糖尿病)-[:HAS_SYMPTOM]->(血压)`，`血压` 被判为检查项而非症状 |
| 关系头必须是疾病 | 22 | `(乏力)-[:HAS_SYMPTOM]->(消瘦)` |
| 端点被规范化过滤 | 19 | 端点是"并发症""症状"这类泛化词 |
| 关系类型与 Schema 不符 | 10 | 大模型自造关系名 |
| 自环 | 5 | `(糖尿病)-[:COMPLICATION]->(糖尿病)`，别名归并后的伪关系 |


<img width="1220" height="212" alt="image" src="https://github.com/user-attachments/assets/0431fa50-dae7-4ddc-888d-354b712750f9" />





### 7.1 建图验收

```bash
python scripts/verify_graph.py
```

| 验收项 | 结果 |
|---|---|
| 节点数与节点表一致 | PASS（1009 / 1009） |
| 关系数与边表一致 | PASS（1042 / 1042） |
| 四类实体都非空 | PASS（300 / 295 / 269 / 145） |
| 四类关系都非空 | PASS（372 / 354 / 167 / 149） |
| 糖尿病症状含"多饮""多尿" | PASS（实际 9 项） |
| 存在疾病—疾病并发症关系 | PASS |
| 关系带 qa_id 与 evidence | PASS |

<img width="1913" height="996" alt="image" src="https://github.com/user-attachments/assets/9f0f5c04-1e5d-4512-b3e4-63d06600e7c2" />

图谱可视化：


<img width="2003" height="1158" alt="image" src="https://github.com/user-attachments/assets/735db037-db11-42ed-95e7-5db7ddb53ca1" />




## 8. 阶段一 E：质量评估与构建侧消融

### 8.1 六维质量评分

```
Q = 0.15 S + 0.15 C + 0.20 N + 0.25 R + 0.15 T + 0.10 V
```

| 维度 | 定义 | 得分 | 权重 |
|---|---|---:|---:|
| S 结构规范 | 类型与方向合法率 + 非孤立点比例 | 92.12% | 15% |
| C 证据支持 | 带证据比例 + 证据含端点的比例 | 93.54% | 15% |
| N 规范化 | 残留别名比例 + 名称合法性 | 99.75% | 20% |
| R 关系质量 | 与人工标注对齐率（在标注覆盖子集上）+ 证据对应 | 68.79% | 25% |
| T 溯源能力 | 带 qa_id 且编号合法 | 100.00% | 15% |
| V 覆盖程度 | 产出关系的问答比例 + 类型覆盖 | 88.57% | 10% |
| **Q 综合** | — | **88.72%** | 100% |


说明：

1. **R 只在人工标注覆盖的关系子集上计算**。参考集只有 20 条问答，如果按全部 1042 条边算对齐率，未标注问答产出的正确关系会被整体算成错误，指标会失真（按全量算时 R 只有 36.56%）。
2. **孤立节点 265 个（26.3%）**，主要是被抽到但没有构成合法关系的实体，例如只在问题里出现过一次的症状。这是召回导向抽取的必然代价，也是 V 维度只有 88.57% 的原因。


<img width="1049" height="617" alt="image" src="https://github.com/user-attachments/assets/e9a6f764-b5ea-43d7-9889-d2d4b716a8b7" />





### 8.2 构建侧消融：规则 / 大模型 / 融合三套图

同一份 300 条语料，用三条抽取链路分别建图，得到三张结构不同的图，再统一比较：

```bash
python scripts/fuse_import.py --source rule      # -> medical_kg_rule
python scripts/fuse_import.py --source llm       # -> medical_kg_llm
python scripts/fuse_import.py --source hybrid    # -> medical_kg_300（主图）
python scripts/compare_graphs.py
```

| 链路 | 节点 | 关系 | 平均度 | 孤立率 | 连通分量 | 问答覆盖 | 边/问答 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 纯规则 | 162 | 64 | 0.79 | 65.43% | 109 | 18.00% | 0.21 |
| 纯大模型 | 987 | 1002 | 2.03 | 24.62% | 267 | 82.67% | 3.34 |
| 融合（主图） | 1009 | 1042 | 2.07 | 25.07% | 271 | **83.67%** | 3.47 |

| 链路 | 症状 | 用药 | 检查 | 并发症 | 证据率 | 证据含端点 | 标注对齐率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 纯规则 | 28 | 15 | 14 | 7 | 100% | 98.44% | **70.00%** |
| 纯大模型 | 359 | 346 | 153 | 144 | 100% | 86.63% | 56.25% |
| 融合 | 372 | 354 | 167 | 149 | 100% | 87.04% | 55.77% |

三条结论：

1. **纯规则图基本不可用**：只覆盖 18% 的问答，65% 的节点是孤立点，109 个连通分量说明图几乎是散的。
2. **大模型是覆盖率的主要来源**：关系数从 64 涨到 1002，问答覆盖从 18% 到 82.7%。
3. **规则的价值在精度**：在被标注覆盖的子集上，规则的对齐率 70% 高于大模型的 56%，但它的分母只有 20 条边，样本太小，只能作为方向性参考。融合取两者并集，覆盖率最高（83.67%），精度略低于纯大模型，这是"用召回换精度"的取舍，符合本实验的目标（图谱宁可多一些候选关系，也不要漏掉症状/用药这类关键边）。


<img width="1216" height="569" alt="image" src="https://github.com/user-attachments/assets/4eeca99f-4fff-4efb-8b9a-6b63c4d36959" />





