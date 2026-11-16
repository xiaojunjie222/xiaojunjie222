# Agent Tool Search：用 TF-IDF 做工具粗筛

工具很多时，不能每轮都把所有工具的描述和 JSON Schema 交给模型。更轻的做法是：先用 TF-IDF 从全部工具中找出 Top-K 候选，再由模型决定具体调用哪个工具、填写什么参数。

```text
用户问题 -> TF-IDF 召回 Top-K -> 模型阅读工具卡 -> Schema / 权限检查 -> 调用工具
```

TF-IDF 只负责“像不像”，不负责授权，也不替模型做最终选择。

## 工具卡如何进入索引

把每个工具当成短文档：

```text
工具名       get_gpu_metrics
searchHint   gpu utilization memory temperature
描述         查询指定机器的 GPU 使用率、显存和温度
```

构建索引时给字段加权：

```text
工具名      × 3.0  # 精确身份
searchHint  × 2.5  # 同义词、典型任务词
描述        × 1.0  # 覆盖较广，也更容易有泛词
```

文本先统一处理：英文转小写、去停用词、简单词干化；中文可增加双字切分。这样 `metrics` 与 `metric`、以及相邻中文表达更容易匹配。

## TF 和 IDF 分别在做什么

`TF`（Term Frequency）表示一个词在**当前工具卡**中出现得多不多，字段权重也包含在其中。例如 `metric` 出现在 `get_gpu_metrics` 的工具名中，会比它只在描述中出现一次得到更高 TF。

`IDF`（Inverse Document Frequency）表示一个词在**整个工具库**中有多稀有：

```text
machine  很多工具都有        -> IDF 低，区分能力弱
gpu      少数监控工具有        -> IDF 高，区分能力强
cron     只在定时任务工具中    -> IDF 高，区分能力强
```

```text
TF-IDF(词, 工具) = TF(词, 工具) × IDF(词)
```

直觉是：**工具名里出现的少见词最有价值；所有描述里都出现的泛词几乎没有价值。**

## 查询如何排序工具

设有三个工具：

```text
get_gpu_metrics  hint: gpu utilization memory temperature
list_machines    hint: machine list host
deploy_service   hint: deploy inference service
```

用户输入“看一下推理机 GPU 显存使用率”，查询按同一规则切词：

```text
{inference, gpu, memory, utilization}
```

工具和查询会成为稀疏向量：

```text
get_gpu_metrics: {gpu: 4.2, memory: 2.1, utilization: 2.4, metric: 5.0}
list_machines:   {machine: 4.0, host: 2.3, list: 1.8}
deploy_service:  {deploy: 4.5, inference: 2.0, service: 2.2}
```

再计算查询与每个工具向量的**余弦相似度**。它不是看谁的描述更长，而是看双方的高权重词是否对齐：

```text
get_gpu_metrics  -> gpu / memory / utilization 同时命中，分数最高
deploy_service   -> 只可能命中 inference，分数较低
list_machines    -> 只有泛化的机器概念，分数更低
```

最后从高到低取 Top-K，例如只给模型 5 个候选工具，而不是 500 个工具的完整 Schema。

## 最小伪代码

```python
index = build_tfidf_index(deferred_tools)

def search_tools(query: str, top_k: int = 5):
    query_vector = vectorize_query(query, index.vocabulary, index.idf)
    scores = {
        tool.name: cosine_similarity(query_vector, tool.tfidf_vector)
        for tool in index.tools
    }
    return sorted(scores, key=scores.get, reverse=True)[:top_k]
```

索引应在工具注册、描述、`searchHint` 或 Schema 改变时重建；缓存 key 不能只包含工具名。

## 为什么还需要精确关键词

TF-IDF 适合自然语言的多词匹配；工具名、MCP Server 名称、资源 ID 更适合精确规则。

```text
get_gpu_metrics  -> 直接精确命中
看显卡利用率     -> TF-IDF 排序
查一下           -> 信息不足，结合上下文或追问
```

实际流程一般是：精确关键词保底，再用 TF-IDF 排序。若工具跨中英文、同义表达特别多，再只对 TF-IDF 的 Top-K 使用 embedding rerank。

## 优点与限制

| 优点 | 原因 |
| --- | --- |
| 快、便宜 | 无需额外模型调用，查询主要是稀疏向量计算 |
| 可解释 | 可以看到哪些词、哪个字段带来了分数 |
| 稳定 | 相同索引和查询得到稳定排序，便于回归测试 |
| 专有名词强 | `cron`、`kubectl`、MCP 名称、资源 ID 等精确词效果好 |

| 限制 | 处理方式 |
| --- | --- |
| 不理解同义词或跨语言表达 | `searchHint` 加别名；必要时对 Top-K 做 embedding rerank |
| 依赖工具描述质量 | 写清典型任务、输入实体和反例 |
| 短查询容易歧义 | 使用会话上下文或追问 |
| 不是权限机制 | 召回后仍必须过 Schema、权限和审计检查 |

## 与 Embedding 检索的区别

TF-IDF 主要看“词有没有重合”；Embedding 主要看“意思像不像”。

| 维度 | TF-IDF | Embedding |
| --- | --- | --- |
| 表示方式 | 稀疏词表向量 | 稠密语义向量 |
| 主要信号 | 词面重叠、词频、词的稀有度 | 训练得到的语义相近性 |
| 同义词 / 跨语言 | 弱，需手动补别名 | 通常较强 |
| 成本与延迟 | 很低，可完全本地计算 | 要调用或运行 embedding 模型 |
| 可解释性 | 高：可以指出命中了哪些词 | 低：通常只有相似度分数 |
| 专有名词和 ID | 强：MCP 名称、资源 ID 可精确匹配 | 可能把相似但不同的名称混淆 |

例如工具描述是 `查询 GPU utilization`：

```text
查询：看显卡占用
TF-IDF：与 GPU / utilization 词面几乎不重合，可能漏召回
Embedding：通常仍能召回 GPU 指标工具
```

不建议二选一：明确工具名、MCP 名称、资源 ID 走精确关键词；普通自然语言查询先用 TF-IDF 从全量工具低成本召回 Top-K；同义表达、口语化或跨语言明显时，仅对 Top-K 做 Embedding rerank。
