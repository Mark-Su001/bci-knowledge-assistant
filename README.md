# 🧠 BCI Knowledge Assistant

基于 **RAG(检索增强生成)** 的脑机接口(Brain-Computer Interface, BCI)科研问答助手。

系统以 4 篇 BCI 综述论文为知识库,通过**混合检索 + 重排 + 引文校验**流水线回答问题,所有回答均严格基于检索到的原文内容,并附有逐条引文标注 `[Source N]` 及独立的事实核查报告。

- **前端**:Streamlit 聊天界面(深色主题,支持多轮对话)
- **LLM**:DeepSeek(OpenAI 兼容接口)
- **嵌入模型**:`BAAI/bge-small-en-v1.5`
- **重排模型**:`BAAI/bge-reranker-base`
- **向量数据库**:ChromaDB(持久化,636 个文本块)

## ✨ 核心特性

| 特性 | 说明 |
|---|---|
| **混合检索** | 稠密检索(Dense MMR)+ 稀疏检索(BM25),经 RRF(倒数排名融合)合并 |
| **Cross-Encoder 重排** | 融合后取前 20 候选,由 bge-reranker-base 精排,返回 Top 5 |
| **查询改写** | 结合多轮对话历史,将口语化提问改写成检索友好的查询(解析代词指代) |
| **上下文过滤** | LLM 对候选文本块做相关性过滤,无关内容不进提示词 |
| **上下文充分性检查** | 检索内容不足时直接拒答,不编造答案 |
| **引文生成与校验** | 回答逐句标注 `[Source N]`,随后独立校验每条引文是否真实支持对应论断 |
| **多轮对话** | 保留最近 6 轮对话历史,支持追问与代词指代 |
| **Token 追踪** | 按流水线模块统计 token 消耗,控制成本 |

## 🏗️ 系统架构

### 知识库构建(离线)

```mermaid
flowchart LR
    A[📄 PDF 论文<br/>data/papers/] --> B[文本提取<br/>PyPDFLoader]
    B --> C[引用清理<br/>过滤 References 之后的<br/>参考文献部分]
    C --> D[文本清洗<br/>修复断行 / 去页码]
    D --> E[文本切分<br/>chunk_size=800<br/>overlap=150]
    E --> F[向量化<br/>bge-small-en-v1.5]
    F --> G[(ChromaDB<br/>collection: BCI_papers)]
```

### 问答流水线(在线)

```mermaid
flowchart TD
    A[👤 用户提问] --> B[🔍 查询改写<br/>query_rewrite<br/>结合历史上下文]
    B --> C{混合检索}
    C --> C1[稠密检索<br/>Dense MMR<br/>k=10, fetch=20]
    C --> C2[稀疏检索<br/>BM25<br/>k=10]
    C1 --> D[RRF 倒数排名融合<br/>按 chunk_id 去重]
    C2 --> D
    D --> E[Cross-Encoder 重排<br/>bge-reranker-base<br/>Top 20 → Top 5]
    E --> F[🧹 上下文过滤<br/>context_filter<br/>LLM 相关性判断]
    F --> G{上下文<br/>是否充分?}
    G -->|不充分| H[❌ 拒答<br/>明确告知信息不足]
    G -->|充分| I[✍️ 生成回答<br/>DeepSeek<br/>要求标注 Source N]
    I --> J[✅ 引文校验<br/>citation_verifier<br/>逐条核实论断支撑]
    J --> K[💬 展示答案<br/>正文 + 引文查看器 + 校验报告]
```

## 📁 项目结构

```
BCI Knowledge Assistant/
├── app.py                      # Streamlit 前端入口
├── src/
│   ├── core/                   # 核心流水线
│   │   ├── config.py           # 集中配置(路径 / 模型 / 检索参数)
│   │   ├── rag_pipeline.py     # 主流程编排 ask_question()
│   │   ├── query_rewrite.py    # 查询改写
│   │   ├── retriever.py        # 混合检索 + RRF + 重排
│   │   ├── context_filter.py   # 上下文相关性过滤
│   │   ├── citation_verifier.py# 引文校验
│   │   ├── embeddings.py       # HuggingFace 嵌入模型加载
│   │   ├── vector_store.py     # 离线建库(PDF → ChromaDB)
│   │   ├── document_loader.py  # PDF 加载与参考文献截断
│   │   ├── text_clean.py       # 文本清洗
│   │   ├── text_split.py       # 文本切分
│   │   ├── token_tracker.py    # 分模块 token 统计
│   │   └── utils.py            # 引文提取 / 格式化等工具
│   ├── evaluation/             # 检索评估(Precision@5, MRR@5)
│   └── scripts/                # 环境检查 / 对比实验脚本
├── data/
│   └── papers/                 # 4 篇 BCI 综述论文(PDF,已纳入版本库)
└── database/
    └── chroma_db/              # ChromaDB 持久化向量库(git 忽略,需本地构建)
```

### 知识库论文

| 论文 | 年份 / 来源 | 页数 |
|---|---|---|
| EEG-based BCIs: A Survey of Recent Studies (Gu et al.) | IEEE | 22 |
| Current Status, Challenges, and Possible Solutions of EEG-Based BCI (Rashid et al.) | Front. Neurorobotics, 2020 | 35 |
| A Review on Signal Processing Approaches to Reduce Calibration Time (Huang et al.) | Front. Neuroscience, 2021 | 19 |
| State-of-the-Art on Brain-Computer Interface Technology (Peksa & Mamchur) | Sensors, 2023 | 28 |

## 🚀 快速开始

### 1. 环境要求

- Python 3.13+
- (可选)NVIDIA GPU + CUDA——检测到可用时自动使用,否则回退 CPU

### 2. 安装依赖

项目暂无 `requirements.txt`,请使用 pip 安装以下主要依赖:

```bash
pip install streamlit chromadb langchain-core langchain-community langchain-openai \
    langchain-chroma langchain-huggingface langchain-text-splitters \
    sentence-transformers rank-bm25 pypdf python-dotenv torch
```

### 3. 配置环境变量

在项目根目录创建 `.env` 文件(已加入 `.gitignore`):

```bash
DEEPSEEK_API_KEY=你的密钥
# 可选配置
# DEEPSEEK_MODEL=deepseek-v4-pro        # 默认值
# DEEPSEEK_BASE_URL=https://api.deepseek.com  # 默认值
```

### 4. 构建向量数据库

`database/chroma_db/` 未纳入版本库,**首次运行前必须构建**(构建过程无需 API Key):

```bash
python -m src.core.vector_store
```

> ⚠️ 该命令会删除并重建 `database/chroma_db/` 下的全部数据;首次运行会自动从 HuggingFace 下载嵌入模型。

### 5. 启动应用

```bash
streamlit run app.py
```

浏览器将自动打开聊天界面,侧边栏提供示例问题,可直接点击体验。

## ⚙️ 配置说明

所有配置集中在 `src/core/config.py`,修改一处即可全局生效:

| 参数 | 默认值 | 说明 |
|---|---|---|
| `LLM_MODEL` | `deepseek-v4-pro` | 生成 / 改写 / 校验所用 LLM(读环境变量 `DEEPSEEK_MODEL`) |
| `LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容 API 地址(读环境变量 `DEEPSEEK_BASE_URL`) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | 嵌入模型 |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-Encoder 重排模型 |
| `RETRIEVAL_K` | 5 | 最终返回给 LLM 的文本块数量 |
| `FETCH_K` | 10 | 稠密 / 稀疏检索各自的召回数量 |
| `RERANK_CANDIDATES` | 20 | 送入重排模型的候选数量 |
| `RRF_K` | 60 | 倒数排名融合常数 |
| `COLLECTION_NAME` | `BCI_papers` | ChromaDB 集合名 |
| 对话轮数 | 6 | 多轮历史保留的最大轮数 |

## 📊 检索评估

```bash
python -m src.evaluation.evaluate_retriever
```

基于 10 个人工标注问题,计算 **Precision@5** 与 **MRR@5**。

> ⚠️ 注意:当前评估脚本走的是**纯稠密检索(MMR)**路径,尚未适配新的「混合检索 + 重排」流水线,其标注也只对应旧路径的召回结果;如需评估新流水线,需重新标注。

## 🛠️ 其他命令行工具

| 命令 | 说明 |
|---|---|
| `python -m src.core.rag_pipeline` | 命令行直接提问,跳过 UI 跑完整流水线 |
| `python -m src.core.retriever` | 单独测试混合检索结果 |
| `python -m src.core.query_rewrite` | 单独测试查询改写 |
| `python -m src.scripts.check_environment` | 检查依赖环境与版本 |
| `python -m src.scripts.test_token_usage` | 测试 LLM 调用与 token 统计 |

## ⚠️ 已知事项

- **Windows 路径**:Chroma 元数据中存储的 `source` 为 Windows 相对路径,在 Linux/macOS 上重新建库后存储格式会变化(仅用于展示文件名,不影响功能)。
- **重复代码**:`src/evaluation/evaluate_metrixs.py`(拼写有误)为废弃的指标函数副本,`evaluation_questions.py` 为未使用的题目副本,待清理。
- 回答过程中各模块的 token 消耗会实时打印到终端,便于成本观测。

## 📝 回答流程示例

> **用户**:What are the main challenges of EEG-based BCIs?
>
> **助手**:EEG-based BCIs face several key challenges, including ... [Source 1][Source 3]
>
> 每条 `[Source N]` 可在「Citation Viewer」中查看对应原文片段,「Citation Verification」报告逐条说明该引文是否真实支持论断。

## 📄 License

MIT(如适用,请根据实际情况补充)
