# BCI Knowledge Assistant · 脑机接口论文问答

**一句回答，能追到哪篇论文的哪一页？** 用中文或英文提问，在回答中找到 `[Source N]`，再打开引文查看器核对原文。项目随附 [9 篇 BCI 与 EEG 论文](data/papers)，支持多轮追问。

[English guide](README.en.md) · [离线演示](docs/demo.html) · [运行完整应用](#quickstart) · [贡献评测问题](#contribute)

[![中英双语离线演示。选择 P300 的回答，核对 PDF 第 2 页中的约 300 毫秒。](docs/preview.png)](docs/demo.html)

**免安装体验**　打开 [demo.html](docs/demo.html)，点击文件右上角的 **Download raw file**，双击下载的文件。切换 P300 与 SSVEP、运动想象、证据不足三个示例，点选句子查看英文原文。截图来自这个独立演示。示例回答和核查说明均预先编写，查看完整论文链接时才需要联网。

<details>
<summary>直接在 GitHub 看一个例子 · 每个人的 P300 都恰好在 300 毫秒出现吗？</summary>

仅凭这段证据，无法得出每个人都恰好在这一时刻出现 P300 的结论。

> For example, the P300 ERP can be detected after a rare and relevant stimulus onset, with a latency **around 300 ms**.

[Huang 等，2021，PDF 第 2 页](data/papers/fnins-15-733546.pdf) 用了 **around**。它给出了近似时间，没有给出每位参与者的潜伏期。这里演示的是如何识别一个原文无法支持的限定词。

</details>

<a id="quickstart"></a>
## 运行完整应用

![Streamlit 首页，包含提问框、示例问题、文献库和中英文切换](docs/app.png)

点击示例会把问题填入输入框，编辑后按 Enter 发送。右上角的 **文献库** 列出本地 PDF，随项目提供的论文可在 GitHub 上查看。点击 **EN** 切换界面语言。**新对话** 会清空当前对话。

建议使用 Python 3.13。已下载项目的用户可直接在项目根目录创建虚拟环境。

```bash
git clone https://github.com/Mark-Su001/bci-knowledge-assistant.git
cd bci-knowledge-assistant
python -m venv .venv
```

Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 执行 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements-app.txt
```

[运行依赖](requirements-app.txt) 不指定 CUDA 构建。程序检测到可用的 CUDA 时使用 GPU，否则使用 CPU。原始 [环境快照](requirements.txt) 保留了 `+cu130` 版本，供复现原环境时参考。

**首次建库**会下载嵌入模型，无需 API 密钥。已有索引请先备份，命令会删除并重建 `database/chroma_db/`。

```bash
python -m src.core.vector_store
```

将 [.env.example](.env.example) 复制为 `.env`，填入 `DEEPSEEK_API_KEY`。已有 `.env` 时直接编辑，避免覆盖。启动应用后，试着问“P300 和 SSVEP 有什么区别？”，再追问“哪段原文提到了刺激频率？”

```bash
python -m streamlit run app.py
```

首次提问会加载重排模型。在线问答会将问题、部分对话历史和检索片段发送到配置的模型服务，可能产生费用。请勿提交密钥或上传敏感材料。

**如何核对回答**　按正文编号在 **引用原文** 中查找文件名、PDF 页码和原文。**引文核查** 展示同一模型另一次调用的判断，可能出错。编号只在当前回答中有效。若模型判断证据不足，系统会跳过答案生成。

## ✨ 核心特性

| 特性 | 说明 |
|---|---|
| **混合检索** | 稠密检索(Dense MMR)+ 稀疏检索(BM25),经 RRF(倒数排名融合)合并 |
| **Cross-Encoder 重排** | 融合后取前 20 候选,由 bge-reranker-base 精排,返回 Top 5 |
| **查询改写** | 结合多轮对话历史,将口语化提问改写成检索友好的查询(解析代词指代) |
| **上下文过滤** | LLM 对候选文本块做相关性过滤,无关内容不进提示词 |
| **上下文充分性检查** | 模型判定检索内容不足时跳过答案生成 |
| **引文生成与校验** | 回答逐句标注 `[Source N]`,随后由同一模型另行检查引文能否支持论断 |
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
├── requirements-app.txt        # 运行依赖
├── docs/demo.html              # 独立双语演示
├── tests/                      # Streamlit 界面回归测试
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
│   └── papers/                 # BCI 综述论文(PDF,已纳入版本库)
└── database/
    └── chroma_db/              # ChromaDB 持久化向量库(git 忽略,需本地构建)
```

## ⚙️ 配置说明

模型、路径和检索参数见 [config.py](src/core/config.py)。历史轮数由 [app.py](app.py) 和 [utils.py](src/core/utils.py) 控制。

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

<a id="contribute"></a>
## 帮忙验证一个问题

欢迎在 [Issues](https://github.com/Mark-Su001/bci-knowledge-assistant/issues) 提交一个可以核查的 BCI 问题。写明**问题、预期回答或拒答理由、仓库内 PDF 文件名和页码**。尤其欢迎容易把“可能”误读成“一定”的例子。请勿粘贴密钥、完整日志或个人信息。

修改界面后可用固定的问答结果测试引文展示、历史回放和无效编号，无需 API 密钥或向量库。

```bash
python -m unittest discover -s tests -v
```
