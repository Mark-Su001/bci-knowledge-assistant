# BCI Knowledge Assistant

[中文](README.md) · [Offline demo](docs/demo.html) · [Source papers](data/papers)

Ask questions about brain–computer interfaces (BCI) and EEG in English or Chinese. Follow a claim’s `[Source N]` marker to the PDF filename, page and passage in **Citation Viewer**. The included corpus contains nine papers.

## Try a question without an API key

**Does P300 occur at exactly 300 ms in everyone?** The [review by Huang et al., PDF page 2](data/papers/fnins-15-733546.pdf) says “around 300 ms”. This passage gives an approximate latency. It cannot establish an exact value for every person.

Open [demo.html](docs/demo.html), select **Download raw file**, open the saved file in a browser and choose **English**. Select a claim to highlight the relevant words in the paper. The three examples and explanations are prewritten. The demo works offline except for external links.

## Run the Streamlit app

The [home screen](docs/app.png) opens in Chinese. Select **EN** to switch to English. Click an example to edit it before sending, or open **Library** to browse local PDFs and view the bundled papers on GitHub. **New chat** clears the current conversation.

Use Python 3.13. Start in the directory where you want to clone the project.

```bash
git clone https://github.com/Mark-Su001/bci-knowledge-assistant.git
cd bci-knowledge-assistant
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements-app.txt
```

The [runtime dependencies](requirements-app.txt) leave the PyTorch build selectable. The original [environment snapshot](requirements.txt) pins CUDA 13.0 builds. Inference uses CUDA when available and falls back to CPU.

**Back up any existing index first.** This command deletes and rebuilds `database/chroma_db/`. It downloads the embedding model on first use and requires no DeepSeek key.

```bash
python -m src.core.vector_store
```

Copy [.env.example](.env.example) to `.env` if you do not already have one. Set `DEEPSEEK_API_KEY` and keep it private. Live queries send questions, recent history and selected passages to the configured model provider and may incur charges.

```bash
python -m streamlit run app.py
```

Try “How do P300 and SSVEP differ?” and follow up with “Which passage mentions flicker frequency?” The reranker loads on first use.

## How to read the results

1. The app rewrites follow-up questions, combines dense MMR and BM25 results using reciprocal rank fusion, then reranks up to 20 candidates with a BGE cross-encoder.
2. The model filters the top five passages and checks whether they contain enough evidence. An insufficient result skips answer generation.
3. For each answer, match its source numbers to **Citation Viewer**. Numbers restart with each turn. **Citation Verification** uses a separate call to the same model. Check the passages yourself before citing a claim.

The [existing evaluation](src/evaluation/evaluate_retriever.py) covers dense MMR only. Its scores do not measure the hybrid pipeline. To suggest a test case, [open an issue](https://github.com/Mark-Su001/bci-knowledge-assistant/issues) with a question, expected answer or reason to abstain, and PDF filename and page.

Run UI tests with fixed responses and no API key or index.

```bash
python -m unittest discover -s tests -v
```
