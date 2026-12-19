"""Presentation helpers for the Streamlit research workspace."""

from base64 import b64encode
from functools import lru_cache
from math import exp, sin
from pathlib import Path

import streamlit as st

from src.core.utils import format_source

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "data" / "papers"
PAPER_URL = "https://github.com/Mark-Su001/bci-knowledge-assistant/blob/master/data/papers/"

# Only link the public sample corpus. Local additions stay local.
PAPER_TITLES = {
    "11571_2021_Article_9676.pdf": "Brain encoding and decoding mechanisms for EEG-based BCI",
    "BCI_Survey.pdf": "EEG-based BCIs · Signal sensing and computational intelligence",
    "Guetschel_2024_J._Neural_Eng._21_061002.pdf": "Deep representation learning for BCIs",
    "fnbot-14-00025.pdf": "EEG-based BCI · Challenges and possible solutions",
    "fncom-16-1006763.pdf": "Deep learning for EEG-based BCI applications",
    "fnhum-15-643386.pdf": "Short and zero calibration for EEG-based BCIs",
    "fnins-15-733546.pdf": "Reducing calibration time in EEG-based BCIs",
    "sensors-22-03331-v3.pdf": "Past, present, and future of EEG-based BCI applications",
    "sensors-23-06001.pdf": "State of the art in brain-computer interface technology",
}

SAMPLES = (
    ("neurology", "脑机接口如何解读大脑信号？", "How does a BCI decode brain signals?"),
    ("compare_arrows", "P300 和 SSVEP 有什么区别？", "How do P300 and SSVEP differ?"),
    ("graphic_eq", "如何去除 EEG 信号中的噪声？", "How is noise removed from EEG?"),
    ("directions_run", "运动想象需要真的做动作吗？", "Does motor imagery require movement?"),
)


def tr(zh, en):
    return en if st.session_state.english else zh


def svg_image(svg, name):
    data = b64encode(svg.encode()).decode()
    return f'<img class="{name}" alt="" src="data:image/svg+xml;base64,{data}">'


LOGO = svg_image("""
    <svg xmlns="http://www.w3.org/2000/svg" width="38" height="38" viewBox="0 0 38 38">
      <rect width="38" height="38" rx="12" fill="#3959ea"/>
      <path d="M7 19h4l3-7 4 15 4-19 3 15 2-4h4" stroke="white" stroke-width="2.3"
            fill="none" stroke-linejoin="round" stroke-linecap="round"/>
    </svg>""", "logo")


@lru_cache(maxsize=1)
def wave():
    """Draw a decorative stack of signal traces. No external assets required."""
    traces = []
    for row in range(23):
        t = row / 22
        points = []
        for x in range(-360, 361, 3):
            u = x + 55 * (t - .5)
            y = 76 + (t - .5) * 22
            y += 54 * exp(-(u / 111) ** 2) * sin(u / 26 - t * 2.5)
            y += 20 * exp(-((u - 135) / 82) ** 2) * sin(u / 24 + t * 4)
            y += 16 * exp(-((u + 160) / 87) ** 2) * sin(u / 28 - t * 4)
            points.append(f"{x + 360},{y:.1f}")
        traces.append(f'<polyline points="{" ".join(points)}"/>')
    return svg_image(f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 152" fill="none">
      <defs>
        <linearGradient id="ink">
          <stop stop-color="#23bbcc" stop-opacity="0"/>
          <stop offset=".26" stop-color="#139ddf"/>
          <stop offset=".52" stop-color="#3154ff"/>
          <stop offset=".73" stop-color="#8656ed"/>
          <stop offset="1" stop-color="#9563eb" stop-opacity="0"/>
        </linearGradient>
      </defs>
      <g stroke="url(#ink)" stroke-width="1.15" stroke-opacity=".61">
        {''.join(traces)}
      </g>
    </svg>""", "signal")


def change_language():
    st.session_state.english = not st.session_state.english


def reset_chat():
    st.session_state.messages = []
    st.session_state.pending = None
    st.session_state.prompt = ""


def header():
    files = sorted(PAPERS.glob("*.pdf"))

    @st.dialog(tr("文献库", "Paper library"))
    def show_papers():
        st.caption(tr("本地 PDF 文件 · 点击标题在 GitHub 查看公开论文",
                      "Local PDFs · Select a title to view the public paper on GitHub"))
        with st.container(height=385, border=False):
            for paper in files:
                if paper.name in PAPER_TITLES:
                    st.link_button(PAPER_TITLES[paper.name], PAPER_URL + paper.name,
                                   icon=":material/article:", width="stretch")
                else:
                    st.text(paper.name)
            if not files:
                st.info(tr("请将论文放入 data/papers 目录。", "Add PDFs to data/papers."))

    with st.container(key="navigation", horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute", wrap=False):
        st.html(f'<div class="brand">{LOGO}<strong>BCI<span> Knowledge Assistant</span></strong></div>',
                width="content")
        with st.container(horizontal=True, width="content", wrap=False, gap="small"):
            if st.button(tr("文献库", "Library") + f" · {len(files)}", key="library",
                         icon=":material/menu_book:", type="tertiary"):
                show_papers()
            st.button(tr("EN", "中文"), key="language", on_click=change_language,
                      icon=":material/language:", type="tertiary")
            if st.session_state.messages:
                st.button(tr("新对话", "New chat"), key="new_chat", icon=":material/add:",
                          on_click=reset_chat)


def fill_prompt(question):
    st.session_state.prompt = question


def intro(submit):
    with st.container(key="welcome"):
        title = tr("探索脑机接口研究", "Explore BCI research")
        subtitle = tr("用中英文提问，对照论文原文和页码核查回答。",
                      "Ask in English or Chinese. Trace answers back to passages and page numbers.")
        st.html(f'<div class="hero">{wave()}<h1>{title}</h1><p>{subtitle}</p></div>')
        st.chat_input(tr("想了解 BCI 或 EEG 的哪些问题？", "Ask about BCI or EEG…"),
                      key="prompt", on_submit=submit)
        st.html('<div class="examples">' + tr("试试这些问题", "Suggested questions") + '</div>')
        for offset in (0, 2):
            with st.container(horizontal=True, key=f"examples_{offset}"):
                for i in (offset, offset + 1):
                    icon, zh, en = SAMPLES[i]
                    question = tr(zh, en)
                    st.button(question, key=f"sample_{i}", icon=f":material/{icon}:",
                              on_click=fill_prompt, args=(question,), width="stretch")


def render_answer(message):
    st.markdown(message["content"])
    docs = message["docs"]
    cited = message["cited_sources"]
    missing = cited.difference(range(1, len(docs) + 1))
    if missing:
        markers = ", ".join(f"[Source {i}]" for i in sorted(missing))
        st.warning(tr("未找到对应原文 ", "No matching passage for ") + markers)

    count = len(cited - missing)
    with st.expander(tr("引用原文", "Citation Viewer") + f" · {count}",
                     icon=":material/menu_book:"):
        if not cited:
            st.info(tr("这条回答没有生成引文。", "No citations were generated."))
        for i, doc in enumerate(docs, 1):
            if i not in cited:
                continue
            filename, page = format_source(doc)
            st.markdown(f"**Source {i}**")
            if filename in PAPER_TITLES:
                st.markdown(f"[{PAPER_TITLES[filename]} ↗]({PAPER_URL}{filename})")
            st.caption(tr(f"{filename} · PDF 第 {page} 页", f"File: {filename} | PDF page: {page}"))
            st.text(doc.page_content)

    with st.expander(tr("引文核查", "Citation Verification"), icon=":material/fact_check:"):
        st.caption(tr("由模型核查，引用前请对照论文原文。",
                      "Model assessment. Check the original passages before citing."))
        st.markdown(message["verification"])

    st.caption(tr(f"筛选后保留 {len(docs)} 段原文", f"Passages retained after filtering: {len(docs)}"))
