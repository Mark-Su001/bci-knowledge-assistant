from pathlib import Path

import streamlit as st

from src.core.utils import extract_cited_sources
from src.ui import header, intro, render_answer, tr


st.set_page_config(page_title="BCI Knowledge Assistant", page_icon=":material/neurology:",
                   layout="wide")
st.html(Path(__file__).parent / "src" / "style.css")

state = st.session_state
state.setdefault("messages", [])
state.setdefault("english", False)
state.setdefault("pending", None)


def submit():
    state.pending = (state.prompt or "").strip()


def build_history(messages, max_turns=6):
    """Use completed turns only and keep source numbers local to each turn."""
    history = []
    question = None
    for message in messages:
        if message["role"] == "user":
            question = message["content"]
        elif message["role"] == "assistant" and question is not None:
            history.append((question, message["display_answer"]))
            question = None
    return history[-max_turns:]


def show_message(message):
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])
    elif message["role"] == "error":
        st.error(message["content"])
    else:
        with st.chat_message("assistant", avatar=":material/graphic_eq:"):
            render_answer(message)


def generate(question, history):
    with st.spinner(tr("正在检索论文并核对引文…", "Searching papers and checking citations…")):
        try:
            from src.core.rag_pipeline import ask_question

            result = ask_question(question, history)
            return {
                "role": "assistant",
                "content": result.answer,
                "display_answer": result.display_answer,
                "docs": result.docs,
                "cited_sources": extract_cited_sources(result.answer),
                "verification": result.verification,
            }
        except Exception:
            return {
                "role": "error",
                "content": tr(
                    "无法完成回答。请检查 API 密钥、模型连接和本地索引，然后重新提问。",
                    "Could not complete the answer. Check the API key, model connection and local index, then retry.",
                ),
            }


question = state.pending
state.pending = None
if question:
    history = build_history(state.messages)
    state.messages.append({"role": "user", "content": question})

header()
if not state.messages:
    intro(submit)
else:
    with st.container(key="thread"):
        for message in state.messages:
            show_message(message)
        if question:
            answer = generate(question, history)
            state.messages.append(answer)
            show_message(answer)
    st.chat_input(tr("继续提问…", "Ask a follow-up…"), key="prompt", on_submit=submit)
