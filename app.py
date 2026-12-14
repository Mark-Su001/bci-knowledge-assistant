
import streamlit as st

from src.core.rag_pipeline import ask_question
from src.core.utils import extract_cited_sources, format_source


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="BCI Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# Custom CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #05060A;
    color: #E8F0F8;
}

[data-testid="stSidebar"] {
    background-color: #0A0D14;
    border-right: 1px solid #17202B;
}

.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #00E5FF;
    letter-spacing: 1px;
}

.subtitle {
    color: #8293A5;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    color: #00E5FF;
    font-size: 18px;
    font-weight: 600;
}

.answer-box {
    background-color: #0D121B;
    border: 1px solid #18313E;
    border-radius: 12px;
    padding: 20px;
    line-height: 1.8;
}

.source-box {
    background-color: #0D121B;
    border: 1px solid #253344;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 10px;
}

.metric-box {
    background-color: #0D121B;
    border: 1px solid #18313E;
    border-radius: 10px;
    padding: 12px;
}

div.stButton > button {
    background-color: #00BFD8;
    color: #05060A;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #00E5FF;
    color: #05060A;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# Helper Functions
# ==========================================

def build_history(messages, max_turns=6):
    """Collect recent (user, assistant) pairs from chat history."""

    history = []

    current_question = None

    for message in messages:

        if message["role"] == "user":

            current_question = message["content"]

        elif (
            message["role"] == "assistant"
            and current_question is not None
        ):

            history.append(
                (current_question, message["display_answer"])
            )

            current_question = None

    return history[-max_turns:]


# ==========================================
# Sidebar
# ==========================================

with st.sidebar:

    st.markdown(
        "<div class='main-title'>BCI ASSISTANT</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>Scientific Research Assistant</div>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### System Capabilities")

    st.markdown("""
    - PDF-based Knowledge Retrieval
    - Query Rewriting
    - MMR Retrieval
    - Context Filtering
    - Context Sufficiency Detection
    - Citation Verification
    """)

    st.divider()

    st.markdown("### Example Questions")

    example_questions = [
        "What is a brain-computer interface?",
        "What is motor imagery in BCI?",
        "What is the difference between P300 and SSVEP?",
        "What are the common EEG preprocessing methods?"
    ]

    for example in example_questions:

        if st.button(
            example,
            key=f"example_{example}",
            use_container_width=True
        ):

            st.session_state.pending_question = example

    st.divider()

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()


# ==========================================
# Initialize Session State
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==========================================
# Main Header
# ==========================================

st.markdown(
    "<div class='main-title'>BCI Knowledge Assistant</div>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='subtitle'>
    An intelligent research assistant for Brain-Computer
    Interfaces and EEG scientific literature.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# Display Chat History
# ==========================================

for message_index, message in enumerate(
    st.session_state.messages
):

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            # Display clean answer without citations
            st.markdown(message["display_answer"])

            # Citation Viewer
            with st.expander("📚 Citation Viewer"):

                cited_sources = message["cited_sources"]
                docs = message["docs"]

                if not cited_sources:

                    st.info("No citations were generated.")

                else:

                    for i, doc in enumerate(docs, 1):

                        if i not in cited_sources:
                            continue

                        filename, page = format_source(doc)

                        st.markdown(f"**Source {i}**")

                        st.caption(
                            f"File: {filename} | Page: {page}"
                        )

                        st.markdown("Original passage:")

                        st.markdown(
                            f"> {doc.page_content}"
                        )

                        st.divider()

            # Citation Verification
            with st.expander("🔍 Citation Verification"):

                st.markdown(message["verification"])


# ==========================================
# User Input
# ==========================================

user_input = st.chat_input(
    "Ask a question about BCI or EEG..."
)

if st.session_state.pending_question:

    user_input = st.session_state.pending_question
    st.session_state.pending_question = None


# ==========================================
# Process Question
# ==========================================

if user_input:

    # Build conversation history from previous turns
    history = build_history(st.session_state.messages)

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner("Analyzing scientific literature..."):

            try:

                result = ask_question(user_input, history)

                answer = result.answer
                display_answer = result.display_answer
                docs = result.docs
                verification = result.verification

                # Extract original citations
                cited_sources = extract_cited_sources(answer)

                # Display clean answer
                st.markdown(display_answer)

                # Citation Viewer
                with st.expander("📚 Citation Viewer"):

                    if not cited_sources:

                        st.info("No citations were generated.")

                    else:

                        for i, doc in enumerate(docs, 1):

                            if i not in cited_sources:
                                continue

                            filename, page = format_source(doc)

                            st.markdown(f"**Source {i}**")

                            st.caption(
                                f"File: {filename} | Page: {page}"
                            )

                            st.markdown("Original passage:")

                            st.markdown(
                                f"> {doc.page_content}"
                            )

                            st.divider()

                # Citation Verification
                with st.expander("🔍 Citation Verification"):

                    st.markdown(verification)

                # Retrieved document count
                st.caption(
                    f"Retrieved relevant documents: {len(docs)}"
                )

                # Save conversation
                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "display_answer": display_answer,

                    "docs": docs,

                    "cited_sources": cited_sources,

                    "verification": verification

                })

            except Exception as e:

                st.error(f"An error occurred: {str(e)}")


# ==========================================
# Footer
# ==========================================

st.divider()

st.markdown(
    """
    <div style='text-align:center; color:#526273; font-size:12px;'>
    BCI Knowledge Assistant | RAG-based Scientific Research System
    </div>
    """,
    unsafe_allow_html=True
)
