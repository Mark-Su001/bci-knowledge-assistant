"""
Shared helpers used across the pipeline and the Streamlit UI.
"""

import re

from pathlib import Path


def format_source(doc):
    """Return (filename, page) for a retrieved document.

    Pages are converted to 1-based numbering for display.
    """

    source = doc.metadata.get("source", "Unknown")

    page = doc.metadata.get("page", "Unknown")

    if isinstance(page, int):

        page += 1

    filename = Path(source).name

    return filename, page


def extract_cited_sources(answer):
    """Extract cited source numbers from a generated answer."""

    return set(
        int(num)
        for num in re.findall(r"\[Source\s+(\d+)\]", answer)
    )


def clean_answer_for_display(answer):
    """Remove [Source N] markers for display."""

    return re.sub(
        r"\s*\[Source\s+\d+\]",
        "",
        answer
    ).strip()


def format_history(history, max_turns=6):
    """Format recent conversation turns for prompts.

    history: list of (user_question, assistant_answer) tuples.
    The history is dialogue only and must not be cited.
    """

    if not history:

        return "No previous conversation."

    lines = []

    for i, (user_msg, assistant_msg) in enumerate(history[-max_turns:], 1):

        lines.append(
            f"Turn {i}\n"
            f"User: {user_msg}\n"
            f"Assistant: {assistant_msg}"
        )

    return "\n\n".join(lines)
