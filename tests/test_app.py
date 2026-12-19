"""UI regression tests with fixed pipeline results. No model or API required."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


class CitationUITest(unittest.TestCase):
    def setUp(self):
        self.ask = Mock()
        pipeline = SimpleNamespace(ask_question=self.ask)
        modules = patch.dict("sys.modules", {"src.core.rag_pipeline": pipeline})
        modules.start()
        self.addCleanup(modules.stop)
        self.ui = AppTest.from_file(str(APP), default_timeout=15).run()

    def submit(self, question, answer, clean, docs):
        self.ask.return_value = SimpleNamespace(
            answer=answer, display_answer=clean, docs=docs, verification="Test report"
        )
        self.ui.chat_input[0].set_value(question).run()
        self.assertFalse(self.ui.exception)
        self.assertFalse(self.ui.error)

    def test_citations_survive_follow_up_but_stay_out_of_prompt_history(self):
        self.ui.button(key="language").click().run()
        docs = [
            SimpleNamespace(metadata={"source": "a.pdf", "page": 0}, page_content="Unused"),
            SimpleNamespace(metadata={"source": "b.pdf", "page": 5}, page_content="Evidence"),
        ]
        self.submit("First?", "Claim [Source 2]", "Claim", docs)
        self.assertIn("Claim [Source 2]", [m.value for m in self.ui.markdown])
        self.submit("And?", "Insufficient evidence", "Insufficient evidence", [])
        self.ask.assert_called_with("And?", [("First?", "Claim")])
        self.assertIn("Claim [Source 2]", [m.value for m in self.ui.markdown])
        self.assertEqual([t.value for t in self.ui.text], ["Evidence"])
        self.assertIn("File: b.pdf | PDF page: 6", [c.value for c in self.ui.caption])
        self.assertEqual(self.ui.info[0].value, "No citations were generated.")

    def test_example_does_not_send_until_submitted(self):
        self.ui.button(key="sample_1").click().run()
        self.ask.assert_not_called()
        self.assertFalse(self.ui.exception)
        self.assertFalse(self.ui.chat_message)

    def test_switch_language_and_clear_chat(self):
        doc = SimpleNamespace(metadata={"source": "paper.pdf", "page": 2}, page_content="Text")
        self.submit("问题", "回答 [Source 1]", "回答", [doc])
        self.assertIn("paper.pdf · PDF 第 3 页", [c.value for c in self.ui.caption])
        self.ui.button(key="language").click().run()
        self.assertIn("File: paper.pdf | PDF page: 3", [c.value for c in self.ui.caption])
        self.ask.assert_called_once()
        self.ui.button(key="new_chat").click().run()
        self.assertFalse(self.ui.exception)
        self.assertFalse(self.ui.chat_message)
        self.assertIn("P300", self.ui.button(key="sample_1").label)

    def test_unmatched_citation_is_flagged(self):
        self.submit("Question?", "Claim [Source 9]", "Claim", [])
        self.assertIn("[Source 9]", self.ui.warning[0].value)
        self.assertFalse(self.ui.text)


if __name__ == "__main__":
    unittest.main()
