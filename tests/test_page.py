"""Opens the real page without a browser, to catch errors that only show when it runs."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import library
from tests.helpers import WordEmbeddings

PAGE = str(Path(__file__).parents[1] / "app.py")


def test_page_opens_and_loads_the_sample(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path / "db"))
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(library, "local_embeddings", WordEmbeddings)
    page = AppTest.from_file(PAGE, default_timeout=30).run()
    assert not page.exception
    assert "GROQ_API_KEY" in page.warning[0].value
    next(b for b in page.sidebar.button if b.label == "Use the sample handbook").click().run()
    assert not page.exception
    assert any("logistics-handbook.pdf" in m.value for m in page.sidebar.markdown)
