from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import library as library_module
from agent import LogisticsAgent
from library import Library
from tests.helpers import WordEmbeddings

SAMPLE = Path(__file__).parents[1] / "sample" / "logistics-handbook.pdf"


class ScriptedModel(GenericFakeChatModel):
    """Plays back fixed replies, so the tests check our code and not the language model."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(tool: str, query: str, number: int = 1) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": tool, "args": {"query": query}, "id": str(number)}])


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(library_module, "MAX_DISTANCE", 0.95)  # word counts spread wider than real embeddings
    library = Library(tmp_path / "db", WordEmbeddings())
    library.add(SAMPLE)

    def start(*replies, search=lambda query: f"Web result for {query}"):
        agent = LogisticsAgent(library, ScriptedModel(messages=iter(replies)), search)
        return list(agent.run([("user", "question")]))

    return start


def test_document_search_returns_the_page(run):
    steps = run(call("search_documents", "free storage days for each pallet"), AIMessage("Seven days."))
    assert [s.kind for s in steps] == ["call", "result", "answer"]
    assert "logistics-handbook.pdf, page 4" in steps[1].text and "seven days" in steps[1].text
    assert steps[-1].text == "Seven days."


def test_both_tools_can_be_used_for_one_question(run):
    steps = run(call("search_documents", "delivery", 1), call("search_web", "port delays", 2), AIMessage("Done."))
    assert [s.tool for s in steps if s.kind == "call"] == ["search_documents", "search_web"]
    assert steps[3].text == "Web result for port delays"


def test_unrelated_query_says_nothing_was_found(run):
    assert run(call("search_documents", "quantum xylophone"), AIMessage("No."))[1].text == "Nothing in the documents."


def test_endless_tool_use_is_stopped(run):
    with pytest.raises(Exception, match="(?i)recursion"):
        run(*[call("search_web", "again", i) for i in range(50)])


def test_web_search_failure_becomes_a_message(monkeypatch):
    import agent

    class Broken:
        def text(self, *args, **kwargs):
            raise TimeoutError("slow")

    monkeypatch.setattr(agent, "DDGS", Broken)
    assert agent.web_results("rates") == "The web search failed: slow"
