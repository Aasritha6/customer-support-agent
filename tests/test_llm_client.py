import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from dotenv import dotenv_values

from llm.client import GroqLLMClient


class FakeChatOpenAI:
    """Stands in for LangChain's client and remembers what it was asked for."""

    def __init__(self, **settings):
        self.settings = settings

    def bind(self, max_tokens):
        self.settings["max_tokens"] = max_tokens
        return self

    def invoke(self, messages):
        return SimpleNamespace(content="billing")


def test_groq_client_uses_a_live_model_and_leaves_room_for_reasoning(monkeypatch):
    messages = ModuleType("langchain_core.messages")
    messages.HumanMessage = messages.SystemMessage = lambda content: content
    openai = ModuleType("langchain_openai")
    openai.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_core", ModuleType("langchain_core"))
    monkeypatch.setitem(sys.modules, "langchain_core.messages", messages)
    monkeypatch.setitem(sys.modules, "langchain_openai", openai)
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    client = GroqLLMClient()

    assert client.complete("system", "prompt", max_tokens=10) == "billing"
    assert client._model.settings["model"] == "openai/gpt-oss-120b"
    assert client._model.settings["max_tokens"] >= 1000


def test_copying_the_example_env_file_keeps_mock_mode():
    example = dotenv_values(Path(__file__).parent.parent / ".env.example")
    assert not example["GROQ_API_KEY"]
