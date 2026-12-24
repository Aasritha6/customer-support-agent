"""Runs the real chat page without a browser and without an API server."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from guardrails import daily_limits
from llm.client import LLMClient, MockLLMClient

PAGE = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")
REFUND = "I was charged twice for April, please refund me. My ID is CUST-1001."


@pytest.fixture(autouse=True)
def fresh_page(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")  # empty, so a local .env can't switch the real model on
    st.cache_resource.clear()


def open_page():
    page = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not page.exception
    return page


def say(page, text):
    page.chat_input[0].set_value(text).run()
    assert not page.exception
    return page.session_state.messages[-1]["content"]


def test_chat_works_without_an_api_server():
    assert "approved the refund" in say(open_page(), REFUND)


def test_two_visitors_do_not_share_chats_or_refunds():
    ann, bob = open_page(), open_page()
    assert "approved the refund" in say(ann, REFUND)
    assert bob.session_state.messages == []
    assert "approved the refund" in say(bob, REFUND)
    assert "approved the refund" not in say(ann, REFUND)


def test_page_says_when_the_mock_model_is_used():
    assert any("mock model" in box.value for box in open_page().info)


def test_limit_message_then_the_mock_model(monkeypatch):
    class PretendRealModel(LLMClient):
        model_name = "pretend"

        def complete(self, system, prompt, max_tokens=600):
            return MockLLMClient().complete(system, prompt, max_tokens)

    monkeypatch.setattr("llm.client.get_llm_client", PretendRealModel)
    monkeypatch.setattr(daily_limits, "LIMITS", daily_limits.DailyLimits("test", per_visitor=1, total=9))
    page = open_page()
    say(page, "How do I add a team member?")
    page.chat_input[0].set_value("And how do I remove one?").run()
    assert "your limit of 1" in page.warning[0].value
    next(b for b in page.button if b.label == "Continue with the mock model").click().run()
    assert any("mock model" in box.value for box in page.info)
    assert say(page, REFUND)
