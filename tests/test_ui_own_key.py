"""Visitors with their own API key. The network is replaced by a function that writes down which key
each request carried, so these tests see what a real provider would see."""
import json
import os
from pathlib import Path

import httpx2 as httpx  # the HTTP library of the OpenAI client
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from guardrails import daily_limits
from llm.client import MockLLMClient

PAGE = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")
ANN, BOB, SERVER = "ann-own-key-1111", "bob-own-key-2222", "server-key-3333"


@pytest.fixture
def network(monkeypatch):
    class Network:
        requests = []
        rejected = set()
        while_waiting = None

    net = Network()
    net.requests = []

    def send(client, request, **kwargs):
        key = request.headers["authorization"].removeprefix("Bearer ")
        messages = json.loads(request.content)["messages"]
        net.requests.append((key, messages[-1]["content"]))
        if net.while_waiting:
            other_visitor, net.while_waiting = net.while_waiting, None
            other_visitor()
        if key in net.rejected:
            return httpx.Response(401, json={"error": {"message": "Invalid API Key"}}, request=request)
        text = MockLLMClient().complete(messages[0]["content"], messages[-1]["content"])
        return httpx.Response(200, request=request, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setenv("GROQ_API_KEY", SERVER)
    monkeypatch.setattr(daily_limits, "LIMITS", daily_limits.DailyLimits("test", per_visitor=0, total=0))
    st.cache_resource.clear()
    return net


def click(page, label):
    next(b for b in page.button if b.label == label).click().run()
    assert not page.exception


def open_page(key):
    page = AppTest.from_file(PAGE, default_timeout=60).run()
    page.text_input(key="own_Groq").set_value(key).run()
    assert not page.exception
    return page


def ask(page, name):
    page.chat_input[0].set_value(f"This is {name}. How do I add a team member?").run()
    assert not page.exception


def test_two_visitors_at_the_same_time_only_use_their_own_key(network):
    ann, bob = open_page(ANN), open_page(BOB)
    network.while_waiting = lambda: ask(bob, "bob")  # Bob asks while Ann's first request is still open
    ask(ann, "ann")
    assert {key for key, text in network.requests if "This is ann" in text} == {ANN}
    assert {key for key, text in network.requests if "This is bob" in text} == {BOB}
    assert SERVER not in {key for key, _ in network.requests}
    assert len(ann.session_state.messages) == len(bob.session_state.messages) == 2


def test_wrong_key_gives_a_clear_error_and_the_server_key_is_not_used(network, caplog):
    network.rejected = {ANN}
    page = open_page(ANN)
    ask(page, "ann")
    assert any("Groq rejected" in e.value for e in page.error)
    assert {key for key, _ in network.requests} == {ANN}
    shown = " ".join(box.value for box in [*page.error, *page.warning, *page.info, *page.caption, *page.markdown])
    assert ANN not in shown + caplog.text + str(page.query_params)
    assert ANN not in os.environ.values()


def test_text_that_is_not_a_key_is_refused_before_any_request(network):
    page = open_page("not a key\u2026")
    assert "doesn't look like a Groq key" in page.error[0].value
    assert network.requests == []


def test_remove_key_goes_back_to_the_free_tries(network):
    page = open_page(ANN)
    ask(page, "ann")
    click(page, "Remove key")
    assert page.session_state["own_Groq"] == ""
    asked = len(network.requests)
    ask(page, "ann")
    assert len(network.requests) == asked  # the free limit is 0 in these tests, so no request is made
    assert any("your limit of 0" in w.value for w in page.warning)
