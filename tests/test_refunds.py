from concurrent.futures import ThreadPoolExecutor

import pytest

from agents.billing_agent import is_refund_request
from agents.refund_store import RefundStore
from models.schemas import AgentName, ConversationStatus

REFUND_REQUEST = "I was charged twice for April, please refund me. My ID is CUST-1001."


def ask(orch, *messages):
    """Send messages in one new conversation. Returns the last reply and the state."""
    state = orch.start_conversation()
    for message in messages:
        response = orch.send_message(state.conversation_id, message)
    return response, state


def test_only_the_first_of_three_requests_in_one_conversation_is_approved(make_orchestrator):
    orch = make_orchestrator()
    state = orch.start_conversation()
    replies = [orch.send_message(state.conversation_id, REFUND_REQUEST) for _ in range(3)]

    assert ["I've approved the refund" in r.content for r in replies] == [True, False, False]
    assert [r.agent_name for r in replies[1:]] == [AgentName.ESCALATION, AgentName.ESCALATION]
    assert state.handover_history[-1].reason == "refund_already_approved"


def test_refund_is_remembered_in_a_new_conversation(make_orchestrator):
    orch = make_orchestrator()
    first, _ = ask(orch, REFUND_REQUEST)
    second, state = ask(orch, REFUND_REQUEST)

    assert "I've approved the refund" in first.content
    assert "I've approved the refund" not in second.content
    assert state.status == ConversationStatus.ESCALATED


def test_refund_is_remembered_after_a_restart(make_orchestrator):
    first, _ = ask(make_orchestrator(), REFUND_REQUEST)
    second, _ = ask(make_orchestrator(), REFUND_REQUEST)  # new objects, same file on disk

    assert "I've approved the refund" in first.content
    assert "I've approved the refund" not in second.content


def test_repeat_reply_quotes_the_amount_without_a_grounding_flag(make_orchestrator):
    orch = make_orchestrator()
    ask(orch, REFUND_REQUEST)
    second, _ = ask(orch, REFUND_REQUEST)
    assert "$99.00" in second.content
    assert second.guardrail_flags == []


def test_customer_without_a_duplicate_charge_is_not_refunded(make_orchestrator):
    response, state = ask(make_orchestrator(), "I was charged twice, refund me. My ID is CUST-1003.")
    assert response.agent_name == AgentName.ESCALATION
    assert "approved" not in response.content


@pytest.mark.parametrize("message", [
    "What is your refund policy?",
    "How long do refunds take?",
    "When will I get my refund?",
    "Do you give refunds for outages?",
    "Thanks for the refund!",
    "I don't want a refund, I just want to understand my invoice",
])
def test_question_about_refunds_does_not_start_a_refund(message):
    assert not is_refund_request(message)


@pytest.mark.parametrize("message", [
    "I want a refund",
    "Can I get a refund?",
    "Refund the April charge please",
    "I was charged twice. When do I get my money back?",
    "What is your refund policy? I want a refund for April.",
])
def test_request_for_money_starts_a_refund(message):
    assert is_refund_request(message)


def test_policy_question_is_answered_from_the_knowledge_base(make_orchestrator):
    response, state = ask(make_orchestrator(), "What is your refund policy?")
    assert response.agent_name == AgentName.BILLING
    assert response.retrieved_chunks[0].article_id == "KB-015"
    assert state.status == ConversationStatus.OPEN
    assert state.refund_needs_customer_id is False


def test_policy_question_does_not_cancel_a_pending_refund(make_orchestrator):
    response, _ = ask(
        make_orchestrator(), "I want a refund, I was charged twice", "How long do refunds take?", "CUST-1001"
    )
    assert "I've approved the refund" in response.content


def test_only_one_of_many_simultaneous_saves_succeeds():
    store = RefundStore()
    with ThreadPoolExecutor(max_workers=8) as pool:
        saved = list(pool.map(lambda _: store.record("CUST-1001", "CH-1001-2", 99.0), range(20)))
    assert saved.count(True) == 1
