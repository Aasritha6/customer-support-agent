from concurrent.futures import ThreadPoolExecutor

import pytest

from agents.refund_store import RefundStore
from models.schemas import AgentName, ConversationStatus, ExtractedEntities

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


def reply_to_known_customer(orch, *messages):
    state = orch.start_conversation()
    state.entities = ExtractedEntities(customer_id="CUST-1001")  # this account has a duplicate charge
    for message in messages:
        response = orch.send_message(state.conversation_id, message)
    return response.content


@pytest.mark.parametrize("message", [
    "I want a refund for April please, thanks",
    "Please refund the duplicate April charge, thank you!",
    "Please refund me, how long will it take?",
    "I want a refund because I do not need two charges",
    "I want my money back",
    "I was double-charged, please refund me",
    "I want a refund",
    "Can I get a refund?",
    "Refund the April charge please",
    "What is your refund policy? I want a refund for April.",
    "I'd like a refund for the double charge",
    "Could you please refund my duplicate charge?",
    "Thanks for the help. I need a full refund",
    "I would like to request a refund, thank you",
    "You billed me two times, give me my money back",
    "Why was I charged twice and can I get a refund?",
    "I don't want a credit, I want a refund",
    "We need our money back. When will it arrive?",
    "I was charged twice, can you refund me?",
    "I'm requesting a refund",
    "I do not need two charges I want a refund",
    "This is ridiculous I want a refund",
    "Can I please have a refund? I do not know what went wrong",
    "I don\u2019t understand this bill. Please issue a refund",
])
def test_request_for_money_is_approved(make_orchestrator, message):
    assert "I've approved the refund" in reply_to_known_customer(make_orchestrator(), message)


@pytest.mark.parametrize("message", [
    "What happens if a customer gets charged twice?",
    "What is your policy if someone is charged twice?",
    "Why was I charged twice? I do not want a refund.",
    "I don't think I need a refund",
    "I do not think we want a refund",
    "What is your refund policy?",
    "How long do refunds take?",
    "When will I get my refund?",
    "Do you give refunds for outages?",
    "Thanks for the refund!",
    "I don't want a refund, I just want to understand my invoice",
    "Where is my refund?",
    "What are the refund rules?",
    "How can I get a refund?",
    "How do I request a refund?",
    "Will I be charged twice if I upgrade mid-month?",
    "I was charged twice but I'm not asking for a refund",
    "I don't need my money back, I want to know why I was double-charged",
    "When would you refund me for an outage?",
    "What if I want a refund next month?",
    "Who decides whether I get my money back?",
    "Please don't refund me",
    "I don't want you to refund the charge",
    "I never asked you to refund me",
    "I no longer want a refund",
    "My boss asked whether I want a refund",
    "I want a refund policy document",
    "Is it possible to get a refund?",
    "Please explain how a duplicate charge is refunded",
    "I would like to read the refund policy",
])
def test_question_or_refusal_does_not_approve_a_refund(make_orchestrator, message):
    content = reply_to_known_customer(make_orchestrator(), message)
    assert "I've approved the refund" not in content
    assert "Do you want me to refund" not in content


@pytest.mark.parametrize("message", [
    "I was charged twice for April",
    "Your system billed me double",
    "My colleague was charged twice last year and you fixed it",
    "If I cancel, can I get a refund?",
    "Refund for April",
])
def test_unclear_message_is_confirmed_before_refunding(make_orchestrator, message):
    orch = make_orchestrator()
    assert "Do you want me to refund" in reply_to_known_customer(orch, message)
    assert "I've approved the refund" not in reply_to_known_customer(orch, message, "no thanks")
    assert "I've approved the refund" not in reply_to_known_customer(orch, message, "How do I reset my API key?", "yes")
    assert "I've approved the refund" in reply_to_known_customer(orch, message, "Yes please")


def test_id_sent_with_a_new_question_is_confirmed_before_refunding(make_orchestrator):
    response, _ = ask(
        make_orchestrator(), "I was charged twice", "I'm CUST-1001. How do I download an invoice?"
    )
    assert "Do you want me to refund" in response.content


@pytest.mark.parametrize("customer_id", ["CUST1001", "cust_1001", "Cust 1001"])
def test_other_spellings_of_the_customer_id_are_accepted(make_orchestrator, customer_id):
    response, _ = ask(make_orchestrator(), "I want a refund, I was charged twice", customer_id)
    assert "I've approved the refund" in response.content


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


@pytest.mark.parametrize("reply", [
    "CUST-1001. Do not refund it",
    "CUST-1001, I changed my mind, cancel it",
    "I no longer want it. CUST-1001",
])
def test_refusal_sent_with_the_id_stops_the_refund(make_orchestrator, reply):
    response, state = ask(make_orchestrator(), "I was charged twice", reply)
    assert "I won't go ahead" in response.content
    assert state.refund_needs_customer_id is False


@pytest.mark.parametrize("reply", ["Ok, I want to upgrade my plan", "Sure, what does that involve?"])
def test_yes_must_be_the_whole_answer(make_orchestrator, reply):
    content = reply_to_known_customer(make_orchestrator(), "I was charged twice", reply)
    assert "I've approved the refund" not in content
