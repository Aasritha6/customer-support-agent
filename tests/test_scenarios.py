from models.schemas import AgentName, ConversationStatus, ExtractedEntities


def test_scenario_1_single_agent_resolution(make_orchestrator):
    orch = make_orchestrator()
    state = orch.start_conversation()
    response = orch.send_message(
        state.conversation_id,
        "My CloudDash alerts stopped firing after I updated my AWS integration "
        "credentials yesterday. I'm on the Pro plan.",
    )
    assert response.agent_name == AgentName.TECHNICAL
    assert "KB-002" in response.citations
    assert state.status == ConversationStatus.OPEN


def test_scenario_2_cross_agent_handover(make_orchestrator):
    orch = make_orchestrator()
    state = orch.start_conversation()
    response = orch.send_message(
        state.conversation_id,
        "I want to upgrade from Pro to Enterprise, but first can you check if "
        "the SSO integration issue I reported last week has been resolved?",
    )
    # both legs of the multi-intent message should have been addressed
    visited_agents = {h.target_agent for h in state.handover_history} | {AgentName.TRIAGE}
    assert AgentName.TECHNICAL in visited_agents
    assert AgentName.BILLING in visited_agents
    assert response.agent_name == AgentName.BILLING
    assert any(c.startswith("KB-00") or c.startswith("KB-01") for c in response.citations)


def test_scenario_3_escalation_to_human(make_orchestrator):
    orch = make_orchestrator()
    state = orch.start_conversation()
    response = orch.send_message(
        state.conversation_id,
        "I've been charged twice for April. I need an immediate refund and I "
        "want to speak to a manager.",
    )
    assert response.agent_name == AgentName.ESCALATION
    assert state.status == ConversationStatus.ESCALATED
    assert state.entities.urgency.value == "high"
    # routed through billing before escalating, per the expected flow
    assert any(h.source_agent == AgentName.BILLING for h in state.handover_history)


def test_scenario_4_kb_retrieval_failure_is_acknowledged_honestly(make_orchestrator):
    orch = make_orchestrator()
    state = orch.start_conversation()
    response = orch.send_message(
        state.conversation_id,
        "Does CloudDash support integration with Datadog for cross-platform alerting?",
    )
    # The agent must not fabricate a yes/no — it should ground its answer in
    # KB-006, which explicitly states there's no native Datadog integration,
    # OR escalate if nothing relevant were found at all. Either way, it must
    # never claim unsupported specifics without a citation.
    if response.citations:
        assert "KB-006" in response.citations
    else:
        assert response.agent_name == AgentName.ESCALATION


def test_scenario_3_known_customer_with_small_verified_charge_is_auto_resolved(make_orchestrator):
    """A refund within agent authority, with no explicit manager request,
    should resolve without escalating — contrast case to Scenario 3."""
    orch = make_orchestrator()
    state = orch.start_conversation()
    state.entities = ExtractedEntities(customer_id="CUST-1001")
    response = orch.send_message(
        state.conversation_id, "I was charged twice for my plan this month, can I get a refund?"
    )
    assert response.agent_name == AgentName.BILLING
    assert state.status == ConversationStatus.OPEN
    assert "KB-015" in response.citations


def test_nonsense_question_gets_no_citations_and_is_escalated(make_orchestrator):
    orch = make_orchestrator()
    state = orch.start_conversation()
    response = orch.send_message(state.conversation_id, "asdf qwerty zxcv banana")
    assert response.citations == []
    assert response.agent_name == AgentName.ESCALATION
    assert state.handover_history[-1].reason == "no_kb_match"


def test_confidence_follows_the_match_strength(make_orchestrator):
    orch = make_orchestrator()

    def confidence(question):
        state = orch.start_conversation()
        return orch.send_message(state.conversation_id, question).confidence

    assert confidence("How do I regenerate my API key?") == 1.0
    assert confidence("Our dashboard takes forever to load") < 0.5
