"""Run the four end-to-end support scenarios and print each conversation.

Usage: python3 -m run_demo
"""
from __future__ import annotations

from knowledge_base.ingest import load_retriever
from llm.client import get_llm_client
from llm.embeddings import get_embedding_client
from orchestration.orchestrator import Orchestrator

SCENARIOS = [
    (
        "Scenario 1 — Single-Agent Resolution",
        "My CloudDash alerts stopped firing after I updated my AWS integration "
        "credentials yesterday. I'm on the Pro plan.",
    ),
    (
        "Scenario 2 — Cross-Agent Handover",
        "I want to upgrade from Pro to Enterprise, but first can you check if "
        "the SSO integration issue I reported last week has been resolved?",
    ),
    (
        "Scenario 3 — Escalation to Human",
        "I've been charged twice for April. I need an immediate refund and I "
        "want to speak to a manager.",
    ),
    (
        "Scenario 4 — KB Retrieval Failure",
        "Does CloudDash support integration with Datadog for cross-platform "
        "alerting?",
    ),
]


def main() -> None:
    llm = get_llm_client()
    embeddings = get_embedding_client()
    print(f"LLM client: {llm.__class__.__name__} | Embedding client: {embeddings.__class__.__name__}\n")

    retriever = load_retriever(embedding_client=embeddings, llm=llm)

    for title, customer_message in SCENARIOS:
        orchestrator = Orchestrator(llm, retriever)
        state = orchestrator.start_conversation()
        print(f"{'=' * 70}\n{title}\n{'=' * 70}")
        print(f"\nCustomer: {customer_message}")

        response = orchestrator.send_message(state.conversation_id, customer_message)
        print(f"\n{response.content}")
        print(
            f"\n[final_agent={response.agent_name.value} | citations={response.citations} | "
            f"guardrail_flags={response.guardrail_flags} | conversation_status={state.status.value}]\n"
        )


if __name__ == "__main__":
    main()
