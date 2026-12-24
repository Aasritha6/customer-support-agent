"""Terminal chat interface for the customer support agent.

Usage: python3 -m cli.main
Type 'exit' or 'quit' to end the conversation. Type '/trace' to print the
structured trace log for the current conversation.
"""
from __future__ import annotations

from knowledge_base.ingest import load_retriever
from llm.client import get_llm_client
from observability.logger import trace_logger
from orchestration.orchestrator import Orchestrator


def main() -> None:
    llm = get_llm_client()
    retriever = load_retriever()
    orchestrator = Orchestrator(llm, retriever)
    state = orchestrator.start_conversation()

    print("Customer Support Agent — type 'exit' to quit, '/trace' to inspect the trace log.")
    print(f"(conversation_id: {state.conversation_id} | llm: {llm.__class__.__name__})\n")

    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not message:
            continue
        if message.lower() in ("exit", "quit"):
            break
        if message == "/trace":
            for event in trace_logger.get_events(state.conversation_id):
                print(event)
            continue

        response = orchestrator.send_message(state.conversation_id, message)
        print(f"\n[{response.agent_name.value}] {response.content}")
        if response.citations:
            print(f"(sources: {', '.join(response.citations)})")
        if response.guardrail_flags:
            print(f"(guardrail flags: {', '.join(response.guardrail_flags)})")
        print()


if __name__ == "__main__":
    main()
