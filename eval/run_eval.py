"""Measure how the relevance cutoff changes the answers (mock mode, no API key).

    python -m eval.run_eval              # try every cutoff on the tuning questions
    python -m eval.run_eval --held-out   # score both sets with no cutoff (0) and the chosen one

A question counts as correct if the expected article is among those cited (up to
three, in any position), or if nothing is cited when expected is null, meaning
the knowledge base has no answer.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from knowledge_base.ingest import load_retriever
from llm.client import MockLLMClient
from llm.embeddings import MockEmbeddingClient
from orchestration.orchestrator import Orchestrator
from retrieval.hybrid_retriever import MIN_RELEVANCE

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text())


def evaluate(orchestrator: Orchestrator, questions: list[dict], cutoff: int) -> str:
    orchestrator.retriever.min_relevance = cutoff
    answered = refused = 0
    mistakes = []
    for item in questions:
        state = orchestrator.start_conversation()
        citations = orchestrator.send_message(state.conversation_id, item["question"]).citations
        if item["expected"] is None and not citations:
            refused += 1
        elif item["expected"] in citations:
            answered += 1
        else:
            mistakes.append(f"    {item['question']} expected {item['expected']}, got {citations}")
    answerable = sum(1 for q in questions if q["expected"])
    unanswerable = len(questions) - answerable
    summary = (
        f"answered {answered}/{answerable}, refused {refused}/{unanswerable}, "
        f"total {answered + refused}/{len(questions)}"
    )
    return "\n".join([summary, *mistakes])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()

    logging.getLogger("clouddash").setLevel(logging.WARNING)
    llm = MockLLMClient()
    orchestrator = Orchestrator(llm, load_retriever(MockEmbeddingClient(), llm))

    if args.held_out:
        for name in ("tune", "held_out"):
            for cutoff in (0, MIN_RELEVANCE):  # 0 keeps every article: the "no cutoff" baseline
                print(f"{name}, cutoff {cutoff}: {evaluate(orchestrator, QUESTIONS[name], cutoff)}")
    else:
        for cutoff in range(6):
            print(f"cutoff {cutoff}: {evaluate(orchestrator, QUESTIONS['tune'], cutoff)}")


if __name__ == "__main__":
    main()
