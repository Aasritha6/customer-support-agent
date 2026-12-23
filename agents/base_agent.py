"""Base class for all agents.

An agent gets the conversation state and the latest message and returns an
AgentResponse: answer, hand over, or escalate. It never calls another agent
itself; handovers, fallbacks, guardrails and logging all live in the
orchestrator. That's what lets a new agent be added with one class and one
entry in config/agents.yaml.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.prompts import PromptTemplate

from llm.client import LLMClient
from models.schemas import AgentName, AgentResponse, ConversationState, RetrievedChunk
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.query_rewriter import rewrite_query

GROUNDED_REPLY_TEMPLATE = PromptTemplate.from_template(
    "TASK: GENERATE_RESPONSE\n"
    "PERSONA: {persona}\n"
    "CONTEXT:\n{context}\n"
    "QUERY: {query}\n"
    "INSTRUCTIONS: Answer the customer's query using ONLY the CONTEXT above. "
    "Cite the relevant article ID(s) inline like [KB-002] so the customer can "
    "verify the source. If the context does not actually answer the query, say "
    "so plainly and offer to escalate rather than guessing.\n"
)


class BaseAgent(ABC):
    name: AgentName

    def __init__(self, config: dict, llm: LLMClient, retriever: Optional[HybridRetriever] = None):
        self.config = config
        self.llm = llm
        self.retriever = retriever
        self.system_prompt: str = config.get("system_prompt", "You are a helpful CloudDash support agent.")
        self.kb_categories: list[str] = config.get("kb_categories", [])

    @abstractmethod
    def handle(self, state: ConversationState, message: str) -> AgentResponse:
        ...

    # -- shared helpers -------------------------------------------------------
    def retrieve_context(
        self,
        state: ConversationState,
        message: str,
        top_k: int = 3,
        category: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        if self.retriever is None:
            return []
        query = rewrite_query(self.llm, state, message)
        categories = [category] if category else (self.kb_categories or None)
        # One search over all of this agent's categories. Searching each
        # category separately and merging afterwards broke ties by category
        # order, so a perfect FAQ hit could lose to a weaker troubleshooting one.
        return self.retriever.retrieve(
            query, top_k=top_k, category_filter=categories, entities=state.entities
        )

    def generate_grounded_reply(self, query: str, citations: list[RetrievedChunk]) -> str:
        context_text = "\n---\n".join(f"[{c.article_id}] {c.title}: {c.content}" for c in citations)
        prompt = GROUNDED_REPLY_TEMPLATE.format(
            persona=self.config.get("display_name", self.name),
            context=context_text,
            query=query,
        )
        return self.llm.complete(self.system_prompt, prompt, max_tokens=400)

    @staticmethod
    def match_confidence(citations: list[RetrievedChunk]) -> float:
        """How well the best article matched: its 0-5 relevance score as 0-1.
        This is match strength, not the chance that the answer is right."""
        return min(1.0, citations[0].score / 5) if citations else 0.0

    def detect_handover(self, message: str) -> Optional[AgentName]:
        """Keyword-based cross-domain detection. Keywords come from config
        (`handover_keywords` in config/agents.yaml), not a hardcoded list, so
        routing policy is editable without touching this code."""
        handover_keywords: dict = self.config.get("handover_keywords", {})
        text = message.lower()
        for target, keywords in handover_keywords.items():
            if any(kw in text for kw in keywords):
                return AgentName(target)
        return None
