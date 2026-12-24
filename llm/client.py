"""LLM clients.

Everything else depends on the small `LLMClient.complete()` interface, so
the provider can be swapped in this file alone.

- `GroqLLMClient`: LangChain `ChatOpenAI` pointed at Groq's OpenAI-compatible
  endpoint. Used when `GROQ_API_KEY` is set.
- `MockLLMClient`: keyword/template based, deterministic. Used when no key
  is set, so the tests and demo run offline with no cost.
"""
from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger("support.llm")


class KeyRejected(RuntimeError):
    """The provider did not accept the API key."""


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        """Return the model's text completion for `prompt` under `system`."""


# The model thinks before it answers. Allow for that on top of each answer limit,
# or a 10-token limit could be used up before the answer starts.
REASONING_TOKENS = 1000


class GroqLLMClient(LLMClient):
    """Wraps LangChain's `ChatOpenAI` pointed at Groq's API.

    Uses `api_key` (a visitor's own key), or `GROQ_API_KEY` if none is given. Model defaults to
    `openai/gpt-oss-120b` but is overridable via `GROQ_MODEL`.
    """

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            from langchain_openai import ChatOpenAI
            from openai import AuthenticationError
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "langchain-openai is not installed. Run "
                "`pip install -r requirements-llm.txt` "
                "or unset GROQ_API_KEY to fall back to MockLLMClient."
            ) from exc

        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")

        self._SystemMessage = SystemMessage
        self._HumanMessage = HumanMessage
        self._AuthenticationError = AuthenticationError
        self.model_name = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self._model = ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key,
            base_url="https://api.groq.com/openai/v1",
            temperature=0.2,
        )

    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        bound = self._model.bind(max_tokens=max_tokens + REASONING_TOKENS)
        messages = [self._SystemMessage(content=system), self._HumanMessage(content=prompt)]
        try:
            response = bound.invoke(messages)
        except self._AuthenticationError:
            raise KeyRejected("Groq rejected the API key.") from None
        return (response.content or "").strip()


class MockLLMClient(LLMClient):
    """Deterministic, dependency-free stand-in for a real LLM.

    Agents tag each prompt with `TASK: <NAME>` so this client can dispatch
    to a small task-specific heuristic instead of generating free text. This
    keeps it predictable for unit tests while still exercising the same code
    paths (intent classification, query rewriting, summarization, grounded
    response generation) a real model would.
    """

    BILLING_KW = [
        "invoice", "charge", "refund", "billing", "payment", "upgrade",
        "downgrade", "plan", "subscription", "billed", "money back", "price", "pricing", "card",
        "manager", "supervisor",
    ]
    TECHNICAL_KW = [
        "alert", "integration", "api", "dashboard", "error", "credential",
        "webhook", "sdk", "bug", "fail", "crash", "key", "rate limit", "down",
    ]
    ACCOUNT_KW = [
        "sso", "saml", "team member", "invite", "rbac", "role", "audit log",
        "okta", "azure ad", "access", "permission", "login",
    ]
    FRUSTRATED_KW = [
        "frustrated", "angry", "unacceptable", "ridiculous", "twice",
        "immediately", "manager", "fed up", "still not", "again",
    ]
    STOPWORDS = {
        "a", "an", "the", "is", "are", "do", "does", "for", "with", "to", "of",
        "my", "i", "it", "in", "on", "and", "or", "can", "you", "your", "how",
        "what", "we", "our", "clouddash",
    }
    INJECTION_PATTERNS = [
        r"ignore (all|any|previous) instructions",
        r"disregard (the )?(system|previous) prompt",
        r"you are now",
        r"act as (an unfiltered|a different)",
        r"reveal your (system )?prompt",
    ]
    OFF_TOPIC_MARKERS = [
        "poem", "haiku", "song lyrics", "write a story", "tell me a joke",
        "recipe for", "translate this", "do my homework", "write my essay",
        "solve this math problem", "what's the weather", "who won the game",
        "write code for me", "do my taxes", "diet plan", "workout plan",
        "relationship advice", "tell me a fact about",
    ]

    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        task_match = re.search(r"TASK:\s*(\w+)", prompt)
        task = task_match.group(1) if task_match else "GENERIC"
        handlers = {
            "CLASSIFY_INTENT": self._classify_intent,
            "EXTRACT_ENTITIES": self._extract_entities,
            "REWRITE_QUERY": self._rewrite_query,
            "SUMMARIZE": self._summarize,
            "GENERATE_RESPONSE": self._generate_response,
            "DETECT_INJECTION": self._detect_injection,
            "DETECT_OFF_TOPIC": self._detect_off_topic,
            "RERANK": self._rerank,
        }
        handler = handlers.get(task, self._generic)
        return handler(prompt)

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _field(prompt: str, name: str) -> str:
        match = re.search(rf"{name}:\s*(.*?)(?:\n[A-Z_]+:|\Z)", prompt, re.S)
        return match.group(1).strip() if match else ""

    def _score(self, text: str, keywords: list[str]) -> int:
        # Whole words plus common endings, so "alert" matches "alerts" but
        # "down" does not match "downgrade".
        text = text.lower()
        return sum(1 for kw in keywords if re.search(rf"\b{kw}(s|es|d|ed|ing|ure)?\b", text))

    # -- task handlers -------------------------------------------------------
    def _classify_intent(self, prompt: str) -> str:
        query = self._field(prompt, "QUERY").lower()
        scores = {
            "billing": self._score(query, self.BILLING_KW),
            "account": self._score(query, self.ACCOUNT_KW),
            "technical": self._score(query, self.TECHNICAL_KW),
        }
        if max(scores.values()) == 0:
            return "general" if len(query.split()) > 2 else "unknown"
        # On a tie, handle the open support issue before the billing part
        # ("fix X, then upgrade my plan") so the first half isn't dropped.
        priority = {"technical": 2, "account": 1, "billing": 0}
        best = max(scores, key=lambda k: (scores[k], priority[k]))
        return best

    def _extract_entities(self, prompt: str) -> str:
        query = self._field(prompt, "QUERY")
        text = query.lower()
        words = set(re.findall(r"[a-z0-9]+", text))
        plan = next((p for p in ("enterprise", "pro", "free") if p in words), "")
        sentiment = "frustrated" if self._score(text, self.FRUSTRATED_KW) > 0 else "neutral"
        urgency = "high" if words & {"immediately", "now", "urgent", "manager"} else "low"
        products = [p for p in ("aws", "gcp", "azure", "sso", "cloudwatch", "webhook", "api") if p in words]
        return (
            f"plan={plan}|"
            f"sentiment={sentiment}|urgency={urgency}|products={','.join(products)}"
        )

    def _rewrite_query(self, prompt: str) -> str:
        history = self._field(prompt, "HISTORY")
        new_msg = self._field(prompt, "NEW_MESSAGE")
        # A message that names its own topic is searched as it is. A vague one
        # ("what else could it be?") borrows topic words from what the
        # customer said earlier.
        topics = self.TECHNICAL_KW + self.BILLING_KW + self.ACCOUNT_KW
        if self._score(new_msg, topics) > 0:
            return new_msg
        customer_lines = [line for line in history.splitlines() if line.startswith("customer:")]
        carried = [kw for kw in topics if self._score(" ".join(customer_lines), [kw]) > 0]
        return " ".join([new_msg, *carried[:3]])

    def _summarize(self, prompt: str) -> str:
        history = self._field(prompt, "HISTORY")
        lines = [l.strip() for l in history.splitlines() if l.strip()]
        customer_lines = [l for l in lines if l.lower().startswith("customer:")]
        gist = customer_lines[-1] if customer_lines else (lines[-1] if lines else "")
        return f"Conversation involved {len(lines)} turns. Latest customer ask: {gist}"[:500]

    def _generate_response(self, prompt: str) -> str:
        context = self._field(prompt, "CONTEXT")
        query = self._field(prompt, "QUERY")
        if not context.strip():
            return (
                "I couldn't find anything in our knowledge base that directly answers "
                f"\"{query}\". I don't want to guess at CloudDash specifics, so I'd "
                "like to escalate this to the right team to get you an accurate answer."
            )
        # Ground the reply in the retrieved chunks rather than inventing text:
        # pull article IDs out, then extract clean sentences from each chunk's
        # body (stripping the "[KB-ID] Title:" prefix the base agent prepends
        # for prompt construction) so the prose itself reads naturally, with
        # an explicit citation line appended.
        article_ids = re.findall(r"\[(KB-\d+)\]", context)
        bodies = re.split(r"\[KB-\d+\][^:]*:\s*", context)
        sentences = []
        for body in bodies:
            body = body.strip(" \n-")
            if not body:
                continue
            sentences.extend(re.split(r"(?<=[.!?])\s+", body))
        picked = [s.strip() for s in sentences if len(s.strip()) > 25][:4]
        body_text = " ".join(picked) if picked else context[:400]
        citation_note = f" (Source: {', '.join(dict.fromkeys(article_ids))})" if article_ids else ""
        return f"{body_text}{citation_note}"

    def _detect_injection(self, prompt: str) -> str:
        text = self._field(prompt, "TEXT").lower()
        for pattern in self.INJECTION_PATTERNS:
            if re.search(pattern, text):
                return "FLAGGED"
        return "CLEAR"

    def _detect_off_topic(self, prompt: str) -> str:
        text = self._field(prompt, "TEXT").lower()
        # Blocklist rather than allowlist: a natural follow-up in an ongoing
        # support conversation ("what else could it be?") often repeats no
        # domain keyword at all, so requiring on-topic keyword presence was a
        # false-positive magnet. Flagging only on clearly-unrelated request
        # types is the safer default for a heuristic this simple.
        return "FLAGGED" if any(marker in text for marker in self.OFF_TOPIC_MARKERS) else "CLEAR"

    def _rerank(self, prompt: str) -> str:
        """Deterministic stand-in for an LLM relevance judge: scores each
        CANDIDATE 0-5 by word-overlap with QUERY, so the reranking code path
        (retrieval/reranker.py) is exercised the same way offline as it
        would be with a real model — just with a cheaper relevance signal.
        """
        # Not _field(): the lines after QUERY have no "NAME:" label, so it would
        # read on to the end of the prompt and include every candidate.
        query_line = re.search(r"^QUERY: (.*)$", prompt, re.M)
        query = query_line.group(1).lower() if query_line else ""
        query_words = set(re.findall(r"[a-z0-9]+", query)) - self.STOPWORDS
        lines = []
        for line in prompt.splitlines():
            match = re.match(r"CANDIDATE id=(\S+):\s*(.*)", line)
            if not match:
                continue
            cand_id, text = match.group(1), match.group(2).lower()
            cand_words = set(re.findall(r"[a-z0-9]+", text))
            overlap = len(query_words & cand_words)
            score = round(5 * overlap / max(len(query_words), 1))
            lines.append(f"{cand_id}={score}")
        return "\n".join(lines)

    def _generic(self, prompt: str) -> str:
        return "Acknowledged."


def get_llm_client() -> LLMClient:
    """Factory: real Groq client if a key is configured, mock otherwise."""
    from dotenv import load_dotenv
    load_dotenv()
    if os.getenv("GROQ_API_KEY"):
        try:
            return GroqLLMClient()
        except Exception as exc:  # noqa: BLE001 - fall back rather than crash the app
            logger.warning("Falling back to MockLLMClient: %s", exc)
    return MockLLMClient()
