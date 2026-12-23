"""Triage Agent — runs first on every customer message.

Classifies intent, extracts whatever entities are inferable from this
message (merged into the conversation's running ExtractedEntities so
nothing previously known is lost), and decides which specialist to route
to. A vague follow-up stays with the specialist already helping. Routing targets come from `config/agents.yaml`'s `triage.routing` map,
not a hardcoded if/else chain — changing routing policy is a config edit.
"""
from __future__ import annotations

from agents.base_agent import BaseAgent
from models.schemas import (
    AgentAction,
    AgentName,
    AgentResponse,
    ConversationState,
    ExtractedEntities,
    Sentiment,
    Urgency,
)

VALID_INTENTS = {"technical", "billing", "account", "general", "unknown"}
VALID_SENTIMENTS = {s.value for s in Sentiment}
VALID_URGENCY = {u.value for u in Urgency}


class TriageAgent(BaseAgent):
    name = AgentName.TRIAGE

    def handle(self, state: ConversationState, message: str) -> AgentResponse:
        intent = self._classify_intent(message)
        entities = self._extract_entities(message)
        target = self._choose_agent(state, intent, entities)
        # Greet the customer only when they are moved to a different agent.
        content = "" if target == state.current_agent else self._acknowledgement(intent)

        return AgentResponse(
            agent_name=self.name,
            content=content,
            action=AgentAction.HANDOVER,
            handover_target=target,
            handover_reason=f"intent_classified_as_{intent}",
            entities=entities,
            confidence=0.6 if intent not in ("unknown",) else 0.2,
        )

    def _choose_agent(self, state: ConversationState, intent: str, entities: ExtractedEntities) -> AgentName:
        if state.refund_needs_customer_id and entities.customer_id:
            return AgentName.BILLING
        if intent in ("general", "unknown") and state.current_agent in (AgentName.TECHNICAL, AgentName.BILLING):
            return state.current_agent
        routing = self.config.get("routing", {})
        return AgentName(routing.get(intent, routing.get("unknown", "escalation")))

    def _classify_intent(self, message: str) -> str:
        prompt = (
            "TASK: CLASSIFY_INTENT\n"
            "Classify the customer's intent for a CloudDash (cloud infrastructure "
            "monitoring SaaS) support message. Respond with EXACTLY ONE WORD, no "
            "punctuation: technical, billing, account, general, or unknown.\n"
            f"QUERY: {message}\n"
        )
        result = self.llm.complete(self.system_prompt, prompt, max_tokens=10).strip().lower()
        for v in VALID_INTENTS:
            if v in result:
                return v
        return "unknown"

    def _extract_entities(self, message: str) -> ExtractedEntities:
        prompt = (
            "TASK: EXTRACT_ENTITIES\n"
            "Extract entities from this CloudDash support message. Respond in "
            "EXACTLY this pipe-delimited format with no extra text:\n"
            "plan=<Free|Pro|Enterprise|>|customer_id=<id or empty>|"
            "sentiment=<neutral|frustrated|satisfied>|urgency=<low|medium|high>|"
            "products=<comma-separated product/integration mentions, or empty>\n"
            f"QUERY: {message}\n"
        )
        raw = self.llm.complete(self.system_prompt, prompt, max_tokens=80)
        fields = dict(item.split("=", 1) for item in raw.split("|") if "=" in item)

        sentiment_raw = fields.get("sentiment", "").strip().lower()
        urgency_raw = fields.get("urgency", "").strip().lower()
        # The ID decides which account gets refunded, so only accept one the
        # customer actually typed, never one the model made up.
        customer_id = fields.get("customer_id", "").strip().upper()
        if customer_id not in message.upper():
            customer_id = ""
        products = [p.strip() for p in fields.get("products", "").split(",") if p.strip()]

        return ExtractedEntities(
            customer_id=customer_id or None,
            plan=fields.get("plan", "").strip() or None,
            product_refs=products,
            sentiment=Sentiment(sentiment_raw) if sentiment_raw in VALID_SENTIMENTS else Sentiment.NEUTRAL,
            urgency=Urgency(urgency_raw) if urgency_raw in VALID_URGENCY else Urgency.LOW,
        )

    @staticmethod
    def _acknowledgement(intent: str) -> str:
        templates = {
            "technical": "Thanks for the details — this looks like a technical issue, connecting you with Technical Support now.",
            "billing": "Got it — routing you to our Billing team for that.",
            "account": "Thanks — let me connect you with the right team for account and access questions.",
            "general": "Thanks for reaching out — let me get someone to help with that.",
            "unknown": "I want to make sure this gets to the right place — let me have a specialist take a closer look.",
        }
        return templates.get(intent, templates["unknown"])
