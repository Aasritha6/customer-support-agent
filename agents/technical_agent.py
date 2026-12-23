"""Technical Support Agent.

Resolves technical issues (alerts, integrations, dashboards, API usage,
account/access topics) grounded in the KB categories configured for this
agent. If the same message also touches billing (config-driven keyword
detection), it still answers the technical part first and *then* hands over
— so a multi-intent message like "check on my SSO issue, then upgrade my
plan" gets a real answer to part one before routing part two, instead of
silently dropping it. If there's truly nothing relevant in the KB, it says
so honestly and escalates rather than inventing an answer.
"""
from __future__ import annotations

from agents.base_agent import BaseAgent
from models.schemas import AgentAction, AgentName, AgentResponse, ConversationState


class TechnicalSupportAgent(BaseAgent):
    name = AgentName.TECHNICAL

    def handle(self, state: ConversationState, message: str) -> AgentResponse:
        citations = self.retrieve_context(state, message, top_k=3)
        handover_target = self.detect_handover(message)

        if not citations and not handover_target:
            return AgentResponse(
                agent_name=self.name,
                content=(
                    "I searched our knowledge base and couldn't find anything that "
                    "directly addresses this. I don't want to guess at CloudDash's "
                    "behavior here, so I'd like to escalate this to our product/"
                    "engineering team to get you an accurate answer."
                ),
                action=AgentAction.ESCALATE,
                handover_target=AgentName.ESCALATION,
                handover_reason="no_kb_match",
                entities=state.entities,
                confidence=0.2,
            )

        content_parts = []
        if citations:
            content_parts.append(self.generate_grounded_reply(message, citations))
        elif handover_target:
            content_parts.append(
                "I don't have a documented technical answer for that part, but let's "
                "get the rest of your request handled."
            )

        if handover_target:
            target_label = self.config.get("handover_labels", {}).get(handover_target.value, "the right team")
            content_parts.append(f"I'll also bring in {target_label} for the rest of your request.")
            return AgentResponse(
                agent_name=self.name,
                content=" ".join(content_parts),
                citations=[c.article_id for c in citations],
                retrieved_chunks=citations,
                action=AgentAction.HANDOVER,
                handover_target=handover_target,
                handover_reason="cross_domain_billing_question",
                entities=state.entities,
                confidence=self.match_confidence(citations),
            )

        return AgentResponse(
            agent_name=self.name,
            content=content_parts[0],
            citations=[c.article_id for c in citations],
            retrieved_chunks=citations,
            action=AgentAction.RESPOND,
            entities=state.entities,
            confidence=self.match_confidence(citations),
        )
