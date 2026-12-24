"""Agent handover.

- Context: the target agent receives the same ConversationState (full
  history); the payload also carries a short summary for the audit log.
- Entities: `ExtractedEntities.merge` only fills in new fields, so nothing
  captured earlier (customer id, plan, sentiment) is lost.
- Same turn: the orchestrator runs the target agent on the same message
  right away, so the customer never repeats themselves.
- Failure: an unknown or non-callable target falls back to the configured
  fallback agent. Exceptions inside an agent are caught by the orchestrator
  and routed through the same fallback.
- Audit: every handover is written to the handover audit log and the trace log.
"""
from __future__ import annotations

from models.schemas import (
    AgentName,
    ConversationState,
    ExtractedEntities,
    HandoverPayload,
    HandoverStatus,
)
from handover.audit_log import record_handover
from observability.logger import trace_logger


class HandoverManager:
    def __init__(self, fallback_agent: AgentName = AgentName.ESCALATION):
        self.fallback_agent = fallback_agent

    def build_payload(
        self,
        state: ConversationState,
        source: AgentName,
        target: AgentName,
        reason: str,
        new_entities: ExtractedEntities,
    ) -> HandoverPayload:
        merged_entities = state.entities.merge(new_entities)
        return HandoverPayload(
            conversation_id=state.conversation_id,
            source_agent=source,
            target_agent=target,
            reason=reason,
            context_summary=self._context_summary(state),
            entities=merged_entities,
        )

    def execute(
        self,
        state: ConversationState,
        payload: HandoverPayload,
        agent_registry: dict,
    ) -> tuple[ConversationState, AgentName]:
        """Apply a handover payload to conversation state, falling back to
        `self.fallback_agent` if the target can't actually be invoked.
        Returns (updated_state, agent_actually_routed_to)."""
        state.entities = payload.entities
        target = payload.target_agent
        fallback_note = None

        if target == AgentName.HUMAN or target not in agent_registry:
            payload.status = HandoverStatus.FALLBACK
            target = self.fallback_agent
            payload.target_agent = target
            fallback_note = "target_unavailable_or_human_queue"
        else:
            payload.status = HandoverStatus.ACCEPTED

        state.current_agent = target
        state.handover_history.append(payload)

        record_handover(payload)
        trace_logger.log(
            state.conversation_id,
            "handover",
            agent=payload.source_agent.value,
            target=payload.target_agent.value,
            reason=payload.reason,
            status=payload.status.value,
            fallback_note=fallback_note,
            context_snapshot=payload.context_summary,
        )
        return state, target

    def fallback_payload(self, state: ConversationState, source: AgentName, reason: str) -> HandoverPayload:
        """Used by the orchestrator when a target agent raises at runtime —
        a handover that was accepted in principle but failed in execution."""
        payload = self.build_payload(state, source, self.fallback_agent, reason, state.entities)
        payload.status = HandoverStatus.FALLBACK
        return payload

    @staticmethod
    def _context_summary(state: ConversationState) -> str:
        last = state.last_customer_message() or ""
        return (
            f"{len(state.messages)} messages so far; entities so far: "
            f"{state.entities.model_dump()}; latest customer message: '{last}'"
        )[:600]
