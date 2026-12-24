"""Orchestrator: runs one customer message through the agents.

Per message: input guardrail -> triage -> (handover -> next agent)*
-> merge every agent's contribution into one reply -> output guardrail.
A plain loop with a hop cap instead of a graph framework; the whole flow
fits on one screen and is easy to step through in a debugger.
"""
from __future__ import annotations

import logging
from typing import Optional

from agents.base_agent import BaseAgent
from guardrails.input_guardrails import check_input
from guardrails.output_guardrails import apply_output_guardrails
from handover.handover_manager import HandoverManager
from llm.client import KeyRejected, LLMClient
from models.schemas import (
    AgentAction,
    AgentName,
    AgentResponse,
    ConversationState,
    ConversationStatus,
    Speaker,
    TurnState,
)
from observability.logger import trace_logger
from orchestration.agent_registry import build_registry, load_config
from retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger("support.orchestrator")

# Max agent hops per message, so a bad handover rule can't loop forever.
MAX_HOPS = 12


class Orchestrator:
    def __init__(self, llm: LLMClient, retriever: HybridRetriever,
                 conversations: Optional[dict[str, ConversationState]] = None):
        """Pass another bot's `conversations` to let this one carry on with them."""
        self.llm = llm
        self.retriever = retriever
        self.config = load_config()
        self.agents: dict[AgentName, BaseAgent] = build_registry(llm, retriever, self.config)
        self.display_names: dict[AgentName, str] = {
            AgentName(key): cfg.get("display_name", key)
            for key, cfg in self.config.get("agents", {}).items()
        }
        fallback = AgentName(self.config.get("routing_defaults", {}).get("fallback_agent", "escalation"))
        self.handover_manager = HandoverManager(fallback_agent=fallback)
        self._conversations = {} if conversations is None else conversations

    # -- conversation lifecycle ----------------------------------------------
    def start_conversation(self, visitor_id: str = "") -> ConversationState:
        state = ConversationState(visitor_id=visitor_id)
        self._conversations[state.conversation_id] = state
        trace_logger.log(state.conversation_id, "conversation_started")
        return state

    def get_conversation(self, conversation_id: str) -> Optional[ConversationState]:
        return self._conversations.get(conversation_id)

    def list_conversation_ids(self) -> list[str]:
        return list(self._conversations.keys())

    # -- one customer message ---------------------------------------------
    def send_message(self, conversation_id: str, message: str) -> AgentResponse:
        state = self._conversations.get(conversation_id)
        if state is None:
            raise KeyError(f"Unknown conversation_id: {conversation_id}")

        blocked = self._check_input(state, message)
        if blocked is not None:
            state.add_message(Speaker.AGENT, blocked.content, agent_name=blocked.agent_name)
            return blocked

        turn = TurnState(conversation=state, message=message, next_agent=AgentName.TRIAGE)
        final_response: Optional[AgentResponse] = None

        for _ in range(MAX_HOPS):
            turn.contributions.append(self._run_agent(state, message, turn.next_agent))
            turn.visited.append(turn.next_agent)

            if self._should_respond(turn):
                final_response = self._finalize(turn)
                break
            turn.next_agent = self._hand_over(state, turn.contributions[-1])

        if final_response is None:
            trace_logger.log(state.conversation_id, "max_hops_exceeded")
            final_response = AgentResponse(
                agent_name=AgentName.ESCALATION,
                content="This needs a closer look from a specialist — escalating now.",
                action=AgentAction.RESPOND,
                entities=state.entities,
            )

        state.add_message(Speaker.AGENT, final_response.content, agent_name=final_response.agent_name)
        if final_response.agent_name == AgentName.ESCALATION and final_response.action == AgentAction.RESPOND:
            state.status = ConversationStatus.ESCALATED
        return final_response

    # -- steps ---------------------------------------------------------------
    def _check_input(self, state: ConversationState, message: str) -> Optional[AgentResponse]:
        """Returns a canned reply if the message is blocked, else None."""
        guard = check_input(self.llm, message)
        trace_logger.log(state.conversation_id, "input_guardrail", flag=guard.flag, passed=guard.passed)
        state.add_message(Speaker.CUSTOMER, message)
        if guard.passed:
            return None
        return AgentResponse(
            agent_name=state.current_agent,
            content=guard.safe_response or "I can't process that message.",
            guardrail_flags=[guard.flag] if guard.flag else [],
        )

    def _run_agent(self, state: ConversationState, message: str, agent_name: AgentName) -> AgentResponse:
        trace_logger.log(state.conversation_id, "agent_invocation_start", agent=agent_name.value)
        try:
            response = self.agents[agent_name].handle(state, message)
        except KeyRejected:
            raise  # every agent would fail, so the visitor has to know
        except Exception as exc:  # noqa: BLE001 - one broken agent must not kill the conversation
            logger.exception("Agent %s raised during handle()", agent_name.value)
            trace_logger.log(state.conversation_id, "agent_error", agent=agent_name.value, error=type(exc).__name__)
            response = AgentResponse(
                agent_name=agent_name,
                content="",
                action=AgentAction.ESCALATE,
                handover_target=self.handover_manager.fallback_agent,
                handover_reason="agent_runtime_error",
                entities=state.entities,
            )
        trace_logger.log(
            state.conversation_id,
            "agent_invocation_end",
            agent=agent_name.value,
            action=response.action.value,
            citations=response.citations,
        )
        return response

    def _hand_over(self, state: ConversationState, last: AgentResponse) -> AgentName:
        target = last.handover_target or self.handover_manager.fallback_agent
        payload = self.handover_manager.build_payload(
            state,
            source=last.agent_name,
            target=target,
            reason=last.handover_reason or "unspecified",
            new_entities=last.entities,
        )
        _, routed_to = self.handover_manager.execute(state, payload, self.agents)
        return routed_to

    def _finalize(self, turn: TurnState) -> AgentResponse:
        merged = self._merge_contributions(turn.contributions)
        guarded = apply_output_guardrails(merged.content, citations=merged.retrieved_chunks)
        merged.content = guarded.content
        merged.guardrail_flags = sorted(set(merged.guardrail_flags) | set(guarded.flags))
        turn.conversation.current_agent = merged.agent_name
        return merged

    # -- routing -------------------------------------------------------------
    def _should_respond(self, turn: TurnState) -> bool:
        last = turn.contributions[-1]
        if last.action == AgentAction.RESPOND:
            return True

        target = last.handover_target or self.handover_manager.fallback_agent
        if target in turn.visited:
            # Each agent re-scans the raw message for the other domain's
            # keywords, so a message mentioning both would ping-pong between
            # them. Both have already answered their part; stop here.
            trace_logger.log(
                turn.conversation.conversation_id,
                "handover_loop_suppressed",
                agent=last.agent_name.value,
                target=target.value,
            )
            return True
        return False

    def _merge_contributions(self, contributions: list[AgentResponse]) -> AgentResponse:
        if len(contributions) == 1:
            return contributions[0]

        parts, citations, chunks, flags = [], [], [], []
        several_spoke = sum(1 for resp in contributions if resp.content) > 1
        for resp in contributions:
            if resp.content and not several_spoke:
                parts.append(resp.content)
            elif resp.content:
                label = self.display_names.get(resp.agent_name, resp.agent_name.value)
                parts.append(f"[{label}] {resp.content}")
            citations.extend(resp.citations)
            chunks.extend(resp.retrieved_chunks)
            flags.extend(resp.guardrail_flags)

        final = contributions[-1]
        return AgentResponse(
            agent_name=final.agent_name,
            content="\n\n".join(parts),
            citations=sorted(set(citations)),
            retrieved_chunks=chunks,
            confidence=final.confidence,
            action=AgentAction.RESPOND,
            entities=final.entities,
            guardrail_flags=sorted(set(flags)),
        )
