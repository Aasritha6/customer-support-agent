"""Billing agent.

Explains invoices, compares plans and runs simulated refunds against
mock_data/customers.json. A verified duplicate charge up to
`refund_auto_approve_limit` (config, $200 per KB-015) is refunded directly,
once: approved refunds are saved in agents/refund_store.py. Anything else (a
manager request, an unverifiable charge, an amount over the limit, a charge
that was already refunded) is escalated to a human.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from agents.base_agent import BaseAgent
from agents.refund_store import RefundStore
from models.schemas import AgentAction, AgentName, AgentResponse, ConversationState, RetrievedChunk, Urgency

CUSTOMERS_PATH = Path(__file__).parent.parent / "mock_data" / "customers.json"

MANAGER_PHRASES = ("manager", "supervisor", "speak to a human", "speak with a human")
DOUBLE_CHARGE_PHRASES = ("charged twice", "double charge", "duplicate charge", "billed twice")
# Sentences that mention refunds without asking for one.
REFUND_INFO_RE = re.compile(
    r"policy|how long|how (do|does)|when (will|do|does)|do you (offer|give|issue|allow)|"
    r"thank|(don.?t|do not) (want|need)"
)

NO_ID_RE = re.compile(r"\b(don.?t|do not|can.?t|cannot) (know|have|remember|find)")
CANCEL_RE = re.compile(r"\b(never ?mind|forget it|(don.?t|do not) (want|need))")

ESCALATION_TEXT = (
    "I can see this billing issue, and I want it handled properly. This is "
    "outside what I'm authorized to resolve directly, so I'm escalating it "
    "to a billing specialist with full context attached — you won't need to "
    "repeat anything."
)


def is_refund_request(message: str) -> bool:
    """True if the customer wants money back, False for a question about refunds."""
    text = message.lower()
    if any(phrase in text for phrase in DOUBLE_CHARGE_PHRASES):
        return True
    sentences = re.split(r"[.?!]", text)
    return any("refund" in s and not REFUND_INFO_RE.search(s) for s in sentences)


class BillingAgent(BaseAgent):
    name = AgentName.BILLING

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._customers: dict = json.loads(CUSTOMERS_PATH.read_text())
        self.refund_limit: float = self.config.get("refund_auto_approve_limit", 200)
        self.refunds = RefundStore()

    def handle(self, state: ConversationState, message: str) -> AgentResponse:
        text = message.lower()
        handover_target = self.detect_handover(message)

        if state.refund_needs_customer_id and CANCEL_RE.search(text):
            state.refund_needs_customer_id = False
            return self._respond_or_hand_over(state, "Okay, I won't go ahead with that refund.", handover_target)

        # Billing asked for a customer ID earlier: carry on once we have it, or
        # once the customer says they can't give one.
        refund_can_continue = state.refund_needs_customer_id and (
            state.entities.customer_id or NO_ID_RE.search(text)
        )
        if refund_can_continue or is_refund_request(message):
            return self._handle_refund(state, message, handover_target)

        citations = self.retrieve_context(state, message, top_k=3)
        if not citations and not handover_target:
            return self._escalate(state, "no_kb_match", confidence=0.2)

        content_parts = []
        if citations:
            content_parts.append(self.generate_grounded_reply(message, citations))
        elif handover_target:
            content_parts.append("I don't have a documented billing answer for that part, but let's handle the rest.")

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
                handover_reason="cross_domain_technical_question",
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

    # -- refund handling -------------------------------------------------------
    def _handle_refund(self, state: ConversationState, message: str, handover_target) -> AgentResponse:
        text = message.lower()
        already_asked_for_id = state.refund_needs_customer_id
        state.refund_needs_customer_id = False
        wants_manager = any(p in text for p in MANAGER_PHRASES)
        if wants_manager:
            return self._escalate(state, "explicit_manager_request", urgency_override=Urgency.HIGH)

        if not state.entities.customer_id:
            if already_asked_for_id:
                return self._escalate(state, "customer_id_not_provided")
            state.refund_needs_customer_id = True
            return self._respond_or_hand_over(
                state,
                "I can help with that refund. What is your customer ID (for example CUST-1234)? "
                "I need it to check the charge.",
                handover_target,
            )

        account = self._lookup_account(state)
        duplicates = self._find_duplicate_charges(account)
        if not duplicates:
            return self._escalate(state, "unable_to_verify_charge")

        for charge in duplicates:
            if charge["amount"] > self.refund_limit:
                return self._escalate(state, "refund_exceeds_agent_authority", urgency_override=Urgency.MEDIUM)
            if self.refunds.record(account["customer_id"], charge["id"], charge["amount"]):
                return self._approve_refund(state, charge["amount"], handover_target)

        amount = duplicates[-1]["amount"]
        return self._escalate(
            state,
            "refund_already_approved",
            content=(
                f"A refund for the duplicate ${amount:.2f} charge on this account was already "
                f"approved, so I can't approve it again. I'm passing this to a billing "
                f"specialist who can check on it."
            ),
            evidence=[self._account_evidence(amount)],
        )

    def _approve_refund(self, state: ConversationState, amount: float, handover_target) -> AgentResponse:
        evidence = self._account_evidence(amount)
        content = (
            f"I found and verified a duplicate charge of ${amount:.2f} on your "
            f"account. I've approved the refund — per our refund policy [KB-015], it will "
            f"post to your original payment method within 5-10 business days."
        )
        return self._respond_or_hand_over(
            state, content, handover_target, citations=["KB-015"], evidence=[evidence]
        )

    def _respond_or_hand_over(
        self,
        state: ConversationState,
        content: str,
        handover_target: AgentName | None,
        citations: list[str] | None = None,
        evidence: list[RetrievedChunk] | None = None,
    ) -> AgentResponse:
        """Reply about a refund, then pass on the rest of the message if part
        of it belongs to another agent."""
        if handover_target:
            target_label = self.config.get("handover_labels", {}).get(handover_target.value, "the right team")
            content += f" I'll also bring in {target_label} for the rest of your request."
        return AgentResponse(
            agent_name=self.name,
            content=content,
            citations=citations or [],
            retrieved_chunks=evidence or [],
            action=AgentAction.HANDOVER if handover_target else AgentAction.RESPOND,
            handover_target=handover_target,
            handover_reason="cross_domain_technical_question" if handover_target else None,
            entities=state.entities,
            confidence=0.9,
        )

    @staticmethod
    def _account_evidence(amount: float) -> RetrievedChunk:
        """The verified amount, in the form the output grounding check reads."""
        return RetrievedChunk(
            article_id="ACCOUNT-VERIFICATION",
            title="Mock billing system lookup",
            category="internal",
            content=f"Verified duplicate charge of ${amount:.2f} found in billing records for this account.",
            score=1.0,
        )

    def _escalate(
        self,
        state: ConversationState,
        reason: str,
        confidence: float = 0.5,
        urgency_override: Urgency | None = None,
        content: str = ESCALATION_TEXT,
        evidence: list[RetrievedChunk] | None = None,
    ) -> AgentResponse:
        entities = state.entities
        if urgency_override is not None:
            entities = state.entities.merge(state.entities.__class__(urgency=urgency_override))
        return AgentResponse(
            agent_name=self.name,
            content=content,
            retrieved_chunks=evidence or [],
            action=AgentAction.ESCALATE,
            handover_target=AgentName.ESCALATION,
            handover_reason=reason,
            entities=entities,
            confidence=confidence,
        )

    # -- mock account lookup ---------------------------------------------------
    def _lookup_account(self, state: ConversationState) -> dict | None:
        cid = state.entities.customer_id
        if cid and cid.upper() in self._customers:
            return self._customers[cid.upper()]
        return None

    @staticmethod
    def _find_duplicate_charges(account: dict | None) -> list[dict]:
        """Charges with the same date and amount as an earlier one. KB-015 says
        a charge must be verified first, so no matched account means no refund."""
        if not account:
            return []
        seen = set()
        duplicates = []
        for charge in account["recent_charges"]:
            key = (charge["date"], charge["amount"])
            if key in seen:
                duplicates.append(charge)
            seen.add(key)
        return duplicates
