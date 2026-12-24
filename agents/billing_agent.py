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

# A direct request: "I want a refund", "can I get my money back", "please refund me".
A_REFUND = r"(an?|my|our|the) (\w+ )?(refund|money back)(?! policy)"
ASK_RE = re.compile(
    rf"\b(i|we)('d|'m| would| am)? (want|need|like|request|requesting)( to (get|have|request))? {A_REFUND}"
    rf"|\b(can|could|may) (i|we) (please )?(get|have) {A_REFUND}"
    rf"|(^|please |(can|could|would|will) you )(give me|issue|process) {A_REFUND}"
    r"|(^|please |(can|could|would|will) you )refund (me|us|my|our|the|this|it)\b"
)
REFUSAL_RE = re.compile(
    r"\b(don't|do not|not|no longer|never) (think (i|we) )?(want|need|ask\w*|request\w*|issue|process)( \w+){0,3} (refund|money back)"
    r"|\b(don't|do not) refund|\bno refund"
)
# Anything that may be about getting money back.
MENTION_RE = re.compile(
    r"refund|money back|(charged|billed)( me)? (twice|double|two times)|(double|duplicate)[- ]charge"
)
# Questions and thanks, which must never approve a refund.
QUESTION_RE = re.compile(
    r"^(is|are|has|was i)\b"
    r"|\b(what|when|why|how|where|who|which|whether|if|do you|does|did|will i|explain|policy|rules|thanks? (you )?for)\b"
)

NO_ID_RE = re.compile(r"\b(don.?t|do not|can.?t|cannot) (know|have|remember|find)")
YES_RE = re.compile(r"(yes|yeah|yep|sure|ok|okay|go ahead|please do)( please| thanks| thank you)?")
CANCEL_RE = re.compile(
    r"^\s*no(pe)?\b(?! idea)|\b(never ?mind|forget it|cancel (it|that)|changed my mind|no longer|(don.?t|do not) (want|need|refund))"
)

ESCALATION_TEXT = (
    "I can see this billing issue, and I want it handled properly. This is "
    "outside what I'm authorized to resolve directly, so I'm escalating it "
    "to a billing specialist with full context attached — you won't need to "
    "repeat anything."
)


def refund_intent(message: str) -> str:
    """"yes" if the customer asks for a refund, "unsure" if they only mention a
    refund or a double charge, "no" for a refusal, a question or anything else."""
    text = message.lower().replace("\u2019", "'")
    if REFUSAL_RE.search(text):
        return "no"
    intent = "no"
    # Look at each part alone: "Please refund me, how long will it take?" asks,
    # even though its second part is a question.
    for part in re.split(r"[.,;?!]\s*|\b(?:and|but)\s+", text):
        ask = ASK_RE.search(part)
        if ask and not QUESTION_RE.search(part[:ask.start()]):
            # "If I cancel, can I get a refund?" is not a request yet.
            return "unsure" if re.search(r"\bif\b", text) else "yes"
        if MENTION_RE.search(part) and not QUESTION_RE.search(part):
            intent = "unsure"
    return intent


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

        intent = refund_intent(message)
        pending = state.refund_needs_customer_id or state.refund_needs_confirmation
        if pending and intent != "yes" and CANCEL_RE.search(text):
            state.refund_needs_customer_id = state.refund_needs_confirmation = False
            return self._respond_or_hand_over(state, "Okay, I won't go ahead with that refund.", handover_target)

        if state.refund_needs_confirmation:
            state.refund_needs_confirmation = False
            if YES_RE.fullmatch(re.sub(r"[,.!]", "", text).strip()):
                intent = "yes"
        elif state.refund_needs_customer_id and (state.entities.customer_id or NO_ID_RE.search(text)):
            # Sending the ID we asked for means yes, unless it comes with a new question.
            intent = "unsure" if QUESTION_RE.search(text) else "yes"

        if intent != "no":
            return self._handle_refund(state, message, handover_target, sure=intent == "yes")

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
    def _handle_refund(self, state: ConversationState, message: str, handover_target, sure: bool) -> AgentResponse:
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

        if not sure:
            state.refund_needs_confirmation = True
            return self._respond_or_hand_over(
                state,
                "Do you want me to refund a duplicate charge on your account, if I find one? "
                "Please reply yes or no.",
                handover_target,
            )

        account = self._lookup_account(state)
        duplicates = self._find_duplicate_charges(account)
        if not duplicates:
            return self._escalate(state, "unable_to_verify_charge")

        for charge in duplicates:
            if charge["amount"] > self.refund_limit:
                return self._escalate(state, "refund_exceeds_agent_authority", urgency_override=Urgency.MEDIUM)
            if self.refunds.record(account["customer_id"], charge["id"], charge["amount"], state.visitor_id):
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
