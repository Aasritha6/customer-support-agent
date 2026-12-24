"""Output guardrails, run on every reply before it reaches the customer.

1. PII redaction: regex for emails, phone numbers and card-like digit runs.
   Crude, but catches leaks from the mock account data.
2. Grounding check: any dollar amount or percentage in the
   reply must appear in the retrieved KB chunks. If it doesn't, the
   reply gets a note saying the figure could not be verified.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from models.schemas import RetrievedChunk

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
AMOUNT_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?%")


@dataclass
class OutputGuardrailResult:
    content: str
    flags: list[str] = field(default_factory=list)


def redact_pii(text: str) -> tuple[str, bool]:
    redacted = EMAIL_RE.sub("[redacted-email]", text)
    redacted = PHONE_RE.sub("[redacted-phone]", redacted)
    redacted = CARD_RE.sub("[redacted-card-number]", redacted)
    return redacted, redacted != text


def _numeric_claims(text: str) -> set[tuple[str, float]]:
    """Dollar amounts and percentages as numbers, so "$99" equals "$99.00"
    but "$9" does not."""
    amounts = {("$", float(n.replace(",", ""))) for n in AMOUNT_RE.findall(text)}
    percents = {("%", float(n)) for n in PERCENT_RE.findall(text)}
    return amounts | percents


def check_grounding(content: str, citations: list[RetrievedChunk]) -> tuple[str, bool]:
    source_text = " ".join(c.content for c in citations)
    ungrounded = _numeric_claims(content) - _numeric_claims(source_text)
    if not ungrounded:
        return content, False

    disclaimer = (
        "\n\n(Note: I want to flag that I couldn't fully verify every specific "
        "figure above against our knowledge base — please treat exact numbers "
        "as approximate, or I can escalate this so a specialist confirms them.)"
    )
    return content + disclaimer, True


def apply_output_guardrails(content: str, citations: list[RetrievedChunk]) -> OutputGuardrailResult:
    flags: list[str] = []
    redacted, was_redacted = redact_pii(content)
    if was_redacted:
        flags.append("pii_redacted")

    checked, was_flagged = check_grounding(redacted, citations)
    if was_flagged:
        flags.append("ungrounded_claim_flagged")

    return OutputGuardrailResult(content=checked, flags=flags)
