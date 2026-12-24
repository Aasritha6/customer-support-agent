"""Second-stage reranking.

1. LLM relevance judge: one batched prompt scores every shortlisted chunk
   0-5 against the query (one call per query, not one per chunk).
2. Metadata boost: small multiplier when the chunk applies to the
   customer's plan or its tags match products already mentioned.
"""
from __future__ import annotations

import logging
import re

from llm.client import LLMClient
from models.schemas import ExtractedEntities

logger = logging.getLogger("clouddash.reranker")


def llm_rerank(
    llm: LLMClient, query: str, candidates: list[tuple[dict, float]], top_n: int = 8
) -> list[tuple[dict, float]]:
    """Re-scores the top `top_n` RRF candidates by LLM-judged relevance.

    Only the top `top_n` (not the full candidate pool) are sent to the LLM —
    reranking is meant to refine an already-decent shortlist, not replace
    first-stage retrieval, and keeping the prompt small keeps latency/cost
    bounded regardless of KB size.
    """
    if not candidates:
        return candidates

    shortlist = candidates[:top_n]
    rest = candidates[top_n:]

    # Collapse newlines so customer text can't add its own CANDIDATE lines.
    one_line_query = " ".join(query.split())
    prompt_lines = [
        "TASK: RERANK",
        f"QUERY: {one_line_query}",
        "For each CANDIDATE below, output its id and a relevance score from "
        "0 (irrelevant) to 5 (directly answers the query). Respond as one "
        "line per candidate, EXACTLY: <id>=<score>. No other text.",
    ]
    for chunk, _score in shortlist:
        snippet = chunk["content"][:400].replace("\n", " ")
        prompt_lines.append(f"CANDIDATE id={chunk['chunk_id']}: {chunk['title']} — {snippet}")
    prompt = "\n".join(prompt_lines)

    raw = llm.complete(
        "You are a relevance-ranking judge for a customer support knowledge base.",
        prompt,
        max_tokens=200,
    )
    scores = _parse_scores(raw, valid_ids={c["chunk_id"] for c, _ in shortlist})
    if not scores:
        # Everything then counts as 0, falls below the cutoff and is escalated.
        logger.warning("Reranker returned no usable scores")

    # The judge only outputs 0-5, so ties are common. Adding the (small) RRF
    # score keeps the first-stage order as the tie-breaker instead of
    # whatever order the shortlist happened to be in.
    rescored = [
        (chunk, float(scores.get(chunk["chunk_id"], 0)) + rrf_score)
        for chunk, rrf_score in shortlist
    ]
    rescored.sort(key=lambda pair: pair[1], reverse=True)
    return rescored + rest


def _parse_scores(raw: str, valid_ids: set[str]) -> dict[str, int]:
    scores: dict[str, int] = {}
    for line in raw.splitlines():
        match = re.match(r"\s*(\S+)\s*=\s*(\d)", line)
        if match and match.group(1) in valid_ids:
            scores[match.group(1)] = min(5, max(0, int(match.group(2))))
    return scores


def metadata_boost(
    candidates: list[tuple[dict, float]], entities: ExtractedEntities | None
) -> list[tuple[dict, float]]:
    if entities is None:
        return candidates
    boosted = []
    for chunk, score in candidates:
        adjusted = score
        if entities.plan and entities.plan.title() in chunk.get("applies_to", []):
            adjusted *= 1.15
        tag_overlap = set(t.lower() for t in chunk.get("tags", [])) & set(
            p.lower() for p in entities.product_refs
        )
        if tag_overlap:
            adjusted *= 1 + 0.1 * len(tag_overlap)
        boosted.append((chunk, adjusted))
    return sorted(boosted, key=lambda pair: pair[1], reverse=True)
