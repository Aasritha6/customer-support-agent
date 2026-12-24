# Architecture notes

```mermaid
flowchart TD
    C[Customer message] --> IG[Input guardrails<br/>injection / off-topic]
    IG -->|flagged| Safe[Fixed safe reply]
    IG -->|ok| TRI[Triage]

    A --> TECH[Technical Support]
    A --> BILL[Billing]
    A --> ESC[Escalation]

    TRI -->|handover| H[Handover manager]
    TECH -->|other domain / no KB match| H
    BILL -->|other domain / refund needs a human| H
    BILL --> REF[(refunds.db)]
    H -->|merge entities, log| A{next agent}

    TECH --> RET[Hybrid retriever]
    BILL --> RET
    RET --> CH[(Chroma)]
    RET --> BM[BM25]
    RET --> RR[RRF + LLM rerank + cutoff]

    TECH & BILL & ESC -->|respond| OG[Output guardrails<br/>PII / grounding]
    OG --> R[Reply]

    H --> AUD[(handover_audit.jsonl)]
    ESC --> Q[(human_queue.jsonl)]
```

## Decisions

**Plain loop instead of LangGraph.** The routing is: run agent, if it hands over run the
next one, stop when someone responds. That's a loop with a hop cap (`MAX_HOPS = 12`).
LangGraph added state-dict plumbing and made stack traces harder to read, so I removed it.

**Agent errors don't end the conversation.** `agent.handle()` is wrapped; an exception is
logged and turned into an escalation to the fallback agent.

**Multi-intent messages.** Every agent that runs in a turn contributes to the final reply,
labelled by agent. Each agent re-scans the raw message for the other domain's keywords, so
two agents could hand back and forth forever; the orchestrator refuses to route to an agent
that already ran this turn. Tracking resolved sub-intents would be the proper fix.

**Retrieval.**
- Chroma over FAISS: runs in-process, persists in one line, keeps metadata next to vectors.
- BM25 alongside dense search because exact product names ("CloudWatch") and error codes
  get diluted in embeddings.
- RRF to fuse, since cosine and BM25 scores aren't comparable.
- LLM rerank in one batched call; the 0-5 scores tie often, so the RRF score is added as a
  tie-breaker.
- An agent searches all of its KB categories in one query. Searching per category and merging
  afterwards used to break ties by category order, which made a perfect FAQ hit ("we don't
  integrate with Datadog") lose to a weaker troubleshooting article.

**Triage on every message.** The conversation used to stay with whichever agent answered last, so
a billing question after a technical one was answered by the wrong agent, and a customer ID given in
a later message was ignored. Now each message starts at triage, which also extracts entities. Two
exceptions: a vague follow-up ("and when does that happen?") stays with the current specialist, and
a customer ID goes to billing if billing is waiting for one (`refund_needs_customer_id`).

**Refund authority.** Billing refunds a verified duplicate charge up to
`refund_auto_approve_limit` ($200, matching KB-015). Manager requests, unverified charges and
larger amounts are escalated. If the customer ID is missing, billing asks for it once.

**Unsure means ask.** `refund_intent` in `agents/billing_agent.py` returns yes, unsure or no. Only a
direct request ("please refund me") counts as yes. "I was charged twice" is unsure, so billing asks
before refunding. Questions and refusals never start a refund. A customer who sends the ID billing
asked for is taken to want the refund, unless the message also has a new question.

**Each charge is refunded once.** Approved refunds go into a SQLite table with the primary key
(visitor_id, customer_id, charge_id). `INSERT OR IGNORE` checks and saves in one step, so two requests at the
same time can't both succeed. A repeat is escalated.

**Relevance cutoff.** Chunks scored below 1 out of 5 by the reranker are dropped. If nothing is
left, the agent escalates. The value was chosen on 20 labelled questions and checked on 10 others;
see the README for the numbers.

**Grounding check.** Dollar amounts and percentages in a reply must appear in the chunks it
cites. They are compared as numbers, so "$9" does not pass because of "$99". Facts confirmed through the mock account lookup are passed in as an extra
(non-displayed) chunk so a verified amount isn't flagged.

**Logging.** Every event is a JSON line keyed by conversation id (`observability/logger.py`).
`grep`/`jq` reconstructs a conversation. A Langfuse or LangSmith sink would plug into
`TraceLogger.log()` only.

**Account questions go to Technical Support.** SSO/RBAC issues are technical, and their KB
articles are one of that agent's categories. A separate account agent is one class plus one
config block if it's ever needed.

**Mock mode.** With no `GROQ_API_KEY`, a keyword-based mock LLM and hashed embeddings are
used. Every layer (Chroma, BM25, rerank, handover, guardrails) still runs, so the tests are
deterministic and free.

## Scaling it up

- Conversation state to Postgres or Redis behind the same `get_conversation` interface.
- Hosted vector DB instead of local Chroma.
- Auth and per-tenant rate limits on the API.
- A trained intent classifier instead of keyword routing once there's labelled traffic.
