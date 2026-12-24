# Customer Support Agent

A customer-support bot for a fictional cloud monitoring company. Four agents (triage, technical,
billing, escalation) answer from a 20-article knowledge base, approve simple refunds, and pass
the rest to a human queue.

**[Live demo](https://customer-support-agent-44ka.onrender.com)** · [Portfolio](https://portfolio-coral-two-53.vercel.app)

[![tests](https://github.com/Aasritha6/customer-support-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Aasritha6/customer-support-agent/actions/workflows/tests.yml)

![A refund conversation: triage passes it to billing, which asks for the customer ID and approves the refund](docs/refund-conversation.png)

*The live demo with a real model (`openai/gpt-oss-20b` on Groq). The customer and charge are made up.*

## Try it in a minute

The demo runs on a free server, so the first load can take a minute.

1. Click "I was charged twice for April. Can I get a refund?", then type `CUST-1001`. The refund is approved.
2. Ask for the same refund again. It is refused and passed to a human.
3. Ask something the knowledge base can't answer, such as "Does CloudDash integrate with Datadog?"
4. Open "Raw trace" in the sidebar to see every step behind the reply.

## What it does

- Routes every message to the right agent. If a message has two parts ("is my SSO issue fixed, and
  upgrade me to Enterprise"), both agents answer in one reply.
- Answers from the knowledge base and lists the articles it used. If no article scores above the
  cutoff, it escalates. It can still answer a question it should not: see Known limits.
- Refunds a verified duplicate charge up to $200, once. It asks for the customer ID if it is
  missing, and asks "do you want a refund?" if the message only mentions a double charge.
  Repeats, larger amounts and manager requests go to a human queue (a JSONL file).
- Blocks prompt-injection and off-topic messages that match its filter, hides emails and phone
  numbers, and adds a warning when a dollar amount or percentage is not in the source text.

## Use your own key

Nobody needs a key to try the live demo. After the free messages,
the mock model carries on with the same chat and every reply says so. To carry on with the real model, open "Use your own
key" in the sidebar and add your own Groq key. The demo's limits then don't apply, and its own key is
never used for you, even if yours fails.

Your key is kept only in your browser session's memory on the server. It is passed along as a function
argument (`ui/own_key.py`), and never put in a global variable, an environment variable, a shared
cache, a log or a file. A test lets two visitors use the app at the same time and checks which key every
request carried.

## Run it

Works with no API key. A rule-based mock model and hashed mock embeddings are used instead.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m run_demo
```

Chat page, which runs the agents itself:

```bash
streamlit run ui/app.py
```

REST API, with docs at `/docs`: `uvicorn api.main:app --port 8000`

To see the refund flow, say "I was charged twice, can I get a refund?" and then give the ID
`CUST-1001`. On the chat page, each browser session has its own refunds, so
reload the page to try again. The API and the terminal chat share one list in `data/refunds.db`.

Other commands: `pytest -q` (tests), `python -m cli.main` (terminal chat),
`python -m eval.run_eval` (the results below).

To use a real model, copy `.env.example` to `.env` and set `GROQ_API_KEY`. Search then still uses
hashed vectors, which match words, not meaning. For semantic search, also run
`pip install -r requirements-llm.txt` (it pulls in PyTorch) and set `EMBEDDINGS=minilm`.

## Results

30 labelled questions (`eval/questions.json`) check two things: does the reply cite the right
article, and does it cite nothing when the knowledge base has no answer. I used 20 questions to
choose the relevance cutoff and scored the other 10 only after choosing it. "Right article cited"
means it is among the articles cited, at most three per agent. It may not be the first one. Run
`python -m eval.run_eval --held-out` to get the no-cutoff and cutoff 1 rows.

| Mock mode | Right article cited | Unanswerable refused | Total |
|---|---|---|---|
| 20 tuning questions, no cutoff | 12/13 | 0/7 | 12/20 |
| 20 tuning questions, cutoff 1 | 12/13 | 4/7 | 16/20 |
| 20 tuning questions, cutoff 2 | 10/13 | 7/7 | 17/20 |
| 10 held-out questions, no cutoff | 6/6 | 0/4 | 6/10 |
| **10 held-out questions, cutoff 1** | **6/6** | **2/4** | **8/10** |

Cutoff 2 scores one point higher on the tuning questions, but it rejects "My card was declined" and
"Our dashboard takes forever to load", and it drops every article for long two-part messages (the
scenario 2 test fails). So the cutoff is 1. These are small sets, so one question changes the score
a lot.

## How it works

```
message
  -> input guardrail     prompt injection, off-topic
  -> triage              pick the agent, pick out customer ID / plan / urgency
  -> specialist agent    technical or billing; may hand over to another agent
  -> output guardrail    hide personal data, check dollar amounts and percentages
  -> reply
```

- **The loop** is a plain `for` loop with a hop limit (`orchestration/orchestrator.py`). I started
  with LangGraph and removed it because the flow is small enough to read as a loop.
- **Triage runs on every message**, so a new topic reaches the right agent and a customer ID given
  late is still picked up. A vague follow-up stays with the current agent.
- **Refunds** are rows in SQLite with the primary key (visitor, customer, charge). The database
  refuses a second row, so a repeat is caught in a new conversation too
  (`agents/refund_store.py`).
- **Search** uses embeddings (ChromaDB) and keywords (BM25), and joins the two rankings with
  Reciprocal Rank Fusion. Then one model call scores the shortlist 0-5, and articles below the
  cutoff are dropped (`retrieval/`).
- **Confidence** on a knowledge-base answer is the best article's 0-5 score as a fraction. It shows
  match strength, not the chance of being right.

Prompts, routing and keywords are in `config/agents.yaml`. Design notes are in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Known limits

- The tests and the results above use the mock model only. The cutoff has not been measured with a
  real model, which will score differently.
- The mock counts shared words. It misses paraphrases, and an unrelated question that shares a word
  with an article can still get an answer: 2 of the 4 unanswerable held-out questions did.
- An unrelated question in the middle of a conversation borrows words from earlier messages, so it
  can pass the cutoff.
- Refund requests are found with keyword rules, so unusual wording can be missed or misread. If the
  bot is unsure whether you want money back, it asks before refunding.
- There is no login. Anyone who types a customer ID is treated as that customer.
- The chat page limits live messages per visitor and per day (`guardrails/daily_limits.py`), then
  switches to the mock model. A visitor is recognised by a hash of their IP address, so people on one
  network share a limit. The API has no limit, so run it locally only.
- Conversations are kept in memory and are lost on restart. Refunds are kept.
- Personal data is found with regular expressions only.
