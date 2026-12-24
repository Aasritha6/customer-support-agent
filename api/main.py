"""REST API for the customer support agent.

Endpoints:
    POST /conversations                       -> start a conversation
    POST /conversations/{id}/messages          -> send a customer message
    GET  /conversations/{id}                   -> full conversation state
    GET  /conversations/{id}/trace             -> structured trace events
    GET  /conversations/{id}/handovers         -> handover audit trail
    GET  /health                               -> liveness check

Run with: uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from handover.audit_log import read_audit_log
from knowledge_base.ingest import load_retriever
from llm.client import get_llm_client
from observability.logger import trace_logger
from orchestration.orchestrator import Orchestrator

app = FastAPI(
    title="Customer Support Agent API",
    description="Prototype support bot for CloudDash, a made-up cloud monitoring company.",
    version="0.1.0",
)

# Built once per process. Conversation state lives in-memory inside the
# Orchestrator instance — fine for this prototype's scope (see
# ARCHITECTURE.md "known limitations"); swap for a persisted store
# (Redis/Postgres) to survive restarts or run multiple replicas.
_llm = get_llm_client()
_retriever = load_retriever()
orchestrator = Orchestrator(_llm, _retriever)


class SendMessageRequest(BaseModel):
    message: str


class StartConversationResponse(BaseModel):
    conversation_id: str


class MessageResponse(BaseModel):
    conversation_id: str
    agent_name: str
    content: str
    citations: list[str]
    confidence: float
    guardrail_flags: list[str]
    conversation_status: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_client": _llm.__class__.__name__}


@app.post("/conversations", response_model=StartConversationResponse)
def start_conversation() -> StartConversationResponse:
    state = orchestrator.start_conversation()
    return StartConversationResponse(conversation_id=state.conversation_id)


@app.post("/conversations/{conversation_id}/messages", response_model=MessageResponse)
def send_message(conversation_id: str, body: SendMessageRequest) -> MessageResponse:
    try:
        response = orchestrator.send_message(conversation_id, body.message)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown conversation_id")

    state = orchestrator.get_conversation(conversation_id)
    return MessageResponse(
        conversation_id=conversation_id,
        agent_name=response.agent_name.value,
        content=response.content,
        citations=response.citations,
        confidence=response.confidence,
        guardrail_flags=response.guardrail_flags,
        conversation_status=state.status.value if state else "unknown",
    )


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str) -> dict:
    state = orchestrator.get_conversation(conversation_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown conversation_id")
    return state.model_dump()


@app.get("/conversations/{conversation_id}/trace")
def get_trace(conversation_id: str) -> list[dict]:
    return trace_logger.get_events(conversation_id)


@app.get("/conversations/{conversation_id}/handovers")
def get_handovers(conversation_id: str) -> list[dict]:
    return read_audit_log(conversation_id)
