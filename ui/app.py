"""Streamlit chat page. Runs the agents itself, so it needs no API server.

    streamlit run ui/app.py
"""
import copy
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guardrails import daily_limits  # noqa: E402
from handover.audit_log import read_audit_log  # noqa: E402
from knowledge_base.ingest import load_retriever  # noqa: E402
from llm.client import GroqLLMClient, KeyRejected, MockLLMClient, get_llm_client  # noqa: E402
from observability.logger import trace_logger  # noqa: E402
from orchestration.orchestrator import Orchestrator  # noqa: E402
from ui.own_key import own_keys  # noqa: E402

MAX_MESSAGE_CHARS = 1000

AGENT_LABELS = {
    "triage": "Triage",
    "technical_support": "Technical Support",
    "billing": "Billing",
    "escalation": "Escalation",
}

EXAMPLES = [
    "My alerts stopped firing after I rotated my AWS credentials. I'm on Pro.",
    "I want to upgrade to Enterprise, but is the SSO issue from last week fixed?",
    "I was charged twice for April. I want a refund and to talk to a manager.",
    "I was charged twice for April. Can I get a refund?",
    "Does CloudDash integrate with Datadog?",
]

st.set_page_config(page_title="Customer Support Agent", layout="wide")
st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; max-width: 1100px; }
      .hop { font-family: ui-monospace, monospace; font-size: 0.8rem; color: #6b7280; }
      .tag { display:inline-block; padding:1px 8px; border-radius:4px;
             background:#f1f5f9; font-size:0.75rem; margin-right:4px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the knowledge base...")
def load_bots() -> dict[str, Orchestrator]:
    """One bot with the configured model and one with the mock model."""
    llm = get_llm_client()
    live = Orchestrator(llm, load_retriever(llm=llm))
    return {"live": live, "mock": same_bot_with(live, MockLLMClient())}


def same_bot_with(bot: Orchestrator, llm) -> Orchestrator:
    """A bot with another model. It shares the search index and the conversations, so a chat can carry on."""
    retriever = copy.copy(bot.retriever)
    retriever.llm = llm
    return Orchestrator(llm, retriever, bot._conversations)


bots = load_bots()
own_key = own_keys({"Groq": "https://console.groq.com/keys"})["Groq"]
if not own_key:
    st.session_state.pop("own_bot", None)
    bot = bots["live"]
else:
    # This bot holds the visitor's key, so it stays in their session and never in load_bots.
    if "own_bot" not in st.session_state or st.session_state.own_bot.llm.api_key != own_key:
        st.session_state.own_bot = same_bot_with(bots["live"], GroqLLMClient(api_key=own_key))
    bot = st.session_state.own_bot
    st.session_state.pop("limit_message", None)
no_model = isinstance(bot.llm, MockLLMClient)  # no key at all
# A new id for every browser session keeps each visitor's refunds apart.
st.session_state.setdefault("visitor", uuid.uuid4().hex)


def new_conversation() -> None:
    state = bots["live"].start_conversation(st.session_state.visitor)
    st.session_state.conversation_id = state.conversation_id
    st.session_state.messages = []


if "conversation_id" not in st.session_state:
    new_conversation()
conv_id = st.session_state.conversation_id
if bot.get_conversation(conv_id) is None:  # the server restarted while the page was open
    new_conversation()
    conv_id = st.session_state.conversation_id

# -- sidebar: what happened behind the last reply ---------------------------
with st.sidebar:
    st.subheader("Conversation")
    model = "mock" if no_model or st.session_state.get("limit_message") else bot.llm.model_name
    st.caption(f"`{conv_id}`  ·  model: `{model}`")
    st.button("New conversation", width="stretch", on_click=new_conversation)

    st.divider()
    st.subheader("Handovers")
    handovers = read_audit_log(conv_id)
    if not handovers:
        st.caption("None yet.")
    for h in handovers:
        src = AGENT_LABELS.get(h.get("source_agent"), h.get("source_agent"))
        dst = AGENT_LABELS.get(h.get("target_agent"), h.get("target_agent"))
        st.markdown(f"**{src} → {dst}**  \n<span class='hop'>{h.get('reason', '')}</span>",
                    unsafe_allow_html=True)

    with st.expander("Raw trace"):
        st.json(trace_logger.get_events(conv_id))

# -- chat -------------------------------------------------------------------
st.title("Customer Support Agent")
st.caption("Triage, technical, billing and escalation agents that cite a 20-article knowledge base. "
           "The company and its customers are made up, so please don't type real personal details.")
if no_model:
    st.info("Demo mode: replies come from a mock model that matches keywords, not from a real language model. "
            "Add your own key in the sidebar to use a real one.")
notice = st.empty()


def show_limit_message() -> None:
    if st.session_state.get("limit_message"):
        notice.warning(f"{st.session_state.limit_message} Until then, replies come from a mock model that matches "
                       "keywords, not from a real language model.")


show_limit_message()

if not st.session_state.messages:
    st.write("Try one of these:")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"ex{i}", width="stretch"):
            st.session_state.pending = example
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            st.markdown(m["meta"], unsafe_allow_html=True)

prompt = st.chat_input("Describe your issue", max_chars=MAX_MESSAGE_CHARS) or st.session_state.pop("pending", None)
if prompt:
    if not own_key and not no_model:
        st.session_state.limit_message = daily_limits.LIMITS.take(daily_limits.visitor_id(st.context.headers))
        show_limit_message()
    use_mock = no_model or bool(st.session_state.get("limit_message"))
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing..."):
            try:
                reply = (bots["mock"] if use_mock else bot).send_message(conv_id, prompt)
            except Exception as exc:  # noqa: BLE001 - show the problem instead of crashing the page
                if own_key:  # never answer with this app's key instead
                    st.error("Groq rejected your API key. Check it, or press Remove key in the sidebar."
                             if isinstance(exc, KeyRejected) else
                             f"The request with your key failed ({type(exc).__name__}). Your key may have reached "
                             "its own Groq limit. Try again in a minute.")
                    st.stop()
                st.session_state.limit_message = ("The real model can't be reached right now. "
                                                  "You can add your own key in the sidebar.")
                use_mock = True
                reply = bots["mock"].send_message(conv_id, prompt)

        tags = [f"<span class='tag'>{AGENT_LABELS[reply.agent_name.value]}</span>",
                f"<span class='tag'>confidence {reply.confidence:.2f}</span>"]
        tags += ["<span class='tag'>mock model</span>"] if use_mock else []
        tags += [f"<span class='tag'>{c}</span>" for c in reply.citations]
        tags += [f"<span class='tag'>flag: {f}</span>" for f in reply.guardrail_flags]
        if bot.get_conversation(conv_id).status.value == "escalated":
            tags.append("<span class='tag'>escalated to human</span>")
        meta = " ".join(tags)

        st.markdown(reply.content)
        st.markdown(meta, unsafe_allow_html=True)

    st.session_state.messages.append({"role": "assistant", "content": reply.content, "meta": meta})
    st.rerun()
