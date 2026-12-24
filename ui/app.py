"""Streamlit chat UI for the customer support API.

Run the API first (uvicorn api.main:app --port 8000), then:
    streamlit run ui/app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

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


def api(method: str, path: str, **kwargs):
    resp = requests.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    resp.raise_for_status()
    return resp.json()


def new_conversation() -> None:
    st.session_state.conversation_id = api("POST", "/conversations")["conversation_id"]
    st.session_state.messages = []


try:
    if "conversation_id" not in st.session_state:
        new_conversation()
    health = api("GET", "/health")
except requests.RequestException:
    st.error(f"Can't reach the API at {API_URL}. Start it with `uvicorn api.main:app --port 8000`.")
    st.stop()

conv_id = st.session_state.conversation_id

# -- sidebar: what happened behind the last reply ---------------------------
with st.sidebar:
    st.subheader("Conversation")
    st.caption(f"`{conv_id}`  ·  model: `{health['llm_client']}`")
    if st.button("New conversation", use_container_width=True):
        new_conversation()
        st.rerun()

    st.divider()
    st.subheader("Handovers")
    handovers = api("GET", f"/conversations/{conv_id}/handovers")
    if not handovers:
        st.caption("None yet.")
    for h in handovers:
        src = AGENT_LABELS.get(h.get("source_agent"), h.get("source_agent"))
        dst = AGENT_LABELS.get(h.get("target_agent"), h.get("target_agent"))
        st.markdown(f"**{src} → {dst}**  \n<span class='hop'>{h.get('reason', '')}</span>",
                    unsafe_allow_html=True)

    with st.expander("Raw trace"):
        st.json(api("GET", f"/conversations/{conv_id}/trace"))

# -- chat -------------------------------------------------------------------
st.title("Customer Support Agent")
st.caption("Triage, technical, billing and escalation agents that cite a 20-article knowledge base.")

if not st.session_state.messages:
    st.write("Try one of these:")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = example
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            st.markdown(m["meta"], unsafe_allow_html=True)

prompt = st.chat_input("Describe your issue") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing..."):
            try:
                data = api("POST", f"/conversations/{conv_id}/messages", json={"message": prompt})
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
                st.stop()

        tags = [f"<span class='tag'>{AGENT_LABELS.get(data['agent_name'], data['agent_name'])}</span>",
                f"<span class='tag'>confidence {data['confidence']:.2f}</span>"]
        tags += [f"<span class='tag'>{c}</span>" for c in data.get("citations", [])]
        tags += [f"<span class='tag'>flag: {f}</span>" for f in data.get("guardrail_flags", [])]
        if data["conversation_status"] == "escalated":
            tags.append("<span class='tag'>escalated to human</span>")
        meta = " ".join(tags)

        st.markdown(data["content"])
        st.markdown(meta, unsafe_allow_html=True)

    st.session_state.messages.append({"role": "assistant", "content": data["content"], "meta": meta})
    st.rerun()
