"""The "Use your own key" section in the sidebar.

A visitor's key is kept only in their own Streamlit session. The page passes it on as a
function argument. It never goes into a global variable, an environment variable, a cache
that visitors share, a log or a file.
"""
from __future__ import annotations

import re

import streamlit as st

# Real keys use only these characters. Anything else could end up quoted in an error message.
KEY_FORMAT = re.compile(r"[A-Za-z0-9._-]{10,200}")


def own_keys(services: dict[str, str]) -> dict[str, str]:
    """Show a password box for each service (name -> page where you get a key).

    Returns the keys this visitor typed, "" where the box is empty.
    """
    with st.sidebar.expander("Use your own key"):
        st.caption("Optional. The free tries need no key. With your own key there is no daily limit, and this "
                   "app's key is not used at all.")
        for service, link in services.items():
            st.text_input(f"{service} API key", type="password", key=f"own_{service}", autocomplete="off")
            st.markdown(f"[Get your {service} key]({link})")
        st.button("Remove key", on_click=remove_keys, args=(list(services),))
        st.caption(f"Your key stays in this browser session's memory on the server and is sent only to "
                   f"{' or '.join(services)}. It is never saved, logged or shared with other visitors. "
                   "It is forgotten when you press Remove key, or soon after you close or reload the page.")

    keys = {service: st.session_state[f"own_{service}"].strip() for service in services}
    for service, key in keys.items():
        if key and not KEY_FORMAT.fullmatch(key):
            st.error(f"That doesn't look like a {service} key. Paste it again, or press Remove key in the sidebar.")
            st.stop()
    # Always one caption, so the old text is replaced at once and not only when the page has finished loading.
    st.sidebar.caption("Your own key is in use." if any(keys.values()) else "No own key added.")
    return keys


def remove_keys(services: list[str]) -> None:
    for service in services:
        st.session_state[f"own_{service}"] = ""
