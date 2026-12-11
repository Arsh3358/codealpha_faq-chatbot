"""Streamlit chat interface for the FAQ chatbot. Run: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from chatbot import FAQChatbot

FAQ_PATH = Path(__file__).parent / "data" / "faqs.json"
WELCOME = "Hello! 👋 I'm the ShopEase assistant. Ask me anything about orders, shipping, returns or payments."

st.set_page_config(page_title="ShopEase FAQ Chatbot", page_icon="🛍️", layout="centered")


@st.cache_resource
def load_bot(threshold: float) -> FAQChatbot:
    return FAQChatbot(FAQ_PATH, threshold=threshold)


# ---------- Sidebar ----------
with st.sidebar:
    st.title("🛍️ ShopEase Bot")
    st.caption("NLP FAQ chatbot using TF-IDF and cosine similarity.")
    threshold = st.slider("Match threshold", 0.05, 0.60, 0.20, 0.05,
                          help="Minimum similarity needed to answer. Higher = stricter.")
    show_debug = st.toggle("Show match details", value=True)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": WELCOME}]
        st.rerun()
    st.divider()
    st.subheader("Browse FAQs")
    bot = load_bot(threshold)
    bot.threshold = threshold
    for category, items in bot.faqs_by_category().items():
        with st.expander(category):
            for item in items:
                if st.button(item.question, key=f"side_{item.question}"):
                    st.session_state.pending = item.question

# ---------- Chat state ----------
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME}]

st.title("💬 FAQ Chatbot")

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if show_debug and msg.get("meta"):
            st.caption(msg["meta"])

# ---------- Input handling ----------
user_text = st.chat_input("Type your question here...") or st.session_state.pop("pending", None)

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    response = bot.get_response(user_text)
    meta = None
    if response.matched_question:
        meta = (f"Matched: “{response.matched_question}” · {response.category} · "
                f"confidence {response.confidence:.0%}")
    elif response.is_fallback and response.confidence:
        meta = f"Best confidence {response.confidence:.0%} was below the threshold."

    content = response.answer
    if response.suggestions:
        label = "Did you mean:" if response.is_fallback else "Related questions:"
        content += f"\n\n**{label}**\n" + "\n".join(f"- {q}" for q in response.suggestions)

    with st.chat_message("assistant"):
        st.markdown(content)
        if show_debug and meta:
            st.caption(meta)
    st.session_state.messages.append({"role": "assistant", "content": content, "meta": meta})
