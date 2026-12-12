from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from src.chatbot import DatasetChatbot

load_dotenv()

st.set_page_config(page_title="Country Data Chatbot", page_icon="🌍", layout="centered")

@st.cache_resource(show_spinner="Loading the embedding model and dataset...")
def load_chatbot() -> DatasetChatbot:
    return DatasetChatbot.from_default_dataset()


st.title("Country Data Chatbot")
st.caption("A source-grounded RAG chatbot using a public dataset of countries, capitals, currencies, languages, and calling codes.")
st.info("Ask about a country's capital, continent, currency code, listed language codes, or international calling code. Answers are restricted to retrieved FAQ records. If the information is not in the dataset, the assistant replies: ‘I could not find this information in the provided dataset.’")

try:
    bot = load_chatbot()
except Exception as exc:
    st.error(f"The assistant could not start: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("About this demo")
    st.write(f"Dataset: {len(bot.retriever.documents)} country FAQ facts from the public CSV")
    st.write("Embedding: sentence-transformers/all-MiniLM-L6-v2")
    st.write("Vector search: FAISS cosine similarity")
    st.write("LLM: Groq API when GROQ_API_KEY is configured")
    if st.button("Clear conversation"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved source records"):
                for source in msg["sources"]:
                    st.markdown(f"**{source['id']}** · {source['source']} · similarity {source['score']:.3f}")
                    st.write(source["answer"])

question = st.chat_input("Ask about any country in the dataset...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the assignment sources..."):
            result = bot.ask(question)
        st.markdown(result.answer)
        if result.sources:
            with st.expander("Retrieved source records", expanded=True):
                for source in result.sources:
                    st.markdown(f"**{source.id}** · {source.source} · similarity {source.score:.3f}")
                    st.write(source.answer)
        if result.mode == "extractive":
            st.caption("Grounded mode: returned the matching dataset answer directly. Add GROQ_API_KEY to enable LLM phrasing.")
    st.session_state.messages.append({
        "role": "assistant", "content": result.answer,
        "sources": [s.to_dict() for s in result.sources],
    })
