import csv
import os
import time
import streamlit as st
from pdf_chatbot import answer_question

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHAT_LOG_CSV = os.path.join(BASE_DIR, "chat_log.csv")

st.set_page_config(page_title="Apex Horizon Handbook Chatbot", page_icon="📘", layout="wide")


@st.cache_resource
def load_embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


def append_chat_log(question: str, answer: str, source_pages: list):
    exists = os.path.exists(CHAT_LOG_CSV) and os.path.getsize(CHAT_LOG_CSV) > 0
    with open(CHAT_LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "question", "answer", "source_pages"])
        if not exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "question": question,
            "answer": answer,
            "source_pages": ",".join(str(p) for p in source_pages) or "None"
        })


_embed_model = load_embedding_model()

st.title("📘 Apex Horizon Coaching Academy — Handbook Chatbot")
st.caption("Answers strictly from `class_handbook.pdf` stored in ChromaDB (`handbook_pdf`).")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("source_pages"):
            st.caption(f"Source pages: {', '.join(str(p) for p in msg['source_pages'])}")

prompt = st.chat_input("Ask a question about fees, batches, attendance, exams, holidays, refunds, or doubts...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    res = answer_question(prompt)
    ans = res["answer"]
    pages = res["source_pages"]
    append_chat_log(prompt, ans, pages)

    st.session_state.messages.append({"role": "assistant", "content": ans, "source_pages": pages})
    with st.chat_message("assistant"):
        st.markdown(ans)
        if pages:
            st.caption(f"Source pages: {', '.join(str(p) for p in pages)}")
