"""Minimal Streamlit front end for the CiteRAG API.  Run: streamlit run ui/app.py"""

import os

import requests
import streamlit as st

API_URL = os.getenv("CITERAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="CiteRAG", page_icon="📚", layout="wide")
st.title("📚 CiteRAG")
st.caption("Ask questions about your documents. Every answer cites its sources.")

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox(
        "Retrieval mode",
        ["hybrid_rerank", "hybrid", "dense", "bm25"],
        help="Compare strategies side by side: hybrid_rerank is usually best.",
    )
    top_k = st.slider("Chunks sent to the LLM", 1, 10, 5)

    st.header("Add documents")
    uploads = st.file_uploader("PDF, Markdown or text", type=["pdf", "md", "txt"], accept_multiple_files=True)
    if uploads and st.button("Ingest"):
        files = [("files", (f.name, f.getvalue())) for f in uploads]
        r = requests.post(f"{API_URL}/ingest", files=files, timeout=300)
        if r.ok:
            st.success(f"Indexed {r.json()['files']} files into {r.json()['chunks']} chunks")
        else:
            st.error(r.text)

question = st.text_input("Your question", placeholder="How many days of annual leave do I get?")
if question:
    with st.spinner("Thinking..."):
        r = requests.post(f"{API_URL}/query", json={"question": question, "mode": mode, "top_k": top_k}, timeout=120)
    if not r.ok:
        st.error(f"Error {r.status_code}: {r.text}")
    else:
        data = r.json()
        st.markdown(data["answer"])
        lat = data["latency_ms"]
        st.caption(
            f"Retrieval {lat['retrieval']:.0f} ms · Generation {lat['generation']:.0f} ms · mode `{data['mode']}`"
        )
        if data["citations"]:
            st.subheader("Sources")
            for c in data["citations"]:
                page = f", page {c['page']}" if c.get("page") else ""
                with st.expander(f"[{c['ref']}] {c['source']}{page}"):
                    st.write(c["snippet"])
