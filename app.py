"""Streamlit chat UI for the personal RAG assistant."""

from __future__ import annotations

import streamlit as st

from ingest import ingest
from rag import answer

st.set_page_config(page_title="Personal RAG", page_icon=":books:")
st.title("Personal RAG")
st.caption("Answers come only from the files in data/.")


def _show_sources(chunks: list[dict]) -> None:
    """List the files and chunk text used for an answer."""
    with st.expander("Sources"):
        if not chunks:
            st.write("No chunks were retrieved.")
            return
        filenames = sorted({chunk["filename"] for chunk in chunks if chunk.get("filename")})
        st.write("Files: " + ", ".join(filenames))
        for chunk in chunks:
            st.markdown(f"**{chunk.get('filename', 'unknown')}** — chunk {chunk.get('chunk')}")
            st.text(chunk.get("text", ""))


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Knowledge base")
    st.write("Re-scan data/ and embed any new PDFs or text files.")
    if st.button("Re-run ingestion", type="primary"):
        with st.spinner("Ingesting documents..."):
            added = ingest()
        st.success(f"Chunks added: {added}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _show_sources(message.get("chunks") or [])


question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question, "chunks": []})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                result = answer(question)
        except Exception as exc:
            result = {"answer": f"Error: {exc}", "chunks": [], "sources": []}
        st.markdown(result["answer"])
        _show_sources(result["chunks"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "chunks": result["chunks"],
        }
    )
