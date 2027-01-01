"""Run with: streamlit run app.py"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import LogisticsAgent, Step, language_model
from library import Library, UnreadableDocument, local_embeddings

load_dotenv()
SAMPLE = Path(__file__).parent / "sample" / "logistics-handbook.pdf"
TOOLS = {"search_documents": "the documents", "search_web": "the live web"}
st.set_page_config(page_title="Logistics agent", page_icon="🚢")


@st.cache_resource(show_spinner="Loading the search model")
def open_library() -> Library:
    return Library(Path(os.getenv("LIBRARY_DIR", "chroma_db")), local_embeddings())


library = open_library()
st.title("Logistics agent")
st.write("Ask about your documents or about what is happening now. The agent picks where to look and shows its steps.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add to library", disabled=not uploads):
        for upload in uploads:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "upload.pdf"
                path.write_bytes(upload.getbuffer())
                try:
                    st.success(f"{upload.name}: {library.add(path, upload.name)} passages added")
                except UnreadableDocument as error:
                    st.error(str(error))
    names = library.names()
    if not names and st.button("Use the sample handbook"):
        library.add(SAMPLE)
        st.rerun()
    for name in names:
        st.write(f"- {name}")


def show_step(step: Step) -> None:
    if step.kind == "call":
        st.markdown(f"Searching {TOOLS.get(step.tool, step.tool)} for: {step.text}")
    elif step.kind == "result":
        st.text(step.text[:600])


history = st.session_state.setdefault("history", [])
for message in history:
    with st.chat_message(message["role"]):
        if message.get("steps"):
            with st.expander("Steps"):
                for step in message["steps"]:
                    show_step(step)
        st.markdown(message["text"])

if not os.getenv("GROQ_API_KEY"):
    st.warning("Add GROQ_API_KEY to the .env file to get answers. See the README.")
elif question := st.chat_input("Any port delays this week that affect our delivery times?"):
    history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    steps, text = [], "The agent didn't reach an answer. Try a more specific question."
    with st.chat_message("assistant"):
        with st.status("Working on it") as status:
            try:
                recent = [(m["role"], m["text"]) for m in history[-8:]]
                for step in LogisticsAgent(library, language_model()).run(recent):
                    if step.kind == "answer":
                        text = step.text
                    else:
                        steps.append(step)
                        show_step(step)
                status.update(label="Steps", state="complete")
            except Exception:
                text = "The language model didn't answer. Check your key and connection, then try again."
                status.update(label="Stopped", state="error")
        st.markdown(text)
    history.append({"role": "assistant", "text": text, "steps": steps})
