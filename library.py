"""Keeps the documents: reads PDFs, cuts them into passages and finds passages by meaning."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# Cosine distance: 0 means the same meaning. Passages further away than this are not
# related to the question, so they are never shown to the language model. With the sample
# handbook, related questions measured up to 0.7 and unrelated ones 0.88 and above.
MAX_DISTANCE = 0.8


class UnreadableDocument(ValueError):
    pass


@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    page: int
    distance: float


def local_embeddings() -> Embeddings:
    """Runs on this computer. The model is downloaded once, about 90 MB."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def read_pdf(path: Path, name: str) -> list[Document]:
    try:
        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
    except (PyPdfError, OSError) as error:
        raise UnreadableDocument(f"{name} can't be opened as a PDF.") from error
    found = [Document(text, metadata={"source": name, "page": i}) for i, text in enumerate(pages, 1) if text.strip()]
    if not found:
        raise UnreadableDocument(f"{name} has no readable text. It may be a scan.")
    return found


class Library:
    def __init__(self, folder: Path | None, embeddings: Embeddings):
        self.store = Chroma(
            collection_name="documents",
            embedding_function=embeddings,
            persist_directory=str(folder) if folder else None,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=80)

    def add(self, path: Path, name: str | None = None) -> int:
        """Add a PDF and return the number of passages. Adding it again replaces the old version."""
        name = re.sub(r"[^\w .()-]", "_", Path(name or path.name).name)
        passages = self.splitter.split_documents(read_pdf(path, name))
        self.remove(name)
        ids = [hashlib.sha256(f"{name}:{i}".encode()).hexdigest()[:32] for i in range(len(passages))]
        self.store.add_documents(passages, ids=ids)
        return len(passages)

    def remove(self, name: str) -> None:
        ids = self.store.get(where={"source": name}, include=[])["ids"]
        if ids:
            self.store.delete(ids=ids)

    def names(self) -> list[str]:
        return sorted({m["source"] for m in self.store.get(include=["metadatas"])["metadatas"]})

    def search(self, question: str, count: int = 4) -> list[Passage]:
        if not self.names():
            return []
        found = self.store.similarity_search_with_score(question, k=count)
        return [
            Passage(document.page_content, document.metadata["source"], document.metadata["page"], distance)
            for document, distance in found
            if distance <= MAX_DISTANCE
        ]
