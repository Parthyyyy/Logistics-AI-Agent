import re
import zlib

from langchain_core.embeddings import Embeddings


class WordEmbeddings(Embeddings):
    """Compares texts by shared words. Small and repeatable, so tests need no download."""

    skip = set("a an and any are at by for how i in is it many of on or the to what when who with".split())

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 4096
        for word in re.findall(r"[a-z]+", text.lower()):
            if word not in self.skip:
                vector[zlib.crc32(word[:5].encode()) % 4096] += 1.0
        return vector if any(vector) else [1e-6] * 4096

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]
