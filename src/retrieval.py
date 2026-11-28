"""Traceable vector retrieval over extracted document chunks using ChromaDB."""

import hashlib
import math
import re
from dataclasses import dataclass
from uuid import uuid4

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from src.schemas import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Lightweight deterministic pure-Python embedding function for ChromaDB.

    Avoids downloading large external embedding models on cold starts while
    capturing unigram and bigram lexical similarity.
    """

    def __init__(self, dims: int = 256) -> None:
        self.dims = dims

    @staticmethod
    def name() -> str:
        return "forgeai-hashing"

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: Embeddings = []
        for doc in input:
            vec = [0.0] * self.dims
            tokens = _tokenize(doc)
            features = list(tokens)
            features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dims
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[bucket] += sign

            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            embeddings.append(vec)
        return embeddings


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its similarity score and source citation."""

    chunk: DocumentChunk
    score: float
    citation: str


class DocumentRetriever:
    """In-memory ChromaDB retriever that keeps every chunk traceable to its source."""

    def __init__(self, collection_name: str | None = None) -> None:
        self._client = chromadb.EphemeralClient()
        self._collection_name = collection_name or f"forgeai_{uuid4().hex[:12]}"
        self._embedding_fn = HashingEmbeddingFunction()
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks_by_id: dict[str, DocumentChunk] = {}

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Index document chunks into ChromaDB and return the number indexed."""
        if not chunks:
            return 0

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        for chunk in chunks:
            self._chunks_by_id[chunk.chunk_id] = chunk
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            meta: dict[str, str | int] = {
                "source": chunk.source,
                "file_type": chunk.file_type,
                "chunk_index": chunk.chunk_index,
                "citation": chunk.citation_label(),
            }
            if chunk.page is not None:
                meta["page"] = chunk.page
            if chunk.row_start is not None:
                meta["row_start"] = chunk.row_start
            if chunk.row_end is not None:
                meta["row_end"] = chunk.row_end
            metadatas.append(meta)

        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(chunks)

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve the top-k most relevant traceable chunks for a query."""
        if not self._chunks_by_id or not query_text.strip():
            return []

        n_results = min(top_k, len(self._chunks_by_id))
        raw = self._collection.query(query_texts=[query_text], n_results=n_results)

        ids = raw.get("ids", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            chunk = self._chunks_by_id.get(chunk_id)
            if chunk is None:
                continue
            dist = distances[idx] if idx < len(distances) else 1.0
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(similarity, 4),
                    citation=chunk.citation_label(),
                )
            )
        return results

    @property
    def count(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks_by_id)
