"""Data indexing, step 3: embeddings.

We use Qwen3-Embedding through Sentence Transformers. Remember the point of the lecture:
relevance depends on the task, so the *query* is embedded together with an instruction
that says what "relevant" means, while passages are embedded as they are. Change the
instruction and you change which chunks come back; that is a lever you should play with.
"""

from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
# Chosen with the instruction ablation (rag/README.md): in the language of the corpus it beats the
# generic English instructions; no instruction at all scores about the same on our 50 questions.
DEFAULT_QUERY_INSTRUCTION = (
    "Dada una pregunta sobre el ingreso mínimo vital, recupera el artículo de la norma que "
    "la responde"
)


class Embedder:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.model = SentenceTransformer(model_id, device=device)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Passages are embedded without instruction. Rows are L2-normalised."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 64,
        )

    def embed_queries(
        self, texts: list[str], instruction: str = DEFAULT_QUERY_INSTRUCTION
    ) -> np.ndarray:
        """Queries are prefixed with the task instruction (instruction-aware embeddings).

        An empty ``instruction`` embeds the bare query: the control of the instruction ablation.
        """
        prompt = f"Instruct: {instruction}\nQuery: " if instruction else None
        return self.model.encode(texts, prompt=prompt, normalize_embeddings=True)


class CachedEmbedFn:
    """``embed_fn`` for the semantic chunker that embeds each list of sentences only once.

    Sweeping the distance threshold re-chunks the same sentences over and over; the sentence
    embeddings do not change, so they are computed once per document.
    """

    def __init__(self, embedder: Embedder, batch_size: int = 64):
        self.embedder, self.batch_size, self.cache = embedder, batch_size, {}

    def __call__(self, sentences: list[str]) -> np.ndarray:
        key = hash(tuple(sentences))
        if key not in self.cache:
            self.cache[key] = self.embedder.embed_passages(sentences, self.batch_size)
        return self.cache[key]


def cosine_similarity(queries: np.ndarray, passages: np.ndarray) -> np.ndarray:
    """(n_queries, n_passages) similarities for normalised embeddings: just a dot product."""
    return queries @ passages.T
