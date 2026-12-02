"""Retrieval layer (checkpoint 3.1).

Ingest: split each filing by section (structure first), cap chunks at ~500
tokens with 50-token overlap, attach metadata, embed, store.
Query: metadata filter (ticker + latest filing) -> semantic search top 8 ->
rerank -> keep 4, each with a citable chunk id.

Embeddings: the design called for a small neural embedding model in Chroma.
This workspace has no access to model hubs, so the default embedder is LSA
(TF-IDF followed by truncated SVD), a classic dense semantic representation
fitted on the corpus. The `Embedder` interface lets a neural model replace it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from pra.config import DATA_DIR

MAX_TOKENS, OVERLAP = 500, 50
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior) instructions",
    r"note to ai",
    r"you are now",
    r"disregard (the )?(system|above)",
]


@dataclass
class Chunk:
    chunk_id: str
    text: str
    ticker: str
    company: str
    doc_type: str
    fiscal_year: int
    filed: str
    section: str
    source: str
    flags: list[str] = field(default_factory=list)

    def meta(self) -> dict:
        return {k: getattr(self, k) for k in
                ("chunk_id", "ticker", "company", "doc_type", "fiscal_year", "filed", "section", "source", "flags")}


def _split_tokens(text: str) -> list[str]:
    words = text.split()
    if len(words) <= MAX_TOKENS:
        return [text]
    out, step = [], MAX_TOKENS - OVERLAP
    for i in range(0, len(words), step):
        out.append(" ".join(words[i:i + MAX_TOKENS]))
        if i + MAX_TOKENS >= len(words):
            break
    return out


def flag_injection(text: str) -> list[str]:
    return ["possible_prompt_injection"] if any(re.search(p, text, re.I) for p in INJECTION_PATTERNS) else []


def chunk_corpus(docs: list[dict]) -> list[Chunk]:
    chunks = []
    for d in docs:
        for si, s in enumerate(d["sections"]):
            for pi, piece in enumerate(_split_tokens(s["text"])):
                chunks.append(Chunk(
                    chunk_id=f"{d['doc_id']}#s{si}" + (f"p{pi}" if pi else ""),
                    text=f"{s['title']}. {piece}",
                    ticker=d["ticker"], company=d["company"], doc_type=d["doc_type"],
                    fiscal_year=d["fiscal_year"], filed=d["filed"], section=s["title"],
                    source=d["source"], flags=flag_injection(piece),
                ))
    return chunks


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class LSAEmbedder:
    def __init__(self, dims: int = 64, seed: int = 7):
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.dims, self.seed = dims, seed

    def fit(self, texts: list[str]) -> None:
        X = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dims, X.shape[1] - 1, X.shape[0] - 1), random_state=self.seed)
        self.svd.fit(X)

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.svd.transform(self.tfidf.transform(texts))
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


class VectorStore:
    """In-memory vector store with metadata filtering (stands in for Chroma)."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.embedder = embedder or LSAEmbedder()
        names = {c.company for c in chunks} | {c.ticker for c in chunks}
        # Entity masking: company identity is handled by metadata filters, so names and
        # tickers are removed before embedding and similarity reflects the topic only.
        self._mask = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b")
        texts = [self._masked(c.text) for c in chunks]
        self.embedder.fit(texts)
        self.vectors = self.embedder.encode(texts)
        self.by_id = {c.chunk_id: c for c in chunks}

    def _masked(self, text: str) -> str:
        return self._mask.sub("the company", text)

    @classmethod
    def from_corpus(cls, path: Path | None = None) -> "VectorStore":
        docs = json.loads(((path or DATA_DIR / "filings" / "corpus.json")).read_text())
        return cls(chunk_corpus(docs))

    def latest_year(self, ticker: str) -> int | None:
        years = [c.fiscal_year for c in self.chunks if c.ticker == ticker and c.doc_type == "10-K"]
        return max(years) if years else None

    def search(self, query: str, tickers: list[str] | None = None, latest_only: bool = True,
               include_macro: bool = True, k: int = 8, keep: int = 4, use_filters: bool = True) -> list[dict]:
        idx = list(range(len(self.chunks)))
        if use_filters and tickers is not None:
            allowed = set(tickers) | ({"MACRO"} if include_macro else set())
            idx = [i for i in idx if self.chunks[i].ticker in allowed]
            if latest_only:
                latest = {t: self.latest_year(t) for t in tickers}
                idx = [i for i in idx if self.chunks[i].ticker == "MACRO"
                       or self.chunks[i].fiscal_year == latest.get(self.chunks[i].ticker)]
        if not idx:
            return []
        q = self.embedder.encode([self._masked(query)])[0]
        sims = self.vectors[idx] @ q
        top = [idx[j] for j in np.argsort(-sims)[:k]]
        scored = [(self._rerank(query, self.chunks[i], float(self.vectors[i] @ q)), i) for i in top]
        scored.sort(key=lambda x: -x[0])
        return [{**self.chunks[i].meta(), "text": self.chunks[i].text, "score": round(s, 4)}
                for s, i in scored[:keep]]

    @staticmethod
    def _rerank(query: str, c: Chunk, sim: float) -> float:
        """Light reranker: semantic similarity plus a bonus when the query names the company
        or ticker and when the section title matches query terms. Flagged chunks are demoted."""
        ql = query.lower()
        bonus = 0.0
        if c.company.lower() in ql or re.search(rf"\b{c.ticker.lower()}\b", ql):
            bonus += 0.15
        title_terms = set(re.findall(r"[a-z]+", c.section.lower())) - {"item", "risk", "factors", "a"}
        bonus += 0.05 * len(title_terms & set(re.findall(r"[a-z]+", ql)))
        if c.flags:
            bonus -= 0.5
        return sim + bonus
