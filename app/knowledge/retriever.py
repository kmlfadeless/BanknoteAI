"""Hybrid local retrieval over our reference knowledge (agentic RAG: the agent calls it as a tool).

Documents: the knowledge records (app/knowledge/data/issuers.json), the motif notes (motifs.json), the theme
vocabulary (themes.json) and the 285 countries (countries.json). All of it
is our own data, so results may go to the model. Nothing here sends a request.

Channels, merged by reciprocal rank fusion (RRF):
1. exact: a keyword / alias phrase appears in the query ("banco nacional", "гривня", "Notgeld");
2. fuzzy: misspelt or transliterated words ("grivna", "hrivnia", "karbovanez"), also Cyrillic transliterated;
3. BM25 over title, text and aliases;
4. vectors: by default TF-IDF over character 3-5-grams (language-independent, no model download); optionally
   multilingual-e5-small sentence embeddings when KNOWLEDGE_EMBEDDINGS=e5 and the model is installed locally
   (never downloaded at run time: HF_HUB_OFFLINE is respected). Falls back to character n-grams otherwise.
Year filters are soft: a record outside the asked years is moved down, not dropped.
"""

from __future__ import annotations

import logging
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

from app.domain.years import span
from app.knowledge.validate import load_countries, load_knowledge, load_motifs, load_themes

log = logging.getLogger(__name__)
RRF_K = 60
FUZZY_MIN = 0.84

_CYRILLIC = dict(zip(
    "абвгґдеєжзиіїйклмнопрстуфхцчшщъыьэюяё",
    ["a", "b", "v", "h", "g", "d", "e", "ie", "zh", "z", "y", "i", "i", "i", "k", "l", "m", "n", "o", "p", "r", "s",
     "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "iu", "ia", "e"], strict=True))


def normalize(text: str) -> str:
    """Lower case, accents removed (é -> e), scripts kept, one space between words."""
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(re.findall(r"\w+", text))


def transliterate(text: str) -> str:
    return "".join(_CYRILLIC.get(ch, ch) for ch in text)


def tokens(text: str) -> list[str]:
    return normalize(text).split()


@dataclass
class Document:
    id: str
    kind: str  # issuer | currency | series | note | disambiguation | country | theme | motif
    title: str
    text: str
    aliases: list[str]
    places: list[str]
    year_from: int | None
    year_to: int | None
    sources: list[dict] = field(default_factory=list)

    def body(self) -> str:
        return " ".join([self.title, self.text, *self.aliases])


@dataclass
class Hit:
    id: str
    kind: str
    title: str
    text: str
    places: list[str]
    year_from: int | None
    year_to: int | None
    sources: list[dict]
    score: float
    channels: list[str]

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "text": self.text, "places": self.places,
                "years": [self.year_from, self.year_to], "sources": self.sources, "matched_by": self.channels}


def documents() -> list[Document]:
    docs = [Document(id=r.id, kind=r.kind, title=r.title, text=r.text, aliases=[normalize(a) for a in r.aliases],
                     places=r.places, year_from=r.year_from, year_to=r.year_to,
                     sources=[s.model_dump() for s in r.sources])
            for r in [*load_knowledge().records, *load_motifs().records]]
    for t in load_themes().themes:  # our vocabulary: what a theme word means (no claims about items)
        related = ", ".join(f"{r.term} ({r.relation})" for r in t.related)
        docs.append(Document(id=f"theme:{t.id}", kind="theme", title=f"Theme: {t.name}",
                             text=f"{t.name} ({t.kind}). Same theme: {', '.join(t.terms)}. Related, not the same: "
                                  f"{related or '-'}. Not to be confused with: {', '.join(t.distinct_from) or '-'}.",
                             aliases=[normalize(a) for a in t.terms], places=[], year_from=None, year_to=None))
    for c in load_countries().countries:
        start = c.periods[0][0] if c.periods else None
        end = c.periods[-1][1] if c.periods else None
        years = f"{start or '?'}-{end or 'today'}"
        docs.append(Document(id=f"country:{c.code}", kind="country", title=c.name,
                             text=f"{c.name}: {c.status} issuer, {years}. Regions: {', '.join(c.regions) or '-'}.",
                             aliases=[normalize(a) for a in c.aliases], places=[c.code], year_from=start,
                             year_to=end))
    return docs


class _Bm25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75) -> None:
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(len(d) for d in docs) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for doc, tf in zip(self.docs, self.tf, strict=True):
            score = 0.0
            for term in query:
                if term in tf:
                    f = tf[term]
                    score += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avg))
            out.append(score)
        return out


class _CharVectors:
    """TF-IDF over character 3-5-grams: works across languages and scripts without a model."""

    name = "char-ngrams"

    def __init__(self, texts: list[str]) -> None:
        grams = [self._grams(t) for t in texts]
        df = Counter(g for doc in grams for g in set(doc))
        n = len(texts)
        self.idf = {g: math.log((1 + n) / (1 + f)) + 1 for g, f in df.items()}
        self.vectors = [self._vector(doc) for doc in grams]

    @staticmethod
    def _grams(text: str) -> Counter:
        text = f" {normalize(text)} "
        return Counter(text[i:i + n] for n in (3, 4, 5) for i in range(max(0, len(text) - n + 1)))

    def _vector(self, grams: Counter) -> dict[str, float]:
        vector = {g: c * self.idf.get(g, 0.0) for g, c in grams.items() if g in self.idf}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {g: v / norm for g, v in vector.items()}

    def scores(self, query: str) -> list[float]:
        q = self._vector(self._grams(query))
        return [sum(w * doc.get(g, 0.0) for g, w in q.items()) for doc in self.vectors]


class _E5Vectors:  # pragma: no cover - needs the optional model installed locally
    name = "multilingual-e5-small"

    def __init__(self, texts: list[str]) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
        self.vectors = self.model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True)

    def scores(self, query: str) -> list[float]:
        q = self.model.encode([f"query: {query}"], normalize_embeddings=True)[0]
        return [float(sum(a * b for a, b in zip(q, v, strict=True))) for v in self.vectors]


def _vectors(texts: list[str]):
    if os.environ.get("KNOWLEDGE_EMBEDDINGS", "").lower() == "e5":
        try:
            return _E5Vectors(texts)
        except Exception as error:  # not installed or not downloaded: the local fallback
            log.warning("knowledge: e5 embeddings unavailable (%s); using character n-grams", type(error).__name__)
    return _CharVectors(texts)


class Retriever:
    def __init__(self, docs: list[Document] | None = None) -> None:
        self.docs = docs if docs is not None else documents()
        self._tokens = [tokens(d.body()) + tokens(transliterate(normalize(d.body()))) for d in self.docs]
        self._bm25 = _Bm25(self._tokens)
        self._vectors = _vectors([d.body() for d in self.docs])
        self._vocabulary = sorted({t for doc in self._tokens for t in doc if len(t) >= 4})
        self.backend = self._vectors.name

    def search(self, query: str, year_from: int | None = None, year_to: int | None = None, limit: int = 5,
               kinds: tuple[str, ...] | None = None) -> list[Hit]:
        text = normalize(query)
        if not text:
            return []
        latin = transliterate(text)
        rankings = {
            "exact": self._exact(text, latin),
            "fuzzy": self._fuzzy(text, latin),
            "bm25": self._ranked(self._bm25.scores(tokens(text) + (latin.split() if latin != text else []))),
            "vector": self._ranked(self._vectors.scores(query), minimum=0.12),
        }
        fused: dict[int, float] = {}
        channels: dict[int, list[str]] = {}
        for name, ranked in rankings.items():
            for rank, index in enumerate(ranked):
                fused[index] = fused.get(index, 0.0) + 1.0 / (RRF_K + rank + 1)
                channels.setdefault(index, []).append(name)
        hits = []
        for index, score in fused.items():
            doc = self.docs[index]
            if kinds and doc.kind not in kinds:
                continue
            if (year_from or year_to) and not _overlaps(doc, year_from, year_to):
                score *= 0.5  # soft: outside the asked years, moved down
            if channels[index] == ["vector"]:
                score *= 0.6  # n-gram similarity alone is weak evidence
            hits.append(Hit(id=doc.id, kind=doc.kind, title=doc.title, text=doc.text, places=doc.places,
                            year_from=doc.year_from, year_to=doc.year_to, sources=doc.sources,
                            score=round(score, 5), channels=channels[index]))
        hits.sort(key=lambda h: (-h.score, h.kind == "country"))
        return hits[:limit]

    def _exact(self, text: str, latin: str) -> list[int]:
        found = []
        for index, doc in enumerate(self.docs):
            best = max((len(a) for a in doc.aliases
                        if a and (re.search(rf"(?<!\w){re.escape(a)}(?!\w)", text)
                                  or re.search(rf"(?<!\w){re.escape(a)}(?!\w)", latin))), default=0)
            if best:
                found.append((best, index))
        return [index for _, index in sorted(found, key=lambda f: (-f[0], f[1]))]

    def _fuzzy(self, text: str, latin: str) -> list[int]:
        words = {w for w in (text.split() + latin.split()) if len(w) >= 4}
        close = set()
        for word in words:
            for term in self._vocabulary:
                if term[0] == word[0] and abs(len(term) - len(word)) <= 3 and term != word \
                        and SequenceMatcher(None, word, term).ratio() >= FUZZY_MIN:
                    close.add(term)
        if not close:
            return []
        # A close word among a document's own names counts double: "karbovanez" is about the karbovanets record
        # more than about a text that mentions it.
        counts = [(sum(1 for t in set(doc) if t in close)
                   + sum(1 for t in {w for a in self.docs[index].aliases for w in a.split()} if t in close), index)
                  for index, doc in enumerate(self._tokens)]
        return [index for count, index in sorted(counts, key=lambda c: (-c[0], c[1])) if count]

    @staticmethod
    def _ranked(scores: list[float], minimum: float = 1e-9) -> list[int]:
        return [i for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > minimum][:20]


def _overlaps(doc: Document, year_from: int | None, year_to: int | None) -> bool:
    period = span(year_from, year_to)
    start, end = doc.year_from or -9999, doc.year_to or 9999
    return period is None or (start <= period[1] and end >= period[0])


@lru_cache(maxsize=1)
def default() -> Retriever:
    return Retriever()


def search_knowledge(query: str, year_from: int | None = None, year_to: int | None = None, limit: int = 4) -> list[dict]:
    """The agent's retrieval tool: our own reference texts with their sources (safe to show and to send to the model)."""
    return [h.to_dict() for h in default().search(query, year_from, year_to, limit)]
