"""Lightweight local TF-IDF RAG retriever over telecom retention playbooks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from opentelemetry import trace
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agent.schemas import PolicySnippet

# Bilingual bridge terms so Arabic queries match English playbook sections deterministically.
_AR_TO_EN_TERMS: dict[str, str] = {
    "فايبر": "fiber high bill discount",
    "الياف": "fiber high bill discount",
    "ألياف": "fiber high bill discount",
    "فاتورة": "monthly bill charges discount",
    "غالي": "high bill discount pricing",
    "عقد": "month-to-month annual contract upgrade",
    "شهري": "month-to-month annual contract upgrade",
    "دعم": "support calls tech priority escalation",
    "شكوى": "support calls escalation priority",
    "مكالمات": "support calls escalation",
    "جديد": "new subscriber onboarding low tenure",
    "سفر": "roaming bundle travel",
    "تجوال": "roaming bundle travel",
    "دفع": "electronic check autopay payment",
    "احتفاظ": "retention offer vip loyalty",
    "إلغاء": "churn retention offer loyalty",
    "الغاء": "churn retention offer loyalty",
    "عميل": "customer vip retention",
    "عربي": "arabic bilingual vip customer care",
    "مهم": "vip high value customer care",
}


@dataclass(frozen=True)
class _PlaybookChunk:
    source: str
    title: str
    content: str


def _parse_markdown_sections(path: Path) -> list[_PlaybookChunk]:
    """Split a Markdown playbook into one chunk per '##' section."""
    chunks: list[_PlaybookChunk] = []
    text = path.read_text(encoding="utf-8")
    current_title = path.stem.replace("_", " ").title()
    buffer: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            body = "\n".join(buffer).strip()
            if body:
                chunks.append(_PlaybookChunk(source=path.name, title=current_title, content=body))
            current_title = line[3:].strip()
            buffer = []
        elif not line.startswith("# "):
            buffer.append(line)

    body = "\n".join(buffer).strip()
    if body:
        chunks.append(_PlaybookChunk(source=path.name, title=current_title, content=body))
    return chunks


def _expand_bilingual_query(query: str) -> str:
    """Append English equivalents when Arabic telecom terms appear in the query."""
    extras = [en for ar, en in _AR_TO_EN_TERMS.items() if ar in query]
    if not extras:
        return query
    return f"{query} {' '.join(extras)}"


class PlaybookRetriever:
    """In-memory TF-IDF retriever requiring zero external vector database overhead."""

    def __init__(self, playbooks_dir: Path) -> None:
        self.playbooks_dir = playbooks_dir
        self._chunks: list[_PlaybookChunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._load()

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def _load(self) -> None:
        if not self.playbooks_dir.exists():
            return
        for md_file in sorted(self.playbooks_dir.glob("*.md")):
            self._chunks.extend(_parse_markdown_sections(md_file))

        if not self._chunks:
            return
        corpus = [f"{c.title} {c.content}" for c in self._chunks]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._matrix = self._vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 2) -> list[PolicySnippet]:
        """Return top-k relevant retention playbook snippets with similarity scores."""
        tracer = trace.get_tracer("telecom-retention-agent")
        with tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attribute("rag.query_chars", len(query))
            span.set_attribute("rag.corpus_size", len(self._chunks))

            if not self._chunks or self._vectorizer is None or self._matrix is None:
                span.set_attribute("rag.docs_returned", 0)
                return []

            expanded = _expand_bilingual_query(query)
            query_vec = self._vectorizer.transform([expanded])
            scores = cosine_similarity(query_vec, self._matrix).flatten()
            ranked_indices = scores.argsort()[::-1][:top_k]

            results: list[PolicySnippet] = []
            for idx in ranked_indices:
                chunk = self._chunks[int(idx)]
                score = round(float(scores[int(idx)]), 4)
                results.append(
                    PolicySnippet(
                        source=chunk.source,
                        title=chunk.title,
                        content=chunk.content,
                        score=max(0.0, min(1.0, score)),
                    )
                )

            span.set_attribute("rag.docs_returned", len(results))
            if results:
                span.set_attribute("rag.top_score", results[0].score)
            return results
