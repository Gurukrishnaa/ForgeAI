"""Groundability guard: verify requested topics against uploaded document evidence."""

import re
from typing import Any

from src.llm import TextGenerator, generate_validated_json
from src.retrieval import DocumentRetriever, RetrievedChunk
from src.schemas import IngestionResult, RequirementsDocument, TopicGroundability

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "how",
    "what",
    "when",
    "where",
    "who",
    "can",
    "about",
    "into",
    "your",
    "our",
    "policy",
    "policies",
    "questions",
    "information",
}

VALID_GROUNDABILITY_STATUSES = ("supported", "partially_supported", "unsupported")


def _extract_keywords(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def _heuristic_assess_topic(topic: str, hits: list[RetrievedChunk]) -> TopicGroundability:
    """Deterministic fallback groundability check using keyword overlap and retrieval scores."""
    if not hits:
        return TopicGroundability(
            topic=topic,
            status="unsupported",
            evidence_sources=[],
            reason="No matching evidence chunks found in uploaded documents.",
        )

    keywords = _extract_keywords(topic)
    combined_text = " ".join(hit.chunk.text.lower() for hit in hits)
    matched = [kw for kw in keywords if kw in combined_text]
    coverage = len(matched) / len(keywords) if keywords else 0.0
    top_score = max(hit.score for hit in hits)
    citations = list(dict.fromkeys(hit.citation for hit in hits))

    if coverage >= 0.7 and top_score >= 0.18:
        return TopicGroundability(
            topic=topic,
            status="supported",
            evidence_sources=citations[:3],
            reason=f"Matched {len(matched)}/{len(keywords)} topic terms in retrieved evidence.",
        )
    if coverage >= 0.35 and top_score >= 0.1:
        return TopicGroundability(
            topic=topic,
            status="partially_supported",
            evidence_sources=citations[:2],
            reason=f"Only partial keyword coverage ({len(matched)}/{len(keywords)}) found in documents.",
        )
    return TopicGroundability(
        topic=topic,
        status="unsupported",
        evidence_sources=[],
        reason="Uploaded documents do not contain sufficient evidence for this topic.",
    )


def _llm_assess_topic(
    topic: str,
    hits: list[RetrievedChunk],
    generator: TextGenerator,
) -> TopicGroundability:
    """Use an LLM judge constrained to retrieved evidence to classify topic groundability."""
    available_citations = {hit.citation for hit in hits}
    evidence_block = "\n".join(f"- [{hit.citation}] {hit.chunk.text}" for hit in hits)
    prompt = (
        "Assess whether the uploaded document excerpts support the requested topic.\n"
        f"Requested topic: {topic}\n\n"
        f"Retrieved excerpts:\n{evidence_block}\n\n"
        "Classify status as one of: 'supported', 'partially_supported', or 'unsupported'.\n"
        "Only list citations from the retrieved excerpts above in 'evidence_sources'.\n"
        'Return ONLY JSON: {"status": "...", "evidence_sources": ["..."], "reason": "..."}'
    )

    def _validate(payload: dict[str, Any]) -> TopicGroundability:
        status = str(payload.get("status", "")).strip()
        if status not in VALID_GROUNDABILITY_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_GROUNDABILITY_STATUSES}.")
        sources = payload.get("evidence_sources", [])
        if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
            raise ValueError("'evidence_sources' must be a list of strings.")
        valid_sources = [s for s in sources if s in available_citations]
        reason = str(payload.get("reason", "")).strip() or "Assessed against retrieved document chunks."
        return TopicGroundability(
            topic=topic,
            status=status,
            evidence_sources=valid_sources,
            reason=reason,
        )

    return generate_validated_json(
        prompt=prompt,
        validator=_validate,
        generator=generator,
        system_instruction="You are a strict groundability auditor. Never assume facts not in the excerpts.",
    )


def assess_groundability(
    requirements: RequirementsDocument,
    ingestion: IngestionResult,
    retriever: DocumentRetriever,
    generator: TextGenerator | None = None,
) -> RequirementsDocument:
    """Check each must-answer topic against uploaded documents and flag unsupported requests."""
    has_processed_docs = any(item.status == "processed" for item in ingestion.inventory) and retriever.count > 0
    assessments: list[TopicGroundability] = []
    unsupported: list[str] = list(requirements.unsupported_requests)

    for topic in requirements.must_answer_topics:
        if not has_processed_docs:
            assessment = TopicGroundability(
                topic=topic,
                status="unsupported",
                evidence_sources=[],
                reason="No processed document content is available to support this topic.",
            )
        else:
            hits = retriever.query(topic, top_k=4)
            if generator is not None and hits:
                assessment = _llm_assess_topic(topic, hits, generator)
            else:
                assessment = _heuristic_assess_topic(topic, hits)

        assessments.append(assessment)
        if assessment.status == "unsupported" and topic not in unsupported:
            unsupported.append(topic)

    requirements.groundability = assessments
    requirements.unsupported_requests = unsupported
    return requirements
