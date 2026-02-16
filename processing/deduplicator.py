"""
Simple hash-based deduplication for pages and Q&A pairs.
"""

from __future__ import annotations

import hashlib
import logging
import re

from models.schemas import PageContent, QAPair

logger = logging.getLogger("website_to_dataset")


def _sha256(text: str) -> str:
    """Return the SHA-256 hex digest of *text*."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deduplicate_pages(pages: list[PageContent]) -> list[PageContent]:
    """Remove pages whose cleaned text is identical (by SHA-256 hash).

    Args:
        pages: List of extracted pages.

    Returns:
        Deduplicated list with ``content_hash`` populated.
    """
    seen: set[str] = set()
    unique: list[PageContent] = []

    for page in pages:
        h = _sha256(page.text)
        if h in seen:
            logger.debug("Duplicate page dropped: %s", page.url)
            continue
        seen.add(h)
        page.content_hash = h
        unique.append(page)

    dropped = len(pages) - len(unique)
    if dropped:
        logger.info("Page dedup: dropped %d duplicate(s)", dropped)
    return unique


def _normalize_question(text: str) -> str:
    """Lowercase, strip punctuation and whitespace for comparison."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def deduplicate_qa_pairs(pairs: list[QAPair]) -> list[QAPair]:
    """Remove Q&A pairs that have near-identical questions (by normalised text).

    Args:
        pairs: List of QA pairs.

    Returns:
        Deduplicated list.
    """
    seen: set[str] = set()
    unique: list[QAPair] = []

    for pair in pairs:
        key = _normalize_question(pair.input)
        if key in seen:
            continue
        seen.add(key)
        unique.append(pair)

    dropped = len(pairs) - len(unique)
    if dropped:
        logger.info("Q&A dedup: dropped %d duplicate question(s)", dropped)
    return unique
