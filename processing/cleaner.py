"""
Content cleaning and filtering.
"""

from __future__ import annotations

import logging
import re

from config import PipelineConfig
from models.schemas import PageContent

logger = logging.getLogger("website_to_dataset")


def clean_text(text: str) -> str:
    """Normalize whitespace and remove residual HTML artifacts.

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text string.
    """
    # Collapse multiple whitespace / newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return text.strip()


def filter_pages(
    pages: list[PageContent],
    config: PipelineConfig,
) -> list[PageContent]:
    """Filter out pages that are too short or empty.

    Args:
        pages: List of extracted pages.
        config: Pipeline configuration (uses ``min_page_length``).

    Returns:
        Filtered list of pages with cleaned text.
    """
    cleaned: list[PageContent] = []
    dropped = 0

    for page in pages:
        text = clean_text(page.text)
        if len(text) < config.min_page_length:
            dropped += 1
            logger.debug(
                "Dropped page (too short: %d chars): %s", len(text), page.url
            )
            continue

        cleaned.append(
            PageContent(url=page.url, title=page.title, text=text)
        )

    logger.info(
        "Content filter: kept %d pages, dropped %d (< %d chars)",
        len(cleaned),
        dropped,
        config.min_page_length,
    )
    return cleaned
