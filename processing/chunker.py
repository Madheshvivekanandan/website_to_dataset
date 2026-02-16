"""
Content chunking using LangChain's RecursiveCharacterTextSplitter.
"""

from __future__ import annotations

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import PipelineConfig

logger = logging.getLogger("website_to_dataset")


def chunk_text(
    text: str,
    config: PipelineConfig,
) -> list[str]:
    """Split text into overlapping chunks suitable for LLM processing.

    Args:
        text: The full cleaned text of a page.
        config: Pipeline configuration (uses ``chunk_size``, ``chunk_overlap``,
                ``min_chunk_length``).

    Returns:
        List of text chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_text(text)

    # Filter out very short chunks
    filtered = [c for c in chunks if len(c) >= config.min_chunk_length]

    logger.debug(
        "Chunked text (%d chars) → %d chunks (%d after min-length filter)",
        len(text),
        len(chunks),
        len(filtered),
    )
    return filtered
