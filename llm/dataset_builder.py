"""
Dataset builder: orchestrates per-page chunk → LLM → validated Q&A pipeline.
"""

from __future__ import annotations

import asyncio
import logging

from tqdm import tqdm

from config import PipelineConfig
from llm.client import LLMClient
from models.schemas import PageContent, QAPair
from processing.chunker import chunk_text

logger = logging.getLogger("website_to_dataset")


async def build_dataset(
    pages: list[PageContent],
    config: PipelineConfig,
) -> list[QAPair]:
    """Generate Q&A pairs from all pages, respecting ``max_qa_pairs`` cap.

    Strategy: chunk each page individually → send chunks to LLM →
    merge all validated Q&A pairs.

    Args:
        pages: Cleaned and deduplicated pages.
        config: Pipeline configuration.

    Returns:
        List of validated ``QAPair`` objects (up to ``max_qa_pairs``).
    """
    client = LLMClient(config)
    semaphore = asyncio.Semaphore(config.concurrency_limit)
    all_pairs: list[QAPair] = []

    # Build flat list of (page_url, chunk) for progress tracking
    page_chunks: list[tuple[str, str]] = []
    for page in pages:
        chunks = chunk_text(page.text, config)
        for chunk in chunks:
            page_chunks.append((page.url, chunk))

    logger.info(
        "Processing %d chunks from %d pages (max Q&A: %d)",
        len(page_chunks),
        len(pages),
        config.max_qa_pairs,
    )

    progress = tqdm(total=len(page_chunks), desc="Generating Q&A", unit="chunk")

    async def _process_chunk(url: str, chunk: str) -> list[QAPair]:
        async with semaphore:
            pairs = await client.generate_qa_pairs(chunk)
            return pairs

    # Process chunks, stopping early if we hit max_qa_pairs
    for url, chunk in page_chunks:
        if len(all_pairs) >= config.max_qa_pairs:
            logger.info("Reached max_qa_pairs cap (%d) – stopping", config.max_qa_pairs)
            break

        pairs = await _process_chunk(url, chunk)
        # Only keep as many as we need
        remaining = config.max_qa_pairs - len(all_pairs)
        all_pairs.extend(pairs[:remaining])
        progress.update(1)

    progress.close()

    try:
        await client.close()
    except Exception:
        pass

    logger.info("Generated %d total Q&A pairs", len(all_pairs))
    return all_pairs
