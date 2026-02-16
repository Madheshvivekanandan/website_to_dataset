"""
Async BFS crawler with depth limiting, concurrency control, and dedup.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import Optional

import aiohttp

from config import PipelineConfig
from models.schemas import PageContent
from scraper.fetcher import fetch_page, fetch_page_playwright
from scraper.parser import extract_links, extract_text, extract_title
from scraper.url_utils import (
    build_robots_checker,
    is_allowed_by_robots,
    is_excluded_path,
    normalize_url,
)

logger = logging.getLogger("website_to_dataset")


async def crawl(config: PipelineConfig, start_url: str) -> list[PageContent]:
    """Crawl a website starting from *start_url* using async BFS.

    Args:
        config: Pipeline configuration.
        start_url: The root URL to start crawling from.

    Returns:
        List of ``PageContent`` objects with extracted text.
    """
    start_url = normalize_url(start_url)
    visited: set[str] = set()
    pages: list[PageContent] = []
    semaphore = asyncio.Semaphore(config.concurrency_limit)

    # Optional robots.txt
    robots = build_robots_checker(start_url) if config.respect_robots else None

    # Log excluded paths
    if config.excluded_path_keywords:
        logger.info("Excluded paths: %s", config.excluded_path_keywords)

    # BFS queue: (url, depth)
    queue: deque[tuple[str, int]] = deque()
    queue.append((start_url, 0))
    visited.add(start_url)

    async with aiohttp.ClientSession() as session:
        while queue and len(pages) < config.max_pages:
            # Drain current level in batches
            batch: list[tuple[str, int]] = []
            while queue and len(batch) < config.concurrency_limit:
                batch.append(queue.popleft())

            tasks = [
                _process_url(
                    url=url,
                    depth=depth,
                    session=session,
                    config=config,
                    robots=robots,
                    semaphore=semaphore,
                )
                for url, depth in batch
            ]
            results = await asyncio.gather(*tasks)

            for result in results:
                if result is None:
                    continue

                page, discovered_links, depth = result

                if len(pages) >= config.max_pages:
                    break

                pages.append(page)
                logger.info(
                    "Crawled [%d/%d]: %s (%d chars)",
                    len(pages),
                    config.max_pages,
                    page.url,
                    len(page.text),
                )

                # Enqueue discovered links if within depth
                if depth + 1 <= config.max_depth:
                    for link in discovered_links:
                        if link in visited:
                            continue
                        if is_excluded_path(link, config.excluded_path_keywords):
                            logger.debug("Skipping excluded URL: %s", link)
                            continue
                        if len(visited) < config.max_pages * 3:
                            visited.add(link)
                            queue.append((link, depth + 1))

    logger.info("Crawl complete: %d pages collected", len(pages))
    return pages


async def _process_url(
    url: str,
    depth: int,
    session: aiohttp.ClientSession,
    config: PipelineConfig,
    robots: Optional[object],
    semaphore: asyncio.Semaphore,
) -> Optional[tuple[PageContent, list[str], int]]:
    """Fetch and parse a single URL.

    Returns:
        Tuple of (PageContent, discovered_links, depth), or ``None``.
    """
    async with semaphore:
        # Check robots.txt
        if not is_allowed_by_robots(url, robots):
            logger.debug("Blocked by robots.txt: %s", url)
            return None

        # Fetch HTML
        if config.use_playwright:
            html = await fetch_page_playwright(url, timeout=config.request_timeout)
        else:
            html = await fetch_page(url, session, timeout=config.request_timeout)

        if html is None:
            return None

        # Extract content
        text = extract_text(html, url)
        if text is None or len(text.strip()) == 0:
            logger.debug("No text extracted from %s", url)
            return None

        title = extract_title(html)
        links = extract_links(html, url, url)  # base_url = start_url handled upstream

        page = PageContent(url=url, title=title, text=text.strip())
        return page, links, depth
