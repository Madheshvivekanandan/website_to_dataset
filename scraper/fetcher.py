"""
Async page fetcher using aiohttp with optional Playwright fallback.
"""

from __future__ import annotations

import logging
from typing import Optional

import aiohttp

logger = logging.getLogger("website_to_dataset")


async def fetch_page(
    url: str,
    session: aiohttp.ClientSession,
    timeout: int = 30,
) -> Optional[str]:
    """Fetch a page's HTML via aiohttp.

    Args:
        url: The URL to fetch.
        session: An active ``aiohttp.ClientSession``.
        timeout: Request timeout in seconds.

    Returns:
        HTML string, or ``None`` on failure.
    """
    try:
        async with session.get(
            url,
            timeout=aiohttp.ClientTimeout(total=timeout),
            headers={"User-Agent": "WebsiteToDataset/1.0"},
            ssl=False,
        ) as response:
            if response.status != 200:
                logger.warning("HTTP %d for %s", response.status, url)
                return None

            content_type = response.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                logger.debug("Skipping non-HTML content at %s", url)
                return None

            return await response.text()
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None


async def fetch_page_playwright(url: str, timeout: int = 30) -> Optional[str]:
    """Fetch a page using Playwright (headless Chromium) for JS-rendered content.

    Args:
        url: The URL to fetch.
        timeout: Navigation timeout in seconds.

    Returns:
        Rendered HTML string, or ``None`` on failure.
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        logger.error(
            "Playwright is not installed. "
            "Run: pip install playwright && playwright install chromium"
        )
        return None

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, timeout=timeout * 1000, wait_until="networkidle")
            html = await page.content()
            await browser.close()
            return html
    except Exception as exc:
        logger.warning("Playwright failed for %s: %s", url, exc)
        return None
