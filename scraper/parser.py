"""
HTML parsing: content extraction (trafilatura) and link extraction (BeautifulSoup).
"""

from __future__ import annotations

import logging
from typing import Optional

import trafilatura
from bs4 import BeautifulSoup

from scraper.url_utils import is_crawlable_url, is_same_domain, resolve_url

logger = logging.getLogger("website_to_dataset")


def extract_text(html: str, url: str) -> Optional[str]:
    """Extract clean main-content text from raw HTML using trafilatura.

    Args:
        html: Raw HTML string.
        url: The source URL (used for trafilatura metadata).

    Returns:
        Cleaned text, or ``None`` if extraction fails.
    """
    try:
        text = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_recall=True,
        )
        return text
    except Exception as exc:
        logger.warning("trafilatura extraction failed for %s: %s", url, exc)
        return None


def extract_title(html: str) -> str:
    """Extract the page <title> from raw HTML.

    Args:
        html: Raw HTML string.

    Returns:
        Title text, or empty string.
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
        tag = soup.find("title")
        return tag.get_text(strip=True) if tag else ""
    except Exception:
        return ""


def extract_links(html: str, page_url: str, base_url: str) -> list[str]:
    """Extract all internal, crawlable links from HTML.

    Args:
        html: Raw HTML string.
        page_url: The URL this HTML was fetched from.
        base_url: The root URL of the crawl (for domain filtering).

    Returns:
        Deduplicated list of normalized internal URLs.
    """
    soup = BeautifulSoup(html, "html.parser")
    links: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href: str = anchor["href"]

        # Skip mailto, tel, javascript links
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue

        resolved = resolve_url(href, page_url)

        if is_same_domain(resolved, base_url) and is_crawlable_url(resolved):
            links.add(resolved)

    return list(links)
