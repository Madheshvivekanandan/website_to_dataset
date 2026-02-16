"""
URL normalization, same-domain checks, and optional robots.txt parsing.
"""

from __future__ import annotations

import logging
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

logger = logging.getLogger("website_to_dataset")


def normalize_url(url: str) -> str:
    """Normalize a URL by stripping fragments, trailing slashes,
    and lowercasing the scheme + netloc.

    Args:
        url: Raw URL string.

    Returns:
        Normalized URL.
    """
    parsed = urlparse(url)
    # Lowercase scheme & netloc, strip fragment
    normalized = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        fragment="",
        path=parsed.path.rstrip("/") or "/",
    )
    return urlunparse(normalized)


def is_same_domain(url: str, base_url: str) -> bool:
    """Check whether *url* belongs to the same domain as *base_url*.

    Args:
        url: The URL to test.
        base_url: The root domain URL.

    Returns:
        True if both share the same netloc.
    """
    return urlparse(url).netloc.lower() == urlparse(base_url).netloc.lower()


def resolve_url(href: str, base_url: str) -> str:
    """Resolve a potentially relative *href* against *base_url*.

    Args:
        href: Possibly relative href from an <a> tag.
        base_url: The page URL the href was found on.

    Returns:
        Absolute, normalized URL.
    """
    absolute = urljoin(base_url, href)
    return normalize_url(absolute)


def is_crawlable_url(url: str) -> bool:
    """Quick heuristic: skip non-HTML resources like images, PDFs, etc.

    Args:
        url: URL to test.

    Returns:
        True if the URL looks like it points to an HTML page.
    """
    skip_extensions = {
        ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
        ".mp3", ".mp4", ".avi", ".mov", ".zip", ".tar", ".gz",
        ".css", ".js", ".ico", ".woff", ".woff2", ".ttf", ".eot",
        ".xml", ".json", ".rss", ".atom",
    }
    path = urlparse(url).path.lower()
    return not any(path.endswith(ext) for ext in skip_extensions)



def is_excluded_path(url: str, excluded_keywords: list[str]) -> bool:
    """Check whether the URL path contains any excluded keyword.

    Args:
        url: The URL to test.
        excluded_keywords: List of path segments to exclude (e.g. ``["/blog", "/talks"]``).

    Returns:
        True if the URL path matches any excluded keyword (case-insensitive).
    """
    path = urlparse(url).path.lower()
    return any(keyword.lower() in path for keyword in excluded_keywords)


def build_robots_checker(base_url: str) -> RobotFileParser | None:
    """Build a ``RobotFileParser`` for the given site.

    Args:
        base_url: Root URL of the website.

    Returns:
        A ``RobotFileParser`` instance, or ``None`` if the file
        cannot be fetched.
    """
    parsed = urlparse(base_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
        logger.info("Loaded robots.txt from %s", robots_url)
        return rp
    except Exception:
        logger.warning("Could not fetch robots.txt from %s – ignoring", robots_url)
        return None


def is_allowed_by_robots(url: str, robots: RobotFileParser | None) -> bool:
    """Check whether *url* is allowed by the site's robots.txt.

    Args:
        url: The URL to check.
        robots: A ``RobotFileParser``, or ``None`` (always returns True).

    Returns:
        True if the URL may be fetched.
    """
    if robots is None:
        return True
    return robots.can_fetch("*", url)
