"""
Structured logging setup for the pipeline.
"""

from __future__ import annotations

import logging
import sys


def setup_logger(name: str = "website_to_dataset", level: str = "INFO") -> logging.Logger:
    """Create and return a configured logger instance.

    Args:
        name: Logger name (usually the package name).
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).

    Returns:
        Configured ``logging.Logger``.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # already configured

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logger.level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger
