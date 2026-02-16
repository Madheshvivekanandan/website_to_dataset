"""
Pipeline configuration with all tunables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class PipelineConfig:
    """Central configuration for the website-to-dataset pipeline."""

    # ── Crawling ──────────────────────────────────────────────
    max_depth: int = 2
    max_pages: int = 50
    concurrency_limit: int = 5
    respect_robots: bool = False
    use_playwright: bool = False
    request_timeout: int = 30  # seconds
    excluded_path_keywords: list[str] = field(
        default_factory=lambda: ["/blogs", "/blog", "/talks","/works","/design","/pre-upgrade-checklist"]
    )
    # ── Content filtering ─────────────────────────────────────
    min_page_length: int = 300   # chars – pages shorter than this are dropped
    min_chunk_length: int = 200  # chars – chunks shorter than this are dropped

    # ── Chunking ──────────────────────────────────────────────
    chunk_size: int = 1500       # chars (~1000 tokens)
    chunk_overlap: int = 150     # chars

    # ── LLM ───────────────────────────────────────────────────
    model_name: str = "gpt-4o-mini"
    temperature: float = 0.3
    max_retries: int = 2
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL")
    )

    # ── Dataset output ────────────────────────────────────────
    max_qa_pairs: int = 500
    output_format: str = "instruction"  # "instruction" or "chat"
    output_dir: Path = field(default_factory=lambda: Path("output"))

    # ── Logging ───────────────────────────────────────────────
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.output_format not in ("instruction", "chat"):
            raise ValueError(
                f"output_format must be 'instruction' or 'chat', got '{self.output_format}'"
            )
