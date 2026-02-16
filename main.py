#!/usr/bin/env python3
"""
Website-to-Dataset Pipeline
============================
Crawl a website, extract content, and generate FAQ-style Q&A training data
for Unsloth / QLoRA fine-tuning.

Usage:
    pip install -r requirements.txt
    cp .env.example .env  # add your OPENAI_API_KEY
    python main.py --url https://company.com

Options:
    --url           Root URL to crawl (required)
    --max-pages     Maximum pages to crawl (default: 50)
    --max-depth     Maximum crawl depth (default: 2)
    --max-qa        Maximum Q&A pairs to generate (default: 500)
    --output-format Output format: "instruction" or "chat" (default: instruction)
    --model         LLM model name (default: gpt-4o-mini)
    --use-playwright Enable Playwright for JS-rendered pages
    --respect-robots Respect robots.txt

Output:
    output/dataset.jsonl — JSONL file ready for Unsloth supervised fine-tuning.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from config import PipelineConfig
from llm.dataset_builder import build_dataset
from models.schemas import ChatMessage, DatasetEntryChat, DatasetEntryInstruction, QAPair
from processing.cleaner import filter_pages
from processing.deduplicator import deduplicate_pages, deduplicate_qa_pairs
from scraper.crawler import crawl
from utils.file_io import write_jsonl
from utils.logger import setup_logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Website-to-Dataset: Generate FAQ Q&A fine-tuning data from a website.",
    )
    parser.add_argument("--url", required=True, help="Root URL to crawl")
    parser.add_argument("--max-pages", type=int, default=50, help="Max pages to crawl")
    parser.add_argument("--max-depth", type=int, default=2, help="Max crawl depth")
    parser.add_argument("--max-qa", type=int, default=500, help="Max Q&A pairs")
    parser.add_argument(
        "--output-format",
        choices=["instruction", "chat"],
        default="instruction",
        help="Output format",
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model name")
    parser.add_argument(
        "--use-playwright", action="store_true", help="Use Playwright for JS rendering"
    )
    parser.add_argument(
        "--respect-robots", action="store_true", help="Respect robots.txt"
    )
    return parser.parse_args()


def format_qa_pairs(
    pairs: list[QAPair], output_format: str
) -> list[dict]:
    """Convert Q&A pairs into the target output format.

    Args:
        pairs: Validated Q&A pairs.
        output_format: Either "instruction" or "chat".

    Returns:
        List of serialisable dictionaries.
    """
    records: list[dict] = []
    for pair in pairs:
        if output_format == "chat":
            entry = DatasetEntryChat(
                messages=[
                    ChatMessage(role="user", content=pair.input),
                    ChatMessage(role="assistant", content=pair.output),
                ]
            )
        else:
            entry = DatasetEntryInstruction(
                instruction=pair.instruction,
                input=pair.input,
                output=pair.output,
            )
        records.append(entry.model_dump())
    return records


async def run_pipeline(config: PipelineConfig, url: str) -> None:
    """Execute the full pipeline.

    Steps:
        1. Crawl internal pages
        2. Clean and filter content
        3. Deduplicate pages
        4. Generate Q&A pairs via LLM (per-page chunking)
        5. Deduplicate Q&A pairs
        6. Save JSONL dataset
    """
    logger = setup_logger(level=config.log_level)

    logger.info("=" * 60)
    logger.info("Website-to-Dataset Pipeline")
    logger.info("=" * 60)
    logger.info("Target URL : %s", url)
    logger.info("Max pages  : %d", config.max_pages)
    logger.info("Max depth  : %d", config.max_depth)
    logger.info("Max Q&A    : %d", config.max_qa_pairs)
    logger.info("Model      : %s", config.model_name)
    logger.info("Format     : %s", config.output_format)
    logger.info("=" * 60)

    # ── Step 1: Crawl ─────────────────────────────────────────
    logger.info("Step 1/5: Crawling website...")
    pages = await crawl(config, url)
    if not pages:
        logger.error("No pages were crawled. Exiting.")
        return

    # ── Step 2: Clean & filter ────────────────────────────────
    logger.info("Step 2/5: Cleaning and filtering content...")
    pages = filter_pages(pages, config)
    if not pages:
        logger.error("No pages passed content filter. Exiting.")
        return

    # ── Step 3: Deduplicate pages ─────────────────────────────
    logger.info("Step 3/5: Deduplicating pages...")
    pages = deduplicate_pages(pages)

    # ── Step 4: Generate Q&A via LLM ─────────────────────────
    logger.info("Step 4/5: Generating Q&A pairs via LLM...")
    qa_pairs = await build_dataset(pages, config)
    if not qa_pairs:
        logger.error("No Q&A pairs were generated. Exiting.")
        return

    # ── Step 5: Deduplicate Q&A & save ────────────────────────
    logger.info("Step 5/5: Deduplicating and saving dataset...")
    qa_pairs = deduplicate_qa_pairs(qa_pairs)
    records = format_qa_pairs(qa_pairs, config.output_format)
    output_path = config.output_dir / "dataset.jsonl"
    write_jsonl(records, output_path)

    # ── Summary ───────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info("Pages crawled     : %d", len(pages))
    logger.info("Q&A pairs saved   : %d", len(records))
    logger.info("Output format     : %s", config.output_format)
    logger.info("Dataset saved to  : %s", output_path.resolve())
    logger.info("=" * 60)


def main() -> None:
    """CLI entry point."""
    args = parse_args()

    config = PipelineConfig(
        max_depth=args.max_depth,
        max_pages=args.max_pages,
        max_qa_pairs=args.max_qa,
        output_format=args.output_format,
        model_name=args.model,
        use_playwright=args.use_playwright,
        respect_robots=args.respect_robots,
    )

    if not config.openai_api_key:
        print(
            "ERROR: OPENAI_API_KEY is not set. "
            "Create a .env file (see .env.example) or export the variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    asyncio.run(run_pipeline(config, args.url))


if __name__ == "__main__":
    main()
