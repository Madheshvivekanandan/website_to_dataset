"""
Pydantic models for the pipeline data.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Crawl / scrape output ────────────────────────────────────


class PageContent(BaseModel):
    """Represents extracted content from a single web page."""

    url: str
    title: str = ""
    text: str
    content_hash: str = ""  # SHA-256 of cleaned text (set during dedup)


# ── LLM Q&A schemas ──────────────────────────────────────────


class QAPair(BaseModel):
    """A single instruction-tuning example from the LLM."""

    instruction: str = Field(..., min_length=5)
    input: str = Field(..., min_length=10)
    output: str = Field(..., min_length=10)


class LLMResponse(BaseModel):
    """Wrapper for validating the JSON list returned by the LLM."""

    pairs: list[QAPair]


# ── Dataset output schemas ────────────────────────────────────


class DatasetEntryInstruction(BaseModel):
    """Unsloth instruction-format entry."""

    instruction: str
    input: str
    output: str


class ChatMessage(BaseModel):
    """Single message in chat format."""

    role: str  # "user" | "assistant"
    content: str


class DatasetEntryChat(BaseModel):
    """Unsloth chat-format entry."""

    messages: list[ChatMessage]
