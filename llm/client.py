"""
Async OpenAI client wrapper with exponential backoff retry logic.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional

from openai import AsyncOpenAI
from pydantic import ValidationError

from config import PipelineConfig
from llm.prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from models.schemas import QAPair

logger = logging.getLogger("website_to_dataset")


class LLMClient:
    """Thin wrapper around the async OpenAI client with retry + validation."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        kwargs: dict = {"api_key": config.openai_api_key}
        if config.openai_base_url:
            kwargs["base_url"] = config.openai_base_url
        self._client = AsyncOpenAI(**kwargs)

    async def generate_qa_pairs(self, chunk: str) -> list[QAPair]:
        """Send a text chunk to the LLM and return validated Q&A pairs.

        Uses exponential backoff with up to ``config.max_retries`` retries.
        Returns an empty list if all attempts fail.

        Args:
            chunk: The text chunk to convert into Q&A pairs.

        Returns:
            List of validated ``QAPair`` objects.
        """
        user_prompt = USER_PROMPT_TEMPLATE.format(content=chunk)

        for attempt in range(1, self.config.max_retries + 2):  # +1 for initial try
            try:
                response = await self._client.chat.completions.create(
                    model=self.config.model_name,
                    temperature=self.config.temperature,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                )

                raw = response.choices[0].message.content or ""
                pairs = self._parse_response(raw)
                if pairs:
                    return pairs

                logger.warning(
                    "Attempt %d: LLM returned no valid pairs – retrying", attempt
                )

            except Exception as exc:
                logger.warning(
                    "Attempt %d: LLM call failed (%s) – retrying", attempt, exc
                )

            # Exponential backoff: 1s, 2s, 4s, ...
            if attempt <= self.config.max_retries:
                wait = 2 ** (attempt - 1)
                await asyncio.sleep(wait)

        logger.warning("All %d attempts failed for chunk – skipping", self.config.max_retries + 1)
        return []

    @staticmethod
    def _parse_response(raw: str) -> Optional[list[QAPair]]:
        """Parse and validate the LLM JSON response.

        Handles both a raw JSON array and a JSON object with a key
        containing an array (e.g., ``{"pairs": [...]}``, ``{"qa_pairs": [...]}``,
        or ``{"questions": [...]}``, etc.).

        Args:
            raw: Raw JSON string from the LLM.

        Returns:
            List of valid ``QAPair`` objects, or ``None`` if parsing fails.
        """
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.debug("Invalid JSON from LLM: %.200s", raw)
            return None

        # If it's already a list, use directly
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            # Find the first list value in the dict
            items = None
            for value in data.values():
                if isinstance(value, list):
                    items = value
                    break
            if items is None:
                logger.debug("No list found in LLM JSON object")
                return None
        else:
            return None

        # Validate each item
        pairs: list[QAPair] = []
        for item in items:
            try:
                pairs.append(QAPair(**item))
            except (ValidationError, TypeError) as exc:
                logger.debug("Skipping invalid Q&A item: %s", exc)
                continue

        return pairs if pairs else None

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()
