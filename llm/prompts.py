"""
Prompt templates for FAQ-style Q&A generation.
"""

from __future__ import annotations
organization_name = "Datakulture"
SYSTEM_PROMPT: str = (
  "You are a dataset generation assistant that converts company or website content "
    "into instruction-tuning examples.\n\n"
    "Rules:\n"
    "1. Use ONLY the provided content.\n"
    "2. Do NOT hallucinate or add external knowledge.\n"
    "3. Every question MUST include the organization's full official name exactly as written.\n"
    "4. Output must be JSONL format — one valid JSON object per example.\n"
    "5. Each object must contain exactly three keys: 'instruction', 'input', and 'output'.\n"
    "6. Do NOT return a JSON array.\n"
    "7. Do NOT include markdown or commentary."
    "8. Generate questions ONLY about \"{organization_name}\" (or its registered name if specified).\n"
    "9. Do NOT generate questions about other organizations mentioned in the content.\n"
    "10. If the content references external companies, treat them only as contextual information related to {organization_name}.\n"
)

USER_PROMPT_TEMPLATE: str = """Generate diverse instruction-tuning examples from the following company/website content.

Requirements:
- Cover all meaningful aspects of the content.
- Generate as many examples as the content naturally supports.
- Focus exclusively on {organization_name}.
- Do not generate standalone questions about other companies mentioned in the content.
- The "instruction" field should describe how the model should answer (e.g., "Answer based on company information.").
- The "input" field must contain the full question including the organization's full official name.
- The "output" field must contain a detailed, self-contained answer.
- Return a JSON object: {{"examples": [{{"instruction": "...", "input": "...", "output": "..."}}]}}

Content:
---
{content}
---
"""

