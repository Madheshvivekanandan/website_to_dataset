# 🌐 Website-to-Dataset Pipeline

A Python pipeline that **crawls a website**, extracts its content, and uses an LLM (e.g., GPT-4o-mini) to generate **FAQ-style Q&A training data** in JSONL format — ready for [Unsloth](https://github.com/unslothai/unsloth) / QLoRA fine-tuning.

---

## 📑 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
  - [Environment Variables](#environment-variables)
  - [Pipeline Configuration](#pipeline-configuration)
  - [Changing Excluded / Restricted URLs](#changing-excluded--restricted-urls)
- [Usage](#usage)
  - [Basic Run](#basic-run)
  - [CLI Options](#cli-options)
  - [Examples](#examples)
- [Pipeline Steps](#pipeline-steps)
- [Output Format](#output-format)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## ✨ Features

- **Async BFS Crawler** — Efficiently crawls websites with configurable depth, concurrency, and page limits.
- **Path Exclusion** — Skip unwanted URL paths (blogs, talks, etc.) to focus on core content.
- **Robots.txt Support** — Optionally respects `robots.txt` directives.
- **Playwright Support** — Handles JavaScript-rendered (SPA) pages when needed.
- **Content Cleaning & Deduplication** — Filters short/empty pages and deduplicates content via SHA-256 hashing.
- **LLM-Powered Q&A Generation** — Uses OpenAI-compatible models to generate FAQ-style instruction-response pairs.
- **Dual Output Formats** — Supports both `instruction` and `chat` JSONL formats for Unsloth fine-tuning.

---

## 📁 Project Structure

```
website_to_dataset/
├── main.py                  # CLI entry point & pipeline orchestrator
├── config.py                # Central pipeline configuration (dataclass)
├── requirements.txt         # Python dependencies
├── .env.example             # Template for environment variables
├── .env                     # Your local environment variables (not committed)
│
├── scraper/                 # Web crawling module
│   ├── crawler.py           # Async BFS crawler with depth limiting
│   ├── fetcher.py           # HTTP / Playwright page fetching
│   ├── parser.py            # HTML parsing, text & link extraction
│   └── url_utils.py         # URL normalization, domain checks, robots.txt, path exclusion
│
├── processing/              # Content processing module
│   ├── cleaner.py           # Page content filtering (min length, etc.)
│   ├── chunker.py           # Text chunking for LLM context windows
│   └── deduplicator.py      # Page & Q&A pair deduplication
│
├── llm/                     # LLM interaction module
│   ├── client.py            # OpenAI API client wrapper
│   ├── dataset_builder.py   # Orchestrates Q&A generation across pages
│   └── prompts.py           # System & user prompt templates
│
├── models/                  # Data models
│   └── schemas.py           # Pydantic models (PageContent, QAPair, DatasetEntry, etc.)
│
├── utils/                   # Utility modules
│   ├── file_io.py           # JSONL read/write helpers
│   └── logger.py            # Logging setup
│
└── output/                  # Generated output directory
    └── dataset.jsonl        # Final Q&A dataset (auto-generated)
```

---

## 📋 Prerequisites

- **Python 3.10+**
- **OpenAI API Key** (or any OpenAI-compatible API endpoint)
- **Playwright** _(optional)_ — only required if you use the `--use-playwright` flag for JavaScript-rendered pages

---

## 🚀 Installation

1. **Clone the repository:**

   ```bash
   git clone <your-repo-url>
   cd website_to_dataset
   ```

2. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   # venv\Scripts\activate    # Windows
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**

   ```bash
   cp .env.example .env
   ```

   Open `.env` and add your API key:

   ```dotenv
   OPENAI_API_KEY=sk-your-api-key-here

   # Optional: Custom base URL (e.g., for Azure OpenAI or a local LLM server)
   # OPENAI_BASE_URL=https://api.openai.com/v1
   ```

5. **(Optional) Install Playwright browsers** — only if you plan to crawl JavaScript-rendered pages:

   ```bash
   playwright install
   ```

---

## ⚙️ Configuration

### Environment Variables

| Variable          | Required | Description                                                |
| ----------------- | -------- | ---------------------------------------------------------- |
| `OPENAI_API_KEY`  | ✅ Yes   | Your OpenAI (or compatible) API key                        |
| `OPENAI_BASE_URL` | ❌ No    | Custom API base URL (e.g., Azure OpenAI, local LLM server) |

### Pipeline Configuration

All tunables are defined in **`config.py`** via the `PipelineConfig` dataclass. Here's a summary:

| Parameter                | Default       | Description                                     |
| ------------------------ | ------------- | ----------------------------------------------- |
| `max_depth`              | `2`           | Maximum crawl depth from the start URL          |
| `max_pages`              | `50`          | Maximum number of pages to crawl                |
| `concurrency_limit`      | `5`           | Number of concurrent HTTP requests              |
| `respect_robots`         | `False`       | Whether to respect `robots.txt`                 |
| `use_playwright`         | `False`       | Use Playwright for JS-rendered pages            |
| `request_timeout`        | `30`          | HTTP request timeout in seconds                 |
| `excluded_path_keywords` | See below     | URL path segments to exclude from crawling      |
| `min_page_length`        | `300`         | Minimum page text length (chars) to keep        |
| `min_chunk_length`       | `200`         | Minimum chunk text length (chars) to keep       |
| `chunk_size`             | `1500`        | Text chunk size in chars (~1000 tokens)         |
| `chunk_overlap`          | `150`         | Overlap between consecutive text chunks (chars) |
| `model_name`             | `gpt-4o-mini` | LLM model to use for Q&A generation             |
| `temperature`            | `0.3`         | LLM temperature (lower = more deterministic)    |
| `max_retries`            | `2`           | Max LLM call retries on failure                 |
| `max_qa_pairs`           | `500`         | Maximum Q&A pairs to generate                   |
| `output_format`          | `instruction` | Output format: `"instruction"` or `"chat"`      |
| `output_dir`             | `output/`     | Directory for the generated JSONL file          |
| `log_level`              | `INFO`        | Logging level                                   |

---

### 🚫 Changing Excluded / Restricted URLs

The pipeline can **skip certain URL paths** during crawling. This is controlled by the `excluded_path_keywords` field in `config.py`.

#### Where to change it

Open **`config.py`** and find the `excluded_path_keywords` field (around **line 27–29**):

```python
excluded_path_keywords: list[str] = field(
    default_factory=lambda: ["/blogs", "/blog", "/talks", "/works", "/design", "/pre-upgrade-checklist"]
)
```

#### How it works

- Each keyword is matched **case-insensitively** against the URL path.
- If **any** keyword is found anywhere in a URL's path, that URL is **skipped** during crawling.
- For example, with `/blog` in the list, all of these would be excluded:
  - `https://example.com/blog`
  - `https://example.com/blog/my-post`
  - `https://example.com/company/blog/2024`

#### How to modify

**To add a new exclusion**, append it to the list:

```python
excluded_path_keywords: list[str] = field(
    default_factory=lambda: [
        "/blogs", "/blog", "/talks", "/works", "/design",
        "/pre-upgrade-checklist",
        "/careers",       # ← newly added
        "/privacy-policy" # ← newly added
    ]
)
```

**To remove an exclusion**, simply delete it from the list:

```python
excluded_path_keywords: list[str] = field(
    default_factory=lambda: ["/blogs", "/blog"]  # only exclude blog paths
)
```

**To disable all exclusions**, set it to an empty list:

```python
excluded_path_keywords: list[str] = field(default_factory=list)
```

> **Note:** The exclusion logic is implemented in `scraper/url_utils.py` → `is_excluded_path()` and is called during crawling in `scraper/crawler.py`.

---

## 🏃 Usage

### Basic Run

```bash
python main.py --url https://example.com
```

### CLI Options

| Flag               | Type   | Default       | Description                             |
| ------------------ | ------ | ------------- | --------------------------------------- |
| `--url`            | string | _(required)_  | Root URL to crawl                       |
| `--max-pages`      | int    | `50`          | Maximum pages to crawl                  |
| `--max-depth`      | int    | `2`           | Maximum crawl depth                     |
| `--max-qa`         | int    | `500`         | Maximum Q&A pairs to generate           |
| `--output-format`  | string | `instruction` | Output format: `instruction` or `chat`  |
| `--model`          | string | `gpt-4o-mini` | LLM model name                          |
| `--use-playwright` | flag   | `False`       | Enable Playwright for JS-rendered pages |
| `--respect-robots` | flag   | `False`       | Respect `robots.txt` directives         |

### Examples

**Crawl with custom limits:**

```bash
python main.py --url https://company.com --max-pages 100 --max-depth 3 --max-qa 1000
```

**Generate chat-format dataset:**

```bash
python main.py --url https://company.com --output-format chat
```

**Use a different model:**

```bash
python main.py --url https://company.com --model gpt-4o
```

**Crawl a JavaScript-heavy site:**

```bash
python main.py --url https://spa-site.com --use-playwright
```

**Respect robots.txt:**

```bash
python main.py --url https://company.com --respect-robots
```

---

## 🔄 Pipeline Steps

The pipeline executes **5 sequential steps**:

1. **Crawl** — Async BFS crawl starting from the given URL. Collects pages up to the configured depth and page limits. Skips excluded paths and non-HTML resources.

2. **Clean & Filter** — Removes pages that are too short (below `min_page_length` chars) or have no meaningful content.

3. **Deduplicate Pages** — Computes SHA-256 hashes of page content and removes exact duplicates.

4. **Generate Q&A via LLM** — Chunks each page's text and sends it to the LLM with a prompt that generates 3–5 FAQ-style question-answer pairs per chunk.

5. **Deduplicate Q&A & Save** — Removes duplicate Q&A pairs and writes the final dataset to `output/dataset.jsonl`.

---

## 📄 Output Format

The generated dataset is saved to **`output/dataset.jsonl`** (one JSON object per line).

### Instruction Format (default)

```json
{
  "instruction": "What services does the company offer?",
  "response": "The company offers web development, mobile app development, and cloud consulting services."
}
```

### Chat Format

```json
{
  "messages": [
    { "role": "user", "content": "What services does the company offer?" },
    {
      "role": "assistant",
      "content": "The company offers web development, mobile app development, and cloud consulting services."
    }
  ]
}
```

---

## 🛠️ Troubleshooting

| Issue                          | Solution                                                                                    |
| ------------------------------ | ------------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY is not set`    | Create a `.env` file with your API key (see [Installation](#installation) step 4)           |
| No pages crawled               | Check the URL is valid and accessible. Try increasing `--max-depth`                         |
| Too many irrelevant pages      | Add path keywords to `excluded_path_keywords` in `config.py`                                |
| Pages not rendering (SPA / JS) | Use `--use-playwright` flag and install Playwright browsers (`playwright install`)          |
| LLM returning empty results    | Check API key, model name, and network connectivity. Try increasing `max_retries` in config |
| Output file is empty           | Check logs for filtering — pages may be too short. Try lowering `min_page_length` in config |

---

## 📜 License

This project is for internal / personal use. Add your license here as needed.
