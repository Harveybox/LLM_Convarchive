"""Central configuration for LLM Archive OpenAI-only version."""

from __future__ import annotations

# -----------------------------
# Models
# -----------------------------
# Default is nano to minimize first-pass indexing cost. Switch to gpt-5.4-mini
# if you want higher-quality labels / summaries.
SUMMARY_MODEL = "gpt-5.4-nano"
SEARCH_SUMMARY_MODEL = "gpt-5.4-nano"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

# -----------------------------
# Files
# -----------------------------
SUMMARIES_FILE = "summaries.json"
CONVERSATION_TEXTS_FILE = "conversation_texts.jsonl"
EMBEDDINGS_FILE = "embeddings.npz"
DIRECTORY_JSON = "directory.json"
DIRECTORY_MD = "directory.md"
LEXICAL_INDEX_FILE = "lexical_index.joblib"
TOKEN_REPORT_JSON = "token_report.json"
TOKEN_REPORT_MD = "token_report.md"
HANDOFF_DIR = "handoff_packs"

# -----------------------------
# Runtime defaults
# -----------------------------
MAX_CONTENT_CHARS = 6000
MAX_OUTPUT_TOKENS = 700
EMBED_BATCH_SIZE = 100
RESUME = True
N_CLUSTERS = 12
TOP_K = 8

# -----------------------------
# Cost estimates, USD per 1M tokens.
# Update these if OpenAI pricing changes.
# Source checked 2026-05-03:
# https://developers.openai.com/api/docs/pricing
# https://developers.openai.com/api/docs/guides/embeddings
# -----------------------------
MODEL_PRICES_PER_1M = {
    "gpt-5.4-nano": {"input": 0.20, "cached_input": 0.02, "output": 1.25},
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "gpt-5.4": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
    # text-embedding-3-small: docs say ~62,500 pages per $1 assuming 800 tokens/page,
    # i.e. ~50M tokens / $1 = $0.02 / 1M tokens.
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}

# Batch/Flex pricing is roughly half for the GPT-5.4 family according to the pricing table.
BATCH_DISCOUNT_FACTOR = 0.5

