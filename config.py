"""Central config. Loads secrets from the project-local .env (see .env.example).
Import this anywhere before reading keys.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent

# Project-local .env. Existing environment variables take precedence (override=False),
# so CI / shell exports still win.
load_dotenv(PROJECT_ROOT / ".env")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
SOCRATA_APP_TOKEN = os.environ.get("SOCRATA_APP_TOKEN", "")
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://localhost:5432/soho_coop_rag")

# Model choices (see plan)
EMBED_MODEL = "text-embedding-3-small"   # 1536-dim, cheap, strong
GEN_MODEL = "claude-sonnet-4-6"          # grounded answers in the demo
JUDGE_MODEL = "claude-sonnet-4-6"        # LLM-as-judge for evals


def require(name: str) -> str:
    val = os.environ.get(name, "")
    if not val:
        raise RuntimeError(f"{name} not set — add it to the project's .env (see .env.example)")
    return val
