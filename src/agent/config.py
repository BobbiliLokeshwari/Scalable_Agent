"""Central configuration. Reads from environment / .env, with safe defaults so the
system runs fully offline (StubLLM + local TF-IDF retrieval) when no key is set."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "paypal_tools.json"
KB_DIR = DATA_DIR / "knowledge_base"
LOG_DIR = ROOT / ".runlogs"


@dataclass
class Settings:
    # LLM
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    temperature: float = 0.0

    # Retrieval
    top_k_tools: int = int(os.getenv("TOP_K_TOOLS", "8"))
    top_k_domains: int = int(os.getenv("TOP_K_DOMAINS", "3"))
    retriever_backend: str = os.getenv("RETRIEVER_BACKEND", "tfidf")  # tfidf | dense

    # Behaviour
    max_steps: int = int(os.getenv("MAX_STEPS", "6"))
    max_retries_per_step: int = int(os.getenv("MAX_RETRIES", "2"))

    @property
    def has_llm(self) -> bool:
        return bool(self.groq_api_key)


settings = Settings()
