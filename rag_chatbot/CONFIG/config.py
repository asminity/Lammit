import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# Document Q&A model settings for both apps. OPENAI_MODEL preserves the shared default.
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CRAG_ANSWER_MODEL: str = os.getenv("CRAG_ANSWER_MODEL", OPENAI_MODEL)       # Answer from evidence
CRAG_RECOVERY_MODEL: str = os.getenv("CRAG_RECOVERY_MODEL", OPENAI_MODEL)   # Recheck local passages
# Rewrite the question for web search when document evidence is insufficient.
CRAG_REWRITE_MODEL: str = os.getenv("CRAG_REWRITE_MODEL", "gpt-4o-mini")
OPENAI_TEMPERATURE: float = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))

# Embeddings and Vector Store Settings
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
DENSE_TOP_K = 20
BM25_TOP_K = 20
RRF_K = 60
FUSION_TOP_K = 12
FINAL_TOP_K = 5
RETRIEVER_K = FINAL_TOP_K
WEB_PREFILTER_K = 20
POSTGRES_URI = os.getenv("POSTGRES_URI")
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95"))
if not 0 < SEMANTIC_CACHE_THRESHOLD <= 1:
    raise ValueError("SEMANTIC_CACHE_THRESHOLD must be in (0, 1]")
ANSWER_TTL = int(os.getenv("ANSWER_TTL", "86400"))
CRAG_MIN_SCORE: float = float(os.getenv("CRAG_MIN_SCORE", "-0.2"))


# Raw T5 regression scores. Tune these boundaries on representative questions.
CRAG_LOW_SCORE = float(os.getenv("CRAG_LOW_SCORE", "-0.5"))
CRAG_HIGH_SCORE = float(os.getenv("CRAG_HIGH_SCORE", "0.5"))
if not CRAG_LOW_SCORE < CRAG_HIGH_SCORE:
    raise ValueError("CRAG_LOW_SCORE must be below CRAG_HIGH_SCORE")
