import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "backend" / "data"
ART_DIR = ROOT / "backend" / "artifacts"
FRONTEND_DIR = ROOT / "frontend"
DATA_DIR.mkdir(exist_ok=True)
ART_DIR.mkdir(exist_ok=True)

# SQLite by default; set DATABASE_URL=postgresql+psycopg2://user:pw@host/db for PostgreSQL
DB_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'fraud.db'}")
# Redis is optional; an in-memory TTL cache is used when it is unreachable
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "16"))
CACHE_TTL = 60
REVIEW_COST = 15.0  # cost of manually reviewing one false positive
