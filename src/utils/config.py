"""Configuration for embedding model and paths."""

from pathlib import Path

# Default Sentence Transformers model (384-dim, fast on CPU)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "training"
MODELS_DIR = PROJECT_ROOT / "models"
CLASSIFIERS_DIR = MODELS_DIR / "classifiers"
EMBEDDING_DIR = MODELS_DIR / "embedding"


def get_config():
    """Return a simple config namespace for embedding model and paths."""
    return type("Config", (), {
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "project_root": PROJECT_ROOT,
        "data_dir": DATA_DIR,
        "models_dir": MODELS_DIR,
        "classifiers_dir": CLASSIFIERS_DIR,
        "embedding_dir": EMBEDDING_DIR,
    })()
