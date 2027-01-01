from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
OUTPUT_DIR = BASE_DIR / "output"
LOGS_DIR = BASE_DIR / "logs"


# Embedding model
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
EMBEDDING_MODEL_DIR = MODELS_DIR / "embedding"


# Language model
OLLAMA_HOST = "http://127.0.0.1:11434"
LLM_MODEL = "multidems-qwen3-vl-8b"
LLM_MODEL_ID = "cc61569a6185"
LLM_MODELFILE = BASE_DIR / "llm" / "qwen3.Modelfile"


# Summarization settings
DEFAULT_DISCUSSION = "eurhope"
DEFAULT_K = 18
DEFAULT_SPACE = "learned"

SPACES = ("semantic", "learned")
WORD_BUDGET = 250