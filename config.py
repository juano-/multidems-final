from pathlib import Path


DEFAULT_DISCUSSION = "eurhope"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
OUTPUT_DIR = BASE_DIR / "output"

OLLAMA_HOST = "http://127.0.0.1:11434"
LLM_MODEL = "multidems-qwen3-vl-8b"