#!/usr/bin/env bash

set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$BASE_DIR"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 is required to read config.py." >&2
    exit 1
fi


config_value() {
    python3 -c 'import config, sys; print(getattr(config, sys.argv[1]))' "$1"
}


LOGS_DIR="$(config_value LOGS_DIR)"
LOG_FILE="$LOGS_DIR/setup.log"

mkdir -p "$LOGS_DIR"

START_TIME=$SECONDS

# Redirect technical output while preserving terminal access.
exec 3>&1 4>&2
exec > "$LOG_FILE" 2>&1

STAGE="Initialization"
HINT="Check config.py and the project files."
WORKER=""


show() {
    printf '%s\n' "$@" >&3
    printf '%s\n' "$@"
}


stage() {
    STAGE="$1"
    HINT="$2"

    show ""
    show "$STAGE"
    show ""
}


handle_exit() {
    local status=$?

    if [[ -n "$WORKER" ]]; then
        kill "$WORKER" 2>/dev/null || true
    fi

    if [[ "$status" -ne 0 ]]; then
        echo "Setup failed during $STAGE"
        echo "$HINT"

        printf '\nSetup failed during %s\n' "$STAGE" >&4
        printf '%s\n' "$HINT" >&4
        printf '\nTechnical log: %s\n' "$LOG_FILE" >&4
    fi
}


download() {
    # Display elapsed download time without forwarding technical output.
    local start=$SECONDS
    local status=0

    "$@" <&0 &
    WORKER=$!

    if [[ -t 3 ]]; then
        while kill -0 "$WORKER" 2>/dev/null; do
            printf '\r      Downloading... %ds' \
                "$((SECONDS - start))" >&3
            sleep 1
        done

        printf '\r                              \r' >&3
    fi

    wait "$WORKER" || status=$?
    WORKER=""

    return "$status"
}


trap handle_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM


export PYTHONPATH="$BASE_DIR:$BASE_DIR/src"
export PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$BASE_DIR/.venv"

PYTHON="$BASE_DIR/.venv/bin/python"

OLLAMA_HOST="$(config_value OLLAMA_HOST)"
export OLLAMA_HOST

MODEL="$(config_value LLM_MODEL)"
MODELFILE="$(config_value LLM_MODELFILE)"
EXPECTED_ID="$(config_value LLM_MODEL_ID)"

EMBEDDING_MODEL="$(config_value EMBEDDING_MODEL)"
EMBEDDING_DIR="$(config_value EMBEDDING_MODEL_DIR)"
REVISION="$(config_value EMBEDDING_REVISION)"

MARKER="$EMBEDDING_DIR/.multidems-revision"


echo "Started: $(date)"
echo "Project directory: $BASE_DIR"

show "============================================================"
show "                    MultiDems | Setup"
show "============================================================"


# 1. System requirements

stage "[1/5] Checking system requirements" \
    "Install uv from https://docs.astral.sh/uv/"

command -v uv >/dev/null 2>&1 || exit 1

show "      $(uv --version)"

HINT="Install curl and run setup.sh again."

command -v curl >/dev/null 2>&1 || exit 1

show "      curl available."

HINT="Install Ollama from https://ollama.com/download"

command -v ollama >/dev/null 2>&1 || exit 1

show "      Ollama installed."

HINT="Start Ollama with 'ollama serve' and run setup.sh again."

curl -fsS --max-time 5 "$OLLAMA_HOST/api/tags" >/dev/null

show "      $(ollama --version)"
show "      Ollama server running at $OLLAMA_HOST"

HINT="Check the Modelfile at $MODELFILE."

if [[ ! -f "$MODELFILE" ]]; then
    echo "Modelfile not found: $MODELFILE"
    exit 1
fi

BASE_MODEL="$(awk 'toupper($1) == "FROM" {print $2; exit}' "$MODELFILE")"

if [[ -z "$BASE_MODEL" ]]; then
    echo "Base model not specified in Modelfile."
    exit 1
fi


# 2. Python environment

stage "[2/5] Preparing Python environment" \
    "Check pyproject.toml, uv.lock and the installation log."

if [[ -x "$PYTHON" ]]; then
    show "      Reusing existing virtual environment."
else
    show "      Creating virtual environment with Python 3.13..."
fi

show "      Installing dependencies from uv.lock..."

uv sync --locked --python 3.13

show "      $("$PYTHON" --version) ready."
show "      Dependencies installed successfully."


# 3. Embedding model

stage "[3/5] Preparing embedding model" \
    "Check your Hugging Face connection and available disk space."

show "      Model: $EMBEDDING_MODEL"

echo "Embedding revision: $REVISION"

if [[ -f "$MARKER" \
    && "$(cat "$MARKER")" == "$REVISION" \
    && -s "$EMBEDDING_DIR/config.json" \
    && -s "$EMBEDDING_DIR/model.safetensors" ]]; then

    show "      Reusing previously downloaded model."

else

    show "      Downloading model from Hugging Face..."

    rm -f "$MARKER"

    download "$PYTHON" - <<'PYTHON'
from huggingface_hub import snapshot_download

from config import (
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_DIR,
    EMBEDDING_REVISION
)

snapshot_download(
    repo_id=EMBEDDING_MODEL,
    revision=EMBEDDING_REVISION,
    local_dir=EMBEDDING_MODEL_DIR
)
PYTHON

    show "      Model downloaded successfully."

fi

show "      Location: $EMBEDDING_DIR"


# 4. Language model

stage "[4/5] Preparing language model" \
    "Check the Ollama server and available disk space."

show "      Model: $BASE_MODEL"

if ollama show "$BASE_MODEL" >/dev/null 2>&1; then

    show "      Model already available locally."

else

    show "      Downloading model through Ollama..."

    download ollama pull "$BASE_MODEL"

    show "      Model downloaded successfully."

fi

MODEL_ID="$(ollama list | awk -v model="$BASE_MODEL" \
    '$1 == model {print $2}')"

HINT="Expected model ID $EXPECTED_ID, found ${MODEL_ID:-unknown}."

if [[ "$MODEL_ID" != "$EXPECTED_ID" ]]; then
    echo "Unexpected Ollama model version."
    exit 1
fi

show "      Model version verified ($MODEL_ID)."

HINT="Check the Ollama server and the Modelfile."

show "      Registering $MODEL..."

ollama create "$MODEL" -f "$MODELFILE"

show "      Model registered successfully."


# 5. Installation verification

stage "[5/5] Verifying installation" \
    "Check the installed Python dependencies."

uv pip check --python "$PYTHON"

show "      Python dependencies verified."

HINT="Check the embedding model files in $EMBEDDING_DIR."

show "      Loading embedding model offline..."

HF_HUB_OFFLINE=1 "$PYTHON" - <<'PYTHON'
from llm.embeddings import load_embedding_model

model = load_embedding_model()

print(f"Device: {model.device}")
print(f"Dimensions: {model.get_sentence_embedding_dimension()}")
PYTHON

printf '%s\n' "$REVISION" > "$MARKER"

show "      Embedding model available locally."

HINT="Check the registration of $MODEL in Ollama."

ollama show "$MODEL" >/dev/null

show "      Language model available through Ollama."


TOTAL_TIME=$((SECONDS - START_TIME))

MINUTES=$((TOTAL_TIME / 60))
SECONDS_LEFT=$((TOTAL_TIME % 60))

show ""
show "============================================================"
show "Setup completed successfully in ${MINUTES}m ${SECONDS_LEFT}s."
show ""
show "Ready to generate summaries."
show "============================================================"

echo "Finished: $(date)"
