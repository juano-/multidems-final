#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

BASE_MODEL="qwen3-vl:8b-instruct-q8_0"
MODEL="multidems-qwen3-vl-8b"
MODELFILE="llm/qwen3.Modelfile"
EXPECTED_ID="cc61569a6185"

export OLLAMA_HOST="http://127.0.0.1:11434"


# Check Ollama installation
echo "== Checking Ollama installation"

if ! command -v ollama >/dev/null 2>&1; then
    echo "Error: Ollama is not installed." >&2
    echo "Install Ollama from https://ollama.com/download" >&2
    exit 1
fi


# Check Ollama server
echo "== Checking Ollama server"

if ! curl -fsS --max-time 5 "$OLLAMA_HOST/api/tags" >/dev/null; then
    echo "Error: Ollama server is not running." >&2
    echo "Start the server with: ollama serve" >&2
    exit 1
fi

ollama --version


# Check Modelfile
if [[ ! -f "$MODELFILE" ]]; then
    echo "Error: Modelfile not found: $MODELFILE" >&2
    exit 1
fi


# Download base model
echo "== Checking base model: $BASE_MODEL"

if ! ollama show "$BASE_MODEL" >/dev/null 2>&1; then
    echo "Downloading $BASE_MODEL"
    ollama pull "$BASE_MODEL"
else
    echo "Base model already available."
fi


# Verify model version
MODEL_ID=$(ollama list | awk -v model="$BASE_MODEL" '$1 == model {print $2}')

if [[ "$MODEL_ID" != "$EXPECTED_ID" ]]; then
    echo "Error: Unexpected model version." >&2
    echo "Expected: $EXPECTED_ID" >&2
    echo "Found: $MODEL_ID" >&2
    exit 1
fi

echo "Model version verified."


# Register custom model
echo "== Registering $MODEL"

ollama create "$MODEL" -f "$MODELFILE"


# Verify registration
echo "== Verifying model registration"

if ! ollama show "$MODEL" >/dev/null 2>&1; then
    echo "Error: Model registration failed." >&2
    exit 1
fi

echo "== Setup completed successfully"
echo "Model: $MODEL"