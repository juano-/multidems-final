#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: ./summarise.sh DATA_DIR OUTPUT_FILE" >&2
    exit 1
fi

if [[ ! -d "$1" || -z "$2" || -d "$2" || "$2" == */ ]]; then
    echo "Expected a discussion directory and an output file." >&2
    exit 1
fi

# Resolve paths before changing the working directory.
INPUT_DIR="$(cd -- "$1" && pwd -P)"
OUTPUT_FILE="$2"

if [[ "$OUTPUT_FILE" != /* ]]; then
    OUTPUT_FILE="$PWD/$OUTPUT_FILE"
fi

for file in proposals_en.csv participants_proposals_matrix.csv; do

    if [[ ! -s "$INPUT_DIR/$file" ]]; then
        echo "Missing or empty file: $INPUT_DIR/$file" >&2
        exit 1
    fi

    if [[ "$OUTPUT_FILE" -ef "$INPUT_DIR/$file" ]]; then
        echo "The output file would overwrite an input CSV." >&2
        exit 1
    fi

done

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

cd "$BASE_DIR"

export PYTHONPATH="$BASE_DIR:$BASE_DIR/src"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

PYTHON="$BASE_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment not found. Run setup.sh first." >&2
    exit 1
fi

# Load configuration.

config_value() {
    "$PYTHON" -c 'import config, sys; print(getattr(config, sys.argv[1]))' "$1"
}

K="$(config_value DEFAULT_K)"
SPACE="$(config_value DEFAULT_SPACE)"
OUTPUT_DIR="$(config_value OUTPUT_DIR)"

DISCUSSION="${INPUT_DIR##*/}"

RESULT_DIR="$OUTPUT_DIR/$DISCUSSION/k_$K/$SPACE"
SUMMARY_FILE="$RESULT_DIR/global_summary.txt"
LOG_FILE="$RESULT_DIR/pipeline.log"

mkdir -p "$RESULT_DIR"
mkdir -p "$(dirname "$OUTPUT_FILE")"

START_TIME=$SECONDS

STAGE="Initialization"

# Redirect technical output while preserving terminal access.

exec 3>&1 4>&2
exec > "$LOG_FILE" 2>&1

show() {
    printf '%s\n' "$@" >&3
    printf '%s\n' "$@"
}

run_with_progress() {
    "$@" 2>&1 | while IFS= read -r line || [[ -n "$line" ]]; do

        printf '%s\n' "$line"

        if [[ "$line" == "[PROGRESS] "* ]]; then
            printf '    %s\n' "${line#* }" >&3
        fi

    done
}

handle_exit() {
    local status=$?

    if [[ "$status" -ne 0 ]]; then
        echo "Summarization failed during: $STAGE" >&4
        echo "See technical log: $LOG_FILE" >&4
    fi
}

trap handle_exit EXIT

echo "Started: $(date)"
echo "Input: $INPUT_DIR"
echo "Output: $OUTPUT_FILE"
echo "Committee size: $K"
echo "Embedding space: $SPACE"

show "============================================================"
show "              MultiDems | Democratic Summarization"
show "============================================================"
show ""

# Check local models.

STAGE="Model checks"

show "Checking local models..."

run_with_progress "$PYTHON" - <<'PYTHON'
from httpx import HTTPError
from ollama import Client, ResponseError

from config import EMBEDDING_MODEL_DIR, LLM_MODEL, OLLAMA_HOST


if not EMBEDDING_MODEL_DIR.is_dir():
    print("[PROGRESS] Embedding model missing. Run setup.sh first.")
    raise SystemExit(1)

print("[PROGRESS] Local embedding model found.")

try:
    client = Client(host=OLLAMA_HOST, timeout=10)
    client.show(LLM_MODEL)

except ResponseError:
    print(f"[PROGRESS] Cannot access {LLM_MODEL}. Check setup.sh and Ollama.")
    raise

except (ConnectionError, HTTPError):
    print("[PROGRESS] Cannot reach Ollama.")
    print("[PROGRESS] Start Ollama using: ollama serve")
    raise

print(f"[PROGRESS] Ollama model available: {LLM_MODEL}")
PYTHON

# Load discussion.

STAGE="Discussion loading"

show ""
show "Loading discussion..."

run_with_progress "$PYTHON" - "$INPUT_DIR" <<'PYTHON'
import sys

from config import WORD_BUDGET
from discussion import Discussion


discussion = Discussion(sys.argv[1])

print(f"[PROGRESS] Discussion: {discussion.name}")
print(f"[PROGRESS] Participants: {len(discussion.votes)}")
print(f"[PROGRESS] Proposals: {len(discussion.proposals)}")
print(f"[PROGRESS] Word limit: {WORD_BUDGET}")
PYTHON

show "    Committee size: $K"
show "    Embedding space: $SPACE"

# Step 1. Representative selection.

STAGE="Representative selection"

show ""
show "[1/5] Selecting $K representative proposals"
show "    Balancing public support and diversity of opinions."

run_with_progress "$PYTHON" src/pareto.py \
    "$INPUT_DIR" --k "$K"

# Step 2. Proposal embeddings.

STAGE="Proposal embeddings"

show ""
show "[2/5] Computing proposal similarities"

case "$SPACE" in

    learned)
        show "    Using proposal texts and participants' votes."

        run_with_progress "$PYTHON" src/projection.py \
            "$INPUT_DIR"
        ;;

    semantic)
        show "    Using the meaning of each proposal."

        run_with_progress "$PYTHON" - "$INPUT_DIR" <<'PYTHON'
import sys

from discussion import Discussion
from projection import load_semantic_embeddings


discussion = Discussion(sys.argv[1])

embeddings = load_semantic_embeddings(discussion)

print(f"Semantic embeddings: {embeddings.shape}")
PYTHON
        ;;

    *)
        show "    Unknown embedding space: $SPACE"
        exit 1
        ;;

esac

ARGS=("$INPUT_DIR" --k "$K" --space "$SPACE")

# Step 3. Proposal clustering.

STAGE="Proposal clustering"

show ""
show "[3/5] Grouping proposals"
show "    Assigning each proposal to its closest representative."

run_with_progress "$PYTHON" src/cluster.py "${ARGS[@]}"

# Step 4. Local summarization.

STAGE="Local summarization"

show ""
show "[4/5] Generating local summaries"
show "    Summarizing each group around its representative proposal."

run_with_progress "$PYTHON" src/local_summary.py "${ARGS[@]}"

# Step 5. Global summarization.

STAGE="Global summarization"

show ""
show "[5/5] Building the final summary"
show "    Combining local summaries within the word limit."

run_with_progress "$PYTHON" src/global_summary.py "${ARGS[@]}"

# Validate and export the final summary.

STAGE="Final summary validation and export"

run_with_progress "$PYTHON" - "$SUMMARY_FILE" "$OUTPUT_FILE" <<'PYTHON'
import sys

from pathlib import Path
from tempfile import NamedTemporaryFile

from config import WORD_BUDGET


source, target = map(Path, sys.argv[1:])

summary = source.read_text(encoding="utf-8")

words = len(summary.split())

if not 0 < words <= WORD_BUDGET:
    raise ValueError(
        f"Invalid final word count: {words}/{WORD_BUDGET}"
    )

if source.resolve() != target.resolve():

    with NamedTemporaryFile(dir=target.parent, delete=False) as file:
        temp = Path(file.name)

    try:
        temp.write_text(summary, encoding="utf-8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)

print(f"[PROGRESS] Final word count: {words}/{WORD_BUDGET}")
PYTHON

TOTAL_TIME=$((SECONDS - START_TIME))

MINUTES=$((TOTAL_TIME / 60))
SECONDS_LEFT=$((TOTAL_TIME % 60))

show ""
show "============================================================"
show "Summarization completed in ${MINUTES}m ${SECONDS_LEFT}s."
show ""
show "Saved to: $OUTPUT_FILE"
show "============================================================"

echo "Finished: $(date)"