#!/usr/bin/env bash

set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$BASE_DIR"

export PYTHONPATH="$BASE_DIR:$BASE_DIR/src"
export PYTHONUNBUFFERED=1

PYTHON="$BASE_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment not found. Run setup.sh first."
    exit 1
fi

if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo "Usage: ./summarise.sh DISCUSSION [K] [SPACE]"
    exit 1
fi

DISCUSSION="$1"
K="${2:-12}"
SPACE="${3:-semantic}"

if [[ ! "$DISCUSSION" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Invalid discussion name."
    exit 1
fi

if [[ ! -d "data/$DISCUSSION" ]]; then
    echo "Discussion not found: $DISCUSSION"
    exit 1
fi

if [[ ! "$K" =~ ^[1-9][0-9]*$ ]]; then
    echo "Committee size must be a positive integer."
    exit 1
fi

case "$SPACE" in
    semantic|leave_one_out|full_anchor) ;;
    *)
        echo "Invalid embedding space: $SPACE"
        exit 1
        ;;
esac

OUTPUT_DIR="$("$PYTHON" -c 'from config import OUTPUT_DIR; print(OUTPUT_DIR)')"

COMMITTEE_DIR="$OUTPUT_DIR/$DISCUSSION/k_$K"
RESULT_DIR="$COMMITTEE_DIR/$SPACE"
SUMMARY_FILE="$RESULT_DIR/global_summary.txt"
LOG_FILE="$RESULT_DIR/pipeline.log"

mkdir -p "$RESULT_DIR"

START_TIME=$SECONDS

# Redirect technical output while preserving terminal access.
exec 3>&1 4>&2
exec > "$LOG_FILE" 2>&1

show() {
    printf '%s\n' "$@" >&3
    printf '%s\n' "$@"
}

run_with_progress() {
    # Forward progress messages to the terminal and log all output.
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

STAGE="Initialization"

trap handle_exit EXIT

echo "Discussion: $DISCUSSION"
echo "Committee size: $K"
echo "Embedding space: $SPACE"
echo "Started: $(date)"

show "============================================================"
show "              MultiDems | Democratic Summarization"
show "============================================================"
show ""

STAGE="Ollama connection"

show "Checking Ollama connection..."

run_with_progress "$PYTHON" - <<'PYTHON'
from ollama import Client
from httpx import TimeoutException

from config import OLLAMA_HOST

client = Client(host=OLLAMA_HOST, timeout=5)

try:
    client.list()
except (ConnectionError, TimeoutException) as error:
    print("[PROGRESS] Unable to connect to Ollama.")
    print("[PROGRESS] Start Ollama in another terminal using:")
    print("[PROGRESS] ollama serve")
    raise RuntimeError(
        f"Ollama is unavailable at {OLLAMA_HOST}."
    ) from error

print("[PROGRESS] Ollama is running.")
PYTHON

STAGE="Discussion loading"

DISCUSSION_INFO=$("$PYTHON" - "$DISCUSSION" <<'PYTHON'
import sys

from config import DATA_DIR
from discussion import Discussion
from local_summary import WORD_BUDGET

discussion = Discussion(DATA_DIR / sys.argv[1])

print(f"Discussion: {discussion.name}")
print(f"Participants: {len(discussion.votes)}")
print(f"Proposals: {len(discussion.proposals)}")
print(f"Word limit: {WORD_BUDGET}")
PYTHON
)

show ""
show "$DISCUSSION_INFO"

STAGE="Representative selection"

show ""
show "[1/5] Selecting $K representative proposals"
show ""
show "Balancing public support and diversity of opinions."
show ""

run_with_progress "$PYTHON" src/pareto.py \
    "$DISCUSSION" --k "$K"

STAGE="Proposal embeddings"

show ""
show "[2/5] Computing proposal similarities"
show ""

case "$SPACE" in
    semantic)
        show "Identifying proposals with similar meanings."

        "$PYTHON" - "$DISCUSSION" <<'PYTHON'
import sys

from config import DATA_DIR
from discussion import Discussion
from projection import load_semantic_embeddings

discussion = Discussion(DATA_DIR / sys.argv[1])

embeddings = load_semantic_embeddings(discussion)

print(f"Semantic embeddings: {embeddings.shape}")
PYTHON
        ;;

    leave_one_out)
        show "Learning proposal similarities from citizens' votes."

        run_with_progress "$PYTHON" src/projection.py \
            "$DISCUSSION"
        ;;

    full_anchor)
        show "Learning proposal similarities from citizens' votes."

        run_with_progress "$PYTHON" src/projection.py \
            "$DISCUSSION" --full-anchor
        ;;
esac

STAGE="Proposal clustering"

show ""
show "[3/5] Grouping proposals"
show ""
show "Assigning each proposal to its closest representative."
show ""

run_with_progress "$PYTHON" src/cluster.py \
    "$DISCUSSION" --k "$K" --space "$SPACE"

GROUP_COUNT=$("$PYTHON" - "$RESULT_DIR/clusters.json" <<'PYTHON'
import sys
import json

with open(sys.argv[1], encoding="utf-8") as file:
    data = json.load(file)

print(len(data["clusters"]))
PYTHON
)

show "    Groups created: $GROUP_COUNT"

STAGE="Local summarization"

show ""
show "[4/5] Generating local summaries"
show ""
show "Summarizing each group around its representative proposal."
show ""

run_with_progress "$PYTHON" src/local_summary.py \
    "$DISCUSSION" --k "$K" --space "$SPACE"

SUMMARY_COUNT=$("$PYTHON" - "$RESULT_DIR/local_summaries.json" <<'PYTHON'
import sys
import json

with open(sys.argv[1], encoding="utf-8") as file:
    data = json.load(file)

print(len(data["summaries"]))
PYTHON
)

show "    Summaries generated: $SUMMARY_COUNT/$K"

STAGE="Global summarization"

show ""
show "[5/5] Building the final summary"
show ""
show "Combining local summaries within the word limit."
show ""

run_with_progress "$PYTHON" src/global_summary.py \
    "$DISCUSSION" --k "$K" --space "$SPACE"

if [[ ! -s "$SUMMARY_FILE" ]]; then
    echo "Global summary was not generated."
    exit 1
fi

WORD_COUNT=$("$PYTHON" - "$SUMMARY_FILE" <<'PYTHON'
import sys

from local_summary import WORD_BUDGET

with open(sys.argv[1], encoding="utf-8") as file:
    summary = file.read()

words = len(summary.split())

if not 0 < words <= WORD_BUDGET:
    raise ValueError("Invalid final word count.")

print(f"{words}/{WORD_BUDGET}")
PYTHON
)

show "    Final word count: $WORD_COUNT"

TOTAL_TIME=$((SECONDS - START_TIME))

show ""
show "============================================================"
show "Summarization completed in ${TOTAL_TIME}s"
show ""
show "Saved to: output/$DISCUSSION/k_$K/$SPACE/global_summary.txt"
show "============================================================"

echo "Finished: $(date)"