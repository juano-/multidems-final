import argparse
import json
import math

from config import (
    DATA_DIR,
    DEFAULT_DISCUSSION,
    DEFAULT_K,
    DEFAULT_SPACE,
    OUTPUT_DIR,
    SPACES,
    WORD_BUDGET
)
from discussion import Discussion
from cluster import load_committee
from llm.api import generate


MAX_ROUNDS = 3


COMPRESSION_SYSTEM_PROMPT = """
You compress summaries of citizen policy proposals.

Preserve the full meaning of the representative proposal.
Preserve as many distinct demands as possible.
Remove redundancy and unnecessary wording.
Do not introduce new demands or imply consensus.
Use concise English and return only the rewritten summary.
""".strip()


VALIDATION_SYSTEM_PROMPT = """
You evaluate whether a compressed summary preserves the full
meaning of a representative citizen proposal.

Check that the representative demand is preserved, including
its direction, conditions and essential details.

Reject summaries that contradict the representative proposal
or introduce demands unsupported by the original summary
or representative proposal.

Return only YES or NO.
""".strip()


def load_local_summaries(discussion, k, space):
    directory = OUTPUT_DIR / discussion.name / f"k_{k}" / space
    path = directory / "local_summaries.json"

    if not path.exists():
        raise FileNotFoundError(
            "Local summaries not found. Run local_summary.py first."
        )

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if (
        data["discussion"] != discussion.name
        or data["k"] != k
        or data["space"] != space
        or len(data["summaries"]) != k
    ):
        raise ValueError("Local summary metadata does not match.")

    summaries = data["summaries"]

    committee = load_committee(discussion, k)
    representatives = [s["representative"] for s in summaries]

    if set(representatives) != set(committee):
        raise ValueError("Representatives do not match the committee.")

    for item in summaries:
        if not item["summary"].strip():
            raise ValueError("Empty local summary.")

        item["word_count"] = len(item["summary"].split())

    return summaries


def approval_rates(discussion):
    return discussion.votes.eq(1).mean(axis=0) * 100


def rank_summaries(discussion, summaries):
    rates = approval_rates(discussion)

    ranked = []

    for item in summaries:
        representative = item["representative"]

        ranked.append({
            **item,
            "approval": float(rates.at[representative])
        })

    return sorted(
        ranked,
        key=lambda item: (-item["approval"], item["cluster"])
    )


def count_words(summaries):
    return sum(len(item["summary"].split()) for item in summaries)


def build_compression_prompt(seed_text, summary, max_words):
    return f"""
Rewrite the following summary in at most {max_words} English words.

Preserve the full meaning of the seed.
Preserve as many distinct demands as possible.
Remove redundancy and unnecessary wording.
Do not introduce new information.
Return only the rewritten summary.

SEED:
{seed_text}

SUMMARY:
{summary}
""".strip()


def validate_compression(seed_text, original, compressed):
    prompt = f"""
REPRESENTATIVE PROPOSAL:
{seed_text}

ORIGINAL SUMMARY:
{original}

COMPRESSED SUMMARY:
{compressed}

Does the compressed summary satisfy all validation requirements?
""".strip()

    response = generate(VALIDATION_SYSTEM_PROMPT, prompt)

    return response.strip().upper().rstrip(".") == "YES"


def compress_summary(seed_text, summary, max_words):
    prompt = build_compression_prompt(
        seed_text,
        summary,
        max_words
    )

    compressed = generate(COMPRESSION_SYSTEM_PROMPT, prompt).strip()

    if not compressed:
        return summary

    if len(compressed.split()) >= len(summary.split()):
        return summary

    if not validate_compression(seed_text, summary, compressed):
        return summary

    return compressed


def truncate_summaries(summaries, word_budget=WORD_BUDGET):
    summaries = [item.copy() for item in summaries]

    remaining = word_budget

    for item in summaries:
        words = item["summary"].split()
        original_count = len(words)

        if original_count <= remaining:
            remaining -= original_count
            continue

        if remaining == 0:
            item["summary"] = ""
            item["word_count"] = 0
            item["truncated"] = True

            print(f"Cluster {item['cluster']} omitted.")
            continue

        selected = words[:remaining]

        # Prefer complete demands when truncating.
        for i in range(len(selected) - 1, -1, -1):
            if selected[i].endswith((".", ",", ";", "!", "?")):
                selected = selected[:i + 1]
                break

        text = " ".join(selected).rstrip(",;")

        if text and not text.endswith((".", "!", "?")):
            text += "."

        item["summary"] = text
        item["word_count"] = len(text.split())
        item["truncated"] = True

        print(
            f"Cluster {item['cluster']} truncated: "
            f"{original_count} -> {item['word_count']} words."
        )

        remaining = 0

    return summaries


def selective_compression(discussion, summaries,
                          word_budget=WORD_BUDGET,
                          max_rounds=MAX_ROUNDS):

    summaries = [item.copy() for item in summaries]

    k = len(summaries)

    if k == 0 or word_budget < k:
        raise ValueError("Invalid number of summaries or word budget.")

    total_words = count_words(summaries)

    if total_words <= word_budget:
        print("No compression required.")
        return summaries

    target = math.ceil(word_budget / k)

    print(f"\nWords to remove: {total_words - word_budget}")

    for round_number in range(1, max_rounds + 1):
        print(f"\nCompression round {round_number}/{max_rounds}")
        print(f"Target words per summary: {target}")

        candidates = sorted(
            summaries,
            key=lambda item: item["word_count"],
            reverse=True
        )

        for item in candidates:
            if total_words <= word_budget:
                return summaries

            current_words = item["word_count"]

            if current_words <= target:
                continue

            excess = total_words - word_budget

            # Avoid requesting more compression than currently necessary.
            max_words = max(target, current_words - excess)

            representative = item["representative"]

            seed_text = discussion.proposals.at[
                representative, "content_en"
            ]

            print(
                f"Cluster {item['cluster']} | "
                f"Current: {current_words} | Target: {max_words}"
            )

            compressed = compress_summary(
                seed_text,
                item["summary"],
                max_words
            )

            new_words = len(compressed.split())

            if new_words >= current_words:
                print("Compression rejected.")
                continue

            item["summary"] = compressed
            item["word_count"] = new_words

            total_words -= current_words - new_words

            print(
                f"Accepted: {current_words} -> {new_words} words | "
                f"Total: {total_words}/{word_budget}"
            )

        if total_words <= word_budget:
            return summaries

        target = max(1, target - 2)

    print(
        f"\nCompression incomplete after {max_rounds} rounds. "
        f"Remaining words: {total_words}/{word_budget}."
    )

    print("Applying approval-based truncation.")

    return truncate_summaries(
        summaries,
        word_budget
    )


def build_global_summary(summaries):
    return " ".join(
        item["summary"].strip()
        for item in summaries
        if item["summary"].strip()
    )


def save_global_summary(discussion, summaries, space,
                        word_budget=WORD_BUDGET):

    k = len(summaries)

    directory = OUTPUT_DIR / discussion.name / f"k_{k}" / space
    directory.mkdir(parents=True, exist_ok=True)

    global_summary = build_global_summary(summaries)

    total_words = len(global_summary.split())

    if total_words > word_budget:
        raise ValueError("Global summary exceeds the word budget.")

    result = {
        "discussion": discussion.name,
        "k": k,
        "space": space,
        "ordering": "approval_descending",
        "word_budget": word_budget,
        "total_words": total_words,
        "summaries": summaries
    }

    json_path = directory / "compressed_summaries.json"
    text_path = directory / "global_summary.txt"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    with open(text_path, "w", encoding="utf-8") as file:
        file.write(global_summary + "\n")

    print(f"\nFinal local summaries saved in: {json_path}")
    print(f"Global summary saved in: {text_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("discussion", nargs="?", default=DEFAULT_DISCUSSION)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--space", choices=SPACES, default=DEFAULT_SPACE)
    args = parser.parse_args()

    discussion = Discussion(DATA_DIR / args.discussion)

    summaries = load_local_summaries(
        discussion,
        args.k,
        args.space
    )

    initial_words = count_words(summaries)

    print(f"Discussion: {discussion.name}")
    print(f"Committee size: {args.k}")
    print(f"Embedding space: {args.space}")
    print(f"Word budget: {WORD_BUDGET}")
    print(f"Initial words: {initial_words}")

    ranked = rank_summaries(discussion, summaries)

    print("\nRepresentative ranking\n")

    for position, item in enumerate(ranked, start=1):
        print(
            f"{position:2d}. "
            f"Cluster {item['cluster']:2d} | "
            f"Representative: {item['representative']} | "
            f"Approval: {item['approval']:.2f}% | "
            f"Words: {item['word_count']}"
        )

    final_summaries = selective_compression(
        discussion,
        ranked
    )

    global_summary = build_global_summary(final_summaries)

    final_words = len(global_summary.split())

    compressed_count = sum(
        original["summary"] != final["summary"]
        for original, final in zip(ranked, final_summaries)
    )

    print("\nGlobal summary\n")
    print(global_summary)

    print("\nGlobal summary statistics\n")
    print(f"Initial words: {initial_words}")
    print(f"Final words: {final_words}/{WORD_BUDGET}")
    print(f"Words removed: {initial_words - final_words}")
    print(f"Compressed summaries: {compressed_count}/{args.k}")

    save_global_summary(
        discussion,
        final_summaries,
        args.space
    )