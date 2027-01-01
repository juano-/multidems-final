import argparse
import json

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
from llm.api import SYSTEM_PROMPT, generate



def load_clusters(discussion, k, space):
    directory = OUTPUT_DIR / discussion.name / f"k_{k}" / space
    path = directory / "clusters.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Clusters not found for k={k}, space={space}. Run cluster.py first."
        )

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if (
        data["discussion"] != discussion.name
        or data["k"] != k
        or data["space"] != space
        or len(data["clusters"]) != k
    ):
        raise ValueError("Cluster metadata does not match the discussion.")

    return data["clusters"]


def build_prompt(discussion, cluster, max_words=20):
    seed = cluster["representative"]

    texts_en = discussion.proposals["content_en"]

    seed_text = texts_en.at[seed]

    neighbors = "\n".join(
        f"- {texts_en.at[neighbor['proposal_id']]}"
        for neighbor in cluster["neighbors"]
    )

    return f"""
    Summarize these proposals in at most {max_words} English words.

    SEED:
    {seed_text}
    NEIGHBORS:
    {neighbors}
    """.strip()


def generate_local_summaries(discussion, clusters, word_budget=WORD_BUDGET):
    k = len(clusters)

    if k == 0 or word_budget < k:
        raise ValueError("Invalid number of clusters or word budget.")

    max_words = word_budget // k

    summaries = []

    for i, cluster in enumerate(clusters, start=1):
        seed = cluster["representative"]
        seed_text = discussion.proposals.at[seed, "content_en"]

        print(f"\nCluster {i}/{k} | {cluster['size']} proposals")
        print(f"Seed: {seed_text}")

        prompt = build_prompt(discussion, cluster, max_words)

        summary = generate(SYSTEM_PROMPT, prompt)

        word_count = len(summary.split())

        summaries.append({
            "cluster": cluster["cluster"],
            "representative": seed,
            "size": cluster["size"],
            "summary": summary,
            "word_count": word_count
        })

        print(f"Summary: {summary}")
        print(f"Words: {word_count}/{max_words}")

    return summaries


def save_local_summaries(discussion, summaries, space,
                         word_budget=WORD_BUDGET):

    k = len(summaries)

    directory = OUTPUT_DIR / discussion.name / f"k_{k}" / space
    directory.mkdir(parents=True, exist_ok=True)

    result = {
        "discussion": discussion.name,
        "k": k,
        "space": space,
        "word_budget": word_budget,
        "words_per_cluster": word_budget // k,
        "total_words": sum(s["word_count"] for s in summaries),
        "summaries": summaries
    }

    path = directory / "local_summaries.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print(f"\nLocal summaries saved in: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("discussion", nargs="?", default=DEFAULT_DISCUSSION)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--space", choices=SPACES, default=DEFAULT_SPACE)
    args = parser.parse_args()

    discussion = Discussion(DATA_DIR / args.discussion)

    clusters = load_clusters(discussion, args.k, args.space)

    if not 1 <= args.k <= WORD_BUDGET:
        raise ValueError("Invalid committee size.")

    max_words = WORD_BUDGET // args.k

    print(f"Discussion: {discussion.name}")
    print(f"Proposals: {len(discussion.proposals)}")
    print(f"Committee size: {args.k}")
    print(f"Embedding space: {args.space}")
    print(f"Word budget: {WORD_BUDGET}")
    print(f"Words per cluster: {max_words}")

    print("\nGenerating local summaries...")

    summaries = generate_local_summaries(discussion, clusters)

    word_counts = [s["word_count"] for s in summaries]
    total_words = sum(word_counts)
    exceeding = sum(count > max_words for count in word_counts)

    print("\nLocal summary statistics\n")
    print(f"Total summaries: {len(summaries)}")
    print(f"Total words: {total_words}/{WORD_BUDGET}")
    print(f"Mean words: {total_words / len(summaries):.2f}")
    print(f"Minimum words: {min(word_counts)}")
    print(f"Maximum words: {max(word_counts)}")
    print(f"Summaries exceeding target: {exceeding}/{args.k}")

    if total_words > WORD_BUDGET:
        print(f"Warning: Word budget exceeded by {total_words - WORD_BUDGET} words.")
    else:
        print("Global word budget respected.")

    save_local_summaries(discussion, summaries, args.space)