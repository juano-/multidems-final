import argparse
import json
import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist

from config import (
    DATA_DIR,
    DEFAULT_DISCUSSION,
    DEFAULT_K,
    DEFAULT_SPACE,
    EMBEDDINGS_DIR,
    OUTPUT_DIR,
    SPACES
)

from discussion import Discussion


def load_committee(discussion, k):
    path = OUTPUT_DIR / discussion.name / f"k_{k}" / "committee.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Committee not found for k={k}. Run pareto.py first."
        )

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    committee = data["committee"]

    if data["discussion"] != discussion.name or data["k"] != k:
        raise ValueError("Committee metadata does not match the discussion.")

    if len(committee) != k or len(set(committee)) != k:
        raise ValueError("Invalid committee size or duplicated representatives.")

    if not set(committee).issubset(discussion.proposals.index):
        raise ValueError("Unknown proposal IDs in committee.")

    return committee


def load_embeddings(discussion, space):
    directory = EMBEDDINGS_DIR / discussion.name

    if space not in SPACES:
        raise ValueError(f"Unknown embedding space: {space}")

    if space == "semantic":
        path = directory / "semantic.npy"
    else:
        path = directory / space / "learned.npy"

    proposal_ids = discussion.proposals.index.to_numpy(dtype=str)
    saved_ids = np.load(directory / "proposal_ids.npy")

    if not np.array_equal(proposal_ids, saved_ids):
        raise ValueError("Stored proposal IDs do not match the discussion.")

    embeddings = np.load(path)

    if embeddings.ndim != 2 or len(embeddings) != len(proposal_ids):
        raise ValueError("Invalid embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values.")

    return embeddings


def cluster_proposals(discussion, committee, embeddings, space):
    proposal_ids = discussion.proposals.index
    indices = proposal_ids.get_indexer(committee)

    if (indices < 0).any():
        raise ValueError("Unknown representative IDs.")

    if space not in SPACES:
        raise ValueError(f"Unknown embedding space: {space}")

    metric = "cosine" if space == "semantic" else "euclidean"

    representatives = embeddings[indices]

    distances = cdist(
        embeddings,
        representatives,
        metric=metric
    )

    if not np.isfinite(distances).all():
        raise ValueError("Invalid distances between proposals.")

    labels = distances.argmin(axis=1)

    # Keep each representative in its own cluster when distances are tied.
    labels[indices] = np.arange(len(committee))

    clusters = []

    for i, representative in enumerate(committee):
        members = np.flatnonzero(labels == i)
        members = members[members != indices[i]]

        order = np.argsort(distances[members, i], kind="stable")
        members = members[order]

        neighbors = [
            {
                "proposal_id": proposal_ids[j],
                "distance": float(distances[j, i])
            }
            for j in members
        ]

        clusters.append({
            "cluster": i + 1,
            "representative": representative,
            "size": len(neighbors) + 1,
            "neighbors": neighbors
        })

    return clusters


def describe_clusters(clusters):
    rows = []

    for cluster in clusters:
        distances = [
            neighbor["distance"]
            for neighbor in cluster["neighbors"]
        ]

        rows.append({
            "Cluster": cluster["cluster"],
            "Representative": cluster["representative"],
            "Size": cluster["size"],
            "Mean distance": np.mean(distances) if distances else 0.0,
            "Max distance": max(distances, default=0.0)
        })

    return pd.DataFrame(rows).set_index("Cluster")


def save_clusters(discussion, clusters, space):
    k = len(clusters)

    directory = OUTPUT_DIR / discussion.name / f"k_{k}" / space
    directory.mkdir(parents=True, exist_ok=True)

    result = {
        "discussion": discussion.name,
        "k": k,
        "space": space,
        "metric": "cosine" if space == "semantic" else "euclidean",
        "clusters": clusters
    }

    path = directory / "clusters.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print(f"Clusters saved in: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("discussion", nargs="?", default=DEFAULT_DISCUSSION)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--space", choices=SPACES, default=DEFAULT_SPACE)
    args = parser.parse_args()

    discussion = Discussion(DATA_DIR / args.discussion)

    print(f"Discussion: {discussion.name}")
    print(f"Participants: {len(discussion.votes)}")
    print(f"Proposals: {len(discussion.proposals)}")
    print(f"Committee size: {args.k}")
    print(f"Embedding space: {args.space}")

    committee = load_committee(discussion, args.k)
    embeddings = load_embeddings(discussion, args.space)

    print(f"Embeddings shape: {embeddings.shape}")

    clusters = cluster_proposals(
        discussion,
        committee,
        embeddings,
        args.space
    )

    stats = describe_clusters(clusters)

    print("\nCluster statistics\n")
    print(stats.round(4).to_string())

    print(f"\nTotal clusters: {len(clusters)}")
    print(f"Total proposals: {stats['Size'].sum()}")
    print(f"Mean cluster size: {stats['Size'].mean():.2f}")
    print(f"Minimum cluster size: {stats['Size'].min()}")
    print(f"Maximum cluster size: {stats['Size'].max()}")

    assigned = []

    for cluster in clusters:
        assigned.append(cluster["representative"])
        assigned.extend(
            neighbor["proposal_id"]
            for neighbor in cluster["neighbors"]
        )

    assert len(clusters) == args.k
    assert len(assigned) == len(discussion.proposals)
    assert len(set(assigned)) == len(assigned)
    assert set(assigned) == set(discussion.proposals.index)

    print("\nAll clustering checks passed.")

    save_clusters(discussion, clusters, args.space)