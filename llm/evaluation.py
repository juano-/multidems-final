import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist, squareform, cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from config import DATA_DIR, DEFAULT_DISCUSSION, EMBEDDINGS_DIR
from discussion import Discussion


NEIGHBORS = [1, 5, 10, 20, 50, 100]


def load_embeddings(discussion):
    directory = EMBEDDINGS_DIR / discussion.name

    proposal_ids = discussion.proposals.index.to_numpy(dtype=str)
    saved_ids = np.load(directory / "proposal_ids.npy")

    if not np.array_equal(proposal_ids, saved_ids):
        raise ValueError("Proposal IDs do not match the stored embeddings.")

    spaces = {
        "Semantic": np.load(directory / "semantic.npy"),
        "Full Anchor": np.load(directory / "full_anchor" / "learned.npy"),
        "Leave-one-out": np.load(directory / "leave_one_out" / "learned.npy")
    }

    for name, embeddings in spaces.items():

        if embeddings.ndim != 2 or embeddings.shape[0] != len(proposal_ids):
            raise ValueError(f"Invalid embedding dimensions in {name}.")

        if not np.isfinite(embeddings).all():
            raise ValueError(f"Invalid embedding values in {name}.")

    return spaces


def preference_distances(discussion):
    votes = discussion.votes.to_numpy()

    return pdist(votes.T, metric="hamming")


def embedding_distances(embeddings):
    return pdist(embeddings, metric="euclidean")


def distance_correlations(distances_a, distances_b):
    if np.ptp(distances_a) == 0 or np.ptp(distances_b) == 0:
        return np.nan, np.nan

    pearson = pearsonr(distances_a, distances_b)[0]
    spearman = spearmanr(distances_a, distances_b)[0]

    return pearson, spearman


def local_preference_alignment(distances, preference_matrix, max_neighbors):
    # Exclude each proposal from its own neighborhood.
    distance_matrix = squareform(distances)
    np.fill_diagonal(distance_matrix, np.inf)

    neighbors = np.argsort(
        distance_matrix,
        axis=1,
        kind="stable"
    )[:, :max_neighbors]

    rows = np.arange(len(distance_matrix))[:, None]

    local_distances = preference_matrix[rows, neighbors]

    cumulative = np.cumsum(local_distances, axis=1)
    counts = np.arange(1, max_neighbors + 1)

    alignment = 1 - (cumulative / counts).mean(axis=0)

    return alignment


def citizen_auc(discussion, embeddings):
    # Evaluate in-sample preference reconstruction using identical full anchors.
    approvals = discussion.votes.eq(1).to_numpy()

    valid = approvals.any(axis=1) & (~approvals).any(axis=1)

    approvals = approvals[valid]

    if len(approvals) == 0:
        return np.nan, np.nan

    counts = approvals.sum(axis=1, keepdims=True)

    anchors = (approvals.astype(float) @ embeddings) / counts

    utilities = -cdist(
        anchors,
        embeddings,
        metric="sqeuclidean"
    )

    scores = [
        roc_auc_score(labels, scores)
        for labels, scores in zip(approvals, utilities)
    ]

    return np.mean(scores), np.median(scores)


def evaluate_embeddings(discussion, spaces):
    n_proposals = len(discussion.proposals)

    if n_proposals < 3:
        raise ValueError("At least three proposals are required.")

    max_neighbors = min(max(NEIGHBORS), n_proposals - 1)

    preference = preference_distances(discussion)
    preference_matrix = squareform(preference)

    semantic = embedding_distances(spaces["Semantic"])

    results = {}
    curves = {}

    for name, embeddings in spaces.items():

        print(f"Evaluating {name}...")

        distances = embedding_distances(embeddings)

        pref_pearson, pref_spearman = distance_correlations(
            distances,
            preference
        )

        sem_pearson, sem_spearman = distance_correlations(
            distances,
            semantic
        )

        alignment = local_preference_alignment(
            distances,
            preference_matrix,
            max_neighbors
        )

        mean_auc, median_auc = citizen_auc(
            discussion,
            embeddings
        )

        metrics = {
            "Dimensions": embeddings.shape[1],
            "Preference Pearson": pref_pearson,
            "Preference Spearman": pref_spearman,
            "Semantic Pearson": sem_pearson,
            "Semantic Spearman": sem_spearman,
            "Mean Citizen AUC": mean_auc,
            "Median Citizen AUC": median_auc
        }

        for q in NEIGHBORS:
            if q <= max_neighbors:
                metrics[f"Local Alignment @{q}"] = alignment[q - 1]

        results[name] = metrics
        curves[name] = alignment

    results = pd.DataFrame(results)

    curves = pd.DataFrame(
        curves,
        index=np.arange(1, max_neighbors + 1)
    )

    curves.index.name = "Neighbors"

    return results, curves


def plot_local_alignment(curves, discussion_name):
    colors = {
        "Semantic": "#64748B",
        "Full Anchor": "#2563EB",
        "Leave-one-out": "#059669"
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    for name in curves.columns:

        ax.plot(
            curves.index,
            curves[name],
            label=name,
            color=colors[name],
            linewidth=2.5
        )

    ax.set_title(
        f"Local Preference Alignment — {discussion_name}",
        fontsize=14,
        pad=15
    )

    ax.set_xlabel("Number of nearest neighbors", fontsize=12)
    ax.set_ylabel("Mean preference alignment", fontsize=12)

    ax.set_xlim(1, curves.index.max())

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=11)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("discussion", nargs="?", default=DEFAULT_DISCUSSION)
    args = parser.parse_args()

    discussion = Discussion(DATA_DIR / args.discussion)

    print(f"Discussion: {discussion.name}")
    print(f"Participants: {len(discussion.votes)}")
    print(f"Proposals: {len(discussion.proposals)}")

    spaces = load_embeddings(discussion)

    print()

    for name, embeddings in spaces.items():
        print(f"{name}: {embeddings.shape}")

    print()

    results, curves = evaluate_embeddings(discussion, spaces)

    print("\nEmbedding evaluation\n")
    print(results.round(4).to_string())

    print("\nLocal preference alignment\n")

    selected_neighbors = [
        q for q in NEIGHBORS if q in curves.index
    ]

    print(curves.loc[selected_neighbors].round(4).to_string())

    plot_local_alignment(curves, discussion.name)