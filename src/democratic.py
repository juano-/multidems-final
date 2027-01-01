import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import argparse
from discussion import Discussion
from scipy.spatial.distance import cdist
from config import DEFAULT_K, WORD_BUDGET


NARRATIVE_RESERVE = 10
MIN_WORDS_PER_CLUSTER = 10

def represented(discussion, proposal_ids):
    votes = discussion.votes.loc[:, list(proposal_ids)]
    return 100 * votes.eq(1).any(axis=1).mean()


def agreement(discussion, proposal_ids):
    selected = list(proposal_ids)
    if not selected:
        return np.nan
    votes = discussion.votes.loc[:, selected]
    return 100 * votes.eq(1).to_numpy().mean()

def gap(discussion, proposal_ids):
    selected = list(proposal_ids)

    if not selected:
        return 1.0

    approvals = discussion.votes.eq(1)
    committee = approvals.loc[:, selected]
    remaining = approvals.any(axis=0) & ~approvals.columns.isin(selected)

    if not remaining.any():
        return 0.0

    distances = cdist(
        approvals.loc[:, remaining].to_numpy().T,
        committee.to_numpy().T,
        metric="hamming"
    )

    return float(distances.min(axis=1).max())

def minimum_k(discussion):
    approvals = discussion.votes.eq(1).to_numpy()
    n, m = approvals.shape

    if n == 0 or m == 0:
        raise ValueError("The discussion is empty.")

    if not approvals.any(axis=1).all():
        raise ValueError("Full representation is impossible for this discussion.")

    result = milp(
        c=np.ones(m),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(approvals, 1, np.inf),
        options={"mip_rel_gap": 0.0}
    )

    if not result.success:
        raise RuntimeError(result.message)

    selected = discussion.votes.columns[result.x > 0.5].tolist()

    return len(selected), selected

def maximum_k(discussion, word_budget=WORD_BUDGET):
    available_words = word_budget - NARRATIVE_RESERVE
    k_max = available_words // MIN_WORDS_PER_CLUSTER

    return min(k_max, len(discussion.proposals))


def validate_k(discussion, k=None, word_budget=WORD_BUDGET):
    k_min, _ = minimum_k(discussion)
    k_max = maximum_k(discussion, word_budget)

    if k_min > k_max:
        raise ValueError(
            "The word budget is insufficient for full representation."
        )

    if k is None:
        return max(k_min, min(DEFAULT_K, k_max))

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("Committee size must be an integer.")

    if k < k_min:
        raise ValueError(
            f"Full representation requires at least {k_min} proposals in this discussion."
        )

    if k > k_max:
        raise ValueError(
            f"The maximum committee size is {k_max}."
        )

    return k

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?", default="data/eurhope")
    args = parser.parse_args()

    discussion = Discussion(args.data_dir)

    k_min, committee = minimum_k(discussion)

    print(f"Discussion: {discussion.name}")
    print(f"Minimum k: {k_min}")
    print(f"Represented: {represented(discussion, committee):.2f}%")
    print(f"Agreement: {agreement(discussion, committee):.2f}%")
    print(f"Gap: {gap(discussion, committee):.4f}")