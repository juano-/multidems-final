import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import pdist, squareform

from democratic import agreement, gap, represented


def preference_distances(discussion):
    # Count disagreements to avoid floating-point comparisons between radii.
    votes = discussion.votes.to_numpy()
    distances = pdist(votes.T, metric="hamming")

    return squareform(np.rint(distances * len(votes)).astype(np.int32))


def solve_committee(approvals, distances, k, radius):
    n, m = approvals.shape
    support = approvals.sum(axis=0)
    coverage = distances[support > 0] <= radius

    constraints = [
        LinearConstraint(np.ones((1, m)), k, k),
        LinearConstraint(approvals, 1, np.inf),
        LinearConstraint(coverage, 1, np.inf),
    ]

    result = milp(
        c=-support,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=constraints,
        options={"mip_rel_gap": 0.0},
    )

    if result.status == 2:
        return None

    if not result.success:
        raise RuntimeError(result.message)

    return np.flatnonzero(result.x > 0.5)


def harmonic_score(agreement_value, gap_value):
    a = agreement_value / 100
    c = 1 - gap_value

    if a + c == 0:
        return 0.0

    return 2 * a * c / (a + c)


def pareto_frontier(discussion, k):
    approvals = discussion.votes.eq(1).to_numpy()
    n, m = approvals.shape

    if not isinstance(k, (int, np.integer)) or not 1 <= k <= m:
        raise ValueError(f"k must be an integer between 1 and {m}.")

    if n == 0 or not approvals.any(axis=1).all():
        raise ValueError("Full representation is impossible for this discussion.")

    distances = preference_distances(discussion)
    radius = n
    rows = []

    while radius >= 0:
        indices = solve_committee(approvals, distances, k, radius)

        if indices is None:
            break

        committee = discussion.votes.columns[indices].tolist()

        r = represented(discussion, committee)
        a = agreement(discussion, committee)
        g = gap(discussion, committee)

        actual_radius = round(g * n)

        if len(committee) != k or r != 100 or actual_radius > radius:
            raise RuntimeError("The committee violates a constraint.")

        rows.append({
            "k": k,
            "committee": committee,
            "represented": r,
            "agreement": a,
            "gap": g,
            "harmonic": harmonic_score(a, g),
        })

        radius = actual_radius - 1

    if not rows:
        raise ValueError(f"No fully representative committee exists for k={k}.")

    frontier = pd.DataFrame(rows)
    frontier = frontier.drop_duplicates("agreement", keep="last")

    return frontier.sort_values("gap").reset_index(drop=True)


def harmonic_committee(frontier):
    ranked = frontier.sort_values(
        ["harmonic", "gap"],
        ascending=[False, True]
    )

    return ranked.iloc[0]["committee"]