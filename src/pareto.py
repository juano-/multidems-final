import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import pdist, squareform

import argparse
import json

from config import DATA_DIR, DEFAULT_DISCUSSION, OUTPUT_DIR
from democratic import agreement, gap, represented, validate_k
from discussion import Discussion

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

def save_committee(discussion, frontier):
    committee = harmonic_committee(frontier)
    k = len(committee)

    directory = OUTPUT_DIR / discussion.name / f"k_{k}"
    directory.mkdir(parents=True, exist_ok=True)

    selected = frontier[
        frontier["committee"].apply(lambda ids: ids == committee)
    ].iloc[0]

    result = {
        "discussion": discussion.name,
        "k": k,
        "committee": committee,
        "represented": float(selected["represented"]),
        "agreement": float(selected["agreement"]),
        "gap": float(selected["gap"]),
        "harmonic": float(selected["harmonic"]),
    }

    path = directory / "committee.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print(f"Committee saved in: {path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("discussion", nargs="?", default=DEFAULT_DISCUSSION)
    parser.add_argument("--k", type=int, default=12)
    args = parser.parse_args()

    discussion = Discussion(DATA_DIR / args.discussion)

    validate_k(discussion, args.k)

    print(f"Discussion: {discussion.name}")
    print(f"Participants: {len(discussion.votes)}")
    print(f"Proposals: {len(discussion.proposals)}")
    print(f"Committee size: {args.k}")

    print("\nComputing Pareto frontier...")

    frontier = pareto_frontier(discussion, args.k)

    print(frontier.drop(columns="committee").to_string(index=False))

    committee = harmonic_committee(frontier)

    print("\nHarmonic committee")
    print(f"Proposal IDs: {committee}")
    print(f"Represented: {represented(discussion, committee):.2f}%")
    print(f"Agreement: {agreement(discussion, committee):.2f}%")
    print(f"Gap: {gap(discussion, committee):.4f}")

    save_committee(discussion, frontier)