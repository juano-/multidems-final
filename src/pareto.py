import argparse
import hashlib
import json
import threading
import time

import numpy as np
import pandas as pd

from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import pdist, squareform

from config import DATA_DIR, DEFAULT_DISCUSSION, DEFAULT_K, OUTPUT_DIR
from democratic import agreement, gap, represented, validate_k
from discussion import Discussion

CACHE_VERSION = 1
PROGRESS_INTERVAL = 5
PROGRESS_SECONDS = 30

def progress(message):
    print(f"[PROGRESS] {message}", flush=True)

def discussion_signature(discussion):
    data = discussion.votes.to_csv(lineterminator="\n")
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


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


def report_progress(stop_event, start_time):
    while not stop_event.wait(PROGRESS_SECONDS):
        elapsed = int(time.monotonic() - start_time)
        progress(f"Still optimizing... {elapsed}s elapsed")


def solve_with_progress(approvals, distances, k, radius):
    # Report elapsed time while the optimization solver is running.
    stop_event = threading.Event()
    start_time = time.monotonic()

    reporter = threading.Thread(
        target=report_progress,
        args=(stop_event, start_time),
        daemon=True
    )

    reporter.start()

    try:
        return solve_committee(approvals, distances, k, radius)
    finally:
        stop_event.set()
        reporter.join()


def pareto_frontier(discussion, k):
    approvals = discussion.votes.eq(1).to_numpy()
    n, m = approvals.shape

    if not isinstance(k, (int, np.integer)) or not 1 <= k <= m:
        raise ValueError(f"k must be an integer between 1 and {m}.")

    if n == 0 or not approvals.any(axis=1).all():
        raise ValueError("Full representation is impossible for this discussion.")

    progress("Computing voting similarities...")

    distances = preference_distances(discussion)

    radius = n
    rows = []

    progress("Optimizing representative selection...")

    while radius >= 0:
        indices = solve_with_progress(approvals, distances, k, radius)

        if indices is None:
            break

        committee = discussion.votes.columns[indices].tolist()

        r = represented(discussion, committee)
        a = agreement(discussion, committee)
        g = gap(discussion, committee)
        h = harmonic_score(a, g)

        actual_radius = round(g * n)

        if len(committee) != k or r != 100 or actual_radius > radius:
            raise RuntimeError("The committee violates a constraint.")

        rows.append({
            "k": k,
            "committee": committee,
            "represented": r,
            "agreement": a,
            "gap": g,
            "harmonic": h,
        })

        print(
            f"Iteration: {len(rows)} | "
            f"Agreement: {a:.4f} | "
            f"Gap: {g:.6f} | "
            f"Harmonic: {h:.6f}"
        )

        if len(rows) % PROGRESS_INTERVAL == 0:
            progress(f"    {len(rows)} candidate committees evaluated")

        radius = actual_radius - 1

    if not rows:
        raise ValueError(f"No fully representative committee exists for k={k}.")

    if len(rows) % PROGRESS_INTERVAL != 0:
        progress(f"    {len(rows)} candidate committees evaluated")

    frontier = pd.DataFrame(rows)
    frontier = frontier.drop_duplicates("agreement", keep="last")

    return frontier.sort_values("gap").reset_index(drop=True)


def save_frontier(discussion, frontier, k):
    directory = OUTPUT_DIR / discussion.name / f"k_{k}"
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / "pareto_frontier.json"

    result = {
        "version": CACHE_VERSION,
        "discussion": discussion.name,
        "signature": discussion_signature(discussion),
        "k": k,
        "solutions": frontier.to_dict(orient="records")
    }

    temporary_path = path.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    temporary_path.replace(path)

    print(f"Pareto frontier saved in: {path}")


def load_frontier(discussion, k):
    directory = OUTPUT_DIR / discussion.name / f"k_{k}"
    path = directory / "pareto_frontier.json"

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, UnicodeDecodeError):
        print("Invalid cached frontier.")
        return None

    if not isinstance(data, dict):
        return None

    if (
        data.get("version") != CACHE_VERSION
        or data.get("discussion") != discussion.name
        or data.get("k") != k
        or data.get("signature") != discussion_signature(discussion)
    ):
        print("Cached frontier does not match the current discussion.")
        return None

    solutions = data.get("solutions")

    if not isinstance(solutions, list) or not solutions:
        return None

    required_columns = {
        "k",
        "committee",
        "represented",
        "agreement",
        "gap",
        "harmonic"
    }

    if any(
        not isinstance(row, dict)
        or not required_columns.issubset(row)
        for row in solutions
    ):
        return None

    proposal_ids = set(discussion.proposals.index)

    for row in solutions:
        committee = row["committee"]

        if (
            row["k"] != k
            or not isinstance(committee, list)
            or len(committee) != k
            or not all(isinstance(pid, str) for pid in committee)
            or len(set(committee)) != k
            or not set(committee).issubset(proposal_ids)
        ):
            return None

    print(f"Loading Pareto frontier from: {path}")

    return pd.DataFrame(solutions)


def get_frontier(discussion, k):
    frontier = load_frontier(discussion, k)

    if frontier is not None:
        progress("Loading previously computed solutions...")
        return frontier

    progress("Checking representation requirements...")

    validate_k(discussion, k)

    frontier = pareto_frontier(discussion, k)

    save_frontier(discussion, frontier, k)

    return frontier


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
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    args = parser.parse_args()

    start_time = time.monotonic()

    discussion = Discussion(DATA_DIR / args.discussion)

    print(f"Discussion: {discussion.name}")
    print(f"Participants: {len(discussion.votes)}")
    print(f"Proposals: {len(discussion.proposals)}")
    print(f"Committee size: {args.k}")

    frontier = get_frontier(discussion, args.k)

    print("\nPareto frontier\n")
    print(frontier.drop(columns="committee").to_string(index=False))

    committee = harmonic_committee(frontier)

    r = represented(discussion, committee)
    a = agreement(discussion, committee)
    g = gap(discussion, committee)

    if r != 100:
        raise RuntimeError("The selected committee is not fully representative.")

    print("\nHarmonic committee")
    print(f"Proposal IDs: {committee}")
    print(f"Represented: {r:.2f}%")
    print(f"Agreement: {a:.2f}%")
    print(f"Gap: {g:.4f}")

    save_committee(discussion, frontier)

    elapsed = time.monotonic() - start_time

    progress(f"Participants represented: {r:g}%")
    progress(f"Average approval: {a:.2f}%")
    progress(f"Completed in {elapsed:.1f}s")