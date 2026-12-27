import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DATA_DIR, DEFAULT_DISCUSSION, EMBEDDINGS_DIR
from discussion import Discussion
from llm.embeddings import load_embedding_model, generate_embeddings


DIM = 32
EPOCHS = 1000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
SEED = 42


def load_semantic_embeddings(discussion):
    directory = EMBEDDINGS_DIR / discussion.name
    directory.mkdir(parents=True, exist_ok=True)

    embeddings_path = directory / "semantic.npy"
    ids_path = directory / "proposal_ids.npy"

    proposal_ids = discussion.proposals.index.to_numpy(dtype=str)

    if embeddings_path.exists() and ids_path.exists():
        saved_ids = np.load(ids_path)

        if np.array_equal(proposal_ids, saved_ids):
            print("Loading existing semantic embeddings.")
            return np.load(embeddings_path)

        raise ValueError("Stored proposal IDs do not match the discussion.")

    print("Generating semantic embeddings.")

    model = load_embedding_model()
    texts = discussion.proposals["content_original"].tolist()

    embeddings = generate_embeddings(model, texts)

    np.save(embeddings_path, embeddings)
    np.save(ids_path, proposal_ids)

    return embeddings


def compute_anchors(embeddings, approvals):
    counts = approvals.sum(dim=1, keepdim=True)
    anchors = (approvals.float() @ embeddings) / counts

    return anchors


def sample_pairs(approvals, rejections):
    n, m = approvals.shape

    indices = torch.arange(m, device=approvals.device).expand(n, m)

    positive_samples = torch.multinomial(
        approvals.float(), m, replacement=True
    )

    negative_samples = torch.multinomial(
        rejections.float(), m, replacement=True
    )

    positive_indices = torch.where(approvals, indices, positive_samples)
    negative_indices = torch.where(rejections, indices, negative_samples)

    return positive_indices, negative_indices


def compute_loss(proposals, citizens, positive_indices,
                 negative_indices, counts, leave_one_out):

    positive = proposals[positive_indices]
    negative = proposals[negative_indices]

    anchors = citizens.unsqueeze(1)

    if leave_one_out:
        counts = counts.unsqueeze(-1)
        anchors = (counts * anchors - positive) / (counts - 1)

    positive_utility = -((anchors - positive) ** 2).sum(dim=-1)
    negative_utility = -((anchors - negative) ** 2).sum(dim=-1)

    return F.softplus(negative_utility - positive_utility).mean()


def train_projection(discussion, semantic_embeddings,
                     dim=DIM, epochs=EPOCHS, leave_one_out=True):

    torch.manual_seed(SEED)

    embeddings = torch.tensor(semantic_embeddings, dtype=torch.float32)
    votes = torch.tensor(discussion.votes.to_numpy(), dtype=torch.int8)

    approvals = votes == 1
    rejections = votes == -1

    minimum_approvals = 2 if leave_one_out else 1

    valid = (
        (approvals.sum(dim=1) >= minimum_approvals)
        & rejections.any(dim=1)
    )

    if not valid.any():
        raise ValueError("No valid participants for training.")

    approvals = approvals[valid]
    rejections = rejections[valid]

    counts = approvals.sum(dim=1, keepdim=True)
    anchors = compute_anchors(embeddings, approvals)

    projection = nn.Linear(
        embeddings.shape[1],
        dim,
        bias=False
    )

    optimizer = torch.optim.AdamW(
        projection.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    print(f"Training participants: {len(anchors)}")
    print(f"Projection dimensions: {dim}")
    print(f"Leave-one-out: {leave_one_out}")

    for epoch in range(epochs):

        optimizer.zero_grad()

        proposals = projection(embeddings)
        citizens = projection(anchors)

        positive_indices, negative_indices = sample_pairs(
            approvals, rejections
        )

        loss = compute_loss(
            proposals,
            citizens,
            positive_indices,
            negative_indices,
            counts,
            leave_one_out
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Loss: {loss.item():.6f}")

    with torch.no_grad():
        learned_embeddings = projection(embeddings).numpy()
        projection_matrix = projection.weight.T.numpy().copy()

    return learned_embeddings, projection_matrix


def save_projection(discussion, learned_embeddings,
                    projection_matrix, leave_one_out=True):

    method = "leave_one_out" if leave_one_out else "full_anchor"

    directory = EMBEDDINGS_DIR / discussion.name / method
    directory.mkdir(parents=True, exist_ok=True)

    np.save(directory / "learned.npy", learned_embeddings)
    np.save(directory / "projection.npy", projection_matrix)

    print(f"Projection saved in: {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("discussion", nargs="?", default=DEFAULT_DISCUSSION)
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--full-anchor", action="store_true")
    args = parser.parse_args()

    leave_one_out = not args.full_anchor

    discussion = Discussion(DATA_DIR / args.discussion)

    print(f"Discussion: {discussion.name}")
    print(f"Participants: {len(discussion.votes)}")
    print(f"Proposals: {len(discussion.proposals)}")

    semantic_embeddings = load_semantic_embeddings(discussion)

    print(f"Semantic embeddings: {semantic_embeddings.shape}")

    learned_embeddings, projection_matrix = train_projection(
        discussion,
        semantic_embeddings,
        dim=args.dim,
        epochs=args.epochs,
        leave_one_out=leave_one_out
    )

    print(f"Learned embeddings: {learned_embeddings.shape}")
    print(f"Projection matrix: {projection_matrix.shape}")

    assert learned_embeddings.shape == (len(discussion.proposals), args.dim)
    assert projection_matrix.shape == (semantic_embeddings.shape[1], args.dim)
    assert np.isfinite(learned_embeddings).all()
    assert np.isfinite(projection_matrix).all()

    save_projection(
        discussion,
        learned_embeddings,
        projection_matrix,
        leave_one_out
    )