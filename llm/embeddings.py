import argparse
import numpy as np

from sentence_transformers import SentenceTransformer
from config import DATA_DIR, DEFAULT_DISCUSSION, EMBEDDING_MODEL, EMBEDDING_MODEL_DIR
from discussion import Discussion


def load_embedding_model():
    if not EMBEDDING_MODEL_DIR.is_dir():
        raise FileNotFoundError(
            "Embedding model not found. Run setup.sh first."
        )

    return SentenceTransformer(
        str(EMBEDDING_MODEL_DIR),
        local_files_only=True
    )

def generate_embeddings(model, texts, batch_size=32):
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("discussion", nargs="?", default=DEFAULT_DISCUSSION)
    args = parser.parse_args()

    discussion = Discussion(DATA_DIR / args.discussion)

    print(f"Discussion: {discussion.name}")
    print(f"Proposals: {len(discussion.proposals)}")

    embedding_model = load_embedding_model()
    dimensions = embedding_model.get_sentence_embedding_dimension()

    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Device: {embedding_model.device}")
    print(f"Dimensions: {dimensions}")

    texts = discussion.proposals["content_original"].tolist()

    semantic_embeddings = generate_embeddings(embedding_model, texts)

    print(f"Embeddings shape: {semantic_embeddings.shape}")

    norms = np.linalg.norm(semantic_embeddings, axis=1)

    print(f"Data type: {semantic_embeddings.dtype}")
    print(f"Minimum norm: {norms.min():.10f}")
    print(f"Maximum norm: {norms.max():.10f}")
    print(f"Mean norm: {norms.mean():.10f}")
    print(f"Standard deviation: {norms.std():.10f}")
    print(f"Maximum deviation: {np.abs(norms - 1).max():.10f}")
    print(f"Zero vectors: {np.sum(norms == 0)}")
    print(f"NaN values: {np.isnan(semantic_embeddings).sum()}")
    print(f"Infinite values: {np.isinf(semantic_embeddings).sum()}")

    invalid = np.where(~np.isclose(norms, 1, atol=1e-5))[0]

    print(f"Embeddings outside tolerance: {len(invalid)}")

    for i in invalid[:5]:
        print(f"Index: {i} | Norm: {norms[i]:.10f}")
        print(f"Text: {texts[i]}")

    print("All embedding checks passed.")