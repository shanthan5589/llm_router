import time
import numpy as np
from sklearn.cluster import KMeans


def fit_centroid_router(embedder, train_items, models, scores, costs, num_centroids, seed):
    """Batch-embeds training queries, fits K-Means, and aggregates per-cluster model stats."""
    print(f"\nEmbedding {len(train_items)} training queries (batched)...")
    train_texts = [q_text for _, _, q_text in train_items]
    train_embs = embedder.encode(
        train_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    )

    print(f"Fitting KMeans (K={num_centroids})...")
    kmeans = KMeans(n_clusters=num_centroids, random_state=seed, n_init=10)
    cluster_labels = kmeans.fit_predict(train_embs)

    centroid_matrix = kmeans.cluster_centers_  # shape (num_centroids, embedding_dim)
    centroid_matrix = centroid_matrix / np.linalg.norm(centroid_matrix, axis=1, keepdims=True)  # shape (num_centroids, embedding_dim)

    global_stats = {
        m: (
            float(np.mean([scores[d][m][i] for d, i, _ in train_items])),
            float(np.mean([costs[d][m][i] for d, i, _ in train_items])),
        )
        for m in models
    }

    cluster_stats = {}
    for k in range(num_centroids):
        member_indices = np.where(cluster_labels == k)[0]
        if len(member_indices) == 0:
            cluster_stats[k] = global_stats
            continue
        members = [train_items[pos] for pos in member_indices]
        cluster_stats[k] = {
            m: (
                float(np.mean([scores[d][m][i] for d, i, _ in members])),
                float(np.mean([costs[d][m][i] for d, i, _ in members])),
            )
            for m in models
        }

    max_cost_by_cluster = {
        k: (max(c for _, c in stats.values()) or 1.0)
        for k, stats in cluster_stats.items()
    }

    return centroid_matrix, cluster_stats, max_cost_by_cluster


def embed_and_route(embedder, test_items, centroid_matrix):
    """Batch-embeds test queries, benchmarks single-query latency, and assigns nearest centroids."""
    print(f"Embedding {len(test_items)} test queries (batched)...")
    test_texts = [q_text for _, _, q_text in test_items]
    test_embs = embedder.encode(
        test_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    )

    # Measure true single-query latency on a 200-query sample
    sample_n = min(200, len(test_texts))
    latencies_ms = []
    for q_text in test_texts[:sample_n]:
        t0 = time.perf_counter()
        q_emb = embedder.encode(q_text, normalize_embeddings=True, show_progress_bar=False)  # (embedding_dim,)
        _ = int(np.argmax(centroid_matrix @ q_emb))  # (num_centroids, embedding_dim) @ (embedding_dim,) -> (num_centroids,)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Vectorized cosine similarity for all test queries at once
    all_sims = test_embs @ centroid_matrix.T  # (test_queries, n_embed) @ (n_embed, num_centroids) -> (test_queries, num_centroids)
    pred_clusters = np.argmax(all_sims, axis=1)  # (test_queries,)

    return pred_clusters, latencies_ms