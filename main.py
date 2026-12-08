from sentence_transformers import SentenceTransformer

from data_loader import build_stratified_split, discover_and_load
from evaluation import (
    compute_baselines,
    eval_for_lambda,
    print_evaluation_report,
    run_lambda_sweep,
)
from router import embed_and_route, fit_centroid_router

# ---------------- CONFIGURATION ----------------
BENCH_DIR = "../results/bench"
POOL = "flagship"          # Choose "small" (20 lightweight models) or "flagship" (13 frontier models)
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
NUM_CENTROIDS = 128        # Try 32, 64, or 128 when using all datasets
SPLIT_RATIO = 0.8
SEED = 42
lam = 0.0
LAMBDAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
# -----------------------------------------------


def main():
    print(f"Auto-discovering all datasets for POOL='{POOL}'...")
    datasets, models, queries, scores, costs = discover_and_load(BENCH_DIR, POOL)
    print(f"Loaded {len(datasets)} dataset splits:")
    for d in datasets:
        print(f"  - {d}")
    print(f"Found {len(models)} common models across all {len(datasets)} splits.")

    embedder = SentenceTransformer(EMBED_MODEL)

    # 1. Stratified Train/Test Split per dataset
    active_datasets, train_items, test_items = build_stratified_split(
        datasets, models, queries, scores, SPLIT_RATIO, SEED
    )

    # 2. Batch-Embed Training Queries & Fit K-Means
    centroid_matrix, cluster_stats, max_cost_by_cluster = fit_centroid_router(
        embedder, train_items, models, scores, costs, NUM_CENTROIDS, SEED
    )

    # 3. Batch-Embed Test Queries & Route via Cosine Similarity
    pred_clusters, latencies_ms = embed_and_route(embedder, test_items, centroid_matrix)

    # 4. Compute Baselines (Random, Best Single, Oracle)
    baselines = compute_baselines(active_datasets, test_items, models, scores, costs)

    # 5. Evaluate Router for target cost weight lambda
    res = eval_for_lambda(
        lam,
        cluster_stats,
        max_cost_by_cluster,
        test_items,
        pred_clusters,
        active_datasets,
        scores,
        costs,
        baselines,
    )
    print_evaluation_report(
        POOL, NUM_CENTROIDS, lam, active_datasets, test_items, baselines, res, latencies_ms
    )

    # 6. Performance-Cost Sweep across user-controlled lambda values
    run_lambda_sweep(
        LAMBDAS,
        cluster_stats,
        max_cost_by_cluster,
        test_items,
        pred_clusters,
        active_datasets,
        scores,
        costs,
        baselines,
    )


if __name__ == "__main__":
    main()