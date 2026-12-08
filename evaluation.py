from collections import Counter, defaultdict
import numpy as np


def compute_baselines(active_datasets, test_items, models, scores, costs):
    """Computes Random, Best Single Model, and Oracle baselines across active datasets."""
    random_acc_by_ds = {}
    oracle_acc_by_ds = {}
    model_acc_by_ds = defaultdict(dict)
    model_cost_by_ds = defaultdict(dict)

    for ds_key in active_datasets:
        ds_test_indices = [idx for d, idx, _ in test_items if d == ds_key]
        random_acc_by_ds[ds_key] = np.mean([
            np.mean([scores[ds_key][m][i] for m in models]) for i in ds_test_indices
        ])
        oracle_acc_by_ds[ds_key] = np.mean([
            max(scores[ds_key][m][i] for m in models) for i in ds_test_indices
        ])
        for m in models:
            model_acc_by_ds[m][ds_key] = np.mean([scores[ds_key][m][i] for i in ds_test_indices])
            model_cost_by_ds[m][ds_key] = np.mean([costs[ds_key][m][i] for i in ds_test_indices])

    best_single_model = max(
        models, key=lambda m: np.mean([model_acc_by_ds[m][d] for d in active_datasets])
    )
    best_single_avg = float(np.mean([model_acc_by_ds[best_single_model][d] for d in active_datasets]))
    best_single_avg_cost = float(np.mean([model_cost_by_ds[best_single_model][d] for d in active_datasets]))
    oracle_avg = float(np.mean(list(oracle_acc_by_ds.values())))

    return {
        "random_acc_by_ds": random_acc_by_ds,
        "oracle_acc_by_ds": oracle_acc_by_ds,
        "model_acc_by_ds": model_acc_by_ds,
        "model_cost_by_ds": model_cost_by_ds,
        "best_single_model": best_single_model,
        "best_single_avg": best_single_avg,
        "best_single_avg_cost": best_single_avg_cost,
        "oracle_avg": oracle_avg,
    }


def eval_for_lambda(
    l_val,
    cluster_stats,
    max_cost_by_cluster,
    test_items,
    pred_clusters,
    active_datasets,
    scores,
    costs,
    baselines,
):
    """Evaluates the centroid router for a given cost weight lambda."""
    best_single_model = baselines["best_single_model"]
    best_single_avg_cost = baselines["best_single_avg_cost"]
    random_acc_by_ds = baselines["random_acc_by_ds"]
    oracle_acc_by_ds = baselines["oracle_acc_by_ds"]
    model_acc_by_ds = baselines["model_acc_by_ds"]

    c2m = {
        k: max(
            stats,
            key=lambda m: stats[m][0] - l_val * (stats[m][1] / max_cost_by_cluster[k]),
        )
        for k, stats in cluster_stats.items()
    }

    r_scores = defaultdict(list)
    r_costs = defaultdict(list)
    chosen_counts = Counter()
    for (ds_key, idx, _), pred_c in zip(test_items, pred_clusters):
        m = c2m[int(pred_c)]
        chosen_counts[m] += 1
        r_scores[ds_key].append(scores[ds_key][m][idx])
        r_costs[ds_key].append(costs[ds_key][m][idx])

    r_acc_by_ds = {d: float(np.mean(r_scores[d])) for d in active_datasets}
    acc = float(np.mean(list(r_acc_by_ds.values())))
    cost = float(np.mean([np.mean(r_costs[d]) for d in active_datasets]))
    gain_r = float(np.mean([
        (r_acc_by_ds[d] / random_acc_by_ds[d]) - 1
        for d in active_datasets if random_acc_by_ds[d] > 0
    ]))
    gain_b = float(np.mean([
        (r_acc_by_ds[d] / model_acc_by_ds[best_single_model][d]) - 1
        for d in active_datasets if model_acc_by_ds[best_single_model][d] > 0
    ]))
    gap_o = float(np.mean([
        1 - (r_acc_by_ds[d] / oracle_acc_by_ds[d])
        for d in active_datasets if oracle_acc_by_ds[d] > 0
    ]))
    cost_save = 1.0 - (cost / best_single_avg_cost) if best_single_avg_cost > 0 else 0.0

    return {
        "acc": acc,
        "cost": cost,
        "gain_r": gain_r,
        "gain_b": gain_b,
        "gap_o": gap_o,
        "cost_save": cost_save,
        "acc_by_ds": r_acc_by_ds,
        "chosen_counts": chosen_counts,
    }


def print_evaluation_report(
    pool, num_centroids, lam, active_datasets, test_items, baselines, res, latencies_ms
):
    """Prints main evaluation metrics, per-dataset breakdown, and model routing counts."""
    best_single_model = baselines["best_single_model"]
    best_single_avg = baselines["best_single_avg"]
    oracle_avg = baselines["oracle_avg"]
    model_acc_by_ds = baselines["model_acc_by_ds"]

    print(f"\n================ EVALUATION RESULTS (POOL={pool}, K={num_centroids}, lam={lam}) ================")
    print(f"Datasets Used     : {len(active_datasets)} splits ({len(test_items)} test queries)")
    print(f"Best Single Model : {best_single_model} ({best_single_avg:.2%})")
    print(f"Oracle Accuracy   : {oracle_avg:.2%}")
    print(f"Centroid Router   : {res['acc']:.2%}")
    print(f"Gain@R (vs Random): {res['gain_r']:+.2%}")
    print(f"Gain@B (vs Best)  : {res['gain_b']:+.2%}")
    print(f"Gap@O (to Oracle) : {res['gap_o']:.2%} (lower is better)")
    print(f"CostSave vs Best  : {res['cost_save']:+.2%}")
    print(f"Avg Route Latency : {np.mean(latencies_ms):.3f} ms/query")

    print("\n--- Per-Dataset Accuracy (Router vs Best Single) ---")
    for d in active_datasets:
        r_acc = res["acc_by_ds"][d]
        b_acc = model_acc_by_ds[best_single_model][d]
        print(f"  {d:26s}: Router {r_acc:.2%} vs BestSingle {b_acc:.2%} ({r_acc - b_acc:+.2%})")

    print("\n--- Test Queries Routed Per Model ---")
    for m, cnt in res["chosen_counts"].most_common():
        print(f"  {m:35s}: {cnt:4d} ({cnt / len(test_items):.1%})")


def run_lambda_sweep(
    lambdas,
    cluster_stats,
    max_cost_by_cluster,
    test_items,
    pred_clusters,
    active_datasets,
    scores,
    costs,
    baselines,
):
    """Runs and prints the performance-cost sweep and Pareto-optimal lambdas."""
    best_single_avg = baselines["best_single_avg"]
    sweep = []

    print("\n--- Performance-Cost Sweep ---")
    print(f"  {'lambda':>6s} | {'Acc':>7s} | {'AvgCost':>9s} | {'Gain@B':>8s} | {'CostSave':>8s}")
    for l_val in lambdas:
        r = eval_for_lambda(
            l_val,
            cluster_stats,
            max_cost_by_cluster,
            test_items,
            pred_clusters,
            active_datasets,
            scores,
            costs,
            baselines,
        )
        sweep.append((l_val, r["acc"], r["cost"], r["gain_b"], r["cost_save"]))
        print(f"  {l_val:6.2f} | {r['acc']:6.2%} | ${r['cost']:8.5f} | {r['gain_b']:+7.2%} | {r['cost_save']:+7.2%}")

    best_pt = max(sweep, key=lambda x: x[1])
    perf_gain = (best_pt[1] / best_single_avg) - 1 if best_single_avg > 0 else 0.0
    valid_pts = [x for x in sweep if x[1] >= best_single_avg]
    max_cost_save = max((x[4] for x in valid_pts), default=0.0)
    pareto = [
        p for p in sweep
        if not any((q[1] >= p[1] and q[2] <= p[2]) and (q[1] > p[1] or q[2] < p[2]) for q in sweep)
    ]
    print(f"\nPerfGain (vs Best Single)        : {perf_gain:+.2%} (at lambda={best_pt[0]})")
    print(f"CostSave (at >= Best Single Acc) : {max_cost_save:+.2%}")
    print(f"Pareto-optimal lambdas           : {[p[0] for p in pareto]}")
