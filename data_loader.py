import glob
import json
import os
from collections import defaultdict
import numpy as np

SMALL_ANCHOR = "Qwen3-8B"
FLAGSHIP_ANCHOR = "claude-sonnet-4"
FLAGSHIP_SKIP_SPLITS = {"hle/subset_500", "mmlupro/test_1000", "simpleqa/subset_500"}


def discover_and_load(bench_dir, pool="small"):
    """
    Scans results/bench/<dataset>/<split>/ and automatically loads every
    dataset split belonging to the chosen model pool.
    """
    anchor = SMALL_ANCHOR if pool == "small" else FLAGSHIP_ANCHOR
    min_models = 18 if pool == "small" else 12

    queries = defaultdict(dict)
    scores = defaultdict(lambda: defaultdict(dict))
    costs = defaultdict(lambda: defaultdict(dict))
    split_models = defaultdict(set)

    # First pass: inspect all dataset/split folders
    for ds in sorted(os.listdir(bench_dir)):
        ds_path = os.path.join(bench_dir, ds)  # benchmark path.
        if not os.path.isdir(ds_path):
            continue
        for split_name in sorted(os.listdir(ds_path)):
            split_path = os.path.join(ds_path, split_name)  # split path
            if not os.path.isdir(split_path):
                continue

            json_files = sorted(glob.glob(os.path.join(split_path, "**", "*.json"), recursive=True))
            if not json_files:
                continue

            # Quickly check which models exist in this split
            found_models = {}
            for jf in json_files:
                model_dir = os.path.basename(os.path.dirname(jf))  # model_dir is model name and jf is complete path to json file.
                found_models[model_dir] = jf  # latest timestamp wins because sorted()

            if anchor not in found_models or len(found_models) < min_models:
                continue

            ds_key = f"{ds}/{split_name}"
            if pool == "flagship" and ds_key in FLAGSHIP_SKIP_SPLITS:
                continue
            for _, jf in sorted(found_models.items()):
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("demo", False):
                    continue
                if "records" not in data or not data["records"]:
                    continue

                model_name = data.get("model_name") or os.path.basename(os.path.dirname(jf))
                split_models[ds_key].add(model_name)
                for rec in data["records"]:
                    idx = rec["index"]
                    raw_q = rec.get("origin_query") or rec.get("prompt") or ""
                    queries[ds_key][idx] = raw_q if isinstance(raw_q, str) else str(raw_q)
                    scores[ds_key][model_name][idx] = float(rec.get("score") or 0.0)
                    costs[ds_key][model_name][idx] = float(rec.get("cost") or 0.0)

    valid_datasets = sorted(split_models.keys())
    if not valid_datasets:
        raise RuntimeError(f"No matching dataset splits found for pool='{pool}' in {bench_dir}")

    common_models = sorted(set.intersection(*(split_models[d] for d in valid_datasets)))
    if not common_models:
        raise RuntimeError("No common models found across discovered splits.")

    return valid_datasets, common_models, queries, scores, costs


def build_stratified_split(datasets, models, queries, scores, split_ratio, seed):
    """Performs a stratified train/test split per dataset over common query indices."""
    rng = np.random.default_rng(seed)
    train_items = []
    test_items = []
    active_datasets = []

    for ds_key in datasets:
        common_indices = sorted(
            set.intersection(*(set(scores[ds_key][m].keys()) for m in models))
        )
        if len(common_indices) < 2:
            print(f"[Warning] Skipping {ds_key}: too few common queries ({len(common_indices)})")
            continue

        perm = rng.permutation(common_indices)
        split = int(len(perm) * split_ratio)
        train_idx, test_idx = perm[:split], perm[split:]
        active_datasets.append(ds_key)

        for i in train_idx:
            train_items.append((ds_key, i, queries[ds_key][i]))
        for i in test_idx:
            test_items.append((ds_key, i, queries[ds_key][i]))

    return active_datasets, train_items, test_items