"""Paired bootstrap significance tests for the TF-IDF augmentation effects (CPU only).

Usage:
    python src/significance.py --data-dir data --out results/significance_tests_tfidf.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import (RUN_SEEDS, conditions, load_dataset, make_aug_train, make_rule_aug_train,
                    make_test_sets, split, variant_maps)
from run_experiments import TFIDF_MODELS, make_tfidf

DATASET_NAMES = {"ruwv": "RUWV-NSR", "uci": "UCI"}
TEST_CONDS = ["clean", "seen_A_mild_100", "unseen_B_mild_100"]
COMPARISONS = [("dictionary", "normal"), ("rule-based", "normal"), ("rule-based", "dictionary")]


def paired_bootstrap(y, pa, pb, n_boot=1000, seed=0):
    """Macro-F1(pa) - Macro-F1(pb) on the same test items.
    Returns the difference, a 95% CI and the one-sided p-value (share of resamples with diff <= 0)."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    n = len(y)
    base = f1_score(y, pa, average="macro") - f1_score(y, pb, average="macro")
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = f1_score(y[idx], pa[idx], average="macro") - f1_score(y[idx], pb[idx], average="macro")
    return base, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), (diffs <= 0).mean()


def run(dataset, data_dir):
    df = load_dataset(dataset, data_dir)
    train_df, _, test_df = split(df)
    full, map_a, map_b = variant_maps(data_dir)
    conds = conditions(full, map_a, map_b)
    rows = []
    for seed in RUN_SEEDS:
        ts = make_test_sets(test_df, seed, conds)
        trains = {"normal": train_df, "dictionary": make_aug_train(train_df, seed, map_a),
                  "rule-based": make_rule_aug_train(train_df, seed)}
        for mname in TFIDF_MODELS:
            preds = {k: {} for k in trains}
            for k, d in trains.items():
                m = make_tfidf(mname, seed).fit(d["roman_urdu"], d["label"])
                for cond in TEST_CONDS:
                    preds[k][cond] = m.predict(ts[cond][0])
            for a, b in COMPARISONS:
                for cond in TEST_CONDS:
                    diff, lo, hi, p = paired_bootstrap(test_df["label"], preds[a][cond], preds[b][cond], seed=seed)
                    rows.append({"dataset": DATASET_NAMES[dataset], "seed": seed, "model": mname,
                                 "comparison": f"{a} vs {b}", "condition": cond, "delta_f1": diff,
                                 "ci_low": lo, "ci_high": hi, "p_one_sided": p})
        print(f"  {DATASET_NAMES[dataset]}: seed {seed} done")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/significance_tests_tfidf.csv")
    args = ap.parse_args()
    rows = run("ruwv", args.data_dir) + run("uci", args.data_dir)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
