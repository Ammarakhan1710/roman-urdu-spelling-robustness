"""Write the clean and perturbed test sets (benchmark release) as CSV files.

One file per dataset and seed; each row is one test text with its gold label and
one column per test condition.

Usage:
    python src/export_test_sets.py --data-dir data --out perturbed_test_sets
"""
import argparse
import os

import pandas as pd

from common import RUN_SEEDS, conditions, load_dataset, make_test_sets, split, variant_maps

NAMES = {"ruwv": "ruwv_nsr", "uci": "uci"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="perturbed_test_sets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    full, map_a, map_b = variant_maps(args.data_dir)
    conds = conditions(full, map_a, map_b)
    for ds in ["ruwv", "uci"]:
        _, _, test_df = split(load_dataset(ds, args.data_dir))
        for seed in RUN_SEEDS:
            sets = make_test_sets(test_df, seed, conds)
            out = pd.DataFrame({"id": range(len(test_df)), "label": test_df["label"]})
            for name, (texts, _) in sets.items():
                out[name] = texts
            path = os.path.join(args.out, f"{NAMES[ds]}_test_seed{seed}.csv")
            out.to_csv(path, index=False, encoding="utf-8")
            print("saved", path, out.shape)


if __name__ == "__main__":
    main()
