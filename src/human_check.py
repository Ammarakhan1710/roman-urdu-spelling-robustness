"""Human check of perturbed texts.

  sample:  build 150 (original, perturbed) pairs from both test sets, as a blind sheet
           (no method or label shown) and a separate answer key.
  analyse: summarise an annotated sheet per method and compare methods with Fisher's exact test.

Usage:
    python src/human_check.py sample  --data-dir data --out human_check
    python src/human_check.py analyse --annotated human_check/human_check_40_annotated.csv
"""
import argparse
import os
import random

import pandas as pd

from common import load_dataset, perturb, rule_perturb, split, variant_maps

QUESTIONS = ["same_meaning (1/0)", "same_sentiment (1/0)", "spelling_looks_natural (1/0)", "grammar_changed (1/0)"]


def sample(data_dir, out):
    os.makedirs(out, exist_ok=True)
    full, _, _ = variant_maps(data_dir)
    tests = {"RUWV-NSR": split(load_dataset("ruwv", data_dir))[2], "UCI": split(load_dataset("uci", data_dir))[2]}
    rows = []
    for dname, te in tests.items():
        # short, readable comments (5-25 words); per dataset 38 dictionary + 37 rule-based pairs
        pool = te[te["roman_urdu"].str.split().str.len().between(5, 25)].sample(frac=1, random_state=2026)
        picked = {"dictionary": 0, "rule-based": 0}
        target = {"dictionary": 38, "rule-based": 37}
        for i, (text, label) in enumerate(zip(pool["roman_urdu"], pool["label"])):
            method = "dictionary" if picked["dictionary"] < target["dictionary"] and i % 2 == 0 else "rule-based"
            if picked[method] >= target[method]:
                method = "dictionary" if method == "rule-based" else "rule-based"
            if picked[method] >= target[method]:
                break
            new = (perturb(text, 1.0, "mild", 777 + i, full)[0] if method == "dictionary"
                   else rule_perturb(text, 0.5, 777 + i))
            if new == text:
                continue
            rows.append({"dataset": dname, "method": method, "gold_label": label, "original": text, "changed": new})
            picked[method] += 1
    pairs = pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)
    pairs.insert(0, "id", range(1, len(pairs) + 1))
    sheet = pairs[["id", "original", "changed"]].copy()
    for q in QUESTIONS:
        sheet[q] = ""
    sheet["notes"] = ""
    sheet.to_csv(os.path.join(out, "human_check_sheet.csv"), index=False, encoding="utf-8-sig")
    pairs.to_csv(os.path.join(out, "human_check_key.csv"), index=False, encoding="utf-8-sig")
    print("pairs:", pairs.groupby(["dataset", "method"]).size().to_dict())


def analyse(path):
    from scipy.stats import fisher_exact
    d = pd.read_csv(path)
    d[QUESTIONS] = d[QUESTIONS].apply(pd.to_numeric, errors="coerce")
    print("Share judged 'yes' (%):")
    print((d.groupby("method")[QUESTIONS].mean() * 100).round(0).to_string())
    print("\nCounts:")
    print(d.groupby("method")[QUESTIONS].agg(["sum", "count"]).to_string())
    print("\nPer dataset (%):")
    print((d.groupby(["dataset", "method"])[QUESTIONS].mean() * 100).round(0).to_string())
    print("\nFisher's exact test, dictionary vs rule-based (two-sided):")
    for q in QUESTIONS:
        t = d.groupby("method")[q].agg(["sum", "count"])
        table = [[t.loc[m, "sum"], t.loc[m, "count"] - t.loc[m, "sum"]] for m in ["dictionary", "rule-based"]]
        print(f"  {q}: p = {fisher_exact(table)[1]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sample", "analyse"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="human_check")
    ap.add_argument("--annotated", default="human_check/human_check_40_annotated.csv")
    args = ap.parse_args()
    if args.mode == "sample":
        sample(args.data_dir, args.out)
    else:
        analyse(args.annotated)


if __name__ == "__main__":
    main()
