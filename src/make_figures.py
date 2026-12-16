"""Paper figures (Figures 1-2) and summary tables from the two results files.

Usage:
    python src/make_figures.py --results results --out figures
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="figures")
cli = ap.parse_args()

OUT = cli.out; os.makedirs(OUT, exist_ok=True)
DATASETS = {"RUWV-NSR (5 classes)": os.path.join(cli.results, "final_results_ruwv.csv"),
            "UCI (3 classes)": os.path.join(cli.results, "final_results_uci.csv")}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
INK, GRID = "#191919", "#e6e6e6"
# (model, training) used as each model's main baseline
MAIN = [("Word TF-IDF + SVM", "normal", "Word TF-IDF", "#257de0", "o"),
        ("Char TF-IDF + SVM", "normal", "Char TF-IDF", "#f47230", "s"),
        ("XLM-RoBERTa", "duplicated (control)", "XLM-R (control)", "#00b894", "^"),
        ("Qwen2.5-3B (zero-shot)", "zero-shot", "Qwen2.5-3B (zero-shot)", "#f2a600", "D")]
BASE = {"Word TF-IDF + SVM": "normal", "Char TF-IDF + SVM": "normal", "XLM-RoBERTa": "duplicated (control)"}
COND_ORDER = ["clean", "mild_25", "mild_50", "mild_100", "heavy_25", "heavy_50", "heavy_100",
              "seen_A_mild_100", "unseen_B_mild_100"]

res = {name: pd.read_csv(path) for name, path in DATASETS.items()}

# ---------- Table 1: mean ± std for every model / training / condition ----------
rows = []
for name, r in res.items():
    g = r.groupby(["model", "training", "condition"]).macro_f1.agg(["mean", "std", "count"]).reset_index()
    g.insert(0, "dataset", name); rows.append(g)
t1 = pd.concat(rows)
t1["condition"] = pd.Categorical(t1["condition"], COND_ORDER, ordered=True)
t1 = t1.sort_values(["dataset", "model", "training", "condition"])
t1.to_csv(os.path.join(OUT, "table1_macro_f1_mean_std.csv"), index=False)

# ---------- Table 2: paired augmentation effects (augmented - baseline, per seed) ----------
rows = []
for name, r in res.items():
    p = r.pivot_table(index=["seed", "model", "training"], columns="condition", values="macro_f1")
    for model, base in BASE.items():
        B = p.xs((model, base), level=["model", "training"])
        for method, tr in [("Dictionary", "augmented"), ("Rule-based", "rule-augmented")]:
            A = p.xs((model, tr), level=["model", "training"])
            for cond in ["clean", "mild_100", "heavy_100", "seen_A_mild_100", "unseen_B_mild_100"]:
                d = (A[cond] - B[cond]).dropna()
                rows.append({"dataset": name, "model": model, "method": method, "condition": cond,
                             "delta_mean": d.mean(), "delta_std": d.std(), "seeds_positive": int((d > 0).sum()),
                             "n_seeds": len(d), "values": d.round(4).tolist()})
t2 = pd.DataFrame(rows)
t2.to_csv(os.path.join(OUT, "table2_augmentation_effects.csv"), index=False)

# ---------- Figure 1: robustness curves (rows = datasets, cols = mild / heavy) ----------
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey="row")
for row, (name, r) in enumerate(res.items()):
    for col, kind in enumerate(["mild", "heavy"]):
        ax = axes[row, col]
        for model, tr, label, color, marker in MAIN:
            d = r[(r.model == model) & (r.training == tr)]
            if d.empty:
                continue
            xs, mu, sd = [0, 25, 50, 100], [], []
            for rate in xs:
                v = d[d.condition == ("clean" if rate == 0 else f"{kind}_{rate}")].macro_f1
                mu.append(v.mean()); sd.append(v.std() if len(v) > 1 else 0.0)
            mu, sd = np.array(mu), np.array(sd)
            ax.fill_between(xs, mu - sd, mu + sd, color=color, alpha=0.15, linewidth=0)
            ax.plot(xs, mu, color=color, lw=2, marker=marker, ms=5.5, mec="white", mew=1.2, label=label)
        letter = "abcd"[row * 2 + col]
        ax.set_title(f"({letter}) {name}, {'mild variants' if kind == 'mild' else 'heavy variants'}",
                     fontsize=8.5, color=INK, loc="left")
        ax.set_xticks([0, 25, 50, 100]); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        if row == 1: ax.set_xlabel("Perturbation rate (%)")
        if col == 0: ax.set_ylabel("Macro-F1")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig1_robustness.{ext}"), dpi=300)
plt.close(fig)

# ---------- Figure 2: augmentation effects (rows = datasets, cols = seen / unseen) ----------
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=True)
MC = {"Dictionary": "#257de0", "Rule-based": "#f47230"}
short = {"Word TF-IDF + SVM": "Word\nTF-IDF", "Char TF-IDF + SVM": "Char\nTF-IDF", "XLM-RoBERTa": "XLM-R"}
for row, name in enumerate(res):
    for col, (cond, title) in enumerate([("seen_A_mild_100", "augmentation half (A)"),
                                         ("unseen_B_mild_100", "held-out half (B)")]):
        ax = axes[row, col]; w = 0.36
        for i, model in enumerate(BASE):
            for j, method in enumerate(MC):
                s = t2[(t2.dataset == name) & (t2.model == model) & (t2.method == method) & (t2.condition == cond)].iloc[0]
                x = i + (j - 0.5) * (w + 0.03)
                ax.bar(x, s.delta_mean, width=w, color=MC[method], label=method if i == 0 else None, zorder=2)
                ax.errorbar(x, s.delta_mean, yerr=s.delta_std, color=INK, capsize=3, lw=1, zorder=3)
                ax.scatter([x] * len(s["values"]), s["values"], s=9, color="white", edgecolor=INK, lw=0.6, zorder=4)
        ax.axhline(0, color="#666666", lw=1)
        ax.set_xticks(range(3)); ax.set_xticklabels([short[m] for m in BASE])
        ax.set_title(f"({'abcd'[row * 2 + col]}) {name}, {title}", fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        if col == 0: ax.set_ylabel("Δ Macro-F1 vs baseline")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"fig2_augmentation.{ext}"), dpi=300)
plt.close(fig)

print("Saved to", OUT, ":", sorted(os.listdir(OUT)))
print("\nHeld-out (B) effects (Table 2 extract):")
print(t2[t2.condition == "unseen_B_mild_100"][["dataset", "model", "method", "delta_mean", "seeds_positive"]]
      .round(3).to_string(index=False))
