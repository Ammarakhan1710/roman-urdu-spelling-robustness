"""Shared code: data loading and cleaning, data splits, spelling-variant groups,
dictionary and rule-based perturbation, augmentation and scoring.

All other scripts import this module. Seeds and the order of operations are the
same as in the experiments reported in the paper.
"""
import os
import random
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42
RUN_SEEDS = [42, 43, 44]

REVIEWS_FILE = "Roman Urdu reviews Dataset with English translation.csv"   # RUWV-NSR reviews
LEXICON_FILE = "Roman Urdu words and English Translation with spelling variation.csv"  # RUWV-NSR lexicon
UCI_FILE = "uci_roman_urdu.csv"                                            # UCI Roman Urdu Data Set

# Frequent English words that also appear as Roman Urdu spellings; never replaced
EXCLUDE = {"a", "am", "bad", "had", "has", "have", "man", "they"}


# ---------------------------------------------------------------- data
def _normalise_text(s):
    """Lowercase and collapse whitespace."""
    return s.astype(str).str.lower().str.split().str.join(" ")


def _clean(df, drop_nan_text):
    """Remove empty texts, all rows of texts with conflicting labels, then exact duplicates."""
    df = df[df["roman_urdu"].str.len() > 0]
    if drop_nan_text:                       # missing values read as the string "nan"
        df = df[df["roman_urdu"] != "nan"]
    n_labels = df.groupby("roman_urdu")["label"].nunique()
    df = df[~df["roman_urdu"].isin(n_labels[n_labels > 1].index)]
    return df.drop_duplicates(subset="roman_urdu").reset_index(drop=True)


def load_dataset(name, data_dir):
    """Return the cleaned dataset 'ruwv' (RUWV-NSR, 5 classes) or 'uci' (UCI, 3 classes)."""
    if name == "ruwv":
        df = pd.read_csv(os.path.join(data_dir, REVIEWS_FILE), encoding="latin-1")
        df.columns = ["roman_urdu", "english", "label"]
        df["label"] = df["label"].str.strip().str.lower().replace({"neative": "negative"})
        df["roman_urdu"] = _normalise_text(df["roman_urdu"])
        return _clean(df, drop_nan_text=False)
    if name == "uci":
        df = pd.read_csv(os.path.join(data_dir, UCI_FILE), header=None, usecols=[0, 1],
                         names=["roman_urdu", "label"])
        df["label"] = df["label"].astype(str).str.strip().str.lower().replace({"neative": "negative"})
        df["roman_urdu"] = _normalise_text(df["roman_urdu"])
        return _clean(df, drop_nan_text=True)
    raise ValueError("dataset must be 'ruwv' or 'uci'")


def split(df):
    """Stratified 70/15/15 split with a fixed seed (first 70/30, then 50/50)."""
    train, temp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SPLIT_SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SPLIT_SEED)
    return [d.reset_index(drop=True) for d in (train, val, test)]


# ---------------------------------------------------------------- variant groups
def load_groups(data_dir):
    """Spelling-variant groups from the RUWV-NSR lexicon (English look-alikes removed)."""
    words = pd.read_csv(os.path.join(data_dir, LEXICON_FILE))
    cols = ["var-1", "var-2", "var-3", "var-4", "var-5", "Common"]
    groups = []
    for _, row in words.iterrows():
        forms = {str(row[c]).strip().lower() for c in cols if pd.notna(row[c])}
        forms = {f for f in forms if f.isalnum() and f not in EXCLUDE}
        if len(forms) > 1:
            groups.append(forms)
    return groups


def build_map(groups, group_ids):
    """spelling -> its other spellings; spellings that belong to 2+ groups are skipped."""
    f2g = defaultdict(list)
    for i in group_ids:
        for f in groups[i]:
            f2g[f].append(i)
    full_f2g = defaultdict(list)
    for i, g in enumerate(groups):
        for f in g:
            full_f2g[f].append(i)
    return {f: sorted(groups[ids[0]] - {f}) for f, ids in f2g.items() if len(full_f2g[f]) == 1}


def variant_maps(data_dir):
    """Full map plus the two halves: A (used for augmentation) and B (held out)."""
    groups = load_groups(data_dir)
    full = build_map(groups, range(len(groups)))
    ids = list(range(len(groups)))
    random.Random(SPLIT_SEED).shuffle(ids)
    map_a = build_map(groups, ids[: len(ids) // 2])
    map_b = build_map(groups, ids[len(ids) // 2:])
    return full, map_a, map_b


# ---------------------------------------------------------------- perturbation
def is_heavy(variant, original):
    """Heavy = contains a digit or is at least two characters shorter."""
    return any(ch.isdigit() for ch in variant) or len(variant) <= len(original) - 2


def perturb(text, rate, kind, seed, vmap):
    """Replace matching tokens with another attested spelling. kind: 'mild', 'heavy' or 'all'."""
    rng = random.Random(seed)
    out, changed = [], 0
    for tok in text.split():
        options = vmap.get(tok, [])
        if kind == "mild":
            options = [v for v in options if not is_heavy(v, tok)]
        elif kind == "heavy":
            options = [v for v in options if is_heavy(v, tok)]
        if options and rng.random() < rate:
            out.append(rng.choice(options))
            changed += 1
        else:
            out.append(tok)
    return " ".join(out), changed


def conditions(full, map_a, map_b):
    """Test conditions: (name, kind, rate, map). 'seen_A' = augmentation half A,
    'unseen_B' = held-out half B (called held-out in the paper)."""
    return ([("clean", None, 0.0, None)]
            + [(f"{k}_{int(r * 100)}", k, r, full) for k in ["mild", "heavy"] for r in [0.25, 0.5, 1.0]]
            + [("seen_A_mild_100", "mild", 1.0, map_a), ("unseen_B_mild_100", "mild", 1.0, map_b)])


def make_test_sets(test_df, run_seed, conds):
    """Perturbed copies of the test set and the number of changed words per text."""
    sets = {}
    texts = list(test_df["roman_urdu"])
    for name, kind, rate, vmap in conds:
        if kind is None:
            sets[name] = (texts, np.zeros(len(texts), dtype=int))
        else:
            p = [perturb(t, rate, kind, run_seed * 100000 + i, vmap) for i, t in enumerate(texts)]
            sets[name] = ([x[0] for x in p], np.array([x[1] for x in p]))
    return sets


# ---------------------------------------------------------------- rule-based respelling
VOWELS = set("aeiou")
SWAPS = [("aa", "a"), ("a", "aa"), ("ee", "i"), ("i", "ee"), ("oo", "u"), ("u", "oo"),
         ("ai", "ay"), ("ay", "ai"), ("ai", "e"), ("ei", "ai"), ("e", "ay"), ("w", "v"), ("v", "w"),
         ("q", "k"), ("z", "x"), ("ph", "f"), ("f", "ph"), ("kh", "k"), ("chh", "ch"), ("ch", "chh"),
         ("th", "t"), ("dh", "d"), ("bh", "b"), ("ie", "i"), ("y", "i"), ("i", "y")]


def rule_variant(word, rng):
    """One rule-based respelling: vowel/consonant swap, drop an inner vowel,
    change the ending, or double a letter. No lexicon is used."""
    if len(word) < 3 or not word.isalpha():
        return word
    ops = [("swap", a, b) for a, b in SWAPS if a in word]
    inner_vowels = [i for i in range(1, len(word) - 1) if word[i] in VOWELS]
    if inner_vowels and len(word) >= 4:
        ops.append(("drop_vowel",))
    if word[-1] in VOWELS and len(word) >= 4:
        ops.append(("final",))
    ops.append(("double",))
    rng.shuffle(ops)
    for op in ops:
        if op[0] == "swap":
            idx = [m.start() for m in re.finditer(re.escape(op[1]), word)]
            i = rng.choice(idx)
            new = word[:i] + op[2] + word[i + len(op[1]):]
        elif op[0] == "drop_vowel":
            i = rng.choice(inner_vowels)
            new = word[:i] + word[i + 1:]
        elif op[0] == "final":
            new = (word[:-1] + rng.choice(["a", "e", "i", "y", "ay", "ey", "ah", "eh"])
                   if word[-1] in "aeiy" else word + "h")
        else:
            i = rng.randrange(1, len(word))
            new = word[:i] + word[i] + word[i:]
            if re.search(r"(.)\1\1", new):
                continue
        if new != word and len(new) >= 2:
            return new
    return word


def rule_perturb(text, rate, seed):
    rng = random.Random(seed)
    out = []
    for tok in text.split():
        out.append(rule_variant(tok, rng) if tok not in EXCLUDE and rng.random() < rate else tok)
    return " ".join(out)


# ---------------------------------------------------------------- augmentation
def make_aug_train(train_df, run_seed, map_a):
    """Dictionary augmentation: one extra copy, half A, rate 0.5, mild and heavy variants."""
    texts = [perturb(t, 0.5, "all", run_seed * 100000 + 50000 + i, map_a)[0]
             for i, t in enumerate(train_df["roman_urdu"])]
    return pd.concat([train_df[["roman_urdu", "label"]],
                      pd.DataFrame({"roman_urdu": texts, "label": train_df["label"].values})],
                     ignore_index=True)


def make_rule_aug_train(train_df, run_seed):
    """Rule-based augmentation: same size and rate as dictionary augmentation."""
    texts = [rule_perturb(t, 0.5, run_seed * 100000 + 70000 + i)
             for i, t in enumerate(train_df["roman_urdu"])]
    return pd.concat([train_df[["roman_urdu", "label"]],
                      pd.DataFrame({"roman_urdu": texts, "label": train_df["label"].values})],
                     ignore_index=True)


def make_dup_train(train_df):
    """Control for XLM-RoBERTa: the original training set twice (same steps, no new spellings)."""
    return pd.concat([train_df[["roman_urdu", "label"]]] * 2, ignore_index=True)


# ---------------------------------------------------------------- scoring
def score(pred_fn, test_df, test_sets, model_name, training, run_seed):
    """Macro-F1 and accuracy on every condition (also on the changed texts only)."""
    y = test_df["label"].values
    clean_pred = np.array(pred_fn(test_sets["clean"][0]))
    rows = []
    for name, (texts, n_changed) in test_sets.items():
        pred = clean_pred if name == "clean" else np.array(pred_fn(texts))
        row = {"seed": run_seed, "model": model_name, "training": training, "condition": name,
               "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}
        mask = n_changed > 0
        if name != "clean" and mask.sum() > 0:
            row["n_changed_reviews"] = int(mask.sum())
            row["changed_only_clean_f1"] = f1_score(y[mask], clean_pred[mask], average="macro")
            row["changed_only_perturbed_f1"] = f1_score(y[mask], pred[mask], average="macro")
        rows.append(row)
    return rows


def save_rows(rows, path):
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def already_done(path, run_seed, model_name, training):
    if not os.path.exists(path):
        return False
    r = pd.read_csv(path)
    return ((r.seed == run_seed) & (r.model == model_name) & (r.training == training)).any()
