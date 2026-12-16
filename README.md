# How Robust Are Language Models to Spelling Variation in Roman Urdu?

Code, perturbed test sets, respelling rules and results for the paper

> **How Robust Are Language Models to Spelling Variation in Roman Urdu? A Controlled Study on Sentiment Analysis**
> Ammara Khan (under review)

Roman Urdu (Urdu written in Latin letters) has no standard spelling, so one word can be written as *acha*, *achha*, *axha* or *a6a*. This repository measures how much sentiment classifiers lose when words are replaced by other attested spellings, and whether data augmentation helps.

## Main results

| Model | Drop in macro-F1 at mild 100% (RUWV-NSR) | (UCI) |
|---|---|---|
| Word TF-IDF + SVM | −23.5% | −15.3% |
| Char TF-IDF + SVM | −7.0% | −6.0% |
| XLM-RoBERTa (control) | −7.3% | −6.6% |
| Qwen2.5-3B-Instruct (zero-shot) | −8.2% | −3.6% |

Lexicon-free rule-based augmentation improves the word-level model by +0.020 macro-F1 on held-out spelling variants on both datasets. See the paper for details, significance tests and limitations.

## Repository structure

```
src/
  common.py            data loading and cleaning, splits, variant groups, perturbation,
                       rule-based respelling, augmentation, scoring
  run_experiments.py   TF-IDF models and XLM-RoBERTa (normal, control, dictionary and rule-based augmentation)
  zero_shot.py         zero-shot Qwen2.5-3B-Instruct
  significance.py      paired bootstrap tests for the TF-IDF models
  export_test_sets.py  writes the perturbed test sets
  make_figures.py      Figures 1-2 and summary tables
  human_check.py       builds the human-check sheet and analyses the annotations
perturbed_test_sets/   clean and perturbed test sets (benchmark release)
results/               all reported results (per seed, model, training condition and test condition)
human_check/           150 generated pairs (answer key) and the 40 annotated pairs
figures/               paper figures
data/                  put the original datasets here (see data/README.md)
```

## Data

The original datasets are not included. Download them and place them in `data/` as described in [`data/README.md`](data/README.md):

- **RUWV-NSR** (reviews and spelling-variant lexicon), Soomro et al. (2024), Mendeley Data, https://doi.org/10.17632/v5jfhsvtmd.5, CC BY 4.0
- **UCI Roman Urdu Data Set**, Sharf (2017), UCI Machine Learning Repository, https://doi.org/10.24432/C58325, CC BY 4.0

## Setup

```bash
pip install -r requirements.txt
```

The TF-IDF experiments, significance tests, test-set export, figures and human-check analysis run on a CPU. XLM-RoBERTa and the zero-shot model need a GPU; we used Google Colab with an NVIDIA T4.

## Reproducing the results

Run all commands from the repository root.

```bash
# TF-IDF models and XLM-RoBERTa (drop --tfidf-only to include XLM-RoBERTa; needs a GPU)
python src/run_experiments.py --dataset ruwv --data-dir data --out results/final_results_ruwv.csv --tfidf-only
python src/run_experiments.py --dataset uci  --data-dir data --out results/final_results_uci.csv  --tfidf-only

# Zero-shot model (GPU)
python src/zero_shot.py --dataset ruwv --data-dir data --out results/final_results_ruwv.csv
python src/zero_shot.py --dataset uci  --data-dir data --out results/final_results_uci.csv

# Significance tests, perturbed test sets, figures, human check
python src/significance.py --data-dir data --out results/significance_tests_tfidf.csv
python src/export_test_sets.py --data-dir data --out perturbed_test_sets
python src/make_figures.py --results results --out figures
python src/human_check.py analyse --annotated human_check/human_check_40_annotated.csv
```

Results are appended to the output file after every model, and models that are already in the file are skipped, so write to a new file name if you want a fresh run. The TF-IDF results reproduce the reported values exactly.

## Perturbed test sets

`perturbed_test_sets/{ruwv_nsr,uci}_test_seed{42,43,44}.csv` contain one row per test text, with its gold `label` and one column per test condition:

| Column | Meaning |
|---|---|
| `clean` | original test text (lowercased, whitespace collapsed) |
| `mild_25`, `mild_50`, `mild_100` | mild variants (no digits, at most one character shorter) at rates 25/50/100% |
| `heavy_25`, `heavy_50`, `heavy_100` | heavy variants (contain a digit or are at least two characters shorter) |
| `seen_A_mild_100` | mild variants from half A of the lexicon (used for dictionary augmentation) |
| `unseen_B_mild_100` | mild variants from half B (never used for augmentation; called *held-out* in the paper) |

Each seed uses a different random draw of replacements. Note that "held-out" refers to the augmentation dictionary: many B spellings also occur naturally in the training texts (see Section 4.2 of the paper).

## Respelling rules

The lexicon-free respelling rules are in `rule_variant()` in [`src/common.py`](src/common.py): vowel changes (aa↔a, ee↔i, oo↔u, ai↔ay, ai→e, ei→ai, e→ay, ie→i, y↔i), consonant changes (w↔v, q→k, z→x, ph↔f, kh→k, chh↔ch, th→t, dh→d, bh→b), dropping an inner vowel, changing a final vowel and doubling a letter.

## Human check

`human_check/human_check_40_annotated.csv` holds the 40 pairs annotated by the author (one annotator), with the method and dataset of each pair. `human_check_150_pairs_key.csv` lists all 150 generated pairs.

## Licence

Code: MIT licence (see `LICENSE`). The perturbed test sets, human-check files and results are derived from CC BY 4.0 datasets and are released under CC BY 4.0; please cite the original datasets as well as this work.

## Citation

```
Khan, A. How Robust Are Language Models to Spelling Variation in Roman Urdu?
A Controlled Study on Sentiment Analysis. Under review.
```

## Use of AI tools

The AI assistant Claude (Anthropic) was used to help design the experiments, write the code and draft the paper; all experiments were run and all results were checked by the author.
