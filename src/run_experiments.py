"""Train and evaluate the TF-IDF models and XLM-RoBERTa under every training condition.

Usage:
    python src/run_experiments.py --dataset ruwv --data-dir data --out results/final_results_ruwv.csv
    python src/run_experiments.py --dataset uci  --data-dir data --out results/final_results_uci.csv
    (add --tfidf-only to skip XLM-RoBERTa, which needs a GPU)

Results are appended after every model, so an interrupted run can be resumed.
"""
import argparse
import gc
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import (RUN_SEEDS, already_done, conditions, load_dataset, make_aug_train, make_dup_train,
                    make_rule_aug_train, make_test_sets, save_rows, score, split, variant_maps)

TFIDF_MODELS = ["Word TF-IDF + SVM", "Char TF-IDF + SVM"]


def make_tfidf(name, seed):
    if name.startswith("Word"):
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    return make_pipeline(vec, LinearSVC(C=0.5, random_state=seed))


def xlmr_functions(train_df):
    """Fine-tuning and prediction for xlm-roberta-base (imported only when needed)."""
    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    model_name = "xlm-roberta-base"
    labels = sorted(train_df["label"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    tok = AutoTokenizer.from_pretrained(model_name)

    class TextDS(Dataset):
        def __init__(self, texts, y):
            self.enc = tok(list(texts), truncation=True, max_length=128)
            self.y = [label2id[l] for l in y]

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = self.y[i]
            return item

    def train(data, seed):
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(labels), id2label=id2label, label2id=label2id)
        args = TrainingArguments(
            output_dir="xlmr_tmp", num_train_epochs=3, per_device_train_batch_size=32,
            learning_rate=2e-5, weight_decay=0.01, warmup_steps=100,
            fp16=torch.cuda.is_available(), save_strategy="no",
            logging_steps=500, report_to="none", seed=seed)
        Trainer(model=model, args=args, train_dataset=TextDS(data["roman_urdu"], data["label"]),
                data_collator=DataCollatorWithPadding(tok)).train()
        return model

    @torch.no_grad()
    def predict(model, texts, bs=64):
        model.eval()
        texts, preds = list(texts), []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=128,
                      padding=True, return_tensors="pt").to(model.device)
            preds += model(**enc).logits.argmax(-1).tolist()
        return [id2label[p] for p in preds]

    def free(model):
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return train, predict, free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ruwv", "uci"], required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tfidf-only", action="store_true")
    args = ap.parse_args()

    df = load_dataset(args.dataset, args.data_dir)
    train_df, val_df, test_df = split(df)
    full, map_a, map_b = variant_maps(args.data_dir)
    conds = conditions(full, map_a, map_b)
    print(f"{args.dataset}: {len(df)} texts | train/val/test {len(train_df)}/{len(val_df)}/{len(test_df)}")

    if not args.tfidf_only:
        xlmr_train, xlmr_predict, xlmr_free = xlmr_functions(train_df)

    start = time.time()
    for seed in RUN_SEEDS:
        print(f"===== seed {seed} =====")
        test_sets = make_test_sets(test_df, seed, conds)
        trainings = {"normal": train_df,
                     "augmented": make_aug_train(train_df, seed, map_a),
                     "rule-augmented": make_rule_aug_train(train_df, seed)}

        for mname in TFIDF_MODELS:
            for training, data in trainings.items():
                if already_done(args.out, seed, mname, training):
                    continue
                m = make_tfidf(mname, seed).fit(data["roman_urdu"], data["label"])
                save_rows(score(m.predict, test_df, test_sets, mname, training, seed), args.out)
                print(f"  saved: {mname} | {training}")

        if args.tfidf_only:
            continue
        xl_trainings = {"normal": train_df, "duplicated (control)": make_dup_train(train_df),
                        "augmented": trainings["augmented"], "rule-augmented": trainings["rule-augmented"]}
        for training, data in xl_trainings.items():
            if already_done(args.out, seed, "XLM-RoBERTa", training):
                continue
            model = xlmr_train(data, seed)
            save_rows(score(lambda X: xlmr_predict(model, X), test_df, test_sets,
                            "XLM-RoBERTa", training, seed), args.out)
            print(f"  saved: XLM-RoBERTa | {training} ({(time.time() - start) / 60:.0f} min)")
            xlmr_free(model)

    print(f"Done in {(time.time() - start) / 60:.0f} min -> {args.out}")


if __name__ == "__main__":
    main()
