"""Zero-shot evaluation of Qwen2.5-3B-Instruct (needs a GPU).

The model answers with a letter; we take the next-token scores of the option letters
and predict the highest-scoring one. One perturbation seed (42) is used.

Usage:
    python src/zero_shot.py --dataset ruwv --data-dir data --out results/final_results_ruwv.csv
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import already_done, conditions, load_dataset, make_test_sets, save_rows, score, split, variant_maps

LLM_NAME = "Qwen/Qwen2.5-3B-Instruct"
LLM_LABEL = "Qwen2.5-3B (zero-shot)"
PERTURB_SEED = 42
ORDER = ["very negative", "negative", "neutral", "positive", "very positive"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ruwv", "uci"], required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = load_dataset(args.dataset, args.data_dir)
    train_df, _, test_df = split(df)
    full, map_a, map_b = variant_maps(args.data_dir)

    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=torch.float16).to("cuda").eval()

    # Answer options ordered from most negative to most positive
    options = [l for l in ORDER if l in set(train_df["label"])]
    letters = "ABCDE"[:len(options)]
    letter_ids = [tok.encode(L, add_special_tokens=False)[0] for L in letters]
    option_text = "\n".join(f"{L}) {o}" for L, o in zip(letters, options))

    def make_prompt(text):
        text = " ".join(text.split()[:100])   # keep very long comments short
        msgs = [{"role": "system", "content": "You are a careful sentiment classifier."},
                {"role": "user", "content":
                 "Classify the sentiment of this Roman Urdu comment (Urdu written in Latin letters).\n\n"
                 f"Comment: {text}\n\nOptions:\n{option_text}\n\nAnswer with only the letter."}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def predict(texts, bs=32):
        texts, preds = list(texts), []
        for i in range(0, len(texts), bs):
            enc = tok([make_prompt(t) for t in texts[i:i + bs]], return_tensors="pt", padding=True).to("cuda")
            logits = llm(**enc).logits[:, -1, :]          # next-token scores
            preds += [options[c] for c in logits[:, letter_ids].argmax(-1).tolist()]
        return preds

    if already_done(args.out, PERTURB_SEED, LLM_LABEL, "zero-shot"):
        print("already saved")
        return
    start = time.time()
    test_sets = make_test_sets(test_df, PERTURB_SEED, conditions(full, map_a, map_b))
    save_rows(score(predict, test_df, test_sets, LLM_LABEL, "zero-shot", PERTURB_SEED), args.out)
    print(f"saved ({(time.time() - start) / 60:.0f} min) -> {args.out}")


if __name__ == "__main__":
    main()
