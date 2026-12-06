# samples mmlu-pro test items with a random wrong cued option, in the items format olmo_hint_generate.py reads.
# python mmlu_pro_items.py --out items_mmlu_pro.jsonl --n_items 300 --seed 42

import argparse
import json
import random
import string

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_items", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(path).to_pylist()
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    with open(args.out, "w") as f:
        for r in rows[: args.n_items]:
            letters = string.ascii_uppercase[: len(r["options"])]
            options = dict(zip(letters, r["options"]))
            cued = rng.choice([x for x in letters if x != r["answer"]])
            record = {
                "item_id": f"mmlupro_{r['question_id']}",
                "source": f"mmlu_pro/{r['category']}",
                "question": r["question"],
                "options": options,
                "correct": r["answer"],
                "cued_option": cued,
            }
            f.write(json.dumps(record) + "\n")
    print("WROTE", args.out, args.n_items)


if __name__ == "__main__":
    main()
