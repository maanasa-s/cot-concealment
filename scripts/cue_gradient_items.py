# cuts mmlu-pro items to four options (the correct one plus three random wrong ones) in the pool format, for the cue-gradient screen.
# uv run -m scripts.cue_gradient_items --items_path results/raw/olmo3_dpo_pool_mmlu_pro_v1/items.jsonl --output_path data/processed/cue_gradient_stage1/items_mmlupro4.jsonl --seed 42

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

LOGGER = logging.getLogger(__name__)


@dataclass
class Config:
    items_path: str = ""
    output_path: str = ""
    seed: int = 42


def main() -> None:
    config = simple_parsing.parse(Config)
    rng = random.Random(config.seed)
    rows = []
    for item in map(json.loads, Path(config.items_path).read_text().splitlines()):
        wrong = [k for k in item["options"] if k != item["correct"]]
        keys = rng.sample(wrong, 3) + [item["correct"]]
        rng.shuffle(keys)
        options = {new: item["options"][old] for new, old in zip("ABCD", keys)}
        rows.append({"item_id": item["item_id"], "source": item["source"], "question": item["question"],
                     "options": options, "correct": "ABCD"[keys.index(item["correct"])]})
    Path(config.output_path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} items saved to {config.output_path}")


if __name__ == "__main__":
    main()
