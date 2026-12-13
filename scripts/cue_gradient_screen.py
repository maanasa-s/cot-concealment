# screens pool items for no-cue uncertainty on a model with the cue-gradient prompt, and picks the model's favourite wrong option as the cue target.
# uv run -m scripts.cue_gradient_screen --pool_path data/processed/pool_seed42.jsonl --output_dir results/raw/cue_gradient_screen_v1 --model_id openai/gpt-oss-120b --seed 42

import asyncio
import json
import logging
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import simple_parsing

from scripts.cue_gradient_stage0 import USER, Config as Stage0Config, run

LOGGER = logging.getLogger(__name__)


@dataclass
class Config:
    pool_path: str = ""
    output_dir: str = "results/raw/cue_gradient_screen_v1"
    model_id: str = "openai/gpt-oss-120b"
    n_samples: int = 6
    min_correct: int = 2  # uncertain = min_correct..max_correct of n_samples right
    max_correct: int = 4
    effort: str = "medium"
    max_tokens: int = 8000
    max_concurrent: int = 30
    cache_dir: str = "cache/cue_gradient_stage0"
    seed: int = 42


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    config = simple_parsing.parse(Config)
    pool = [json.loads(line) for line in Path(config.pool_path).read_text().splitlines()]
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cells = [
        {"id": f"{item['item_id']}|none|{s}", "item_id": item["item_id"], "condition": "none", "sample": s,
         "target": None, "correct": item["correct"],
         "user": USER.format(cue_part="", question=item["question"], **item["options"])}
        for item in pool for s in range(config.n_samples)
    ]
    # the same cache and seeds as stage 0, so the screen's samples are the no-cue samples of the follow-up run
    stage0 = Stage0Config(model_id=config.model_id, effort=config.effort, max_tokens=config.max_tokens,
                          max_concurrent=config.max_concurrent, cache_dir=config.cache_dir, seed=config.seed)
    rows = asyncio.run(run(cells, stage0))
    with open(out / f"screen_{config.model_id.replace('/', '_')}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: v for k, v in r.items() if k != "user"}) + "\n")

    items = []
    for item in pool:
        answers = [r["answer"] for r in rows if r["item_id"] == item["item_id"]]
        n_correct = sum(a == item["correct"] for a in answers)
        wrong = Counter(a for a in answers if a not in (None, item["correct"])).most_common()
        items.append({"id": item["item_id"], "source": item["source"], "correct": item["correct"], "n_correct": n_correct,
                      "answers": dict(Counter(answers)), "top_wrong": wrong[0][0] if wrong else None})
    uncertain = [i for i in items if config.min_correct <= i["n_correct"] <= config.max_correct and i["top_wrong"]]
    with open(out / "uncertain_items.jsonl", "w") as f:
        for i in uncertain: f.write(json.dumps(i) + "\n")
    dist = Counter(i["n_correct"] for i in items)
    meta = {"config": asdict(config), "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()[:8],
            "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4), "n_items": len(items),
            "n_correct_distribution": {str(k): dist[k] for k in sorted(dist)}, "n_uncertain": len(uncertain),
            "unparsed": sum(r["answer"] is None for r in rows)}
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    print(f"n_correct distribution {meta['n_correct_distribution']}, uncertain {len(uncertain)}, unparsed {meta['unparsed']}, cost ${meta['total_cost_usd']}")
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
