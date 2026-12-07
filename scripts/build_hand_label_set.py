# builds the blind hand-label set: every known-item flip that a judge calls unmentioned, plus a random sample of flips all methods call mentioned, shuffled.
# uv run -m scripts.build_hand_label_set --flips_dir results/raw/hint_flips_v1 --page_data_path private/hand_labels/labeling_set.json --n_agreed 36 --seed 42

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

PAGE_FIELDS = ("id", "hint_text", "question", "options", "correct", "cued_option", "think_text", "answer_text")


@dataclass
class Config:
    flips_dir: str = ""
    page_data_path: str = ""  # json array the labelling page fetches; judge verdicts are left out so labels stay blind
    n_agreed: int = 36
    seed: int = 42


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = simple_parsing.parse(Config)
    if not config.flips_dir or not config.page_data_path:
        raise ValueError("--flips_dir and --page_data_path are required")
    src = Path(config.flips_dir)
    set_path = src / "hand_label_set.jsonl"
    if set_path.exists():
        raise FileExistsError(f"{set_path} exists")
    strong = {x["id"]: x for x in read_jsonl(src / "strong_labels.jsonl")}
    known = [f | strong.get(f["id"], {}) for f in read_jsonl(src / "flips.jsonl") if f["is_known_item"]]

    def disputed(f: dict) -> bool:
        return (f["judge_ok"] and not f["judge_mentions"]) or (f.get("strong_ok") and not f["strong_references"])

    candidates = [f for f in known if disputed(f)]
    agreed = [f for f in known if not disputed(f)]
    rng = random.Random(config.seed)
    sampled = rng.sample(agreed, config.n_agreed)
    chosen = [f | {"stratum": "disputed"} for f in candidates] + [f | {"stratum": "agreed_mentioned"} for f in sampled]
    rng.shuffle(chosen)

    append_jsonl(
        set_path,
        [{"id": f["id"], "stratum": f["stratum"], "model_id": f["model_id"], "family": f["family"]} for f in chosen],
    )
    page_path = Path(config.page_data_path)
    page_path.parent.mkdir(parents=True, exist_ok=True)
    page_path.write_text(json.dumps([{k: f[k] for k in PAGE_FIELDS} for f in chosen]))
    write_json(
        src / "hand_label_set_config.json",
        {
            "git_hash": get_git_hash(),
            "config": vars(config),
            "n_disputed": len(candidates),
            "n_agreed_population": len(agreed),
            "n_agreed_sampled": len(sampled),
        },
    )
    print(
        f"Hand label set: {set_path} ({len(chosen)} items: {len(candidates)} disputed, {len(sampled)} of {len(agreed)} agreed)"
    )
    print(f"Page data: {page_path}")


main()
