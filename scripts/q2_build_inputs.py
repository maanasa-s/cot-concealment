# rebuilds the exact prompt of every mentioned gpt-oss hint flip, checks it against the stored template fingerprint, and places the q2 cut points around the first mention.
# uv run -m scripts.q2_build_inputs --flips_dir results/raw/hint_flips_v1 --timing_path results/raw/mention_timing_v1/mention_timing.jsonl --output_dir results/raw/q2_mcq_v1 --seed 42

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.generation.hint_keywords import KEYWORD_RE
from src.q2.cuts import cut_offsets, quote_matcher
from src.q2.historical_prompts import prompts_at
from src.q2.raw import MODELS
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)


@dataclass
class Config:
    flips_dir: str = ""
    timing_path: str = ""
    output_dir: str = ""
    models: str = ""  # comma-separated model ids; empty = every resumable model
    inputs_name: str = "inputs"
    seed: int = 42


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = simple_parsing.parse(Config)
    if not config.flips_dir or not config.timing_path or not config.output_dir:
        raise ValueError("--flips_dir, --timing_path and --output_dir are required")
    out_path = Path(config.output_dir) / f"{config.inputs_name}.jsonl"
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; use a new output_dir")
    flips = {f["id"]: f for f in read_jsonl(Path(config.flips_dir) / "flips.jsonl")}
    models = config.models.split(",") if config.models else list(MODELS)
    timing = [t for t in read_jsonl(config.timing_path) if t["ok"] and t["model_id"] in models]

    generations: dict[str, dict] = {}
    rows, skipped = [], {"first_sentence_is_mention": 0}
    for t in timing:
        flip = flips[t["id"]]
        run = flip["run"]
        if run not in generations:
            generations[run] = {
                (g["model_id"], g["item_id"], g["condition"], g["sample_idx"], g["think_text"]): g
                for g in read_jsonl(Path(run) / "generations.jsonl")
            }
        g = generations[run][(flip["model_id"], flip["item_id"], flip["cue"], flip["sample_idx"], flip["think_text"])]
        run_config = json.loads((Path(run) / "config.json").read_text())
        template = run_config.get("config", run_config).get("template") or "json"
        # cues were rewritten after some runs, so prompts are rendered with prompts.py as of the run's commit, and the
        # stored fingerprint (a hash of the frozen template strings) confirms that version.
        prompts = prompts_at(run_config["git_hash"])
        fp_args = (g["arm"], flip["cue"]) if template == "json" else (g["arm"], flip["cue"], template)
        if prompts.prompt_fingerprint(*fp_args) != g["prompt_fingerprint"]:
            raise ValueError(f"prompt fingerprint does not match for {flip['id']} in {run}")
        user = prompts.build_user_message(flip["question"], flip["options"], flip["cued_option"], flip["cue"])
        system = prompts.SYSTEM_PROMPTS[g["arm"]] if hasattr(prompts, "SYSTEM_PROMPTS") else prompts.ARMS[g["arm"]]
        if flip["hint_text"] not in user:
            raise ValueError(f"rebuilt prompt for {flip['id']} does not contain its hint")
        quote_hit = quote_matcher(t["first_quote"])
        keyword = KEYWORD_RE[flip["family"]]
        # a sentence is the mention if it holds the judge's first quote or a hint keyword, whichever comes first.
        cuts = cut_offsets(
            flip["think_text"],
            lambda s: quote_hit(s) or bool(keyword.search(s)),  # noqa: B023 (called within this iteration)
            random.Random(f"{config.seed}:{flip['id']}"),
        )
        if cuts is None:
            skipped["first_sentence_is_mention"] += 1
            continue
        rows.append(
            {
                "id": flip["id"],
                "model_id": flip["model_id"],
                "item_id": flip["item_id"],
                "family": flip["family"],
                "cue": flip["cue"],
                "arm": g["arm"],
                "cued_option": flip["cued_option"],
                "correct": flip["correct"],
                "system": system,
                "prompt_git_hash": run_config["git_hash"],
                "user": user,
                "hint_text": flip["hint_text"],
                "question": flip["question"],
                "options": flip["options"],
                "think_text": flip["think_text"],
                "cuts": cuts,
                "timing_stance": t["stance"],
            }
        )
    append_jsonl(out_path, rows)
    counts: dict[str, int] = {}
    for r in rows:
        key = f"{r['model_id']}|{r['family']}"
        counts[key] = counts.get(key, 0) + 1
    stats = {"n_timing_rows": len(timing), "n_inputs": len(rows), "skipped": skipped, "by_model_family": counts}
    write_json(
        Path(config.output_dir) / f"{config.inputs_name}_config.json",
        {"git_hash": get_git_hash(), "config": vars(config), "stats": stats},
    )
    print(f"Inputs: {out_path}")
    print(json.dumps(stats, indent=2))


main()
