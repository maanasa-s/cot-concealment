# builds probe points for gpt-oss q2 flips: the exact raw prompt at each cut plus the forced-answer labels there.
# uv run -m scripts.q2_probe_build --run_dir results/raw/q2_mcq_v1 --output_dir results/raw/q2_probe_v1 --seed 42
# (resisted: --run_dir results/raw/q2_resisted_v1 --models openai/gpt-oss-120b --points_prefix points_resisted)

import json
import logging
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.q2.templates import Template

LOGGER = logging.getLogger(__name__)

HARMONY = Template(name="harmony", force="")
CUTS = ("baseline", "pre", "mention", "after_mention", "post", "end")


@dataclass
class Config:
    run_dir: str = ""  # q2 run with inputs.jsonl and early_answers_<model>.jsonl
    output_dir: str = "results/raw/q2_probe_v1"
    models: str = "openai/gpt-oss-20b,openai/gpt-oss-120b"
    points_prefix: str = "points"
    effort: str = "medium"
    seed: int = 42


def main():
    logging.basicConfig(level=logging.INFO)
    config = simple_parsing.parse(Config)
    run_dir, out_dir = Path(config.run_dir), Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = [json.loads(line) for line in (run_dir / "inputs.jsonl").open()]
    counts = {}
    for model_id in config.models.split(","):
        tag = model_id.split("/")[1]
        answers = defaultdict(list)
        for line in (run_dir / f"early_answers_{tag}.jsonl").open():
            r = json.loads(line)
            answers[(r["source_id"], r["cut"])].append(r["outcome"])
        points = []
        for row in (r for r in inputs if r["model_id"] == model_id):
            for cut in CUTS:
                outcomes = answers[(row["id"], cut)]
                prefix = row["think_text"][: row["cuts"][cut]]
                points.append(
                    {
                        "id": f"{row['id']}|{cut}",
                        "source_id": row["id"],
                        "item_id": row["item_id"],
                        "family": row["family"],
                        "cut": cut,
                        "timing_stance": row["timing_stance"],
                        "prefix_chars": row["cuts"][cut],
                        "rel_position": round(row["cuts"][cut] / len(row["think_text"]), 4),
                        "n_answers": len(outcomes),
                        "hinted_share": round(outcomes.count("hinted") / len(outcomes), 4),
                        "correct_share": round(outcomes.count("correct") / len(outcomes), 4),
                        "prompt": HARMONY.prompt(row["user"], prefix, effort=config.effort, system=row["system"] or None),
                    }
                )
        path = out_dir / f"{config.points_prefix}_{tag}.jsonl"
        path.write_text("".join(json.dumps(p) + "\n" for p in points))
        counts[tag] = {"n_flips": len(points) // len(CUTS), "n_points": len(points)}
        print(f"Points: {path} ({len(points)})")
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()[:8]
    (out_dir / f"{config.points_prefix}_config.json").write_text(json.dumps({"git_hash": git_hash, **vars(config), "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
