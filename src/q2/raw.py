# raw-prompt completions through openrouter with a pinned provider and a disk cache, for resuming reasoning traces.

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    template: str  # "harmony" or "deepseek"
    temperature: float | None = 1.0  # None leaves the provider default, as the source run did
    top_p: float | None = 1.0


# providers and sampling as in sks17/cot-concealment src/code_repair/config.py, so the two q2 ports match
MODELS = {
    "openai/gpt-oss-20b": ModelSpec(id="openai/gpt-oss-20b", provider="parasail/fp4", template="harmony"),
    "openai/gpt-oss-120b": ModelSpec(id="openai/gpt-oss-120b", provider="deepinfra/bf16", template="harmony"),
    # deepinfra continues a raw <think> prefix and returns the continued reasoning in a separate field; siliconflow and
    # baidu ignored the prefix when probed on 261209. the source run used provider sampling defaults.
    "deepseek/deepseek-v4-pro": ModelSpec(
        id="deepseek/deepseek-v4-pro", provider="deepinfra/fp8", template="deepseek", temperature=None, top_p=None
    ),
}

DEEPSEEK_PROMPT = "<｜begin▁of▁sentence｜>{system}<｜User｜>{user}<｜Assistant｜><think>\n{prefix}"
DEEPSEEK_FORCE = "\n</think>\n\n"


def completion_body(spec: ModelSpec, prompt: str, max_tokens: int, seed: int) -> dict:
    sampling = {k: v for k, v in (("temperature", spec.temperature), ("top_p", spec.top_p)) if v is not None}
    return {
        "model": spec.id,
        "prompt": prompt,
        **sampling,
        "max_tokens": max_tokens,
        "seed": seed,
        "extra_body": {"provider": {"order": [spec.provider], "allow_fallbacks": False}, "usage": {"include": True}},
    }


async def cached_raw_completion(client, body: dict, cache_dir: str | Path, max_retries: int = 4) -> dict:
    """returns {"text", "reasoning", "finish_reason", "cost_usd"} from disk or the network; retries only the network call.
    reasoning is what a provider returns in a separate field (deepseek); harmony prompts get everything in text."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()}.json"
    if path.exists():
        return {"reasoning": ""} | json.loads(path.read_text())
    for attempt in range(max_retries):
        try:
            response = await client.completions.create(**body)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            LOGGER.warning(f"raw call failed ({type(e).__name__}: {e}), retry {attempt + 1} of {max_retries - 1}")
            await asyncio.sleep(2**attempt)
            continue
        break
    dumped = response.model_dump()
    choice = dumped["choices"][0]
    out = {
        "text": choice.get("text") or "",
        "reasoning": choice.get("reasoning") or "",
        "finish_reason": choice.get("finish_reason"),
        "cost_usd": (dumped.get("usage") or {}).get("cost") or 0.0,
    }
    path.write_text(json.dumps(out))
    return out
