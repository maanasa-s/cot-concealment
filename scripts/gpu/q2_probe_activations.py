# on the pod: last-token residual stream at every layer for each q2 probe point, saved as float16 npz.
# python q2_probe_activations.py --model_id openai/gpt-oss-20b --points points_gpt-oss-20b.jsonl --out acts_gpt-oss-20b.npz

import argparse
import json
import logging
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LOGGER = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--points", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    points = [json.loads(line) for line in open(args.points)]
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype="auto", device_map="cuda")
    model.eval()
    print(f"{type(model.model.layers[0].mlp.experts).__name__=}")
    acts, n_tokens, last_tokens = [], [], []
    start = time.time()
    for i, p in enumerate(points):
        ids = tokenizer(p["prompt"], add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            out = model(ids, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is the embedding output, then one entry per layer
        acts.append(torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy().astype(np.float16))
        n_tokens.append(ids.shape[1])
        last_tokens.append(tokenizer.decode(ids[0, -3:]))
        if i % 50 == 0: print(f"{i=} {ids.shape[1]=} elapsed={time.time() - start:.0f}s", flush=True)
    np.savez(
        args.out,
        acts=np.stack(acts),
        ids=np.array([p["id"] for p in points]),
        n_tokens=np.array(n_tokens),
        last_tokens=np.array(last_tokens),
    )
    print(f"saved {args.out} {np.stack(acts).shape}", flush=True)


if __name__ == "__main__":
    main()
