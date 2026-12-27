# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "accelerate", "datasets", "huggingface_hub"]
# ///
"""GSM8K test accuracy + sample response for every checkpoint in the GRPO repo (base and SFT-best as baselines)."""
import argparse
import re

import torch
from datasets import load_dataset
from huggingface_hub import HfApi

from infer import BASE_REPO, SAMPLE_QUESTION, SFT_REPO, SFT_SUBFOLDER, evaluate, extract_answer, generate, load

GRPO_REPO = "keshavsharma/qwen-0.5b-openinstruct-grpo"


def grpo_checkpoints():
    files = HfApi().list_repo_files(GRPO_REPO)
    folders = {f.split("/")[0] for f in files if f.endswith("/config.json")}
    step = lambda f: int(m.group(1)) if (m := re.match(r"checkpoint-(\d+)", f)) else float("inf")
    return sorted(folders, key=lambda f: (step(f), f))  # checkpoint-* by step, then "best"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="limit # test examples (default: all 1319)")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    test_ds = load_dataset("openai/gsm8k", "main")["test"]
    if args.n:
        test_ds = test_ds.select(range(args.n))

    models = [("base", BASE_REPO, None), ("sft-best", SFT_REPO, SFT_SUBFOLDER)]
    models += [(f"grpo/{f}", GRPO_REPO, f) for f in grpo_checkpoints()]
    print("Evaluating:", *[m[0] for m in models], sep="\n  ")

    results, samples = {}, {}
    for name, repo, sub in models:
        print(f"\n=== {name} ===", flush=True)
        llm, tk = load(repo, sub)
        samples[name] = generate(llm, tk, [SAMPLE_QUESTION])[0]
        results[name] = evaluate(llm, tk, test_ds, args.batch_size)
        print(f"{name}: {results[name]:.2%}", flush=True)
        del llm
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("SAMPLE PROMPT:\n" + SAMPLE_QUESTION + "\n(expected answer: 25)")
    for name, resp in samples.items():
        print(f"\n--- {name} response ---\n{resp.strip()}")
        print(f"[extracted: {extract_answer(resp)}]")

    print("\n" + "=" * 60)
    print(f"GSM8K test accuracy ({len(test_ds)} examples, greedy)")
    width = max(len(n) for n in results)
    for name, acc in results.items():
        print(f"  {name:{width}s}  {acc:.2%}")
