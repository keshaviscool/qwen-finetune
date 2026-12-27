# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "accelerate", "datasets", "huggingface_hub"]
# ///
import argparse
import re
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SFT_REPO = "keshavsharma/qwen-0.5b-gsm8k-sft"
SFT_SUBFOLDER = "best"
BASE_REPO = "Qwen/Qwen2.5-0.5B"

# must match the prompt format used in training
PROMPT_PREFIX = "Think and answer the following question:\n"
PROMPT_SUFFIX = "\nResponse:"
# stop once answered, or when the model starts inventing a new question
STOP_STRINGS = ["</answer>", "Think and answer"]

SAMPLE_QUESTION = (
    "A bakery makes 120 cupcakes in the morning. It sells 3/4 of them before noon, "
    "then bakes 45 more in the afternoon. If it sells 50 cupcakes in the afternoon, "
    "how many cupcakes are left at the end of the day?"
)


def load(repo, subfolder=None):
    kw = {"subfolder": subfolder} if subfolder else {}
    tk = AutoTokenizer.from_pretrained(repo, **kw)
    tk.padding_side = "left"
    tk.pad_token = tk.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto", dtype=torch.bfloat16, **kw
    )
    llm.eval()
    return llm, tk


def generate(llm, tk, questions, max_new_tokens=512):
    prompts = [PROMPT_PREFIX + q + PROMPT_SUFFIX for q in questions]
    enc = tk(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(llm.device)
    with torch.no_grad():
        out = llm.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tk.eos_token_id,
            pad_token_id=tk.eos_token_id,
            stop_strings=STOP_STRINGS,
            tokenizer=tk,
        )
    return tk.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def to_number(s):
    if s is None:
        return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", "").replace("$", ""))
    return float(nums[-1]) if nums else None


def extract_answer(text):
    """<answer> tag if present (SFT model), else last number in the response (base model)."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if m:
        return to_number(m.group(1))
    text = text.split("Think and answer")[0]
    return to_number(text)


def evaluate(llm, tk, ds, batch_size):
    correct = 0
    for i in range(0, len(ds), batch_size):
        batch = ds[i:i + batch_size]
        responses = generate(llm, tk, batch["question"])
        for resp, gold in zip(responses, batch["answer"]):
            pred = extract_answer(resp)
            gold = to_number(gold.split("####")[1])
            correct += pred is not None and abs(pred - gold) < 1e-6
        done = min(i + batch_size, len(ds))
        print(f"  {done}/{len(ds)} | acc so far {correct / done:.2%}")
    return correct / len(ds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="limit # test examples (default: all 1319)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    test_ds = load_dataset("openai/gsm8k", "main")["test"]
    if args.n:
        test_ds = test_ds.select(range(args.n))

    results, samples = {}, {}
    for name, repo, sub in (("base", BASE_REPO, None), ("sft-best", SFT_REPO, SFT_SUBFOLDER)):
        print(f"\n=== {name} ===")
        llm, tk = load(repo, sub)
        samples[name] = generate(llm, tk, [SAMPLE_QUESTION])[0]
        results[name] = evaluate(llm, tk, test_ds, args.batch_size)
        del llm
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("SAMPLE PROMPT:\n" + SAMPLE_QUESTION + "\n(expected answer: 25)")
    for name, resp in samples.items():
        print(f"\n--- {name} response ---\n{resp.strip()}")
        print(f"[extracted: {extract_answer(resp)}]")

    print("\n" + "=" * 60)
    print(f"GSM8K test accuracy ({len(test_ds)} examples, greedy)")
    for name, acc in results.items():
        print(f"  {name:10s} {acc:.2%}")
