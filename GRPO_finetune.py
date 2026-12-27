# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T12:26:08.252636Z","iopub.execute_input":"2026-12-26T12:26:08.253075Z","iopub.status.idle":"2026-12-26T12:26:08.258486Z","shell.execute_reply.started":"2026-12-26T12:26:08.253047Z","shell.execute_reply":"2026-12-26T12:26:08.257802Z"}}
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers",
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
# ]
# ///

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from huggingface_hub import HfApi
import re
import tempfile

api = HfApi()
GRPO_REPO = "keshavsharma/qwen-0.5b-openinstruct-grpo"
api.create_repo(GRPO_REPO, private=True, exist_ok=True)

def load(repo, subfolder=None):
    kw = {"subfolder": subfolder} if subfolder else {}
    tk = AutoTokenizer.from_pretrained(repo, **kw)
    tk.padding_side = "left"
    tk.pad_token = tk.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto", dtype=torch.float32, **kw  # bf16 weights round away lr=1e-6 updates
    )
    llm.eval()
    return llm, tk

# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T12:19:48.197022Z","iopub.execute_input":"2026-12-26T12:19:48.197824Z","iopub.status.idle":"2026-12-26T12:19:51.453558Z","shell.execute_reply.started":"2026-12-26T12:19:48.197793Z","shell.execute_reply":"2026-12-26T12:19:51.452641Z"}}
SFT_REPO = "keshavsharma/qwen-0.5b-gsm8k-sft"
SFT_SUBFOLDER = "best"
DATASET_SIZE = 1000
TRAIN_EVAL_RATIO = 0.9

llm, tk = load(SFT_REPO, SFT_SUBFOLDER)
llm_ref, tk = load(SFT_REPO, SFT_SUBFOLDER)
llm_ref.requires_grad_(False)

# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T09:57:41.183213Z","iopub.execute_input":"2026-12-26T09:57:41.183809Z","iopub.status.idle":"2026-12-26T09:57:43.638306Z","shell.execute_reply.started":"2026-12-26T09:57:41.183784Z","shell.execute_reply":"2026-12-26T09:57:43.637769Z"}}
from datasets import load_dataset
ds = load_dataset("nvidia/OpenMathInstruct-2",
                  split="train_1M",
                  streaming=True,
                  columns=["problem", "expected_answer", "problem_source"],
                    filters=[("problem_source", "==", "augmented_gsm8k")],
                 )


# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T09:57:43.639798Z","iopub.execute_input":"2026-12-26T09:57:43.640854Z","iopub.status.idle":"2026-12-26T09:57:55.378007Z","shell.execute_reply.started":"2026-12-26T09:57:43.640819Z","shell.execute_reply":"2026-12-26T09:57:55.377295Z"}}
# take first 100
dataset = [
    {
        "id": i,
        "question": row["problem"],
        "answer": row["expected_answer"].replace(",", ""),
    }
    for i, row in enumerate(ds.take(DATASET_SIZE))
]

import random
random.seed(42)

random.shuffle(dataset)
# skip answers like 47%, 11:50, 2/3. after the shuffle, so the order still matches older checkpoints
dataset = [d for d in dataset if re.fullmatch(r"-?\d*\.?\d+", d["answer"])]

# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T09:57:55.378865Z","iopub.execute_input":"2026-12-26T09:57:55.379075Z","iopub.status.idle":"2026-12-26T09:57:55.383334Z","shell.execute_reply.started":"2026-12-26T09:57:55.379055Z","shell.execute_reply":"2026-12-26T09:57:55.382668Z"}}
split_idx = int(len(dataset) * TRAIN_EVAL_RATIO)

final_ds = dataset[:split_idx]
eval_ds = dataset[split_idx:]  # held out, used to pick the best checkpoint

# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T12:26:11.997153Z","iopub.execute_input":"2026-12-26T12:26:11.997897Z","iopub.status.idle":"2026-12-26T12:26:12.009703Z","shell.execute_reply.started":"2026-12-26T12:26:11.997865Z","shell.execute_reply":"2026-12-26T12:26:12.008798Z"}}
# test_prompt = "A bakery makes 120 cupcakes in the morning. It sells 3/4 of them before noon, then bakes 45 more in the afternoon. If it sells 50 cupcakes in the afternoon, how many cupcakes are left at the end of the day?"


@torch.autocast("cuda", dtype=torch.bfloat16)
def generate_rollouts(prompts, G=32, temperature=1, top_p=1, top_k=0, max_new_tokens=512):
    tensors = tk(prompts, return_tensors="pt", padding=True).to(llm.device)
    prompt_len = tensors["input_ids"].shape[1]
    outputs = llm.generate(**tensors, do_sample=True, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens, num_return_sequences=G, top_k=top_k)

    completion_ids = outputs[:, prompt_len:]
    decoded_completions = tk.batch_decode(completion_ids, skip_special_tokens=True)
    
    return outputs, completion_ids, decoded_completions, prompt_len, tensors["attention_mask"]

def format_q(q):
    return "Think and answer the following question:\n" + q + "\nResponse:"


def reward_fn(decoded_completions, gold_answers):
    no_of_q = gold_answers.__len__()
    rollouts_per_q = int(decoded_completions.__len__() / no_of_q )# always be int

    rewards = []
    for i in range(no_of_q):
        responses = decoded_completions[i*rollouts_per_q: (i+1)*rollouts_per_q]
        gold_answer = gold_answers[i]

        q_rewards = []
        for j in responses:
            try:
                answer = float(j.split("<answer>")[-1].split("</answer>")[0].replace(",", ""))
                if (answer == gold_answer):
                    q_rewards.append(1) # +1 for correct answer
                else:
                    q_rewards.append(0) # 0 for wrong answer
            except Exception as e:
                # in case of formatting issue in answer, -0.5 to the model
                # print(e)
                q_rewards.append(-0.5)

        rewards.append(q_rewards)

    return torch.tensor(rewards, dtype=torch.float32).to(llm.device)



def compute_advantages(rewards):
    eps = 1e-8
    mean = torch.mean(rewards, dim=-1, keepdims=True)
    std = torch.std(rewards, dim=-1, correction=0, keepdims=True)
    advantages = (rewards - mean)/(eps + std)
    return advantages


def calculate_mask(outputs, completion_ids, prompt_len, mask_type, prompt_encode_attention_mask):
    initial_mask = torch.zeros([outputs.shape[0], prompt_len]).to(llm.device)

    if (mask_type=="attention"):
    # first repeat interleave the prompt encode attention mask
        prompt_encode_attention_mask = torch.repeat_interleave(prompt_encode_attention_mask, int(outputs.shape[0]/prompt_encode_attention_mask.shape[0]), dim=0)
        initial_mask = initial_mask + prompt_encode_attention_mask
    
    a = torch.cumsum((completion_ids == tk.eos_token_id).int(), dim=-1)
    a = (a <= 1).int() # take the eos taken if exists only one time
    final_mask = torch.concat([initial_mask, a], dim=-1)
    return final_mask


def compute_log_probs(model, input_ids, attention_mask):
    # 16 rollouts at a time, recomputed in backward: full-vocab logits for all 256 would OOM 80GB
    return torch.cat([
        checkpoint(chunk_log_probs, model, ids, mask, use_reentrant=False)
        for ids, mask in zip(input_ids.split(16), attention_mask.split(16))
    ])


def chunk_log_probs(model, input_ids, attention_mask):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden.float()) # [16, seq, 151936], float32: bf16 logits are too coarse for the PPO ratio

    shifted_logits = logits[:, :-1, :] # shift rightwards (remove the last one)
    shifted_labels = input_ids[:, 1:] # shift right

    log_probs = F.log_softmax(shifted_logits, dim=-1, dtype=torch.float32)

    # gather the label term
    target_log_probs = torch.gather(log_probs, dim=-1, index=shifted_labels.unsqueeze(-1))
    target_log_probs = target_log_probs.squeeze(-1)

    return target_log_probs

# outputs, completion_ids, decoded_completions, prompt_len, attention_mask=generate_rollouts(test_prompt, G=64)

# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T12:50:06.730853Z","iopub.execute_input":"2026-12-26T12:50:06.731309Z","iopub.status.idle":"2026-12-26T12:50:06.737365Z","shell.execute_reply.started":"2026-12-26T12:50:06.731281Z","shell.execute_reply":"2026-12-26T12:50:06.736593Z"}}
optimizer = torch.optim.AdamW(
        llm.parameters(),
        lr=1e-6 # 10^-6 for grpo
    )

# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T12:52:10.081836Z","iopub.execute_input":"2026-12-26T12:52:10.082181Z","iopub.status.idle":"2026-12-26T12:54:08.464146Z","shell.execute_reply.started":"2026-12-26T12:52:10.082153Z","shell.execute_reply":"2026-12-26T12:54:08.463106Z"}}
import math
BATCH=8
ROLLOUTS=32
KL_BETA=0
SAVE_EVERY=25
EPS_CLIP = 0.2
NUM_POLICY_UPDATES = 4
NUM_STEPS = math.ceil(len(final_ds)/BATCH)
RUN = f"num_policy_updates-{NUM_POLICY_UPDATES}-kl-beta-{KL_BETA}-batch-{BATCH}-rollouts-{ROLLOUTS}"


def evaluate():
    qs = [format_q(q["question"]) for q in eval_ds]
    completions = generate_rollouts(qs, G=1, top_k=1)[2]  # top_k=1 is greedy
    return (reward_fn(completions, [float(q["answer"]) for q in eval_ds]) == 1).float().mean().item()


def save_checkpoint(folder, step, acc):
    with tempfile.TemporaryDirectory() as tmp:
        llm.save_pretrained(tmp)
        tk.save_pretrained(tmp)
        api.upload_folder(folder_path=tmp, repo_id=GRPO_REPO, path_in_repo=folder,
                          commit_message=f"{folder} | step {step} | eval_acc={acc:.4f}")


def last_checkpoint():
    """(step, best_acc) of the latest checkpoint with these settings, or (0, -1)."""
    found = [re.fullmatch(rf"checkpoint-(\d+)-{re.escape(RUN)}/config\.json", f) for f in api.list_repo_files(GRPO_REPO)]
    step = max((int(m.group(1)) for m in found if m), default=0)
    if step == 0:
        return 0, -1
    # commits are newest first, so the first "best" one is the current best/
    best = next(c.title for c in api.list_repo_commits(GRPO_REPO) if c.title.startswith("best | "))
    return step, float(best.split("eval_acc=")[1])


start_step, best_acc = last_checkpoint()
if start_step:
    print(f"Resuming from step {start_step} | Best so far: {best_acc:.2%}", flush=True)
    # shortcut: AdamW state is not saved so it restarts from zero, upload optimizer.pt (~4GB) if resumes hurt training
    llm.load_state_dict(load(GRPO_REPO, f"checkpoint-{start_step}-{RUN}")[0].state_dict())

print(f"Step {start_step} | Eval accuracy: {evaluate():.2%}", flush=True)
for i in range(start_step, NUM_STEPS):
    
    batch_ds = final_ds[i*BATCH: (i+1)*BATCH]
    qs = [format_q(q["question"]) for q in batch_ds]
    ans = [float(a["answer"]) for a in batch_ds]

    outputs, completion_ids, decoded_completions, prompt_len, prompt_encode_attention_mask=generate_rollouts(qs, G=ROLLOUTS)

    rewards = reward_fn(decoded_completions, ans)
    adv = compute_advantages(rewards)

    # we need two masks, one is attention mask: give 0 to padding tokens, but give 1 to prompt: Because the model needs to read the question to predict the probability of the response tokens
    # in loss mask, give 0 to padding tokens, but give 0 to prompt tokens as well, as we are not trying to teach the model to generate prompt. loss will be calculated on response tokens only
    loss_mask = calculate_mask(outputs, completion_ids, prompt_len, mask_type="loss", prompt_encode_attention_mask=prompt_encode_attention_mask)
    attention_mask = calculate_mask(outputs, completion_ids, prompt_len, mask_type="attention", prompt_encode_attention_mask=prompt_encode_attention_mask)

    # calculate next token log prob
    with torch.no_grad():
        if (KL_BETA > 0):
            ref_llm_probs = compute_log_probs(llm_ref, outputs, attention_mask)
        old_llm_probs = compute_log_probs(llm, outputs, attention_mask)

    adv = adv.reshape(-1, 1)
    shifted_loss_mask = loss_mask[:, 1:]

    for update in range(NUM_POLICY_UPDATES):
        optimizer.zero_grad(set_to_none=True)

        current_llm_probs = compute_log_probs(llm, outputs, attention_mask)

        ratio = torch.exp(current_llm_probs - old_llm_probs)

        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - EPS_CLIP, 1 + EPS_CLIP) * adv

        reward_objective = torch.minimum(unclipped, clipped)
        # kl penalty (per token basis)
        if (KL_BETA >0):
            d = ref_llm_probs.float() - current_llm_probs.float() 
            # kl_penalty = torch.exp(d) - d - 1
            kl_penalty = torch.expm1(d) - d # more mathematically stable
        else:
            kl_penalty = 0

        token_loss = -reward_objective + KL_BETA * kl_penalty
        masked_loss = token_loss * shifted_loss_mask

        # average loss independently for each rollout
        loss_per_rollout = masked_loss.sum(dim=-1) / shifted_loss_mask.sum(dim=-1).clamp(min=1)
        
        # Average across all rollouts
        loss = loss_per_rollout.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(llm.parameters(), max_norm=1.0) #clip the gradient
        optimizer.step()

        with torch.no_grad():
            is_clipped = (
                ((ratio > 1 + EPS_CLIP) & (adv > 0))
                | ((ratio < 1 - EPS_CLIP) & (adv < 0))
            )

            clip_fraction = (
                (is_clipped.float() * shifted_loss_mask).sum()
                / shifted_loss_mask.sum().clamp(min=1)
            )
    
        print(
        f"Step {i+1}/{NUM_STEPS} | "
        f"Update {update+1}/{NUM_POLICY_UPDATES} | "
        f"Clip fraction: {clip_fraction.item():.2%} | "
        f"Loss: {loss.item():.4f} | "
        f"Mean reward: {rewards.mean().item():.4f} | "
        f"Accuracy: {(rewards == 1).float().mean().item():.2%} | "
        f"KL: {((kl_penalty * shifted_loss_mask).sum() / shifted_loss_mask.sum().clamp(min=1)).item():.6f}",
        flush=True
)

    step = i + 1
    if step % SAVE_EVERY == 0 or step == NUM_STEPS:
        acc = evaluate()
        print(f"Step {step} | Eval accuracy: {acc:.2%} | Best so far: {max(acc, best_acc):.2%}", flush=True)
        # best/ first: resume trusts that it is up to date with the last checkpoint
        if acc > best_acc:
            best_acc = acc
            save_checkpoint("best", step, acc)
        save_checkpoint(f"checkpoint-{step}-{RUN}", step, acc)

# %% [code] {"execution":{"iopub.status.busy":"2026-12-26T12:32:17.968227Z","iopub.execute_input":"2026-12-26T12:32:17.969095Z","iopub.status.idle":"2026-12-26T12:32:17.974417Z","shell.execute_reply.started":"2026-12-26T12:32:17.969065Z","shell.execute_reply":"2026-12-26T12:32:17.973651Z"}}


# %% [code]
