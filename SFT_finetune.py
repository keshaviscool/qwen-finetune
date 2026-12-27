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
from datasets import load_dataset
import math
import torch
import torch.nn.functional as F
# preferred output format: <reason>...</reason><answer>...</answer>


## initialize hf repo
from huggingface_hub import HfApi
from pathlib import Path
import json
import tempfile

api = HfApi()

REPO_ID = "keshavsharma/qwen-0.5b-gsm8k-sft"

api.create_repo(
    repo_id=REPO_ID,
    repo_type="model",
    private=True,
    exist_ok=True
)

llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="auto")
tk = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
tk.padding_side = "left"
tk.pad_token = tk.eos_token


dataset = load_dataset("openai/gsm8k", "main")
train_ds, test_ds = dataset["train"], dataset["test"]


def prepare_data(dataset):
    # prepare data
    questions = dataset["question"]
    answers = dataset["answer"]
    PROMPT_PREFIX = "Think and answer the following question:\n"
    PROMPT_SUFFIX = "\nResponse:"
    
    prompts = [PROMPT_PREFIX + q + PROMPT_SUFFIX for q in questions]
    gold_responses = ["<thinking>"+a.split("####")[0].strip()+"</thinking>"+"<answer>"+a.split("####")[1].strip()+"</answer>" for a in answers] # we want exactly this response, so we will SFT on this (teacher forcing)
    
    prompt_ids = [tk(p, add_special_tokens=False)["input_ids"] for p in prompts]
    
    response_ids = [tk(r, add_special_tokens=False)["input_ids"] for r in gold_responses]
    
    inputs = [
        prompt_ids[i] + response_ids[i] + [tk.eos_token_id]
        for i in range(len(prompts))
    ]
    # for loss mask generation later
    prompts_len = torch.tensor(
        [len(p) for p in prompt_ids],
        dtype=torch.long,
        device=llm.device
    )

    return inputs, prompts_len


def compute_loss(ds, batch_prompts_len):
    enc = tk.pad(
    {"input_ids": ds},
    return_tensors="pt",
    padding=True
    ).to(llm.device)
    
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    
    loss_mask = torch.ones_like(enc["input_ids"])
    
    padding_len = attention_mask.shape[1] - attention_mask.sum(dim=1)

    response_start = (batch_prompts_len + padding_len)
    
    for j in range(input_ids.shape[0]):
        loss_mask[j, :response_start[j]] = 0

    # forward pass (logits)
    outputs = llm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits # [4, 198, 151936]

    # shift the logits and mask
    shifted_logits = logits[:, :-1, :] # shift rightwards (remove the last one)
    shifted_labels = input_ids[:, 1:] # shift right
    shifted_mask = loss_mask[:, 1:] # it should be shifted right as well as the inputs_ids shifted


    # calculating loss
    log_probs = F.log_softmax(shifted_logits, dim=-1) # more stable then torch.softmax and then torch.log, of course you will calculate on shifted logits, as there is no use of caluclating log prob of the last token
    
    # print(log_probs.shape)
    # print(shifted_labels.shape) # torch.Size([4, 198, 151936]) # for every token, the next token probablities over the entire vocabulariy, batch response generation

    # gather the label term
    target_log_probs = torch.gather(log_probs, dim=-1, index=shifted_labels.unsqueeze(-1))
    target_log_probs = target_log_probs.squeeze(-1)

    token_loss = -target_log_probs # negative log likelihood 
    # now apply loss mask
    masked_loss = token_loss * shifted_mask

    # average batch loss
    loss = masked_loss.sum() / shifted_mask.sum()

    return loss, shifted_mask.sum()


def validate(val_inputs, val_prompts_len, BATCH_SIZE):
    llm.eval()
    print("=== validation running ===")

    total_loss = 0.0
    total_tokens = 0
    VAL_LENGTH = len(val_inputs)

    with torch.no_grad(): # do not calculate gradient computational graph for this loss
        for i in range(math.ceil(VAL_LENGTH/BATCH_SIZE)):

            ds = val_inputs[i*BATCH_SIZE:(i+1)*BATCH_SIZE]

            batch_prompts_len = val_prompts_len[
                i*BATCH_SIZE:(i+1)*BATCH_SIZE
            ]

            loss, num_tokens = compute_loss(
                ds, batch_prompts_len
            )

            total_loss += loss.item() * num_tokens.item()
            total_tokens += num_tokens.item()

            print(f"val batch {(i+1)} / {math.ceil(VAL_LENGTH/BATCH_SIZE)}")

    llm.train()
    return total_loss / total_tokens


LOG_FILE = Path("train_log.jsonl")


def log(record):
    print(record)
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")


def upload_logs():
    api.upload_file(
        path_or_fileobj=str(LOG_FILE),
        path_in_repo="train_log.jsonl",
        repo_id=REPO_ID,
    )


def save_checkpoint(step, val_loss, optimizer=None, folder=None):
    folder = folder or f"checkpoint-{step}"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        llm.save_pretrained(path)
        tk.save_pretrained(path)

        if optimizer is not None:
            torch.save(optimizer.state_dict(), path / "optimizer.pt")

        with open(path/"training_state.json", "w") as f:
            json.dump({
                "step": step,
                "val_loss": val_loss,
            }, f, indent=4)

        api.upload_folder(
            folder_path=path,
            repo_id=REPO_ID,
            path_in_repo=folder,
            commit_message=f"{folder} | step {step} | val_loss={val_loss:.4f}"
        )

llm.train()

BATCH_SIZE = 32
TRAIN_LENGTH = train_ds.__len__()
NUM_STEPS = math.ceil(TRAIN_LENGTH/BATCH_SIZE)
EVAL_EVERY = 100
SAVE_EVERY = 500

optimizer = torch.optim.AdamW(
        llm.parameters(),
        lr=1e-5 # 10^-5
    )

train_inputs, train_prompts_len = prepare_data(train_ds)
val_inputs, val_prompts_len = prepare_data(test_ds[:200])

val_loss = validate(val_inputs, val_prompts_len, BATCH_SIZE)
log({"step": 0, "val_loss": val_loss})


best_val_loss = float("inf")
best_step = None

for i in range(NUM_STEPS):
    step = i + 1
    optimizer.zero_grad(set_to_none=True) # clear the previous batch gradients, (you can also accumulate them, do some warmup batches, gradient accumulation and then update, and then do regular gradient update per batch, just an idea)
    # prepare data
    ds = train_inputs[i*BATCH_SIZE:(i+1)*BATCH_SIZE]
    batch_prompts_len = train_prompts_len[i*BATCH_SIZE:(i+1)*BATCH_SIZE]
    loss, num_tokens = compute_loss(ds, batch_prompts_len)
    loss.backward() # gradients calculated
    optimizer.step()

    record = {"step": step, "train_loss": loss.item()}

    if step % EVAL_EVERY == 0 or step == NUM_STEPS:
        val_loss = validate(val_inputs, val_prompts_len, BATCH_SIZE)
        record["val_loss"] = val_loss

        # best model: weights only (no optimizer) in best/ folder
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = step
            save_checkpoint(step, val_loss, folder="best")
            api.upload_file(
                path_or_fileobj=json.dumps({
                    "best_step": best_step,
                    "best_val_loss": best_val_loss,
                    "checkpoint": "best",
                }, indent=4).encode("utf-8"),
                path_in_repo="best_checkpoint.json",
                repo_id=REPO_ID
            )
            record["new_best"] = True

    log(record)

    if step % SAVE_EVERY == 0 or step == NUM_STEPS:
        save_checkpoint(step, val_loss, optimizer)

    if step % EVAL_EVERY == 0 or step == NUM_STEPS:
        upload_logs()

print(f"done | best step {best_step} | best val loss {best_val_loss:.4f}")
