# qwen finetune (sft + grpo)

i took qwen2.5-0.5b and tried to make it better at math word problems. first with sft, then with grpo on top of it. the training loops are written in plain pytorch, no trl, because i wanted to understand how it actually works.

the model is trained to answer like this:

```
<thinking>...</thinking><answer>25</answer>
```

## files

1. `SFT_finetune.py` - step one. trains the base model on gsm8k so it learns the format
2. `GRPO_finetune.py` - step two. starts from the best sft model and trains it with rewards
3. `infer.py` - loads a model, generates answers and checks them. compares base vs sft
4. `eval_grpo.py` - gsm8k test accuracy for base, sft and all the grpo checkpoints
5. `modal_run.py` - runs grpo training and eval on modal gpus

## setup

1. install modal and login

```
python3 -m venv env
env/bin/pip install modal
env/bin/modal setup
```

2. add a modal secret called `huggingface` with your `HF_TOKEN` in it (needs write access)
3. change the repo names in the scripts to your own, mine are private

## what to run first

1. sft. this one is not in `modal_run.py`, so run it on any machine with a gpu and uv, logged in to hugging face

```
uv run SFT_finetune.py
```

2. grpo, on modal

```
env/bin/modal run --detach modal_run.py::train
```

3. quick eval on 50 questions, just to check that it works

```
env/bin/modal run modal_run.py::eval_grpo --n 50
```

4. full eval on all 1319 test questions

```
env/bin/modal run --detach modal_run.py::eval_grpo
```

## how the grpo part works

1. take 8 questions and generate 32 answers for each
2. give every answer a reward: 1 if correct, 0 if wrong, -0.5 if the format is broken
3. compare each answer with the other answers to the same question, so better than average gets pushed up and worse gets pushed down
4. update the model 4 times on the same batch, with clipping so it doesn't move too far
5. every 25 steps check accuracy on 100 held out questions and push a checkpoint to hugging face. the best one goes in `best/`

## notes

1. grpo trains on openmathinstruct-2 (the augmented gsm8k part), not on gsm8k itself
2. the accuracy printed during training is on those 100 held out questions, so don't compare it with the `eval_grpo.py` numbers
3. kl penalty is in the code but turned off for now (`KL_BETA=0`)
4. log probs are done 16 sequences at a time, the full batch doesn't fit in 80gb
