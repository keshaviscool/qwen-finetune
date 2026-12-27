import subprocess
import modal

app = modal.App("qwen-grpo")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("uv")
    .add_local_file("GRPO_finetune.py", "/root/GRPO_finetune.py")
    .add_local_file("eval_grpo.py", "/root/eval_grpo.py")
    .add_local_file("infer.py", "/root/infer.py")
)


@app.function(image=image, gpu="H100", timeout=6 * 60 * 60, secrets=[modal.Secret.from_name("huggingface")])
def train():
    # uv installs the dependencies listed at the top of the script
    subprocess.run(["uv", "run", "/root/GRPO_finetune.py"], check=True)


@app.function(image=image, gpu="A100-80GB", timeout=6 * 60 * 60, secrets=[modal.Secret.from_name("huggingface")])
def eval_grpo(n: int = 0):
    args = ["--n", str(n)] if n else []
    subprocess.run(["uv", "run", "/root/eval_grpo.py", *args], check=True, cwd="/root")
