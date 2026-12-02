"""Kaggle kernel for G-Kadry: fine-tunes the G-Micro chat checkpoint on Pani Grazyna interviews, exports slim fp16 weights and prints sample interviews. Settings: GPU T4 x2, internet on, kernel source jerzysukiennik/microg-finetune."""

import glob
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/JerzySukiennik/g-kadry.git"
WORK = "/kaggle/working"
SRC = f"{WORK}/g-kadry"
RUN = f"{WORK}/run"
OUT = f"{WORK}/out"
EPOCHS, LR, BATCH, ACCUM = "3", "5e-5", "8", "4"


def sh(*cmd):
    subprocess.run(list(cmd), check=True)


shutil.rmtree(SRC, ignore_errors=True)
sh("git", "clone", "--depth", "1", REPO, SRC)
os.chdir(SRC)
sh(sys.executable, "-m", "pip", "install", "-q", "tokenizers")

hits = sorted(glob.glob("/kaggle/input/**/sft/best.pt", recursive=True))
assert hits, "G-Micro chat checkpoint sft/best.pt not found in the kernel inputs"
base = hits[0]
print(f"base model: {base}", flush=True)

sh(sys.executable, "data/build_sft.py", "--out-prefix", f"{WORK}/kadry_sft")
sh(sys.executable, "train/finetune.py",
   "--init", base, "--data", f"{WORK}/kadry_sft", "--out", RUN,
   "--batch-size", BATCH, "--grad-accum", ACCUM, "--epochs", EPOCHS, "--lr", LR,
   "--warmup", "30", "--eval-every", "25", "--ckpt-every", "100000", "--log-every", "10")

import torch

os.makedirs(OUT, exist_ok=True)
for src, dst in (("best.pt", "g-kadry.pt"), ("ckpt.pt", "g-kadry-last.pt")):
    ck = torch.load(f"{RUN}/{src}", map_location="cpu", weights_only=False)
    torch.save({"model": {k: v.half() for k, v in ck["model"].items()}, "config": ck["config"],
                "step": ck["step"], "best_val": ck["best_val"]}, f"{OUT}/{dst}")
    print(f"exported {dst}: step {ck['step']}, best val {ck['best_val']:.4f}", flush=True)
    del ck
shutil.copy(f"{RUN}/log.jsonl", f"{OUT}/log.jsonl")

for name in ("g-kadry.pt", "g-kadry-last.pt"):
    res = subprocess.run([sys.executable, "runtime/sample.py", "--weights", f"{OUT}/{name}", "--device", "cuda"],
                         capture_output=True, text=True)
    print(f"\n##### samples from {name}\n{res.stdout}\n{res.stderr[-1500:]}", flush=True)
    with open(f"{OUT}/samples-{name}.txt", "w", encoding="utf-8") as f:
        f.write(res.stdout)

os.chdir(WORK)
shutil.rmtree(SRC, ignore_errors=True)
shutil.rmtree(RUN, ignore_errors=True)
for path in glob.glob(f"{WORK}/kadry_sft_*.bin"):
    os.remove(path)
print("done", flush=True)
