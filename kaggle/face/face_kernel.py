"""Kaggle kernel for the G-Kadry video call: generates photoreal portraits of Pani Grazyna with SDXL and animates them with LivePortrait, so the call shows a real-looking person. Settings: GPU T4, internet on."""

import glob
import os
import subprocess
import sys

WORK = "/kaggle/working"
OUT = f"{WORK}/face"
LP = f"{WORK}/LivePortrait"
os.makedirs(OUT, exist_ok=True)

PROMPT = ("webcam photo, video call screenshot, a stern Polish office clerk woman, 58 years old, short permed chestnut hair, "
          "glasses on a beaded chain, beige cardigan over a floral blouse, sitting at a desk facing the camera, looking straight "
          "into the lens, neutral unimpressed expression, closed mouth, head and shoulders centered, old-fashioned personnel office "
          "background with shelves of lever arch binders, a fern, a wall calendar, fluorescent office light, natural skin texture, "
          "photorealistic, sharp focus")
NEGATIVE = ("cartoon, illustration, 3d render, painting, anime, deformed, extra fingers, text, watermark, logo, smile, open mouth, "
            "teeth, blurry, hands near face, sunglasses")


def sh(cmd, check=False):
    print(f"$ {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True)
    if check and res.returncode:
        raise SystemExit(f"failed: {cmd}")
    return res.returncode


def portraits():
    import torch
    from diffusers import StableDiffusionXLPipeline
    repo = "SG161222/RealVisXL_V5.0"
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(repo, torch_dtype=torch.float16, variant="fp16")
    except Exception as err:
        print(f"fp16 variant unavailable ({err}), loading default", flush=True)
        pipe = StableDiffusionXLPipeline.from_pretrained(repo, torch_dtype=torch.float16)
    pipe.to("cuda")
    for seed in range(1, 9):
        gen = torch.Generator("cuda").manual_seed(seed)
        img = pipe(PROMPT, negative_prompt=NEGATIVE, width=1344, height=768, num_inference_steps=32,
                   guidance_scale=5.0, generator=gen).images[0]
        img.save(f"{OUT}/portrait_{seed:02d}.png")
        print(f"portrait {seed} saved", flush=True)
    del pipe
    torch.cuda.empty_cache()


def animate():
    sh(f"git clone --depth 1 https://github.com/KwaiVGI/LivePortrait {LP}", check=True)
    os.chdir(LP)
    sh("cat requirements_base.txt; cat requirements.txt")
    sh(f"{sys.executable} -m pip install -q tyro pykalman onnxruntime-gpu onnx imageio imageio-ffmpeg lmdb ffmpeg-python rich")
    sh("huggingface-cli download KwaiVGI/LivePortrait --local-dir pretrained_weights --exclude '*.git*' 'README.md' 'docs'", check=True)
    sh(f"{sys.executable} inference.py --help")
    sh("ls -la assets/examples/driving")
    sh(f"{sys.executable} -c \"import numpy, torch, onnxruntime; print(numpy.__version__, torch.__version__, onnxruntime.__version__, onnxruntime.get_available_providers())\"")
    drivers = sorted(glob.glob("assets/examples/driving/*.mp4"))
    for drv in drivers:
        sh(f"{sys.executable} inference.py -s {OUT}/portrait_01.png -d {drv} -o {OUT}/lp")
    for seed in range(2, 9):
        if drivers:
            sh(f"{sys.executable} inference.py -s {OUT}/portrait_{seed:02d}.png -d {drivers[0]} -o {OUT}/lp")
    for clip in sorted(glob.glob(f"{OUT}/lp/*.mp4")):
        if clip.endswith("_concat.mp4"):
            os.remove(clip)
            continue
        sheet = clip[:-4] + ".jpg"
        sh(f"ffmpeg -loglevel error -y -i '{clip}' -vf \"fps=1.5,scale=448:-1,tile=6x2\" -frames:v 1 '{sheet}'")
    sh(f"ls -la {OUT} {OUT}/lp")


portraits()
try:
    animate()
finally:
    os.chdir(WORK)
    subprocess.run(f"rm -rf {LP}", shell=True)
print("done", flush=True)
