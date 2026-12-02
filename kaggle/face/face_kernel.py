"""Kaggle kernel for the G-Kadry video call: generates photoreal portraits of Pani Grazyna with SDXL and renders a looping mouth atlas for each with LivePortrait retargeting (six mouth shapes per frame, shared blinks, gaze and head sway), so the browser can pick the mouth shape from the voice level. Settings: GPU T4, internet on."""

import glob
import math
import os
import subprocess
import sys
import time
import traceback
import types

WORK = "/kaggle/working"
OUT = f"{WORK}/face"
LP = f"{WORK}/LivePortrait"
os.makedirs(OUT, exist_ok=True)

SEEDS = range(1, 9)
FPS = 25
LOOP = 10.0
TW, TH = 960, 540
COLS, ROWS = 3, 2
BLINKS = [0.9, 3.4, 5.1, 7.6, 9.2]
BLINK_SHAPE = {-2: 0.55, -1: 0.15, 0: 0.0, 1: 0.1, 2: 0.5, 3: 0.85}
MOUTHS = [
    {},
    {"lip": 0.08},
    {"lip": 0.17},
    {"lip": 0.30},
    {"lip": 0.14, "purse": 10.0, "pout": 0.03},
    {"lip": 0.10, "grin": 7.0},
]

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
    try:
        from diffusers import StableDiffusionXLPipeline
    except Exception as err:
        print(f"diffusers missing ({type(err).__name__}), installing", flush=True)
        sh(f"{sys.executable} -m pip install -q diffusers transformers accelerate safetensors", check=True)
        from diffusers import StableDiffusionXLPipeline
    repo = "SG161222/RealVisXL_V5.0"
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(repo, torch_dtype=torch.float16, variant="fp16")
    except Exception as err:
        print(f"fp16 variant unavailable ({err}), loading default", flush=True)
        pipe = StableDiffusionXLPipeline.from_pretrained(repo, torch_dtype=torch.float16)
    pipe.to("cuda")
    for seed in SEEDS:
        gen = torch.Generator("cuda").manual_seed(seed)
        img = pipe(PROMPT, negative_prompt=NEGATIVE, width=1344, height=768, num_inference_steps=32,
                   guidance_scale=5.0, generator=gen).images[0]
        img.save(f"{OUT}/portrait_{seed:02d}.png")
        print(f"portrait {seed} saved", flush=True)
    del pipe
    torch.cuda.empty_cache()


def setup():
    sh(f"git clone --depth 1 https://github.com/KwaiVGI/LivePortrait {LP}", check=True)
    os.chdir(LP)
    sh(f"{sys.executable} -m pip install -q tyro pykalman onnxruntime-gpu onnx imageio imageio-ffmpeg lmdb ffmpeg-python rich")
    from huggingface_hub import snapshot_download
    snapshot_download("KwaiVGI/LivePortrait", local_dir="pretrained_weights", ignore_patterns=["*.git*", "README.md", "docs/*"])
    sh("ls pretrained_weights pretrained_weights/liveportrait pretrained_weights/insightface/models/buffalo_l")
    sh(f"{sys.executable} -c \"import numpy, torch, onnxruntime; print(numpy.__version__, torch.__version__, onnxruntime.__version__, onnxruntime.get_available_providers())\"")
    sys.path.insert(0, LP)
    try:
        import gradio
    except Exception as err:
        print(f"gradio unavailable ({type(err).__name__}), using a stub", flush=True)
        stub = types.ModuleType("gradio")
        stub.Error = RuntimeError
        stub.Info = print
        sys.modules["gradio"] = stub
    from src.config.argument_config import ArgumentConfig
    from src.config.crop_config import CropConfig
    from src.config.inference_config import InferenceConfig
    from src.gradio_pipeline import GradioPipeline
    args = ArgumentConfig()
    pick = lambda cls: cls(**{k: v for k, v in args.__dict__.items() if hasattr(cls, k)})
    return GradioPipeline(inference_cfg=pick(InferenceConfig), crop_cfg=pick(CropConfig), args=args)


class Source:
    def __init__(self, pipe, path):
        from src.utils.retargeting_utils import calc_eye_close_ratio, calc_lip_close_ratio
        self.pipe = pipe
        self.w = pipe.live_portrait_wrapper
        dev = self.w.device
        f_s, x_s, R_s, _, info, lmk, M, mask, img = pipe.prepare_retargeting_image(path, 0, 0, 0, 2.5, flag_do_crop=True)
        self.f_s, self.x_s, self.R_s = f_s.to(dev), x_s.to(dev), R_s.to(dev)
        self.info = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in info.items()}
        self.lmk, self.M, self.mask, self.img = lmk, M, mask, img
        self.eye0 = float(calc_eye_close_ratio(lmk[None]).mean())
        self.lip0 = float(calc_lip_close_ratio(lmk[None])[0][0])
        print(f"source {os.path.basename(path)}: image {img.shape}, eye {self.eye0:.3f}, lip {self.lip0:.3f}", flush=True)

    def render(self, p, full=True):
        import torch
        from src.utils.camera import get_rotation_matrix
        from src.utils.crop import paste_back
        g, w, info = self.pipe, self.w, self.info
        with torch.no_grad():
            R_d = get_rotation_matrix(info["pitch"] + p.get("pitch", 0.0), info["yaw"] + p.get("yaw", 0.0),
                                      info["roll"] + p.get("roll", 0.0)).to(w.device)
            R_new = (R_d @ self.R_s.permute(0, 2, 1)) @ self.R_s
            delta = info["exp"].clone()
            if p.get("gx") or p.get("gy"):
                delta = g.update_delta_new_eyeball_direction(float(p.get("gx", 0.0)), float(p.get("gy", 0.0)), delta)
            if p.get("smile"):
                delta = g.update_delta_new_smile(float(p["smile"]), delta)
            if p.get("brow"):
                delta = g.update_delta_new_eyebrow(float(p["brow"]), delta)
            if p.get("pout"):
                delta = g.update_delta_new_lip_variation_zero(float(p["pout"]), delta)
            if p.get("purse"):
                delta = g.update_delta_new_lip_variation_one(float(p["purse"]), delta)
            if p.get("grin"):
                delta = g.update_delta_new_lip_variation_two(float(p["grin"]), delta)
            if p.get("open"):
                delta = g.update_delta_new_lip_variation_three(float(p["open"]), delta)
            x_d = info["scale"] * (info["kp"] @ R_new + delta) + info["t"]
            if p.get("eye") is not None:
                x_d = x_d + w.retarget_eye(self.x_s, w.calc_combined_eye_ratio([[float(p["eye"])]], self.lmk))
            if p.get("lip") is not None:
                x_d = x_d + w.retarget_lip(self.x_s, w.calc_combined_lip_ratio([[float(p["lip"])]], self.lmk))
            x_d = w.stitching(self.x_s, x_d)
            out = w.parse_output(w.warp_decode(self.f_s, self.x_s, x_d)["out"])[0]
        return paste_back(out, self.M, self.img, self.mask) if full else out


def bump(t, center, width):
    d = abs(t - center) / (width / 2)
    return 0.0 if d >= 1 else 0.5 * (1 + math.cos(math.pi * d))


def motion(i, n, eye0):
    t = i / n
    s = lambda k, ph: math.sin(2 * math.pi * k * t + ph)
    p = {
        "yaw": 2.0 * s(1, 0.3) + 0.8 * s(3, 1.7),
        "pitch": 1.2 * s(2, 1.1) + 0.5 * s(5, 0.4),
        "roll": 0.9 * s(1, 2.4) + 0.4 * s(4, 0.9),
        "gy": -22.0 * bump(t, 0.62, 0.13),
        "gx": 7.0 * bump(t, 0.17, 0.09),
        "brow": 12.0 * bump(t, 0.29, 0.10),
    }
    for sec in BLINKS:
        off = i - round(sec * FPS)
        if off in BLINK_SHAPE:
            p["eye"] = eye0 * BLINK_SHAPE[off]
    return p


def tile(img):
    import cv2
    h, w = img.shape[:2]
    th = int(round(w * 9 / 16))
    if th <= h:
        y0 = (h - th) // 2
        img = img[y0:y0 + th]
    else:
        tw = int(round(h * 16 / 9))
        x0 = (w - tw) // 2
        img = img[:, x0:x0 + tw]
    return cv2.resize(img, (TW, TH), interpolation=cv2.INTER_AREA)


def atlas(pipe, seed):
    import cv2
    import numpy as np
    src = Source(pipe, f"{OUT}/portrait_{seed:02d}.png")
    n = int(LOOP * FPS)
    target = f"{OUT}/atlas_{seed:02d}.mp4"
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{COLS * TW}x{ROWS * TH}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
         "-g", str(FPS), "-movflags", "+faststart", target], stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n):
        base = motion(i, n, src.eye0)
        grid = np.zeros((ROWS * TH, COLS * TW, 3), np.uint8)
        for m, mouth in enumerate(MOUTHS):
            p = dict(base)
            p.update(mouth)
            if "lip" in mouth:
                p["lip"] = src.lip0 + mouth["lip"]
            r, c = divmod(m, COLS)
            grid[r * TH:(r + 1) * TH, c * TW:(c + 1) * TW] = tile(src.render(p))
        enc.stdin.write(grid.tobytes())
        if i == 0:
            small = cv2.resize(grid, (COLS * TW // 2, ROWS * TH // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{OUT}/sheet_{seed:02d}.jpg", np.ascontiguousarray(small[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(f"{OUT}/still_{seed:02d}.jpg", np.ascontiguousarray(grid[:TH, :TW, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if i % 50 == 0:
            print(f"atlas {seed}: frame {i}/{n}  {time.time() - t0:.0f}s", flush=True)
    enc.stdin.close()
    enc.wait()
    print(f"atlas {seed} done in {time.time() - t0:.0f}s, {os.path.getsize(target) / 1e6:.1f} MB", flush=True)
    return src


def calibration(src, seed):
    import cv2
    import numpy as np
    stills = [("source", {})]
    stills += [(f"lip {v}", {"lip": src.lip0 + v}) for v in (0.05, 0.1, 0.2, 0.3, 0.45)]
    stills += [(f"purse {v}", {"lip": src.lip0 + 0.12, "purse": v}) for v in (-15, -8, 8, 15)]
    stills += [(f"pout {v}", {"lip": src.lip0 + 0.12, "pout": v}) for v in (-0.06, 0.06)]
    stills += [(f"grin {v}", {"lip": src.lip0 + 0.1, "grin": v}) for v in (5, 10, 15)]
    stills += [(f"open {v}", {"open": v}) for v in (-60, 60, 110)]
    stills += [(f"smile {v}", {"smile": v}) for v in (-0.3, 0.6)]
    stills += [(f"brow {v}", {"brow": v}) for v in (-20, 20)]
    stills += [(f"gy {v}", {"gy": v}) for v in (-30, 30)]
    stills += [(f"gx {v}", {"gx": v}) for v in (-15, 15)]
    stills += [(f"eye x{v}", {"eye": src.eye0 * v}) for v in (0.0, 0.4)]
    stills += [(f"pitch {v}", {"pitch": v}) for v in (-8, 8)]
    stills += [(f"yaw {v}", {"yaw": v}) for v in (-8, 8)]
    stills += [(f"roll {v}", {"roll": v}) for v in (-6, 6)]
    cols = 6
    rows = math.ceil(len(stills) / cols)
    sheet = np.zeros((rows * 256, cols * 256, 3), np.uint8)
    for k, (label, p) in enumerate(stills):
        img = cv2.resize(src.render(p, full=False), (256, 256), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
        cv2.putText(img, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        r, c = divmod(k, cols)
        sheet[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] = img
    cv2.imwrite(f"{OUT}/calib_{seed:02d}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"calibration sheet {seed} saved ({len(stills)} stills)", flush=True)


def main():
    portraits()
    try:
        pipe = setup()
        for seed in SEEDS:
            try:
                src = atlas(pipe, seed)
                if seed in (1, 2):
                    calibration(src, seed)
            except Exception:
                print(f"atlas {seed} failed", flush=True)
                traceback.print_exc()
        sh(f"ls -la {OUT}")
    finally:
        os.chdir(WORK)
        subprocess.run(f"rm -rf {LP}", shell=True)
    print("done", flush=True)


main()
