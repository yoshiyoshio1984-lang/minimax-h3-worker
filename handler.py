"""
RunPod serverless trial worker: PinkCherry MiniMax H3 hybrid v1.8
via ComfyUI core nodes.

JSON contract (compatible with the app's LTX/Pink workers, plus references):
  Input (job["input"]):
    prompt                    str, required
    image_base64              str, optional - first reference image
    reference_images_base64   list[str], optional - up to 9 references total
    negative_prompt           str, optional - appended as an avoid clause
                              because Ref2VA uses a single conditioning path
    width                     int, optional - default 768, multiple of 32
    height                    int, optional - default 1152, multiple of 32
    num_frames                int, optional - converted to a valid H3 length
    duration_seconds          float, optional - used when num_frames absent
    frame_rate                float, optional - fixed at 24 by MiniMax H3
    num_inference_steps       int, optional - default 12 with Turbo LoRA
    seed                      int, optional - default random
  Output:
    {"video_base64": str, "width": int, "height": int, "fps": 24,
     "num_frames": int, "seed": int,
     "model": "SexGod1979/PinkCherry-NSFW_MiniMax-H3-v1.8",
     "has_audio": true, "mode": "h3-ref2va" | "h3-t2va"}

Recommended GPU: 48GB PRO band (Blackwell) for the NVFP4 text encoder.
"""

import base64
import glob
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import runpod

COMFYUI_DIR = "/comfyui"
COMFYUI_URL = "http://127.0.0.1:8188"
INPUT_DIR = os.path.join(COMFYUI_DIR, "input")
OUTPUT_DIR = os.path.join(COMFYUI_DIR, "output")

MODEL_NAME = "PinkCherry_hybrid_v1.8_int8_minimax_h3.safetensors"
ENCODER_NAME = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE_NAME = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE_NAME = "minimax_h3_audio_vae_fp32.safetensors"
TURBO_LORA_NAME = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
MODEL_LABEL = "SexGod1979/PinkCherry-NSFW_MiniMax-H3-v1.8"

DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 1152
DEFAULT_DURATION_SECONDS = 5.0
DEFAULT_STEPS = 12
FPS = 24.0
JOB_TIMEOUT_SEC = 1500


def log(*args):
    print(*args, flush=True)


def download_models():
    log("Downloading models (if needed) ...")
    subprocess.run(["/bin/bash", "/download_models.sh"], check=True)
    log("Models ready.")


def start_comfyui():
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
         "--disable-auto-launch"],
        cwd=COMFYUI_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _pump():
        for line in proc.stdout:
            print("[comfyui]", line.rstrip(), flush=True)

    threading.Thread(target=_pump, daemon=True).start()

    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(COMFYUI_URL + "/system_stats", timeout=5) as r:
                if r.status == 200:
                    log("ComfyUI is ready.")
                    return proc
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("ComfyUI did not become ready within 600s")


def save_input_image(b64, name):
    raw = base64.b64decode(b64)
    path = os.path.join(INPUT_DIR, name)
    with open(path, "wb") as f:
        f.write(raw)
    return name


def valid_frame_count(duration_seconds):
    """MiniMax H3 lengths follow the template's 17-frame cadence."""
    frames = max(5, round(float(duration_seconds) * FPS))
    frames += (5 - (frames % 17)) % 17
    return frames


def build_prompt(prompt, negative, reference_count):
    text = prompt.strip()
    if reference_count and "<Picture" not in text:
        if reference_count == 1:
            prefix = (
                "<Picture 1> is the reference for the woman's identity, face, "
                "hair, and body. Keep the same woman throughout. "
            )
        else:
            tags = ", ".join(
                f"<Picture {i + 1}>" for i in range(reference_count)
            )
            prefix = (
                f"{tags} are references for the same woman's identity, face, "
                "hair, and body. Keep the same woman throughout. "
            )
        text = prefix + text
    if negative:
        text += f" Avoid: {negative.strip()}"
    return text


def build_workflow(prompt_text, image_names, width, height, num_frames,
                   steps, seed):
    wf = {}
    wf["1"] = {"class_type": "UNETLoader",
               "inputs": {"unet_name": MODEL_NAME, "weight_dtype": "default"}}
    wf["2"] = {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["1", 0], "lora_name": TURBO_LORA_NAME,
                          "strength_model": 1.0}}
    wf["3"] = {"class_type": "CLIPLoader",
               "inputs": {"clip_name": ENCODER_NAME, "type": "minimax",
                          "device": "default"}}
    wf["4"] = {"class_type": "VAELoader",
               "inputs": {"vae_name": VIDEO_VAE_NAME}}
    wf["5"] = {"class_type": "VAELoader",
               "inputs": {"vae_name": AUDIO_VAE_NAME}}

    ref_inputs = {
        "clip": ["3", 0],
        "vae": ["4", 0],
        "audio_vae": ["5", 0],
        "prompt": prompt_text,
        "width": width,
        "height": height,
        "length": num_frames,
        "ref_image_size": "match",
    }
    next_id = 10
    for index, image_name in enumerate(image_names[:9]):
        node_id = str(next_id)
        next_id += 1
        wf[node_id] = {"class_type": "LoadImage",
                       "inputs": {"image": image_name}}
        ref_inputs[f"ref_images.ref_image_{index}"] = [node_id, 0]

    wf["6"] = {"class_type": "MiniMaxH3ReferenceToVideo",
               "inputs": ref_inputs}
    wf["7"] = {"class_type": "BasicGuider",
               "inputs": {"model": ["2", 0], "conditioning": ["6", 0]}}
    wf["8"] = {"class_type": "RandomNoise",
               "inputs": {"noise_seed": seed}}
    wf["9"] = {"class_type": "KSamplerSelect",
               "inputs": {"sampler_name": "euler"}}
    wf["20"] = {"class_type": "BasicScheduler",
                "inputs": {"model": ["2", 0], "scheduler": "simple",
                           "steps": steps, "denoise": 1.0}}
    wf["21"] = {"class_type": "SamplerCustomAdvanced",
                "inputs": {"noise": ["8", 0], "guider": ["7", 0],
                           "sampler": ["9", 0], "sigmas": ["20", 0],
                           "latent_image": ["6", 1]}}
    wf["22"] = {"class_type": "VAEDecode",
                "inputs": {"samples": ["21", 0], "vae": ["4", 0]}}
    wf["23"] = {"class_type": "VAEDecodeAudio",
                "inputs": {"samples": ["21", 0], "vae": ["5", 0]}}
    wf["24"] = {"class_type": "CreateVideo",
                "inputs": {"images": ["22", 0], "audio": ["23", 0],
                           "fps": FPS}}
    wf["25"] = {"class_type": "SaveVideo",
                "inputs": {"video": ["24", 0],
                           "filename_prefix": "minimax_h3",
                           "format": "mp4", "codec": "h264"}}
    return wf


def run_workflow(workflow):
    started = time.time()
    client_id = uuid.uuid4().hex
    payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode()
    req = urllib.request.Request(COMFYUI_URL + "/prompt", data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"ComfyUI /prompt HTTP {e.code}: {body}")
    if resp.get("node_errors"):
        raise RuntimeError(f"Workflow validation errors: {resp['node_errors']}")
    prompt_id = resp["prompt_id"]
    log(f"Queued ComfyUI prompt {prompt_id}")

    deadline = time.time() + JOB_TIMEOUT_SEC
    while time.time() < deadline:
        time.sleep(2)
        with urllib.request.urlopen(
                COMFYUI_URL + f"/history/{prompt_id}", timeout=30) as r:
            history = json.loads(r.read())
        if prompt_id not in history:
            continue
        entry = history[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            msgs = [m for m in status.get("messages", [])
                    if m and m[0] == "execution_error"]
            raise RuntimeError(f"ComfyUI execution error: {msgs}")
        if status.get("completed"):
            files = glob.glob(
                os.path.join(OUTPUT_DIR, "**", "minimax_h3*.mp4"),
                recursive=True,
            )
            files = [f for f in files if os.path.getmtime(f) >= started - 5]
            if not files:
                raise RuntimeError("Workflow completed but produced no video file")
            newest = max(files, key=os.path.getmtime)
            with open(newest, "rb") as f:
                return f.read()
    raise RuntimeError(f"Workflow timed out after {JOB_TIMEOUT_SEC}s")


def handler(job):
    job_input = job.get("input", {}) or {}

    prompt = (job_input.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required"}
    negative = (job_input.get("negative_prompt") or "").strip()

    references = []
    if job_input.get("image_base64"):
        references.append(job_input["image_base64"])
    extra_refs = job_input.get("reference_images_base64") or []
    if isinstance(extra_refs, list):
        references.extend([x for x in extra_refs if x])
    references = references[:9]

    width = int(job_input.get("width", DEFAULT_WIDTH))
    height = int(job_input.get("height", DEFAULT_HEIGHT))
    width = max(32, (width // 32) * 32)
    height = max(32, (height // 32) * 32)

    if job_input.get("num_frames") is not None:
        duration = float(job_input["num_frames"]) / FPS
    else:
        duration = float(
            job_input.get("duration_seconds", DEFAULT_DURATION_SECONDS)
        )
    duration = min(15.0, max(4.0, duration))
    num_frames = valid_frame_count(duration)

    steps = int(job_input.get("num_inference_steps", DEFAULT_STEPS))
    steps = min(40, max(1, steps))

    seed_in = job_input.get("seed", -1)
    if seed_in is None or int(seed_in) < 0:
        seed = random.randint(0, 2**31 - 1)
    else:
        seed = int(seed_in)

    job_tag = uuid.uuid4().hex[:8]
    image_names = []
    try:
        for index, image_b64 in enumerate(references):
            image_names.append(
                save_input_image(image_b64, f"{job_tag}_ref{index}.png")
            )
        prompt_text = build_prompt(prompt, negative, len(image_names))
        workflow = build_workflow(
            prompt_text, image_names, width, height, num_frames, steps, seed
        )
        video_bytes = run_workflow(workflow)
    finally:
        for image_name in image_names:
            try:
                os.remove(os.path.join(INPUT_DIR, image_name))
            except OSError:
                pass

    return {
        "video_base64": base64.b64encode(video_bytes).decode(),
        "width": width,
        "height": height,
        "fps": FPS,
        "num_frames": num_frames,
        "seed": seed,
        "model": MODEL_LABEL,
        "has_audio": True,
        "mode": "h3-ref2va" if image_names else "h3-t2va",
    }


download_models()
start_comfyui()
print("Model loaded.", flush=True)
runpod.serverless.start({"handler": handler})
