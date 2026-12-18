# minimax-h3-worker (TRIAL)

RunPod serverless trial worker for PinkCherry MiniMax H3 hybrid v1.8.
It is separate from the live LTX, PinkCherry LTX, Wan, and Qwen workers.

## Recipe

- Diffusion model: PinkCherry hybrid v1.8 pruned INT8, 21.1GB
- Text encoder: Qwen3-VL 32B MiniMax H3 NVFP4 AWQ, 15.7GB
- Video VAE FP16 + audio VAE FP32, 5.8GB
- LightX2V FL2V Turbo 8-step LoRA, 2.0GB, strength 1.0
- Total baked models: about 44.5GB
- ComfyUI v0.49.2, core MiniMax H3 nodes only
- Ref2VA workflow: up to 9 reference images, native stereo audio
- Default sampling: Euler, simple scheduler, 12 steps, following the
  PinkCherry H3 author's Turbo recipe
- Default output: 768x1152, 124 frames at 24fps (about 5.2 seconds)

The author's workflow also contains KJNodes preview/sage-attention nodes
and VideoHelperSuite output. Those are omitted here; core CreateVideo and
SaveVideo produce the MP4 instead.

## Risks / unverified points

- RunPod's 30-minute build limit may reject the roughly 50GB image.
- The author's workflow names the INT8 text encoder; this trial uses the
  smaller NVFP4 AWQ encoder from Comfy-Org to keep the image near 50GB.
- Face fidelity, explicit-motion quality, generation time, and per-clip
  cost are unverified until one real job runs.
- MiniMax H3's license excludes the EU, UK, South Korea, and US. The
  endpoint should be restricted to an allowed datacenter when RunPod
  exposes that choice.
