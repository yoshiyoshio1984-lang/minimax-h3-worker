#!/bin/bash
# Model files for the PinkCherry MiniMax H3 hybrid v1.8 trial worker.
# Total ~44.5GB, baked into the Docker image.
set -e

M=/comfyui/models
mkdir -p "$M/diffusion_models" "$M/text_encoders" "$M/vae" "$M/loras"

dl() {
  if [ ! -f "$2" ]; then
    echo "Downloading $2"
    wget -q -O "$2.part" "$1" && mv "$2.part" "$2"
  else
    echo "Already present: $2"
  fi
}

# PinkCherry MiniMax H3 hybrid v1.8, pruned INT8, ~21.1GB.
# The file is renamed to the name used by the author's workflow.
dl "https://huggingface.co/SexGod1979/PinkCherry-NSFW_MiniMax-H3/resolve/main/1.8-hybrid/PinkCherry_hybrid_v1.8_int8_minimax_h3_pruned.safetensors" \
   "$M/diffusion_models/PinkCherry_hybrid_v1.8_int8_minimax_h3.safetensors"

# Qwen3-VL 32B MiniMax H3 text encoder, NVFP4 AWQ, ~15.7GB.
dl "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
   "$M/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"

# Video and audio VAEs, ~5.8GB total.
dl "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors" \
   "$M/vae/minimax_h3_video_vae_fp16.safetensors"
dl "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors" \
   "$M/vae/minimax_h3_audio_vae_fp32.safetensors"

# LightX2V Turbo LoRA used by the PinkCherry H3 author, ~2.0GB.
dl "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" \
   "$M/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

echo "All models ready."
