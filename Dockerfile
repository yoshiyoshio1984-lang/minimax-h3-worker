FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

WORKDIR /

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pin the torch family as one matching CUDA 12.8 set. CUDA 12.8 supports
# the Blackwell RTX PRO 6000 used by the 48GB PRO serverless band.
RUN pip install --no-cache-dir \
    torch==2.10.0+cu128 torchvision==0.25.0+cu128 torchaudio==2.10.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

# MiniMax H3 nodes are in ComfyUI core. Pin a current release so a future
# upstream change cannot silently alter the trial worker.
ARG COMFYUI_VERSION=v0.49.2
RUN git clone https://github.com/Comfy-Org/ComfyUI.git /comfyui \
    && cd /comfyui && git checkout ${COMFYUI_VERSION} \
    && pip install --no-cache-dir -r /comfyui/requirements.txt

COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

# Bake ~44.5GB of model files into the image. Runtime downloading would
# bill the download on every cold worker and can exhaust container disk.
COPY download_models.sh /download_models.sh
RUN chmod +x /download_models.sh && /bin/bash /download_models.sh

COPY handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
