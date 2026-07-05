# LatentSync lipsync-correction serverless worker — Blackwell (cu128), lean CUDA base.
# Weights live on the network volume (/runpod-volume/latentsync/checkpoints), NOT baked,
# so the image stays small enough for GitHub Actions to build.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-dev git ffmpeg libgl1 libglib2.0-0 \
      build-essential cmake \
 && rm -rf /var/lib/apt/lists/*

# torch cu128 (Blackwell sm_120) — override LatentSync's pinned 2.5.1+cu121
RUN pip3 install torch==2.7.1 torchvision --index-url https://download.pytorch.org/whl/cu128

WORKDIR /root
RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git
WORKDIR /root/LatentSync
# keep torch cu128; ubuntu22.04 python3.10 -> pinned mediapipe 0.10.11 wheel exists
RUN grep -vE '^torch==|^torchvision==|^--extra-index-url' requirements.txt > req2.txt \
 && pip3 install -r req2.txt runpod

# checkpoints resolved from the network volume at runtime (dangling at build = OK)
RUN ln -sf /runpod-volume/latentsync/checkpoints /root/LatentSync/checkpoints

COPY handler.py /root/LatentSync/handler.py
ENTRYPOINT []
CMD ["python3", "-u", "handler.py"]
