# latentsync-runpod-worker

RunPod serverless worker untuk koreksi lipsync **LatentSync 1.6** — Stage E pipeline UGC talking-head OpenClaw (setelah Wan 2.2 S2V).

- **Base:** `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (Blackwell/5090 cu128, py3.10).
- **Weights:** di network volume `/runpod-volume/latentsync/checkpoints/` (`latentsync_unet.pt` + `whisper/tiny.pt`) — tak di-bake agar image ramping.
- **Input:** `{"video": <b64 mp4>, "audio": <b64 wav>, "inference_steps"?, "guidance_scale"?}`
- **Output:** `{"video": <b64 mp4 terkoreksi>}`

Dipanggil oleh `scripts/gen_wan_s2v.py` di VPS OpenClaw (S2V → LatentSync).
