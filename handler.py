#!/usr/bin/env python3
"""RunPod serverless handler untuk koreksi lipsync LatentSync (Stage E pipeline UGC).
Input : {"video": <b64 mp4>, "audio": <b64 wav>, "inference_steps"?, "guidance_scale"?}
Output: {"video": <b64 mp4 hasil koreksi>}  atau  {"error": ...}
Checkpoint dibaca dari network volume: /runpod-volume/latentsync/checkpoints/
  (latentsync_unet.pt + whisper/tiny.pt) via symlink /root/LatentSync/checkpoints.
"""
import base64, os, subprocess, uuid, runpod

LS_DIR = "/root/LatentSync"
CFG = "configs/unet/stage2_512.yaml"
CKPT = "checkpoints/latentsync_unet.pt"


def handler(job):
    inp = job.get("input") or {}
    vid_b64 = inp.get("video"); aud_b64 = inp.get("audio")
    if not vid_b64 or not aud_b64:
        return {"error": "wajib ada 'video' dan 'audio' (base64)"}
    steps = int(inp.get("inference_steps", 20))
    gs = float(inp.get("guidance_scale", 1.5))
    seed = int(inp.get("seed", 1247))

    wd = "/tmp/" + uuid.uuid4().hex
    os.makedirs(wd, exist_ok=True)
    vin, ain, vout = wd + "/in.mp4", wd + "/in.wav", wd + "/out.mp4"
    open(vin, "wb").write(base64.b64decode(vid_b64))
    open(ain, "wb").write(base64.b64decode(aud_b64))

    cmd = ["python3", "-m", "scripts.inference",
           "--unet_config_path", CFG, "--inference_ckpt_path", CKPT,
           "--inference_steps", str(steps), "--guidance_scale", str(gs),
           "--seed", str(seed), "--enable_deepcache",
           "--video_path", vin, "--audio_path", ain, "--video_out_path", vout]
    try:
        r = subprocess.run(cmd, cwd=LS_DIR, capture_output=True, text=True, timeout=800)
    except subprocess.TimeoutExpired:
        return {"error": "latentsync timeout"}
    if not os.path.exists(vout) or os.path.getsize(vout) < 10000:
        return {"error": "latentsync gagal", "stderr": (r.stderr or "")[-2500:]}
    data = base64.b64encode(open(vout, "rb").read()).decode()
    return {"video": data, "bytes": os.path.getsize(vout)}


runpod.serverless.start({"handler": handler})
