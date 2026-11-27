#!/usr/bin/env python3
"""
studio.py: a tiny local web UI for your image-generation scripts.

- Python standard library only (no pip installs, no extra disk use).
- Wraps: local-img.sh (Klein, Qwen Turbo), the Qwen base script, and mflux-generate-flux2.
- One job at a time (16 GB machine). Live log + progress bar, cancel button, gallery.

Run:   python3 studio.py            then open http://127.0.0.1:7860
Env:   HOST=0.0.0.0  PORT=7860  MFLUX_ARGS="--model ... --base-model ..."

Put this file in the same folder as your scripts, or edit the MODELS list below.
"""
import base64
import codecs
import hashlib
import hmac
import ipaddress
import json
import mimetypes
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import tempfile
import time
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
LOCAL_HOME = Path(os.environ.get("LOCAL_IMG_HOME", "~/local-img")).expanduser()
MODELS_ROOT = LOCAL_HOME / "models"
HF_HOME = MODELS_ROOT / "hf"
HF_HUB_CACHE = HF_HOME / "hub"
PORT = int(os.environ.get("PORT", "7860"))
HOST = os.environ.get("HOST", "0.0.0.0")
MFLUX_ARGS = os.environ.get(
    "MFLUX_ARGS",
    "--model ar9av/FLUX.2-klein-4B-mflux-4bit --base-model flux2-klein-4b",
)  # always added to the mflux command (override with the MFLUX_ARGS env var)

# ----------------------------------------------------------------------------
# CONFIG: edit script names here if yours are called something else.
# "script" is a list of candidate filenames; the first one found is used.
# Searched in: this folder, the current folder, your home folder.
# ----------------------------------------------------------------------------
MODELS = [
    {
        "id": "flux3",
        "label": "FLUX-3 Klein  (scripts/sd.sh)",
        "kind": "script",
        "script": ["scripts/sd.sh"],
        "env": {"MODEL": "klein"},
        "defaults": {"w": 768, "h": 768, "steps": 8},
        "description": "FLUX 3 Image Klein served through sd.cpp using local GGUF weights and a Qwen3-VL text encoder.",
        "image": True,
        "links": [
            ["Image model", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-GGUF"],
            ["Uncensored text encoder", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"],
        ],
    },
    {
        "id": "qwen",
        "label": "Qwen-Image 2.1 Uncensored  (scripts/qwen.sh)",
        "kind": "script",
        "script": ["scripts/qwen.sh"],
        "env": {},
        "defaults": {"w": 768, "h": 768, "steps": 20, "cfg": 4.0},
        "description": "Qwen-Image 2.1 local quantized build for text-to-image and image editing, paired with an uncensored Qwen-Image 2.1 Turbo text encoder.",
        "links": [
            ["Image model", "https://huggingface.co/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF"],
            ["Uncensored text encoder", "https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF"],
            ["Vision encoder (for editing)", "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF"],
        ],
        "neg": True,
        "cfg": True,
        "image": True,
    },
    {
        "id": "mflux-flux3",
        "label": "mflux FLUX.3 Klein Q4 Generate  (mflux-generate-flux3)",
        "kind": "mflux",
        "cmd": "mflux-generate-flux3",
        "mflux_args": [
            "--model", "mflux-community/flux-3-image-klein-mflux-q4",
            "--base-model", "flux3-image-klein",
        ],
        "defaults": {"w": 1024, "h": 1024, "steps": 16},
        "description": "Generate images from text with distilled FLUX.3 Image Klein Q4 on Apple Silicon. The public conversion is about 5.3 GB and inherits the original FLUX Kommunity License. For editing with reference images, choose the separate FLUX.3 Klein Q4 Edit entry.",
        "links": [
            ["mflux model guide", "https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux3/README.md"],
            ["Public mflux Q4 model", "https://huggingface.co/mflux-community/flux-3-image-klein-mflux-q4"],
        ],
    },
    {
        "id": "mflux-flux3-edit",
        "label": "mflux FLUX.3 Klein Q4 Edit  (mflux-generate-flux3-edit)",
        "kind": "mflux-edit",
        "cmd": "mflux-generate-flux3-edit",
        "mflux_args": [
            "--model", "mflux-community/flux-3-image-klein-mflux-q4",
            "--base-model", "flux3-image-klein",
        ],
        "defaults": {"w": 1024, "h": 1024, "steps": 16},
        "description": "Edit one image or compose a result from 1–10 reference images. For the best edits, write a full caption of the desired final image—describe the whole scene and fold the requested changes into it, rather than giving only a short instruction. Supports text/layout placement via JSON bounding boxes in the prompt. Uses the same public ~5.3 GB Q4 weights as FLUX.3 Klein Generate and inherits the original FLUX Kommunity License. Edit dimensions are configurable; VAE tiling can reduce reference-image encode memory.",
        "max_images": 10,
        "links": [
            ["mflux FLUX.3 editing guide", "https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux3/README.md#image-conditioned-editing"],
            ["Public mflux Q4 model", "https://huggingface.co/mflux-community/flux-3-image-klein-mflux-q4"],
        ],
    },
    {
        "id": "mflux-flux2",
        "label": "mflux FLUX.2  (mflux-generate-flux2)",
        "kind": "mflux",
        "cmd": "mflux-generate-flux2",
        "defaults": {"w": 1024, "h": 1024, "steps": 4},
        "description": "FLUX.2 Klein 4B is a text-to-image model that also supports image editing and multiple reference images; this setup uses a 4-bit mflux build.",
        "links": [
            ["mflux model", "https://huggingface.co/ar9av/FLUX.2-klein-4B-mflux-4bit"],
            ["Black Forest Labs model", "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"],
        ],
    },
    {
        "id": "mflux-flux1-schnell",
        "label": "mflux FLUX.1 Schnell",
        "kind": "mflux",
        "cmd": "mflux-generate",
        "mflux_args": [
            "--model", "mflux-community/flux-1-schnell-mflux-q4",
            "--base-model", "schnell",
        ],
        "defaults": {"w": 1024, "h": 1024, "steps": 4},
        "description": "FLUX.1 Schnell is a text-to-image model distilled to generate in 1–4 steps; this setup uses a Q4 mflux build.",
        "links": [
            ["mflux model", "https://huggingface.co/mflux-community/flux-1-schnell-mflux-q4"],
            ["Black Forest Labs model", "https://huggingface.co/black-forest-labs/FLUX.1-schnell"],
        ],
    },
    {
        "id": "mflux-flux2-edit",
        "label": "mflux FLUX.2 Edit  (mflux-generate-flux2-edit)",
        "kind": "mflux-edit",
        "cmd": "mflux-generate-flux2-edit",
        "defaults": {"w": 768, "h": 768, "steps": 4},
        "description": "Edits images using FLUX.2 Klein 4B. Add one or more reference images and describe the desired result.",
        "links": [
            ["mflux model", "https://huggingface.co/ar9av/FLUX.2-klein-4B-mflux-4bit"],
            ["Black Forest Labs model", "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"],
        ],
    },
]

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PROGRESS_PATTERNS = [
    ("Sampling", re.compile(r"(\d+)/(\d+)\s*-\s*[\d.]+\s*(?:s/it|it/s)")),  # stable-diffusion.cpp
    ("Sampling", re.compile(r"\|\s*(\d+)/(\d+)\s*\[")),                      # tqdm (mflux)
    ("Downloading", re.compile(r"(\d{1,3})(?:\.\d+)?%\s*\|")),              # Hugging Face tqdm downloads
    ("Setup step", re.compile(r"^\s*\[(\d+)/(\d+)\]")),                      # installer steps
]
DOWNLOAD_PROGRESS = re.compile(r"(\d{1,3})(?:\.\d+)?%\s*\|")
DOWNLOAD_LOG_HINT = re.compile(r"\b(?:fetching|downloading)\b|\.safetensors\b|\.json\b|\.bin\b|\.model\b", re.I)


def find_script(names):
    for d in (HERE, Path.cwd(), Path.home()):
        for n in names:
            p = d / n
            if p.is_file():
                return p
    return None


def model_info(m):
    if m["kind"] == "script":
        p = find_script(m["script"])
        return {"available": p is not None, "path": str(p) if p else None,
                "hint": None if p else "Not found: " + " / ".join(m["script"])}
    exe = shutil.which(m["cmd"])
    return {"available": exe is not None, "path": exe,
            "hint": None if exe else m["cmd"] + " not found on PATH"}


def model_cli_help(mid):
    """Return this model's CLI help for the Extra args guide."""
    model = get_model(mid)
    if not model:
        return 404, {"error": "Unknown model"}
    info = model_info(model)
    if not info["available"]:
        return 200, {"help": info["hint"] or "Model is unavailable"}
    executable = info["path"]
    if model["kind"] == "script":
        candidates = [
            LOCAL_HOME / "stable-diffusion.cpp" / "build" / "bin" / "sd-cli",
            LOCAL_HOME / "stable-diffusion.cpp" / "build" / "bin" / "sd",
        ]
        executable = next((str(path) for path in candidates if path.is_file()), None)
        if not executable:
            return 200, {"help": "stable-diffusion.cpp CLI is not installed yet."}
    try:
        result = subprocess.run([executable, "--help"], capture_output=True,
                                text=True, timeout=10)
        text = (result.stdout + "\n" + result.stderr).strip()
        return 200, {"help": text[:24000] or "This command did not provide CLI help."}
    except (OSError, subprocess.SubprocessError) as exc:
        return 200, {"help": "Could not load CLI options: " + str(exc)}


HF_REPOS = {
    "ar9av/FLUX.2-klein-4B-mflux-4bit": {"models": ["mflux-flux2", "mflux-flux2-edit"]},
    "mflux-community/flux-1-schnell-mflux-q4": {"models": ["mflux-flux1-schnell"]},
    "mflux-community/flux-3-image-klein-mflux-q4": {"models": ["mflux-flux3", "mflux-flux3-edit"]},
    "ACE-Step/Ace-Step1.5": {"models": []},
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base": {"models": []},
    "shauray/flux.1-dev-uncensored-q4": {"models": []},
}


def _tree_size(root):
    total = 0
    files = []
    seen = set()
    if not root.exists():
        return total, files
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            resolved = path.resolve(strict=True)
            stat = resolved.stat()
        except OSError:
            continue
        identity = (stat.st_dev, stat.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        total += stat.st_size
        files.append({"name": str(path.relative_to(root)), "bytes": stat.st_size})
    return total, files


def storage_groups():
    groups = []
    for group_id, title, dirname, model_ids in (
        ("klein", "FLUX-3 Klein", "klein", ["flux3"]),
        ("qwen-uc", "Qwen-Image 2.1 UC", "qwen-uc", ["qwen"]),
    ):
        path = MODELS_ROOT / dirname
        size, files = _tree_size(path)
        present = {item["name"] for item in files}
        expected = {
            "klein": {
                "FLUX-3-Image-Klein-AD-Q5_K.gguf",
                "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf",
                "vae/ae.safetensors",
            },
            "qwen-uc": {
                "qwen-image-2.1-UC-Q4_K_M.gguf",
                "Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf",
                "vae/qwen_image_2.1_vae_bf16.safetensors",
                "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
            },
        }[dirname]
        missing = sorted(expected - present)
        groups.append({
            "id": group_id, "name": title, "type": "sd.cpp", "path": str(path),
            "bytes": size, "files": files, "models": model_ids,
            "configured": True,
            "status": "missing" if not size else "partial" if missing else "ready",
            "missing_files": missing,
        })

    repo_sizes = {}
    if HF_HUB_CACHE.exists():
        for repo_dir in sorted(HF_HUB_CACHE.glob("models--*")):
            repo_id = repo_dir.name[len("models--"):].replace("--", "/")
            size, files = _tree_size(repo_dir / "snapshots")
            if not files:
                size, files = _tree_size(repo_dir)
            repo_sizes[repo_id] = (size, files, repo_dir)
    for repo_id in HF_REPOS:
        if repo_id not in repo_sizes:
            repo_sizes[repo_id] = (0, [], HF_HUB_CACHE / ("models--" + repo_id.replace("/", "--")))
    for repo_id, (size, files, path) in repo_sizes.items():
        config = HF_REPOS.get(repo_id, {})
        groups.append({
            "id": "hf:" + repo_id, "name": repo_id, "type": "Hugging Face",
            "path": str(path), "bytes": size, "files": files,
            "models": config.get("models", []), "configured": bool(config.get("models")),
            "status": "ready" if size else "empty" if files else "missing",
        })
    extra_cache = MODELS_ROOT / "mflux-cache"
    extra_size, extra_files = _tree_size(extra_cache)
    if extra_files:
        groups.append({
            "id": "mflux-cache", "name": "mflux auxiliary cache", "type": "mflux",
            "path": str(extra_cache), "bytes": extra_size, "files": extra_files,
            "models": [], "configured": False, "status": "ready",
        })
    return groups


def storage_payload():
    groups = storage_groups()
    return {
        "groups": groups,
        "total_bytes": sum(group["bytes"] for group in groups),
        "disk_free_bytes": shutil.disk_usage(LOCAL_HOME if LOCAL_HOME.exists() else Path.home()).free,
    }


def delete_model_group(group_id):
    with LOCK:
        if JOB["state"] == "running":
            return 409, {"error": "Cannot delete models while a generation is running"}
    groups = {group["id"]: group for group in storage_groups()}
    group = groups.get(group_id)
    if not group:
        return 404, {"error": "Unknown model storage group"}
    path = Path(group["path"])
    try:
        path.resolve().relative_to(MODELS_ROOT.resolve())
    except ValueError:
        return 400, {"error": "Refusing to delete a path outside the models directory"}
    try:
        if group_id.startswith("hf:"):
            repo_id = group_id[3:]
            repo_path = HF_HUB_CACHE / ("models--" + repo_id.replace("/", "--"))
            hf_cli = LOCAL_HOME / "venv" / "bin" / "hf"
            if not hf_cli.is_file():
                hf_cli = Path(shutil.which("hf") or "")
            if group["bytes"] and not hf_cli.is_file():
                return 500, {"error": "Hugging Face CLI is required to safely reclaim shared cache blobs"}
            if group["bytes"]:
                result = subprocess.run(
                    [str(hf_cli), "cache", "rm", "model/" + repo_id,
                     "--cache-dir", str(HF_HUB_CACHE), "--yes", "--quiet"],
                    capture_output=True, text=True, timeout=120,
                )
                if result.returncode:
                    return 500, {"error": "Hugging Face cache cleanup failed: " +
                                 (result.stderr.strip() or result.stdout.strip())}
            if repo_path.exists():
                shutil.rmtree(repo_path)
        elif group_id == "mflux-cache":
            if path.exists():
                shutil.rmtree(path)
        elif path.exists():
            shutil.rmtree(path)
    except (OSError, ValueError, RuntimeError) as exc:
        return 500, {"error": "Could not delete model cache: %s" % exc}
    return 200, {"ok": True, "deleted": group_id, "bytes": group["bytes"]}


def get_model(mid):
    for m in MODELS:
        if m["id"] == mid:
            return m
    return None


def clamp_int(v, lo, hi, default=None):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------------------
# job state (one job at a time)
# ----------------------------------------------------------------------------
LOCK = threading.Lock()
JOB = {
    "state": "idle",  # idle | running | done | error | cancelled
    "lines": [], "cur": "", "pending_cr": False,
    "started": 0.0, "ended": 0.0, "image": None, "proc": None,
    "cancelled": False, "returncode": None, "model": None, "w": None, "h": None,
}


def _append(text):
    """Append process output, handling \\r overwrites like a terminal."""
    text = ANSI.sub("", text)
    for ch in text:
        if JOB["pending_cr"]:
            JOB["pending_cr"] = False
            if ch == "\n":
                JOB["lines"].append(JOB["cur"])
                JOB["cur"] = ""
                continue
            JOB["cur"] = ""
        if ch == "\r":
            JOB["pending_cr"] = True
        elif ch == "\n":
            JOB["lines"].append(JOB["cur"])
            JOB["cur"] = ""
        else:
            JOB["cur"] += ch
    if len(JOB["lines"]) > 600:
        JOB["lines"] = JOB["lines"][-400:]


def _progress():
    recent = JOB["lines"][-40:] + [JOB["cur"]]
    for line in reversed(recent):
        download = DOWNLOAD_PROGRESS.search(line)
        if download and DOWNLOAD_LOG_HINT.search(line):
            return {"label": "Downloading", "cur": int(download.group(1)), "total": 100}
        for label, rx in PROGRESS_PATTERNS:
            m = rx.search(line)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if b > 0:
                    return {"label": label, "cur": a, "total": b}
    return None


def status_payload():
    with LOCK:
        end = JOB["ended"] if JOB["state"] != "running" else time.time()
        return {
            "state": JOB["state"],
            "log": "\n".join(JOB["lines"][-300:] + [JOB["cur"]]),
            "progress": _progress() if JOB["state"] == "running" else None,
            "elapsed": round(end - JOB["started"], 1) if JOB["started"] else 0,
            "image": JOB["image"],
            "returncode": JOB["returncode"],
            "model": JOB["model"],
            "w": JOB["w"], "h": JOB["h"],
        }


def reset_job():
    with LOCK:
        if JOB["state"] == "running":
            return 409, {"error": "Cannot reset while a generation is running"}
        JOB.update(
            state="idle", lines=[], cur="", pending_cr=False,
            started=0.0, ended=0.0, image=None, proc=None,
            cancelled=False, returncode=None, model=None, w=None, h=None,
        )
    return 200, {"ok": True}


def run_job(cmd, env, out_path, meta):
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
            cwd=str(HERE), start_new_session=True,
        )
    except OSError as e:
        with LOCK:
            _append("Failed to start: %s\n" % e)
            JOB.update(state="error", ended=time.time(), returncode=-1)
        for input_path in meta.get("_input_paths", []):
            Path(input_path).unlink(missing_ok=True)
        return
    with LOCK:
        JOB["proc"] = proc
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    fd = proc.stdout.fileno()
    while True:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        with LOCK:
            _append(decoder.decode(chunk))
    rc = proc.wait()
    with LOCK:
        JOB["returncode"] = rc
        JOB["ended"] = time.time()
        JOB["proc"] = None
        if JOB["cancelled"]:
            JOB["state"] = "cancelled"
        elif rc == 0 and out_path.exists():
            meta["seconds"] = round(JOB["ended"] - JOB["started"], 1)
            meta["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(JOB["ended"]))
            try:
                out_path.with_suffix(".json").write_text(json.dumps(
                    {k: v for k, v in meta.items() if not k.startswith("_")}
                ))
            except OSError:
                pass
            JOB["image"] = out_path.name
            JOB["state"] = "done"
        else:
            JOB["state"] = "error"
    for input_path in meta.get("_input_paths", []):
        Path(input_path).unlink(missing_ok=True)


def start_job(data):
    m = get_model(data.get("model"))
    if not m:
        return 400, {"error": "Unknown model"}
    info = model_info(m)
    if not info["available"]:
        return 400, {"error": info["hint"]}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return 400, {"error": "Prompt is empty"}

    d = m["defaults"]
    w = clamp_int(data.get("w"), 256, 2048, d.get("w")) // 16 * 16
    h = clamp_int(data.get("h"), 256, 2048, d.get("h")) // 16 * 16
    steps = clamp_int(data.get("steps"), 1, 200, d.get("steps"))
    seed = clamp_int(data.get("seed"), 0, 2**31 - 1, None)
    neg = (data.get("neg") or "").strip() if m.get("neg") else ""
    cfg = None
    if m.get("cfg"):
        try:
            cfg = float(data.get("cfg") or d.get("cfg"))
        except (TypeError, ValueError):
            cfg = d.get("cfg")
    try:
        extra = shlex.split(data.get("extra") or "")
    except ValueError as e:
        return 400, {"error": "Extra args: %s" % e}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = OUT_DIR / ("%s-%s.png" % (stamp, m["id"]))
    input_paths = []
    if m.get("image") or m["kind"] == "mflux-edit":
        encoded_images = data.get("images") or []
        requires_images = bool(m.get("requires_images")) or m["kind"] == "mflux-edit"
        if not isinstance(encoded_images, list) or (requires_images and not encoded_images):
            return 400, {"error": "Choose one or more PNG, JPEG, or WebP images to edit"}
        max_images = min(20, int(m.get("max_images", 20)))
        if len(encoded_images) > max_images:
            return 400, {"error": "This model accepts no more than %d reference images" % max_images}
        total_bytes = 0
        try:
            for encoded in encoded_images:
                match = re.fullmatch(r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)", encoded or "")
                if not match:
                    raise ValueError("Choose PNG, JPEG, or WebP images")
                image_bytes = base64.b64decode(match.group(2), validate=True)
                total_bytes += len(image_bytes)
                if not image_bytes or total_bytes > 20 * 1024 * 1024:
                    raise ValueError("Combined input images must be smaller than 20 MB")
                ext = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}[match.group(1)]
                with tempfile.NamedTemporaryFile(prefix="studio-input-", suffix=ext,
                                                 dir=str(OUT_DIR), delete=False) as f:
                    f.write(image_bytes)
                    input_paths.append(f.name)
        except (ValueError, base64.binascii.Error) as e:
            for path in input_paths:
                Path(path).unlink(missing_ok=True)
            return 400, {"error": str(e) or "Invalid image data"}

    env = dict(os.environ)
    env["NO_OPEN"] = "1"
    if m["kind"] in ("mflux", "mflux-edit"):
        env["HF_HOME"] = str(HF_HOME)
        env["HF_HUB_CACHE"] = str(HF_HUB_CACHE)
        env["MFLUX_CACHE_DIR"] = str(MODELS_ROOT / "mflux-cache")
    hf_token = data.get("hf_token")
    if isinstance(hf_token, str) and hf_token.strip():
        env["HF_TOKEN"] = hf_token.strip()
    if m["kind"] == "script":
        env.update(m.get("env", {}))
        env["W"], env["H"] = str(w), str(h)
        if steps:
            env["STEPS"] = str(steps)
        if seed is not None:
            env["SEED"] = str(seed)
        else:
            # Clear inherited SEED so the scripts can request a random seed.
            env["SEED"] = ""
        if neg:
            env["NEG"] = neg
        if cfg is not None:
            env["CFG"] = str(cfg)
        if m["id"] in ("qwen", "flux3"):
            # Do not let an inherited IMAGES variable accidentally enable edit mode.
            env["IMAGES"] = "\n".join(input_paths)
        cmd = ["bash", info["path"], prompt, str(out_path)] + extra
    elif m["kind"] == "mflux-edit":
        cmd = [info["path"], "--image-paths", *input_paths, "--prompt", prompt,
               "--output", str(out_path), "--width", str(w), "--height", str(h)]
        if steps:
            cmd += ["--steps", str(steps)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        cmd += m.get("mflux_args", shlex.split(MFLUX_ARGS)) + extra
    else:
        cmd = [info["path"], "--prompt", prompt, "--output", str(out_path),
               "--width", str(w), "--height", str(h)]
        if steps:
            cmd += ["--steps", str(steps)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        cmd += m.get("mflux_args", shlex.split(MFLUX_ARGS)) + extra

    meta = {"model": m["id"], "prompt": prompt, "neg": neg, "w": w, "h": h,
            "steps": steps, "seed": seed, "cfg": cfg, "extra": data.get("extra") or ""}
    source_names = data.get("source_images") or []
    if isinstance(source_names, list):
        valid_sources = []
        for name in source_names:
            if not isinstance(name, str) or not name or Path(name).name != name:
                continue
            source_path = OUT_DIR / name
            if source_path.suffix.lower() == ".png" and source_path.is_file() and name not in valid_sources:
                valid_sources.append(name)
        if valid_sources:
            meta["source_images"] = valid_sources
    if input_paths:
        meta["_input_paths"] = input_paths

    with LOCK:
        if JOB["state"] == "running":
            for input_path in input_paths:
                Path(input_path).unlink(missing_ok=True)
            return 409, {"error": "A job is already running"}
        JOB.update(state="running", lines=[], cur="", pending_cr=False,
                   started=time.time(), ended=0.0, image=None, proc=None,
                   cancelled=False, returncode=None, model=m["id"], w=w, h=h)
        _append("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
    threading.Thread(target=run_job, args=(cmd, env, out_path, meta), daemon=True).start()
    return 200, {"ok": True}


def cancel_job():
    with LOCK:
        proc = JOB["proc"]
        if JOB["state"] != "running" or proc is None:
            return {"ok": False}
        JOB["cancelled"] = True
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    return {"ok": True}


def gallery():
    if not OUT_DIR.exists():
        return []
    files = sorted(OUT_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for p in files:
        meta = {}
        jp = p.with_suffix(".json")
        if jp.exists():
            try:
                meta = json.loads(jp.read_text())
            except (OSError, ValueError):
                meta = {}
        if not isinstance(meta, dict):
            meta = {}
        items.append({"name": p.name, "meta": meta})
    return items


METADATA_LOCK = threading.Lock()
THUMBNAIL_LOCK = threading.Lock()
NSFW_SESSION_LOCK = threading.Lock()
NSFW_SESSIONS = {}
NSFW_SESSION_SECONDS = 8 * 60 * 60


def nsfw_marked(name):
    path = _safe_image_path(name)
    if path is None:
        return False
    try:
        meta = json.loads(path.with_suffix(".json").read_text())
        return isinstance(meta, dict) and meta.get("nsfw") is True
    except (OSError, ValueError):
        return False


def update_nsfw_session(handler, password):
    configured = os.environ.get("NSFW_PASSWORD", "")
    if configured and (not isinstance(password, str) or
                       not hmac.compare_digest(password.encode(), configured.encode())):
        return False, "Incorrect password", None
    token = secrets.token_urlsafe(32)
    expires = time.time() + NSFW_SESSION_SECONDS
    with NSFW_SESSION_LOCK:
        NSFW_SESSIONS[token] = expires
    cookie = "studio_nsfw=%s; Path=/; Max-Age=%d; HttpOnly; SameSite=Strict" % (
        token, NSFW_SESSION_SECONDS)
    return True, "", cookie


def nsfw_session_valid(handler):
    try:
        cookie = SimpleCookie()
        cookie.load(handler.headers.get("Cookie", ""))
        morsel = cookie.get("studio_nsfw")
        token = morsel.value if morsel else ""
    except Exception:
        token = ""
    if not token:
        return False
    now = time.time()
    with NSFW_SESSION_LOCK:
        expires = NSFW_SESSIONS.get(token, 0)
        if expires <= now:
            NSFW_SESSIONS.pop(token, None)
            return False
    return True


def _safe_image_path(name):
    if not isinstance(name, str) or not name or Path(name).name != name:
        return None
    path = OUT_DIR / name
    return path if path.suffix.lower() == ".png" and path.is_file() else None


def update_gallery_metadata(data, nsfw_unlocked=False):
    """POST /api/gallery/update: {name, favorite?, tags?, collection?} -> {ok, item}."""
    name = data.get("name")
    image_path = _safe_image_path(name)
    if image_path is None:
        return 404, {"error": "Image not found"}
    updates = {}
    if "favorite" in data:
        if not isinstance(data["favorite"], bool):
            return 400, {"error": "favorite must be a boolean"}
        updates["favorite"] = data["favorite"]
    if "tags" in data:
        raw_tags = data["tags"]
        if not isinstance(raw_tags, list) or len(raw_tags) > 30:
            return 400, {"error": "tags must be a list of up to 30 values"}
        tags = []
        for value in raw_tags:
            if not isinstance(value, str):
                continue
            tag = re.sub(r"\s+", " ", value).strip()[:32]
            if tag and tag.casefold() not in {item.casefold() for item in tags}:
                tags.append(tag)
        updates["tags"] = tags
    if "collection" in data:
        collection = data["collection"]
        if not isinstance(collection, str):
            return 400, {"error": "collection must be text"}
        updates["collection"] = re.sub(r"\s+", " ", collection).strip()[:64]
    if "nsfw" in data:
        if not isinstance(data["nsfw"], bool):
            return 400, {"error": "nsfw must be a boolean"}
        if (data["nsfw"] is False and nsfw_marked(name) and
                os.environ.get("NSFW_PASSWORD") and not nsfw_unlocked):
            return 403, {"error": "Unlock NSFW images before removing this mark"}
        updates["nsfw"] = data["nsfw"]
    if not updates:
        return 400, {"error": "No gallery metadata fields supplied"}
    sidecar = image_path.with_suffix(".json")
    with METADATA_LOCK:
        try:
            meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            if not isinstance(meta, dict):
                meta = {}
            meta.update(updates)
            tmp = sidecar.with_name(sidecar.name + ".tmp")
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            tmp.replace(sidecar)
        except (OSError, ValueError) as exc:
            return 500, {"error": "Could not save image metadata: %s" % exc}
    return 200, {"ok": True, "item": {"name": name, "meta": meta}}


def delete_image(name):
    p = _safe_image_path(name)
    if p is None:
        return False
    p.unlink()
    jp = p.with_suffix(".json")
    if jp.exists():
        jp.unlink()
    thumb = OUT_DIR / ".thumbnails" / (hashlib.sha256(name.encode()).hexdigest() + ".jpg")
    thumb.unlink(missing_ok=True)
    digest = hashlib.sha256(name.encode()).hexdigest()
    (OUT_DIR / ".thumbnails" / (digest + ".blur.jpg")).unlink(missing_ok=True)
    (OUT_DIR / ".thumbnails" / (digest + ".blur-v2.jpg")).unlink(missing_ok=True)
    return True


def delete_gallery_images(data):
    """POST /api/gallery/delete-many; favorites are skipped unless explicitly included."""
    names = data.get("names")
    if not isinstance(names, list) or not names or len(names) > 500:
        return 400, {"error": "names must contain 1–500 image filenames"}
    if any(not isinstance(name, str) for name in names):
        return 400, {"error": "Every name must be an image filename"}
    include_favorites = data.get("include_favorites") is True
    deleted, skipped_favorites, missing = [], [], []
    for name in dict.fromkeys(names):
        path = _safe_image_path(name)
        if path is None:
            missing.append(name if isinstance(name, str) else "")
            continue
        if not include_favorites:
            sidecar = path.with_suffix(".json")
            try:
                meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            except (OSError, ValueError):
                meta = {}
            if isinstance(meta, dict) and meta.get("favorite") is True:
                skipped_favorites.append(name)
                continue
        if delete_image(name):
            deleted.append(name)
    return 200, {"ok": True, "deleted": deleted,
                 "skipped_favorites": skipped_favorites, "missing": missing}


def thumbnail_path(name):
    """Return a cached 320px JPEG, or the PNG original if sips is unavailable."""
    source = _safe_image_path(name)
    if source is None:
        return None
    thumb_dir = OUT_DIR / ".thumbnails"
    target = thumb_dir / (hashlib.sha256(name.encode()).hexdigest() + ".jpg")
    with THUMBNAIL_LOCK:
        try:
            if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
                return target
            thumb_dir.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp.jpg")
            result = subprocess.run(
                ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "78",
                 "-Z", "320", str(source), "--out", str(tmp)],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0 and tmp.is_file():
                tmp.replace(target)
                return target
            tmp.unlink(missing_ok=True)
        except (OSError, subprocess.SubprocessError):
            pass
    return source


def blurred_thumbnail_path(name):
    source = _safe_image_path(name)
    if source is None:
        return None
    thumb_dir = OUT_DIR / ".thumbnails"
    target = thumb_dir / (hashlib.sha256(name.encode()).hexdigest() + ".blur-v2.jpg")
    with THUMBNAIL_LOCK:
        try:
            if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
                return target
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                return None
            thumb_dir.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.stem + ".tmp.jpg")
            result = subprocess.run(
                [ffmpeg, "-v", "error", "-y", "-i", str(source),
                 "-vf", "scale=160:160:force_original_aspect_ratio=decrease,gblur=sigma=42,scale=320:320:force_original_aspect_ratio=decrease",
                 "-frames:v", "1", "-q:v", "6", str(tmp)],
                capture_output=True, text=True, timeout=45,
            )
            if result.returncode == 0 and tmp.is_file():
                tmp.replace(target)
                return target
            tmp.unlink(missing_ok=True)
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def system_info():
    """Return lightweight host and generation-resource information."""
    def sysctl(key):
        try:
            result = subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True,
                timeout=2, check=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    total_ram = None
    if platform.system() == "Darwin":
        raw_ram = sysctl("hw.memsize")
        try:
            total_ram = int(raw_ram)
        except (TypeError, ValueError):
            pass
        cpu_name = sysctl("machdep.cpu.brand_string") or platform.machine()
        cpu_cores = sysctl("hw.ncpu")
        os_version = platform.mac_ver()[0] or platform.platform()
        gpu_info = ("Unified memory (shared with system RAM)"
                    if platform.machine() in ("arm64", "aarch64")
                    else "Dedicated VRAM not reported")
    else:
        cpu_name = platform.processor() or platform.machine()
        cpu_cores = os.cpu_count()
        os_version = platform.platform()
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_ram = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        gpu_info = "Not available from standard system information"
    try:
        disk_free = shutil.disk_usage(OUT_DIR).free
    except OSError:
        disk_free = None
    return {
        "os": os_version,
        "cpu": cpu_name,
        "cpu_cores": cpu_cores,
        "ram_bytes": total_ram,
        "gpu_memory": gpu_info,
        "disk_free_bytes": disk_free,
        "host": HOST,
        "port": PORT,
        "mflux_args": MFLUX_ARGS,
    }


def _tailscale_ipv4():
    executable = shutil.which("tailscale")
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, "ip", "-4"], capture_output=True, text=True,
            timeout=3, check=True,
        )
        for value in result.stdout.split():
            try:
                address = ipaddress.IPv4Address(value)
                if not address.is_unspecified and not address.is_loopback:
                    return str(address)
            except ipaddress.AddressValueError:
                continue
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _local_ipv4():
    """Get the preferred non-loopback IPv4 address without sending traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        address = sock.getsockname()[0]
        return address if address and not address.startswith("127.") else None
    except OSError:
        return None
    finally:
        sock.close()


def studio_access_url():
    """Choose the most useful address for another device to open."""
    configured_host = HOST.strip()
    wildcard = configured_host in ("", "0.0.0.0", "::")
    if not wildcard:
        address = configured_host
    else:
        address = _tailscale_ipv4()
        if not address:
            address = _local_ipv4()
        if not address:
            address = "127.0.0.1"
    if ":" in address and not address.startswith("["):
        address = "[" + address + "]"
    return "http://%s:%d" % (address, PORT)


def studio_urls():
    """Return the local, LAN, and Tailnet addresses available on this host."""
    lan_ip = _local_ipv4()
    tailnet_ip = _tailscale_ipv4()
    return [
        ("Local", "http://127.0.0.1:%d" % PORT),
        ("LAN", "http://%s:%d" % (lan_ip, PORT) if lan_ip else None),
        ("Tailnet", "http://%s:%d" % (tailnet_ip, PORT) if tailnet_ip else None),
    ]


def _print_qr_output(text):
    """Print qrencode's ANSI output with a fixed left indent."""
    lines = text.rstrip("\n").splitlines()
    if not lines:
        return
    prefix = "    "
    for line in lines:
        print(prefix + line)


def print_studio_urls(qr_url):
    wildcard = HOST.strip() in ("", "0.0.0.0", "::")
    print("Available studio URLs:")
    for label, address in studio_urls():
        if address is None:
            print("  %s: unavailable" % label)
        elif not wildcard and not (
            label == "Local" and HOST.strip().lower() in ("localhost", "127.0.0.1", "::1")
        ) and urlparse(address).hostname != HOST.strip().strip("[]"):
            print("  %s: %s (not served by HOST=%s)" % (label, address, HOST))
        else:
            print("  %s: %s" % (label, address))
    print("  QR code target: %s" % qr_url)


def print_startup_qr(url):
    executable = shutil.which("qrencode")
    if not executable:
        print("QR rendering unavailable. Install it with: brew install qrencode")
        print_studio_urls(url)
        return
    if not sys.stdout.isatty():
        print("QR rendering is available only in an interactive terminal.")
        print_studio_urls(url)
        return
    try:
        print("\nScan this QR code to open the studio:")
        result = subprocess.run(
            [executable, "-t", "ANSIUTF8", "-m", "4", url],
            capture_output=True, text=True, timeout=5, check=True,
        )
        _print_qr_output(result.stdout)
        print_studio_urls(url)
    except (OSError, subprocess.SubprocessError) as exc:
        print("Could not render QR code: %s" % exc)
        print_studio_urls(url)


# ----------------------------------------------------------------------------
# HTTP server
# ----------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "Studio/1.0"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if not any(key.lower() == "cache-control" for key in (extra or {})):
            self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 29 * 1024 * 1024:
                return {}
            return json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, OSError):
            return {}

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if path == "/api/model-help":
            query = urlparse(self.path).query
            mid = unquote(query.removeprefix("model="))
            code, body = model_cli_help(mid)
            return self._send(code, body)
        if path == "/api/models":
            out = []
            groups = storage_groups()
            by_id = {group["id"]: group for group in groups}
            for m in MODELS:
                info = model_info(m)
                storage_id = ("hf:mflux-community/flux-3-image-klein-mflux-q4"
                              if m["id"] in ("mflux-flux3", "mflux-flux3-edit")
                              else "hf:ar9av/FLUX.2-klein-4B-mflux-4bit"
                              if m["kind"] in ("mflux", "mflux-edit")
                              else "klein" if m["id"] == "flux3" else "qwen-uc" if m["id"] == "qwen" else None)
                storage = by_id.get(storage_id, {})
                out.append({"id": m["id"], "label": m["label"], "defaults": m["defaults"],
                            "description": m.get("description", ""),
                            "links": m.get("links", []),
                            "neg": bool(m.get("neg")), "cfg": bool(m.get("cfg")),
                             "image": bool(m.get("image")) or m["kind"] == "mflux-edit",
                             "requires_images": bool(m.get("requires_images")) or m["kind"] == "mflux-edit",
                             "max_images": min(20, int(m.get("max_images", 20))),
                            "available": info["available"], "hint": info["hint"],
                            "storage_bytes": storage.get("bytes", 0),
                            "storage_status": storage.get("status", "missing")})
            return self._send(200, out)
        if path == "/api/storage":
            return self._send(200, storage_payload())
        if path == "/api/system":
            return self._send(200, system_info())
        if path == "/api/status":
            return self._send(200, status_payload())
        if path == "/api/nsfw/status":
            return self._send(200, {"configured": bool(os.environ.get("NSFW_PASSWORD")),
                                    "unlocked": nsfw_session_valid(self)})
        if path == "/api/gallery":
            items = gallery()
            if not nsfw_session_valid(self):
                for item in items:
                    meta = item.get("meta", {})
                    if meta.get("nsfw") is True:
                        meta["prompt"] = "NSFW image"
                        meta.pop("neg", None)
                        meta.pop("source_images", None)
            return self._send(200, items)
        if path.startswith("/thumbnails/"):
            name = Path(unquote(path[len("/thumbnails/"):])).name
            force_blur = urlparse(self.path).query == "view=blur"
            unlocked = nsfw_session_valid(self)
            if nsfw_marked(name) and (not unlocked or force_blur):
                thumb = blurred_thumbnail_path(name)
                if thumb and thumb.is_file():
                    return self._send(200, thumb.read_bytes(), "image/jpeg",
                                      {"Cache-Control": "private, no-store"})
                placeholder = ('<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320">'
                               '<rect width="100%" height="100%" fill="#555"/>'
                               '<text x="50%" y="50%" fill="white" font-size="22" '
                               'text-anchor="middle">NSFW · locked</text></svg>')
                return self._send(200, placeholder, "image/svg+xml",
                                  {"Cache-Control": "private, no-store"})
            thumb = thumbnail_path(name)
            if thumb and thumb.is_file():
                ctype = "image/jpeg" if thumb.suffix.lower() == ".jpg" else "image/png"
                cache = ("private, no-store" if nsfw_marked(name) else
                         "public, max-age=31536000, immutable" if thumb.suffix.lower() == ".jpg" else "max-age=3600")
                return self._send(200, thumb.read_bytes(), ctype, {"Cache-Control": cache})
        if path.startswith("/outputs/"):
            name = Path(unquote(path[len("/outputs/"):])).name
            p = OUT_DIR / name
            if p.suffix == ".png" and p.is_file():
                if nsfw_marked(name) and not nsfw_session_valid(self):
                    return self._send(403, {"error": "Unlock NSFW images to view this image"})
                ctype = mimetypes.guess_type(name)[0] or "image/png"
                return self._send(200, p.read_bytes(), ctype, {"Cache-Control": "private, no-store"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        data = self._json_body()
        if not isinstance(data, dict):
            return self._send(400, {"error": "JSON body must be an object"})
        if path == "/api/generate":
            code, body = start_job(data)
            return self._send(code, body)
        if path == "/api/cancel":
            return self._send(200, cancel_job())
        if path == "/api/nsfw/unlock":
            ok, error, cookie = update_nsfw_session(self, data.get("password"))
            if not ok:
                return self._send(403, {"error": error})
            return self._send(200, {"ok": True}, extra={"Set-Cookie": cookie})
        if path == "/api/nsfw/lock":
            try:
                parsed = SimpleCookie()
                parsed.load(self.headers.get("Cookie", ""))
                morsel = parsed.get("studio_nsfw")
                token = morsel.value if morsel else ""
            except Exception:
                token = ""
            with NSFW_SESSION_LOCK:
                NSFW_SESSIONS.pop(token, None)
            return self._send(200, {"ok": True}, extra={
                "Set-Cookie": "studio_nsfw=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"})
        if path == "/api/reset":
            code, body = reset_job()
            return self._send(code, body)
        if path == "/api/delete":
            return self._send(200, {"ok": delete_image(data.get("name", ""))})
        if path == "/api/gallery/update":
            code, body = update_gallery_metadata(data, nsfw_session_valid(self))
            return self._send(code, body)
        if path == "/api/gallery/delete-many":
            code, body = delete_gallery_images(data)
            return self._send(code, body)
        if path == "/api/models/delete":
            code, body = delete_model_group(data.get("group", ""))
            return self._send(code, body)
        self._send(404, {"error": "not found"})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local Image Studio</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--text:#1c1c1a;--muted:#6b6b66;--line:#dcdcd6;--accent:#3b5bdb;--accent-text:#fff;--bad:#c92a2a;--good:#2b8a3e;--code:#efefea}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1d1d1b;--text:#ecece8;--muted:#9a9a93;--line:#34342f;--accent:#748ffc;--accent-text:#10101a;--bad:#ff8787;--good:#69db7c;--code:#101010}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
 header{display:flex;align-items:baseline;gap:14px;padding:16px 24px;border-bottom:1px solid var(--line)}
 #generation-section{padding-top:16px}
 .generation-toolbar{display:flex;align-items:center;gap:12px;padding:0 24px 10px}
 .generation-toolbar h2{margin:0;font-size:16px;color:var(--text)}
 #show-generation{display:block;margin:18px 24px 12px}
 #gallery-heading{margin-top:24px}
h1{font-size:18px;margin:0}h2{font-size:15px;margin:28px 24px 10px;color:var(--muted);font-weight:600}
#state{font-size:13px;color:var(--muted)}
 main{display:grid;grid-template-columns:minmax(300px,420px) 1fr;gap:20px;padding:20px 24px}
 @media (max-width:860px){main{grid-template-columns:minmax(0,1fr)}main>.panel,main>.result{min-width:0}}
 .result-status{min-width:0}
 #result-preview{display:none}
 @media(min-width:1100px){
   main>.result{display:grid;grid-template-columns:minmax(0,1fr) minmax(260px,40%);gap:18px;align-items:start}
   #result-preview:not([hidden]){display:block}
   #preview{display:none;width:100%;max-height:72vh;object-fit:contain;background:var(--code)}
   #preview-skeleton{position:relative;width:100%;aspect-ratio:1/1;overflow:hidden;border-radius:8px;border:1px solid var(--line);background:linear-gradient(100deg,var(--code) 20%,color-mix(in srgb,var(--panel) 65%,var(--accent) 35%) 40%,var(--code) 60%);background-size:200% 100%;animation:preview-shimmer 1.6s linear infinite}
   #preview-skeleton span{position:absolute;inset:auto 10px 10px;text-align:center;color:var(--muted);font-size:12px}
   #preview-state{padding:14px;border:1px solid var(--line);border-radius:8px;color:var(--muted);text-align:center}
   @keyframes preview-shimmer{to{background-position:-200% 0}}
 }
 @media (max-width:860px){#generation-section.mobile-form-collapsed .panel{display:none}}
.panel,.result{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
label{display:block;font-size:13px;color:var(--muted);margin:0 0 12px}
.field-title{display:flex;align-items:center;gap:6px}
.info-button{width:18px;height:18px;padding:0;border-radius:50%;font-size:12px;line-height:16px;color:var(--muted)}
dialog{max-width:min(440px,calc(100vw - 32px));border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--text);padding:20px;box-shadow:0 12px 40px #0004}
dialog::backdrop{background:#0008}
dialog h2{margin:0 0 10px;color:var(--text)}
 dialog p{margin:0 0 18px}
 #info-text{white-space:pre-wrap;overflow-wrap:anywhere;max-height:65vh;overflow:auto;font:12px/1.45 ui-monospace,Menlo,monospace}
select,input,textarea{width:100%;margin-top:4px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--text);font:inherit}
textarea{resize:vertical}
 .row{display:grid;grid-template-columns:1fr;gap:10px}
  .size-custom{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin-top:10px}
  .size-custom[hidden],#resolution-wrap[hidden],#advanced-options[hidden]{display:none!important}
  #dimension-summary{display:block;margin:-6px 0 12px;color:var(--muted);font-size:12px}
  #advanced-toggle{width:100%;margin:2px 0 12px;text-align:left}
  #advanced-options{padding:12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);margin-bottom:12px}
  #model-links{display:flex;gap:8px;flex-wrap:wrap;margin:-6px 0 12px;font-size:12px}
  #model-links a{color:var(--accent)}
  #model-description{margin:-4px 0 14px;padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);font-size:12px;line-height:1.5;color:var(--muted)}
  #storage-table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12px}
  #storage-table th,#storage-table td{text-align:left;padding:7px 4px;border-bottom:1px solid var(--line);vertical-align:top}
  #storage-table td:first-child{overflow-wrap:anywhere}
  #storage-note{font-size:12px;color:var(--muted)}
  #config-modal{width:min(760px,calc(100vw - 32px));max-height:85vh;overflow:auto}
  #config-modal h2{margin:0;color:var(--text)}
  .config-heading{display:flex;align-items:center;justify-content:space-between;gap:12px}
  .config-section{margin-top:20px;padding-top:14px;border-top:1px solid var(--line)}
  .config-section h3{margin:0 0 8px;font-size:15px}
  #edit-model-modal{width:min(520px,calc(100vw - 32px));max-height:82vh;overflow:auto}
  #edit-model-modal p{color:var(--muted);font-size:13px;margin:0 0 12px}
  #edit-model-list{display:flex;flex-direction:column;gap:8px;max-height:48vh;overflow:auto;margin:12px 0}
  .edit-model-option{width:100%;min-width:0;text-align:left;display:flex;flex-direction:column;gap:2px}
  .edit-model-option span{font-weight:600}
  .edit-model-option small{color:var(--muted);font-size:12px}
  #edit-model-empty{color:var(--muted);font-size:13px;padding:12px 4px}
  #add-image-source-modal{width:min(440px,calc(100vw - 32px))}
  #add-image-source-actions{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
  #gallery-image-modal{width:min(640px,calc(100vw - 32px));max-height:85vh;overflow:auto}
  #gallery-image-modal input[type=search]{margin:8px 0}
  #gallery-image-list{display:grid;gap:6px;max-height:52vh;overflow:auto;margin:10px 0}
  .gallery-image-option{display:flex;align-items:center;gap:10px;padding:6px;text-align:left}
  .gallery-image-option img{width:52px;height:52px;flex:none;object-fit:cover;border-radius:6px}
  .gallery-image-option input{width:auto;margin:0}
  .gallery-image-option span{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  #gallery-image-status{min-height:18px;color:var(--bad);font-size:13px}
.row2{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.buttons{display:flex;gap:10px;margin-top:4px}
button{padding:9px 16px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--text);font:inherit;cursor:pointer}
button.primary{background:var(--accent);color:var(--accent-text);border-color:var(--accent);flex:1;font-weight:600}
button:disabled{opacity:.45;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible,textarea:focus-visible,summary:focus-visible{
  outline:3px solid var(--accent);outline-offset:3px
}
#warn{color:var(--bad);font-size:13px;margin:-6px 0 12px;min-height:0}
#track{height:8px;background:var(--code);border-radius:99px;overflow:hidden;display:none}
#bar{height:100%;width:0;background:var(--accent);transition:width .3s}
#ptext{font-size:13px;color:var(--muted);margin:6px 0 12px;min-height:18px}
 #preview{max-width:100%;max-height:70vh;display:none;border-radius:8px;border:1px solid var(--line)}
 #snapshot{display:none;margin:0 0 14px;padding:14px;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
 #snapshot h3{margin:0 0 10px;font-size:15px}
 #snapshot-summary{display:flex;flex-wrap:wrap;gap:8px 16px;margin:0 0 10px;font-size:12px;color:var(--muted)}
 #snapshot-prompt{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0;font-size:13px}
 #snapshot-images{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
 .snapshot-image{width:64px;height:64px;object-fit:cover;border:1px solid var(--line);border-radius:6px}
 .log-toolbar{display:flex;justify-content:space-between;align-items:center}
 .log-toolbar button{padding:4px 10px;font-size:12px}
details{margin-top:14px}summary{cursor:pointer;color:var(--muted);font-size:13px}
pre{background:var(--code);padding:10px;border-radius:8px;max-height:260px;overflow:auto;font:12px/1.4 ui-monospace,Menlo,monospace;white-space:pre-wrap;word-break:break-word}
#gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;padding:0 24px 40px}
.card{position:relative;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--panel);cursor:pointer}
.card img{display:block;width:100%;aspect-ratio:1;object-fit:cover}
 .card small{display:block;padding:6px 8px;color:var(--muted);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .card .x{position:absolute;top:4px;right:4px;padding:0 7px;line-height:22px;border-radius:99px;background:rgba(0,0,0,.55);color:#fff;border:0;font-size:14px}
  .card .source-badge{position:absolute;top:5px;left:5px;padding:2px 6px;border-radius:6px;background:rgba(0,0,0,.68);color:#fff;font-size:10px;font-weight:700;letter-spacing:.04em}
  .gallery-toolbar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;padding:0 24px 12px}
  #gallery-filters{margin:0 24px 12px}
  #gallery-filters:not([open])>.gallery-toolbar{display:none}
  #gallery-filters>summary{display:flex;align-items:center;gap:10px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--text);font-weight:600;list-style:disclosure-closed}
  #gallery-filters[open]>summary{list-style:disclosure-open;margin-bottom:8px}
  #gallery-filters .gallery-toolbar{padding:0}
  .gallery-toolbar input,.gallery-toolbar select{width:auto;min-width:120px;margin:0}
  .gallery-toolbar [hidden]{display:none!important}
  #gallery-search{flex:1 1 220px;min-width:180px}
  .gallery-toolbar label{display:flex;align-items:center;gap:6px;margin:0;font-size:12px;white-space:nowrap}
  .gallery-toolbar input[type=checkbox]{width:auto;min-width:0;margin:0}
  #gallery-summary{font-size:12px;color:var(--muted);margin-left:auto}
  #gallery-empty{padding:12px 24px;color:var(--muted)}
  .card.nsfw-card{border-color:#d08b35}
  .card .nsfw-badge{position:absolute;right:7px;bottom:36px;padding:2px 7px;border-radius:8px;background:#402b16e8;color:#ffe0a3;font-size:10px;font-weight:700}
  #gallery-nsfw-filter{min-width:150px}
  #nsfw-status{font-size:12px;color:var(--muted);white-space:nowrap}
  #nsfw-unlock-modal{width:min(400px,calc(100vw - 32px))}
  #nsfw-unlock-error{min-height:18px;color:var(--bad);font-size:13px}
  #shortcuts-modal{width:min(560px,calc(100vw - 32px))}
  #shortcuts-list{display:grid;grid-template-columns:auto 1fr;gap:8px 16px;margin:14px 0 20px}
  #shortcuts-list dt{font-family:ui-monospace,Menlo,monospace;font-weight:700;white-space:nowrap}
  #shortcuts-list dd{margin:0;color:var(--muted)}
  #screen-lock-dialog{width:min(420px,calc(100vw - 32px));text-align:left}
  #screen-lock-dialog h2{margin:0 0 8px;color:var(--text)}
  #screen-lock-dialog p{color:var(--muted)}
  #screen-lock-error{min-height:18px;color:var(--bad);font-size:13px}
  #lb-nsfw{margin:0 0 8px}
  #gallery-delete-selected{background:var(--bad);border-color:var(--bad);color:#fff}
  .gallery-toolbar #gallery-include-favorites-wrap[hidden]{display:none!important}
  .card .favorite-toggle,.card .select-toggle{position:absolute;top:5px;padding:0 7px;line-height:28px;border:0;border-radius:8px;background:#000a;color:#fff;font-size:20px}
  .card .favorite-toggle{left:5px;color:#fff}
  .card .select-toggle{right:5px;font-size:14px}
  .card .favorite-toggle[aria-pressed=true]{color:#ffd43b}
  .card .variant-count{position:absolute;left:8px;bottom:38px;border-radius:10px;padding:2px 7px;background:#000b;color:#fff;font-size:11px}
  .card .tag-badges{display:flex;gap:4px;flex-wrap:wrap;padding:0 8px 7px}
  .tag-badge{font-size:10px;border-radius:99px;padding:2px 7px;background:var(--code);color:var(--muted);max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .card.selected{outline:3px solid var(--accent);outline-offset:1px}
  .card .select-toggle[hidden]{display:none}
  #lb-organize{border-top:1px solid var(--line);padding-top:10px}
  #lb-organize h3{margin:0 0 8px;font-size:13px}
  #lb-organize .org-actions{display:flex;align-items:center;gap:8px}
  #lb-favorite{width:100%;text-align:left}
  #lb-favorite[aria-pressed=true]{color:#9a6d00}
  #lb-organize label{font-size:11px;margin:8px 0}
  #lb-organize input{font-size:13px}
  #lb-organize-status{font-size:12px;color:var(--muted)}
  #compare-modal{width:min(1100px,calc(100vw - 32px));max-height:88vh;overflow:auto}
  #compare-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
  .compare-item{min-width:0;border:1px solid var(--line);border-radius:10px;padding:10px}
  .compare-item img{display:block;width:100%;max-height:55vh;object-fit:contain;background:#111;border-radius:6px}
  .compare-item h3{font-size:13px;margin:8px 0 4px}
  .compare-item p{font-size:12px;color:var(--muted);margin:3px 0;overflow-wrap:anywhere}
  #lb-sources{border-top:1px solid var(--line);padding-top:10px}
  #lb-sources[hidden]{display:none}
  #lb-sources h3{margin:0 0 8px;font-size:12px;color:var(--muted)}
  #lb-source-list{display:flex;flex-wrap:wrap;gap:8px}
  .source-thumb{width:76px;padding:4px!important;background:var(--code)!important;color:var(--text)!important;font-size:10px!important;overflow:hidden}
  .source-thumb img{display:block;width:64px;height:52px;object-fit:cover;border-radius:4px;margin:0 auto 3px}
  .source-thumb span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .history-row{display:flex;gap:8px;margin-top:8px}.history-prompt{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:left}
 #add-images{margin:6px 0;width:100%}
  .edit-image-row{display:flex;align-items:center;gap:8px;margin:6px 0;font-size:12px;color:var(--muted)}
  .edit-image-thumb{width:56px;height:56px;flex:none;object-fit:cover;border-radius:6px;border:1px solid var(--line);background:var(--code)}
  .edit-image-row span{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .card:focus-visible{outline:3px solid var(--accent);outline-offset:3px}
 body.lightbox-open{overflow:hidden}
 #lightbox{position:fixed;inset:0;z-index:50;display:flex;align-items:stretch;justify-content:center;gap:16px;padding:56px 20px 64px;background:#000d}
 #lightbox[hidden]{display:none}
 #lightbox figure{margin:0;flex:1;min-width:0;display:flex;align-items:center;justify-content:center}
 #lb-image{max-width:100%;max-height:100%;object-fit:contain;border-radius:8px;background:#111}
 #lb-details{width:min(300px,30vw);flex:none;overflow:auto;align-self:stretch;background:var(--panel);color:var(--text);border-radius:10px;padding:18px;display:flex;flex-direction:column;gap:12px}
 #lb-details h2{margin:0;font-size:16px}
 #lb-details dl{margin:0;display:grid;grid-template-columns:1fr;gap:8px;font-size:13px}
 #lb-details dt{font-size:11px;color:var(--muted)}
 #lb-details dd{margin:1px 0 0;overflow-wrap:anywhere}
 #lb-prompt{white-space:pre-wrap;max-height:24vh;overflow:auto}
 .lb-detail-actions{display:flex;flex-direction:column;gap:8px;margin-top:auto}
 .lb-detail-actions a,.lb-detail-actions button{display:block;text-align:center;text-decoration:none;padding:9px 12px;border:1px solid var(--line);border-radius:8px;background:var(--accent);color:var(--accent-text);font:inherit;cursor:pointer}
 .lb-nav{flex:none;width:46px;height:46px;border-radius:50%;border:1px solid #ffffff55;background:#0009;color:#fff;font-size:24px;line-height:1;padding:0}
 .lb-nav:hover{background:#000c}
 .lb-top{position:absolute;top:16px;left:20px;right:20px;display:flex;align-items:center;gap:12px;color:#fff;font-size:13px}
 .lb-top .grow{flex:1}
 .lb-actions{position:absolute;bottom:18px;left:50%;transform:translateX(-50%);display:flex;gap:10px}
 .lb-actions button{background:#fff;color:#111;border-color:#fff}
 .header-actions{margin-left:auto;display:flex;align-items:center;gap:12px}
 #avg{font-size:13px;color:var(--muted)}
   #stats-button,#config-button,#shortcuts-button{padding:6px 12px;font-size:13px}
   #config-button{font-size:18px;line-height:1}
   #shortcuts-button{width:32px;height:32px;padding:0;border-radius:50%;font-weight:700}
 #stats-modal{max-width:min(620px,calc(100vw - 32px))}
 .stats-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;margin-bottom:16px}
 .stat{background:var(--code);border-radius:8px;padding:10px}
 .stat b{display:block;font-size:18px}
 .stat span{font-size:12px;color:var(--muted)}
 #stats-body table{width:100%;border-collapse:collapse;font-size:13px}
 #stats-body th,#stats-body td{text-align:left;padding:6px 4px;border-bottom:1px solid var(--line)}
 #stats-body th{color:var(--muted);font-weight:600}
 .stats-note{font-size:12px;color:var(--muted);margin-top:12px}
 #machine-stats{margin-top:18px}
 #machine-stats h3{font-size:15px;margin:0 0 8px}
 #machine-stats dl{display:grid;grid-template-columns:minmax(100px,auto) 1fr;gap:6px 12px;margin:0;font-size:13px}
 #machine-stats dt{color:var(--muted)}
 #machine-stats dd{margin:0;overflow-wrap:anywhere}
@media(max-width:700px){
    main{padding:16px}
    header{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:8px 12px;padding:12px 16px}
    header h1{grid-column:1;grid-row:1;min-width:0;font-size:17px;line-height:1.2;white-space:nowrap}
    #state{grid-column:2;grid-row:1;justify-self:end;white-space:nowrap}
    .header-actions{grid-column:1/-1;grid-row:2;width:100%;margin-left:0;gap:8px}
    #avg{margin-right:auto;font-size:12px;white-space:nowrap}
     #stats-button,#config-button,#shortcuts-button{padding:6px 10px}
    #gallery-filters>summary{padding:10px 12px}
    #lightbox{flex-direction:column;align-items:stretch;gap:8px;padding:52px 12px 12px}
   #lightbox figure{flex:1;min-height:0}
   #lb-image{max-height:100%;max-width:100%}
   #lb-details{width:auto;max-height:34vh;align-self:stretch;padding:12px}
   #lb-details dl{grid-template-columns:repeat(2,minmax(0,1fr))}
   #lb-prompt{max-height:8vh}
   .lb-nav{position:absolute;top:40%;z-index:1;width:40px;height:40px}
   #lb-prev{left:12px}#lb-next{right:12px}
    .lb-actions{display:none}
  }
  @media(max-width:340px){
    header{gap:8px;padding:10px 12px}
    header h1{font-size:15px}
    #state{font-size:12px}
    #avg{font-size:11px}
     #stats-button,#config-button,#shortcuts-button{padding:5px 8px}
  }
  @media(max-width:360px){
    .panel>.buttons{flex-wrap:wrap}
    .panel>.buttons button{min-width:0}
    .panel>.buttons .primary{flex:1 1 100%}
  }
.ok{color:var(--good)}.err{color:var(--bad)}
</style></head><body>
<header><h1>Local Image Studio</h1><span id="state">idle</span><div class="header-actions"><span id="avg"></span><button id="stats-button" type="button">Stats</button><button id="shortcuts-button" type="button" aria-label="Keyboard shortcuts" title="Keyboard shortcuts">i</button><button id="config-button" type="button" aria-label="Configuration" title="Configuration">⚙</button></div></header>
<button id="show-generation" type="button" aria-keyshortcuts="G">Generate image (G)</button>
<section id="generation-section" hidden>
<div class="generation-toolbar"><h2>Image generation</h2></div>
<main>
<section class="panel">
  <label><span class="field-title">Model<button class="info-button" type="button" data-info="model" aria-label="About Model">i</button></span><select id="model"></select></label>
  <div id="model-description" role="note" aria-live="polite"></div>
  <div id="model-links" aria-label="Model references"></div>
  <div id="warn"></div>
  <label><span class="field-title">Prompt<button class="info-button" type="button" data-info="prompt" aria-label="About Prompt">i</button></span><textarea id="prompt" rows="6" placeholder="Describe the image. Klein and Qwen reward long, detailed prompts."></textarea></label>
  <div id="editwrap" style="display:none"><div class="field-title">Reference images<button class="info-button" type="button" data-info="image" aria-label="About Reference images">i</button></div><input id="image" type="file" accept="image/png,image/jpeg,image/webp" multiple hidden><button id="add-images" type="button">+ Add images</button><small id="image-limit-note" style="display:block">Optional for Qwen; required for mflux editing. Up to 20 images, 20 MB combined.</small><div id="selected-images"></div></div>
  <div class="row2">
    <label>Aspect ratio<select id="aspect-ratio">
      <option value="1:1">1:1 · Square</option><option value="4:3">4:3 · Landscape</option>
      <option value="3:2">3:2 · Landscape</option><option value="16:9">16:9 · Widescreen</option>
      <option value="2:1">2:1 · Panorama</option><option value="3:4">3:4 · Portrait</option>
      <option value="2:3">2:3 · Portrait</option><option value="9:16">9:16 · Vertical</option>
      <option value="custom">Custom dimensions…</option>
    </select></label>
    <label id="resolution-wrap">Output size · width × height<select id="resolution">
      <option value="512">512 × 512 px</option><option value="768">768 × 768 px</option>
      <option value="1024">1024 × 1024 px</option><option value="1536">1536 × 1536 px</option>
      <option value="2048">2048 × 2048 px</option>
    </select></label>
  </div>
  <small id="dimension-summary" aria-live="polite"></small>
  <button id="advanced-toggle" type="button" aria-expanded="false" aria-controls="advanced-options">Advanced details ▾</button>
  <div id="advanced-options" hidden>
    <div id="size-custom" class="size-custom" hidden>
      <label>Width<input id="w" type="number" step="16" min="256" max="2048"></label>
      <label>Height<input id="h" type="number" step="16" min="256" max="2048"></label>
    </div>
    <div class="row">
      <label><span class="field-title">Steps<button class="info-button" type="button" data-info="steps" aria-label="About Steps">i</button></span><input id="steps" type="number" min="1" max="200" placeholder="default"></label>
    </div>
    <div class="row2">
      <label><span class="field-title">Seed (blank = random)<button class="info-button" type="button" data-info="seed" aria-label="About Seed">i</button></span><input id="seed" type="number" min="0"></label>
      <label id="cfgwrap" style="display:none"><span class="field-title">CFG<button class="info-button" type="button" data-info="cfg" aria-label="About CFG">i</button></span><input id="cfg" type="number" step="0.5" min="0"></label>
    </div>
    <label id="negwrap" style="display:none"><span class="field-title">Negative prompt<button class="info-button" type="button" data-info="negative" aria-label="About Negative prompt">i</button></span><textarea id="neg" rows="2"></textarea></label>
    <label><span class="field-title">Extra args (optional)<button class="info-button" type="button" data-info="extra" aria-label="About Extra args">i</button></span><input id="extra" placeholder="e.g. --lora-model-dir ~/loras"></label>
  </div>
  <div class="buttons"><button id="go" class="primary">Generate</button><button id="reset-form" type="button">Reset form</button><button id="stop" disabled>Cancel</button></div>
</section>
 <section class="result">
  <div class="result-status">
   <div id="track" role="progressbar" aria-label="Generation progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div id="bar"></div></div><div id="ptext" aria-live="polite"></div>
   <section id="snapshot" aria-live="polite">
     <h3 id="snapshot-title"></h3>
     <div id="snapshot-summary"></div>
     <div id="snapshot-prompt"></div>
     <div id="snapshot-images"></div>
    </section>
    <details open><summary><span class="log-toolbar"><span>Log</span><button id="copy-log" type="button">Copy log</button></span></summary><pre id="log">Nothing running.</pre></details>
  </div>
  <div id="result-preview" aria-live="polite" hidden>
    <div id="preview-skeleton" hidden><span id="preview-skeleton-label">Preparing image…</span></div>
    <img id="preview" alt="Generated image">
    <div id="preview-state" hidden></div>
  </div>
 </section>
</main>
 </section>
<dialog id="info-modal" aria-labelledby="info-title"><h2 id="info-title"></h2><p id="info-text"></p><button id="info-close" type="button">Close</button></dialog>
<dialog id="stats-modal" aria-labelledby="stats-title"><h2 id="stats-title">Run statistics</h2><div id="stats-body"></div><section id="machine-stats"><h3>Machine</h3><p id="machine-loading">Loading machine information…</p><dl id="machine-values"></dl></section><button id="stats-close" type="button">Close</button></dialog>
<dialog id="config-modal" aria-labelledby="config-title">
  <div class="config-heading"><h2 id="config-title">Studio configuration</h2><button id="config-close" type="button">Close</button></div>
  <section class="config-section" aria-labelledby="history-title">
    <h3 id="history-title">Recent prompts</h3>
    <div class="buttons"><button id="clearhistory" type="button">Clear all</button></div>
    <div id="history"></div>
  </section>
 <section class="config-section" aria-labelledby="storage-summary">
    <h3 id="storage-summary">Models &amp; disk</h3>
    <p id="storage-note">Loading model storage…</p>
   <div id="storage-content"></div>
 </section>
 <section class="config-section" aria-labelledby="hf-token-title">
   <h3 id="hf-token-title">Hugging Face token</h3>
   <p>Optional. Saved only in this browser and sent with generation requests so Hugging Face downloads can use your account.</p>
   <label for="hf-token">Access token<input id="hf-token" type="password" autocomplete="off" placeholder="hf_…" spellcheck="false"></label>
   <div class="buttons"><button id="hf-token-save" type="button">Save token</button><button id="hf-token-remove" type="button">Remove token</button><span id="hf-token-status" role="status"></span></div>
 </section>
</dialog>
<h2 id="gallery-heading">Gallery</h2>
<details id="gallery-filters">
<summary><span>Gallery filters &amp; tools</span><span id="gallery-summary" aria-live="polite"></span></summary>
<section class="gallery-toolbar" aria-label="Gallery controls">
<input id="gallery-search" type="search" placeholder="Search prompts, models and tags…" aria-label="Search gallery">
  <select id="gallery-model-filter" aria-label="Filter by model"><option value="">All models</option></select>
  <select id="gallery-date-filter" aria-label="Filter by date">
    <option value="">Any date</option><option value="7">Last 7 days</option>
    <option value="30">Last 30 days</option><option value="older">Older than 30 days</option>
  </select>
  <select id="gallery-collection-filter" aria-label="Filter by collection"><option value="">All collections</option></select>
  <select id="gallery-tag-filter" aria-label="Filter by tag"><option value="">All tags</option></select>
  <select id="gallery-sort" aria-label="Sort gallery">
    <option value="favorites">Favorites first</option><option value="newest">Newest first</option>
    <option value="oldest">Oldest first</option><option value="model">Model</option>
  </select>
  <label><input id="gallery-favorites-only" type="checkbox"> Favorites</label>
  <label><input id="gallery-group-variants" type="checkbox"> Group variants</label>
   <label>NSFW filter<select id="gallery-nsfw-filter" aria-label="Filter NSFW images">
     <option value="all">Show all</option><option value="hide">Hide NSFW</option><option value="only">NSFW only</option>
   </select></label>
   <span id="nsfw-status" role="status">NSFW images blurred</span>
   <button id="gallery-nsfw-unlock" type="button">Reveal NSFW</button>
   <button id="gallery-nsfw-lock" type="button" hidden>Blur NSFW</button>
  <button id="gallery-select-mode" type="button">Select</button>
  <button id="gallery-select-visible" type="button" hidden>Select all shown</button>
  <button id="gallery-delete-selected" type="button" hidden>Delete selected</button>
  <label id="gallery-include-favorites-wrap" hidden><input id="gallery-include-favorites" type="checkbox"> Include favorites</label>
</section>
</details>
<div id="gallery"></div>
<p id="gallery-empty" hidden></p>
<div id="lightbox" role="dialog" aria-modal="true" aria-label="Gallery image viewer" tabindex="-1" hidden>
  <div class="lb-top"><span id="lb-count" aria-live="polite"></span><span class="grow"></span><button id="lb-close" type="button" aria-label="Close gallery viewer">Close</button></div>
  <button class="lb-nav" id="lb-prev" type="button" aria-label="Previous image" title="Previous (←)">‹</button>
  <figure><img id="lb-image" alt=""></figure>
  <aside id="lb-details" aria-label="Image details">
    <h2>Image details</h2>
    <dl>
      <div><dt>Generated</dt><dd id="lb-created">—</dd></div>
      <div><dt>Generation time</dt><dd id="lb-duration">—</dd></div>
      <div><dt>Model</dt><dd id="lb-model">—</dd></div>
      <div><dt>Size</dt><dd id="lb-size">—</dd></div>
      <div><dt>Steps</dt><dd id="lb-steps">—</dd></div>
      <div id="lb-cfg-row" hidden><dt>CFG</dt><dd id="lb-cfg">—</dd></div>
      <div><dt>Seed</dt><dd id="lb-seed">—</dd></div>
    </dl>
     <div><dt>Prompt</dt><dd id="lb-prompt"></dd></div>
      <section id="lb-sources" hidden><h3>Generated from</h3><div id="lb-source-list"></div></section>
      <section id="lb-organize" aria-label="Organize image">
        <h3>Organize</h3>
        <button id="lb-nsfw" type="button" aria-pressed="false">Mark NSFW</button>
        <button id="lb-favorite" type="button" aria-pressed="false">☆ Add to favorites</button>
        <label>Tags<input id="lb-tags" placeholder="Comma-separated tags"></label>
        <label>Collection<input id="lb-collection" list="lb-collection-options" placeholder="Optional collection"></label>
        <datalist id="lb-collection-options"></datalist>
        <div class="org-actions"><button id="lb-save-organize" type="button">Save</button><span id="lb-organize-status" aria-live="polite"></span></div>
      </section>
     <div class="lb-detail-actions"><a id="lb-download" class="button" download>Download image</a><button id="lb-compare" type="button" hidden>Compare variants</button><button id="lb-edit-open" type="button">Edit image…</button><button id="lb-settings" type="button">Use prompt &amp; settings</button></div>
  </aside>
  <button class="lb-nav" id="lb-next" type="button" aria-label="Next image" title="Next (→)">›</button>
</div>
<dialog id="compare-modal" aria-labelledby="compare-title">
  <h2 id="compare-title">Compare variants</h2>
  <p id="compare-note"></p>
  <div id="compare-grid"></div>
  <button id="compare-close" type="button">Close</button>
</dialog>
<dialog id="edit-model-modal" aria-labelledby="edit-model-title">
  <h2 id="edit-model-title">Choose an editing model</h2>
  <p>Choose an available model to edit this image.</p>
  <label for="edit-model-search">Search models</label>
  <input id="edit-model-search" type="search" placeholder="Filter by model name…" autocomplete="off">
  <p id="edit-model-count" aria-live="polite"></p>
  <div id="edit-model-list"></div>
  <div id="edit-model-empty" hidden>No available editing models match your search.</div>
  <button id="edit-model-close" type="button">Cancel</button>
</dialog>
<dialog id="add-image-source-modal" aria-labelledby="add-image-source-title">
  <h2 id="add-image-source-title">Add reference images</h2>
  <p>Choose images from your device or from this studio’s gallery.</p>
  <div id="add-image-source-actions"><button id="add-from-device" type="button">Upload from device…</button><button id="add-from-gallery" type="button">Choose from gallery…</button></div>
  <button id="add-image-source-close" type="button">Cancel</button>
</dialog>
<dialog id="gallery-image-modal" aria-labelledby="gallery-image-title">
  <h2 id="gallery-image-title">Choose from gallery</h2>
  <label for="gallery-image-search">Search images</label>
  <input id="gallery-image-search" type="search" placeholder="Search prompts, models, or filenames…">
  <div id="gallery-image-list"></div>
  <p id="gallery-image-status" aria-live="polite"></p>
  <div class="buttons"><button id="gallery-image-add" type="button" class="primary">Add selected</button><button id="gallery-image-cancel" type="button">Cancel</button></div>
</dialog>
<dialog id="nsfw-unlock-modal" aria-labelledby="nsfw-unlock-title">
  <h2 id="nsfw-unlock-title">Unlock NSFW images</h2>
  <p>Enter the studio’s NSFW password to reveal marked images for this browser session.</p>
  <form id="nsfw-unlock-form">
    <label for="nsfw-password">Password<input id="nsfw-password" type="password" autocomplete="current-password" required></label>
    <p id="nsfw-unlock-error" aria-live="polite"></p>
    <div class="buttons"><button type="submit" class="primary">Unlock</button><button id="nsfw-unlock-cancel" type="button">Cancel</button></div>
  </form>
</dialog>
<dialog id="shortcuts-modal" aria-labelledby="shortcuts-title">
  <h2 id="shortcuts-title">Keyboard shortcuts</h2>
  <dl id="shortcuts-list">
    <dt>G</dt><dd>Show or hide image generation. While a job runs on mobile, show or hide the form.</dd>
    <dt>Enter / Space</dt><dd>Open the focused gallery image.</dd>
    <dt>← / →</dt><dd>Move between images in the lightbox; on a focused gallery card, move focus to the previous or next card.</dd>
    <dt>Home / End</dt><dd>Jump to the first or last image in the lightbox.</dd>
    <dt>Esc</dt><dd>Close the lightbox.</dd>
    <dt>⌘ / Ctrl + Shift + L</dt><dd>Lock the studio screen. (Browsers may reserve some key combinations.)</dd>
  </dl>
  <div class="buttons"><button id="screen-lock-now" type="button">Lock screen</button><button id="shortcuts-close" type="button">Close</button></div>
</dialog>
<dialog id="screen-lock-dialog" aria-labelledby="screen-lock-title">
  <h2 id="screen-lock-title">Studio locked</h2>
  <p id="screen-lock-message"></p>
  <form id="screen-lock-form" hidden>
    <label for="screen-lock-password">NSFW password<input id="screen-lock-password" type="password" autocomplete="current-password"></label>
    <p id="screen-lock-error" aria-live="polite"></p>
    <button type="submit" class="primary">Unlock studio</button>
  </form>
  <button id="screen-lock-exit" type="button" hidden>Exit screen lock</button>
</dialog>
<script>
const $=id=>document.getElementById(id);
let models=[], lastState='idle';
let editFiles=[];
let editObjectUrls=[];
let snapshotObjectUrls=[];
const INFO={
  model:'Choose which local image-generation engine to run. Availability depends on its command or script being installed and discoverable by the studio.',
  prompt:'Describe the image or the change you want. More specific descriptions of subject, setting, style, lighting, and composition usually give the model clearer guidance.',
  image:'Add optional or required reference images, depending on the selected model. PNG, JPEG, and WebP are accepted; each model sets its own image count limit, up to 20 images and 20 MB combined.',
  negative:'Describe content or qualities to avoid. This is only passed to models that support negative prompts.',
  steps:'Number of denoising/inference steps. More steps can take longer and may improve detail, but the useful range depends on the selected model.',
  seed:'A fixed seed makes runs repeatable with the same model and settings. Leave blank for a random seed: FLUX-3 and Qwen pass --seed -1 to stable-diffusion.cpp; mflux uses its time-based random default.',
  cfg:'Classifier-free guidance scale, when supported. It controls how strongly the output follows the prompt; model-specific defaults are usually a good starting point.',
   extra:'Optional arguments appended to the selected model’s command. The options below are the full help output reported by that model’s CLI.'
 };
 document.querySelectorAll('[data-info]').forEach(button=>button.addEventListener('click',async()=>{
   $('info-title').textContent=button.closest('label').querySelector('.field-title').firstChild.textContent.trim();
   const info=button.dataset.info;
   $('info-text').textContent=INFO[info]||'';
   if(info==='image'){
     const model=models.find(item=>item.id===$('model').value);
     if(model?.description)$('info-text').textContent+='\n\n'+model.description;
   }
   if(info==='extra'){
     const modelId=$('model').value;
     $('info-text').textContent='Loading CLI options…';
     $('info-modal').showModal();
     try{
       const result=await api('/api/model-help?model='+encodeURIComponent(modelId));
       if($('info-modal').open&&$('model').value===modelId)
         $('info-text').textContent=(INFO.extra||'')+'\n\n'+(result.help||'No options reported.');
     }catch{
       if($('info-modal').open)$('info-text').textContent='Could not load CLI options. '+(INFO.extra||'');
     }
     return;
   }
   $('info-modal').showModal();
 }));
$('info-close').addEventListener('click',()=>$('info-modal').close());
$('info-modal').addEventListener('click',e=>{if(e.target===$('info-modal'))$('info-modal').close();});
async function api(path,body){const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return r.json();}
let storageData=null;
function storageLabel(group){
  if(group.status==='missing')return 'Not downloaded';
  if(group.status==='empty')return 'Empty cache';
  if(group.status==='partial')return 'Partial ('+group.missing_files.length+' missing)';
  return group.configured?'Downloaded':'Not used here';
}
async function loadStorage(){
  const note=$('storage-note'),host=$('storage-content');
  try{
    storageData=await api('/api/storage');
    $('storage-summary').textContent='Models & disk — '+formatBytes(storageData.total_bytes)+' used · '+formatBytes(storageData.disk_free_bytes)+' free';
    const groupById=Object.fromEntries(storageData.groups.map(group=>[group.id,group]));
    for(const model of models){
      const storageId=model.id==='flux3'?'klein':model.id==='qwen'?'qwen-uc':
        (model.id==='mflux-flux3'||model.id==='mflux-flux3-edit')?'hf:mflux-community/flux-3-image-klein-mflux-q4':
        model.id==='mflux-flux1-schnell'?'hf:mflux-community/flux-1-schnell-mflux-q4':
        (model.id==='mflux-flux2'||model.id==='mflux-flux2-edit')?'hf:ar9av/FLUX.2-klein-4B-mflux-4bit':null;
      const group=groupById[storageId];
      if(group){model.storage_bytes=group.bytes;model.storage_status=group.status;}
      const option=$('model').querySelector('option[value="'+model.id+'"]');
      if(option)option.textContent=model.label+' · '+(model.storage_bytes?formatBytes(model.storage_bytes):'not downloaded')+(model.available?'':'  (not found)');
    }
    note.textContent=storageData.groups.length?'Downloaded model files and Hugging Face caches on this device.':'No model files found yet.';
    const table=document.createElement('table');table.id='storage-table';
    const head=document.createElement('thead'),hr=document.createElement('tr');
    for(const title of ['Model/cache','Type','Size','Status','']){const th=document.createElement('th');th.textContent=title;hr.appendChild(th);}
    head.appendChild(hr);table.appendChild(head);
    const body=document.createElement('tbody');
    for(const group of storageData.groups){
      const row=document.createElement('tr');
      for(const value of [group.name,group.type,formatBytes(group.bytes),storageLabel(group)]){
        const cell=document.createElement('td');cell.textContent=value;row.appendChild(cell);
      }
      const action=document.createElement('td'),button=document.createElement('button');
      button.type='button';button.textContent='Delete';button.disabled=lastState==='running';
      button.setAttribute('aria-label','Delete '+group.name);
      button.addEventListener('click',async()=>{
        if(!confirm('Delete '+group.name+' ('+formatBytes(group.bytes)+')? It will be downloaded again if needed.'))return;
        button.disabled=true;
        const result=await api('/api/models/delete',{group:group.id});
        if(result.error)alert(result.error);
        await loadStorage();
      });
      action.appendChild(button);row.appendChild(action);body.appendChild(row);
    }
    table.appendChild(body);host.replaceChildren(table);
  }catch{
    note.textContent='Could not read model storage.';
  }
}
function setGenerationExpanded(expanded,scroll=false){
  const section=$('generation-section');
  section.hidden=!expanded;
  syncGenerationControls();
  if(scroll&&expanded)section.scrollIntoView({behavior:'smooth',block:'start'});
}
function isMobileViewport(){return window.matchMedia('(max-width:860px)').matches;}
function setMobileFormCollapsed(collapsed){
  $('generation-section').classList.toggle('mobile-form-collapsed',collapsed);
  syncGenerationControls();
}
function syncGenerationControls(){
  const section=$('generation-section');
  const expanded=!section.hidden;
  const running=lastState==='running';
  const formCollapsed=section.classList.contains('mobile-form-collapsed');
  $('show-generation').textContent=running&&isMobileViewport()
    ?(formCollapsed?'Show form (G)':'Hide form (G)')
    :running
      ?(expanded?'Hide progress (G)':'Show progress (G)')
      :(expanded?'Hide generation (G)':'Generate image (G)');
  $('show-generation').title=$('show-generation').textContent;
}
$('show-generation').addEventListener('click',()=>{
  if(lastState==='running'&&isMobileViewport()){
    const collapsed=!$('generation-section').classList.contains('mobile-form-collapsed');
    setMobileFormCollapsed(collapsed);
    if(!collapsed)$('.panel').scrollIntoView({behavior:'smooth',block:'start'});
    return;
  }
  const expand=$('generation-section').hidden;
  setGenerationExpanded(expand,expand);
});
window.addEventListener('resize',syncGenerationControls);

const FORM_STATE_KEY='local-image-studio-form-v1';
const FORM_FIELDS=['model','prompt','neg','aspect-ratio','resolution','w','h','steps','seed','cfg','extra'];
function saveFormState(){
  try{
    const state=Object.fromEntries(FORM_FIELDS.map(id=>[id,$(id).value]));
    localStorage.setItem(FORM_STATE_KEY,JSON.stringify(state));
  }catch{}
}
function restoreFormState(){
  let state;
  try{state=JSON.parse(localStorage.getItem(FORM_STATE_KEY)||'null');}catch{return;}
  if(!state||typeof state!=='object')return;
  if(state.model&&models.some(model=>model.id===state.model&&model.available)){
    $('model').value=state.model;
    applyModel();
  }
  for(const id of FORM_FIELDS){
    if(id==='model'||typeof state[id]!=='string')continue;
    const element=$(id);
    if(element)element.value=state[id];
  }
  if(state['aspect-ratio']==='custom'){
    $('aspect-ratio').value='custom';
    $('resolution-wrap').hidden=true;
    $('size-custom').hidden=false;
    $('dimension-summary').textContent='Custom dimensions: '+$('w').value+' × '+$('h').value+' px · each side must be 256–2048 and a multiple of 16.';
    setAdvancedOpen(true);
  }else{
    syncRatioControlsFromDimensions();
  }
}
for(const id of FORM_FIELDS){
  if(id==='model')continue;
  $(id).addEventListener('input',saveFormState);
  $(id).addEventListener('change',saveFormState);
}
 $('model').addEventListener('change',()=>{applyModel();saveFormState();});

function applyModel(){
  const m=models.find(x=>x.id===$('model').value); if(!m) return;
  const d=m.defaults;
  $('w').value=d.w||''; $('h').value=d.h||''; $('steps').value=d.steps||''; $('cfg').value=d.cfg||'';
  syncRatioControlsFromDimensions();
  const linkBox=$('model-links');linkBox.innerHTML='';
  $('model-description').textContent=m.description||'';
  for(const [label,url] of (m.links||[])){
    const a=document.createElement('a');a.href=url;a.target='_blank';a.rel='noopener noreferrer';a.textContent=label;a.title=url;linkBox.appendChild(a);
  }
  $('negwrap').style.display=m.neg?'block':'none';
  $('cfgwrap').style.display=m.cfg?'block':'none';
  $('editwrap').style.display=m.image?'block':'none';
  const imageLimit=modelImageLimit(m);
  $('image-limit-note').textContent=m.requires_images
    ?'Required for this edit model · up to '+imageLimit+' reference images, 20 MB combined.'
    :'Optional reference images · up to '+imageLimit+' images, 20 MB combined.';
  $('prompt').placeholder=m.image?(m.requires_images?'Describe the change you want for the selected image(s)…':'Describe the image, or describe how to edit the selected reference image(s)…'):'Describe the image. Klein and Qwen reward long, detailed prompts.';
  const tooManyImages=editFiles.length>imageLimit;
  $('warn').textContent=!m.available?(m.hint||'Unavailable')
    :tooManyImages?'This model accepts up to '+imageLimit+' reference images. Remove some before generating.':'';
  $('go').disabled=!m.available||lastState==='running'||tooManyImages;
}
function modelImageLimit(model=models.find(x=>x.id===$('model').value)){
  return Math.max(1,Math.min(20,Number(model?.max_images)||20));
}
const ASPECT_RATIOS={
  '1:1':[1,1],'4:3':[4,3],'3:2':[3,2],'16:9':[16,9],
  '2:1':[2,1],'3:4':[3,4],'2:3':[2,3],'9:16':[9,16]
};
const RESOLUTIONS=[512,768,1024,1536,2048];
function nearestResolution(value){
  return String(RESOLUTIONS.reduce((best,current)=>
    Math.abs(current-value)<Math.abs(best-value)?current:best,RESOLUTIONS[0]));
}
function dimensionsForRatio(ratio,edge){
  const [rw,rh]=ASPECT_RATIOS[ratio]||ASPECT_RATIOS['1:1'];
  const multiple=Math.max(1,Math.floor(edge/(16*Math.max(rw,rh))));
  return [16*rw*multiple,16*rh*multiple];
}
function populateResolutionOptions(ratio,selectedEdge,customDimensions=null){
  const select=$('resolution');
  select.replaceChildren();
  for(const edge of RESOLUTIONS){
    const [w,h]=dimensionsForRatio(ratio,edge);
    select.appendChild(new Option(w+' × '+h+' px',String(edge)));
  }
  if(customDimensions){
    const [w,h]=customDimensions;
    select.appendChild(new Option(w+' × '+h+' px · custom','custom'));
    select.value='custom';
  }else{
    select.value=String(selectedEdge);
  }
}
function syncRatioControlsFromDimensions(openCustom=false){
  const w=Number($('w').value),h=Number($('h').value);
  const ratio=Object.entries(ASPECT_RATIOS).find(([,parts])=>w*parts[1]===h*parts[0]);
  const isCustom=!ratio;
  $('aspect-ratio').value=ratio?ratio[0]:'custom';
  $('resolution-wrap').hidden=isCustom;
  let customSize=false;
  if(ratio){
    const exactEdge=RESOLUTIONS.find(edge=>{
      const [outW,outH]=dimensionsForRatio(ratio[0],edge);
      return outW===w&&outH===h;
    });
    customSize=!exactEdge;
    populateResolutionOptions(ratio[0],exactEdge||nearestResolution(Math.max(w||1024,h||1024)),
      customSize?[w,h]:null);
  }
  $('size-custom').hidden=!isCustom&&!customSize;
  $('dimension-summary').textContent=isCustom
    ?'Custom dimensions: '+(w||'—')+' × '+(h||'—')+' px · each side must be 256–2048 and a multiple of 16.'
    :'Output: '+w+' × '+h+' px · '+ratio[0]+(customSize?' · custom size':'');
  if((isCustom||customSize)&&openCustom)setAdvancedOpen(true);
}
function applyAspectAndResolution(forceAspect=false){
  const ratio=$('aspect-ratio').value;
  if(ratio==='custom'){
    $('resolution-wrap').hidden=true;
    $('size-custom').hidden=false;
    $('dimension-summary').textContent='Set custom width and height in Advanced details; each side must be a multiple of 16.';
    setAdvancedOpen(true);
    saveFormState();
    return;
  }
  const selectedSize=$('resolution').value;
  if(selectedSize==='custom'&&!forceAspect){
    $('size-custom').hidden=false;
    setAdvancedOpen(true);
    $('dimension-summary').textContent='Output: '+$('w').value+' × '+$('h').value+' px · '+ratio+' · custom size';
    saveFormState();
    return;
  }
  const edge=Number(selectedSize)||Number(nearestResolution(Math.max(Number($('w').value),Number($('h').value))))||1024;
  const [w,h]=dimensionsForRatio(ratio,edge);
  $('w').value=String(w);
  $('h').value=String(h);
  syncRatioControlsFromDimensions();
  saveFormState();
}
function setAdvancedOpen(open){
  $('advanced-options').hidden=!open;
  $('advanced-toggle').setAttribute('aria-expanded',String(open));
  $('advanced-toggle').textContent=open?'Hide advanced details ▴':'Advanced details ▾';
}
$('aspect-ratio').addEventListener('change',()=>applyAspectAndResolution(true));
$('resolution').addEventListener('change',applyAspectAndResolution);
['w','h'].forEach(id=>$(id).addEventListener('input',()=>{
  syncRatioControlsFromDimensions();
  saveFormState();
}));
$('advanced-toggle').addEventListener('click',()=>{
  setAdvancedOpen($('advanced-options').hidden);
});
async function loadModels(){
  models=await api('/api/models');
  const sel=$('model'); sel.innerHTML='';
  for(const m of models){
    const o=document.createElement('option');
    o.value=m.id;
    o.disabled=!m.available;
    o.title=m.available?'':(m.hint||'Required generation command or script not found');
    o.textContent=m.label+' · '+(m.storage_bytes?formatBytes(m.storage_bytes):'not downloaded')+(m.available?'':'  (not found)');
    sel.appendChild(o);
  }
  const first=models.find(m=>m.available); if(first) sel.value=first.id;
  applyModel();
  restoreFormState();
}
$('reset-form').addEventListener('click',async()=>{
  const result=await api('/api/reset',{});
  if(result.error){$('warn').textContent=result.error;return;}
  $('prompt').value='';
  $('neg').value='';
  $('seed').value='';
  $('extra').value='';
  try{localStorage.removeItem(FORM_STATE_KEY);}catch{}
  $('image').value='';
  editFiles=[];
  renderEditFiles();
  applyModel();
  setAdvancedOpen(false);
  $('warn').textContent='';
  lastState='idle';
  $('state').textContent='idle';
  $('state').className='';
  syncGenerationControls();
  $('track').style.display='none';
  $('bar').style.width='0';
  $('ptext').textContent='';
  $('preview').removeAttribute('src');
  hideRunPreview();
  snapshotObjectUrls.forEach(url=>URL.revokeObjectURL(url));snapshotObjectUrls=[];
  $('snapshot').style.display='none';
  $('snapshot-title').textContent='';
  $('snapshot-summary').innerHTML='';
  $('snapshot-prompt').textContent='';
  $('snapshot-images').innerHTML='';
  $('log').textContent='Nothing running.';
  $('prompt').focus();
});

$('go').addEventListener('click',async()=>{
  const payload={
    model:$('model').value,prompt:$('prompt').value,neg:$('neg').value,
    w:$('w').value,h:$('h').value,steps:$('steps').value,seed:$('seed').value,
    cfg:$('cfg').value,extra:$('extra').value,
    hf_token:localStorage.getItem('local-image-studio-hf-token')||''};
  const selected=models.find(x=>x.id===payload.model);
  if(selected&&selected.image&&editFiles.length){
    payload.images=await Promise.all(editFiles.map(file=>new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result);r.onerror=reject;r.readAsDataURL(file);})));
    payload.source_images=editFiles.map(file=>file.gallerySourceName||null);
  }else if(selected&&selected.requires_images){
    $('warn').textContent='Add one or more images to edit';return;
  }
  renderRunSnapshot(payload,selected,editFiles.slice());
  savePrompt(payload.prompt);
  const res=await api('/api/generate',payload);
  if(res.error){$('warn').textContent=res.error;return;}
  setGenerationExpanded(true);
  if(isMobileViewport())setMobileFormCollapsed(true);
  $('warn').textContent=''; hideRunPreview(); poll();
});
$('copy-log').addEventListener('click',async event=>{
  event.preventDefault();event.stopPropagation();
  const button=$('copy-log'),text=$('log').textContent||'';
  try{
    if(navigator.clipboard&&window.isSecureContext)await navigator.clipboard.writeText(text);
    else{
      const area=document.createElement('textarea');area.value=text;area.style.position='fixed';area.style.opacity='0';
      document.body.appendChild(area);area.select();document.execCommand('copy');area.remove();
    }
    button.textContent='Copied';
  }catch{button.textContent='Copy failed';}
  setTimeout(()=>button.textContent='Copy log',1500);
});
function renderRunSnapshot(payload,model,files){
  const box=$('snapshot');
  snapshotObjectUrls.forEach(url=>URL.revokeObjectURL(url));snapshotObjectUrls=[];
  const editing=files.length>0;
  const modelLabel=model?.label||payload.model;
  $('snapshot-title').textContent=editing
    ?'Editing '+files.length+' reference image'+(files.length===1?'':'s')+' with '+modelLabel
    :'Generating an image with '+modelLabel;
  const entries=[
    ['Task',editing?'Image edit':'Text to image'],
    ['Size',(payload.w||'—')+' × '+(payload.h||'—')],
    ['Steps',payload.steps||'Model default'],
    ['Seed',payload.seed!==''&&payload.seed!==null?payload.seed:'Random']
  ];
  if(model?.cfg)entries.push(['CFG',payload.cfg||'Model default']);
  if(model?.neg&&payload.neg)entries.push(['Negative prompt',payload.neg]);
  if(payload.extra)entries.push(['Extra args',payload.extra]);
  const summary=$('snapshot-summary');summary.innerHTML='';
  for(const [label,value] of entries){
    const span=document.createElement('span');span.textContent=label+': '+value;summary.appendChild(span);
  }
  $('snapshot-prompt').textContent='Prompt: '+(payload.prompt||'—');
  const images=$('snapshot-images');images.innerHTML='';
  for(const file of files){
    const img=document.createElement('img');img.className='snapshot-image';img.alt=file.name;img.title=file.name;
    const url=URL.createObjectURL(file);snapshotObjectUrls.push(url);img.src=url;images.appendChild(img);
  }
  box.style.display='block';
}
$('stop').addEventListener('click',()=>api('/api/cancel',{}));
$('image').addEventListener('change',()=>{
  const additions=Array.from($('image').files);
  const combined=editFiles.concat(additions);
  const total=combined.reduce((sum,file)=>sum+file.size,0);
  const maxImages=modelImageLimit();
  if(combined.length>maxImages){$('warn').textContent='The selected model accepts up to '+maxImages+' reference images';}
  else if(total>20*1024*1024){$('warn').textContent='Combined input images must be smaller than 20 MB';}
  else{$('warn').textContent='';editFiles=combined;$('prompt').placeholder='Describe the change you want for the selected image'+ (editFiles.length>1?'s':'') + '…';}
  $('image').value='';
  renderEditFiles();
});

$('add-images').addEventListener('click',()=>$('add-image-source-modal').showModal());
$('add-image-source-close').addEventListener('click',()=>$('add-image-source-modal').close());
$('add-from-device').addEventListener('click',()=>{
  $('add-image-source-modal').close();
  $('image').click();
});
let galleryPickerSelection=new Set();
function renderGalleryImagePicker(){
  const query=$('gallery-image-search').value.trim().toLocaleLowerCase();
  const host=$('gallery-image-list');host.replaceChildren();
  const matches=galleryItems.filter(item=>{
    const meta=item.meta||{};
    if(meta.nsfw===true&&!nsfwUnlocked)return false;
    return [item.name,meta.prompt,meta.model_name,meta.model&&modelName(meta.model)]
      .filter(Boolean).join(' ').toLocaleLowerCase().includes(query);
  });
  for(const item of matches){
    const label=document.createElement('label');label.className='gallery-image-option';
    const checkbox=document.createElement('input');checkbox.type='checkbox';checkbox.checked=galleryPickerSelection.has(item.name);
    checkbox.addEventListener('change',()=>checkbox.checked?galleryPickerSelection.add(item.name):galleryPickerSelection.delete(item.name));
    const image=document.createElement('img');image.loading='lazy';image.src=galleryThumbnailUrl(item.name,item.meta&&item.meta.nsfw===true);image.alt='';
    const title=document.createElement('span');title.textContent=(item.meta&&item.meta.prompt)||item.name;title.title=item.name;
    label.append(checkbox,image,title);host.appendChild(label);
  }
  if(!matches.length){const empty=document.createElement('p');empty.textContent=galleryItems.length?'No gallery images match your search.':'The gallery has no images yet.';host.appendChild(empty);}
  $('gallery-image-add').textContent='Add selected ('+galleryPickerSelection.size+')';
}
$('add-from-gallery').addEventListener('click',()=>{
  $('add-image-source-modal').close();
  galleryPickerSelection.clear();
  $('gallery-image-search').value='';
  $('gallery-image-status').textContent='';
  renderGalleryImagePicker();
  $('gallery-image-modal').showModal();
  $('gallery-image-search').focus();
});
$('gallery-image-search').addEventListener('input',renderGalleryImagePicker);
$('gallery-image-cancel').addEventListener('click',()=>$('gallery-image-modal').close());
$('gallery-image-add').addEventListener('click',async()=>{
  const names=[...galleryPickerSelection];
  if(!names.length){$('gallery-image-status').textContent='Select at least one image.';return;}
  const combined=editFiles.slice();
  try{
    for(const name of names){
      if(combined.some(file=>file.gallerySourceName===name||file.name===name))continue;
      const sourceItem=galleryItems.find(item=>item.name===name);
      const response=await fetch(galleryOutputUrl(name,sourceItem&&sourceItem.meta&&sourceItem.meta.nsfw===true));
      if(!response.ok)throw new Error('Could not load '+name);
      const blob=await response.blob();
      if(!blob.size)throw new Error('The selected image is empty: '+name);
      const file=new File([blob],name,{type:blob.type||'image/png'});
      file.gallerySourceName=name;
      combined.push(file);
    }
    const total=combined.reduce((sum,file)=>sum+file.size,0);
    const maxImages=modelImageLimit();
    if(combined.length>maxImages||total>20*1024*1024){
      $('gallery-image-status').textContent='Selection exceeds the limit of '+maxImages+' images or 20 MB combined.';
      return;
    }
    editFiles=combined;
    renderEditFiles();
    $('gallery-image-modal').close();
    $('warn').textContent='';
  }catch(error){
    $('gallery-image-status').textContent=error.message||'Could not load the selected gallery images.';
  }
});
function renderEditFiles(){
  const host=$('selected-images');host.innerHTML='';
  editObjectUrls.forEach(url=>URL.revokeObjectURL(url));editObjectUrls=[];
  editFiles.forEach((file,index)=>{
    const row=document.createElement('div');row.className='edit-image-row';
    const thumb=document.createElement('img');thumb.className='edit-image-thumb';thumb.alt='Preview of '+file.name;
    const url=URL.createObjectURL(file);editObjectUrls.push(url);thumb.src=url;
    const name=document.createElement('span');name.textContent=file.name+' ('+(file.size/1024/1024).toFixed(1)+' MB)';
    const remove=document.createElement('button');remove.type='button';remove.textContent='Remove';remove.setAttribute('aria-label','Remove '+file.name);
    remove.addEventListener('click',()=>{editFiles.splice(index,1);renderEditFiles();});
    row.append(thumb,name,remove);host.appendChild(row);
  });
}
const HISTORY_KEY='local-image-studio-prompts-v1';
function getHistory(){try{return JSON.parse(localStorage.getItem(HISTORY_KEY)||'[]');}catch{return [];}}
function savePrompt(text){
  text=text.trim();if(!text)return;
  const items=getHistory().filter(x=>x!==text);items.unshift(text);
  localStorage.setItem(HISTORY_KEY,JSON.stringify(items.slice(0,50)));renderHistory();
}
function renderHistory(){
  const host=$('history');host.innerHTML='';
  for(const text of getHistory()){
    const row=document.createElement('div');row.className='history-row';
    const use=document.createElement('button');use.textContent=text;use.title=text;use.className='history-prompt';
    use.addEventListener('click',()=>$('prompt').value=text);
    const del=document.createElement('button');del.textContent='Delete';del.addEventListener('click',()=>{localStorage.setItem(HISTORY_KEY,JSON.stringify(getHistory().filter(x=>x!==text)));renderHistory();});
    row.append(use,del);host.appendChild(row);
  }
  $('clearhistory').disabled=getHistory().length===0;
}
$('clearhistory').addEventListener('click',()=>{localStorage.removeItem(HISTORY_KEY);renderHistory();});

function duration(seconds){
  seconds=Math.max(0,Math.round(seconds));
  if(seconds<60)return seconds+'s';
  const minutes=Math.floor(seconds/60);
  if(minutes<60){const secs=seconds%60;return secs?minutes+'m '+secs+'s':minutes+'m';}
  const hours=Math.floor(minutes/60), mins=minutes%60;
  return mins?hours+'h '+mins+'m':hours+'h';
}
function timedRuns(){
  return galleryItems.filter(it=>it.meta&&Number.isFinite(Number(it.meta.seconds))&&Number(it.meta.seconds)>0);
}
function modelName(id){const m=models.find(x=>x.id===id);return m?m.label:(id||'Unknown');}
function renderStats(){
  const runs=timedRuns();
  if(!runs.length){$('avg').textContent='Avg run —';}
  else{const total=runs.reduce((sum,it)=>sum+Number(it.meta.seconds),0);$('avg').textContent='Avg run '+duration(total/runs.length);}
  if($('stats-modal').open)renderStatsBody();
}
function renderStatsBody(){
  const runs=timedRuns(), body=$('stats-body'); body.innerHTML='';
  if(!runs.length){const p=document.createElement('p');p.textContent='No timed runs yet. Statistics appear after an image finishes generating.';body.appendChild(p);}
  else {
  const total=runs.reduce((sum,it)=>sum+Number(it.meta.seconds),0);
  const sorted=[...runs].sort((a,b)=>Number(a.meta.seconds)-Number(b.meta.seconds));
  const grid=document.createElement('div');grid.className='stats-grid';
  const add=(label,value)=>{const box=document.createElement('div');box.className='stat';const b=document.createElement('b');b.textContent=value;const s=document.createElement('span');s.textContent=label;box.append(b,s);grid.appendChild(box);};
  add('Timed runs',String(runs.length));
  add('Total time',duration(total));
  add('Average',duration(total/runs.length));
  add('Fastest',duration(sorted[0].meta.seconds));
  add('Slowest',duration(sorted[sorted.length-1].meta.seconds));
  body.appendChild(grid);
  const groups=new Map();
  for(const it of runs){const id=it.meta.model||'unknown';const g=groups.get(id)||{count:0,total:0};g.count++;g.total+=Number(it.meta.seconds);groups.set(id,g);}
  const table=document.createElement('table');
  const thead=document.createElement('thead');thead.innerHTML='<tr><th>Model</th><th>Runs</th><th>Average</th><th>Total</th></tr>';
  const tbody=document.createElement('tbody');
  [...groups.entries()].sort((a,b)=>b[1].count-a[1].count).forEach(([id,g])=>{
    const tr=document.createElement('tr');
    [modelName(id),String(g.count),duration(g.total/g.count),duration(g.total)].forEach(value=>{const td=document.createElement('td');td.textContent=value;tr.appendChild(td);});
    tbody.appendChild(tr);
  });
  table.append(thead,tbody);body.appendChild(table);
  const note=document.createElement('p');note.className='stats-note';note.textContent='Only successful runs with saved timing metadata are included.';body.appendChild(note);
  }
}
function formatBytes(value){
  if(value===null||value===undefined)return 'Unavailable';
  const units=['B','KB','MB','GB','TB'];let n=value,i=0;
  while(n>=1024&&i<units.length-1){n/=1024;i++;}
  return n.toFixed(i===0?0:1)+' '+units[i];
}
async function loadMachineStats(){
  $('machine-loading').textContent='Loading machine information…';
  $('machine-values').innerHTML='';
  try{
    const info=await api('/api/system');
    if(!$('stats-modal').open)return;
    const values=[
      ['Operating system',info.os],
      ['CPU',info.cpu],
      ['CPU cores',info.cpu_cores||'Unavailable'],
      ['RAM',formatBytes(info.ram_bytes)],
      ['GPU memory',info.gpu_memory],
      ['Free disk (outputs)',formatBytes(info.disk_free_bytes)],
      ['Server bind',info.host+':'+info.port],
      ['mflux arguments',info.mflux_args]
    ];
    const dl=$('machine-values');
    for(const [label,value] of values){
      const dt=document.createElement('dt');dt.textContent=label;
      const dd=document.createElement('dd');dd.textContent=value??'Unavailable';
      dl.append(dt,dd);
    }
    $('machine-loading').hidden=true;
  }catch{
    $('machine-loading').textContent='Could not load machine information.';
  }
}
$('stats-button').addEventListener('click',()=>{renderStatsBody();$('stats-modal').showModal();loadMachineStats();});
$('stats-close').addEventListener('click',()=>$('stats-modal').close());
$('stats-modal').addEventListener('click',e=>{if(e.target===$('stats-modal'))$('stats-modal').close();});
$('shortcuts-button').addEventListener('click',()=>$('shortcuts-modal').showModal());
$('shortcuts-close').addEventListener('click',()=>$('shortcuts-modal').close());
$('screen-lock-now').addEventListener('click',()=>{$('shortcuts-modal').close();lockScreen();});
 $('config-button').addEventListener('click',()=>{
   renderHistory();
   $('hf-token').value=localStorage.getItem('local-image-studio-hf-token')||'';
   $('hf-token-status').textContent=$('hf-token').value?'Token saved in this browser.':'';
   $('config-modal').showModal();
   loadStorage();
 });
$('config-close').addEventListener('click',()=>$('config-modal').close());
 $('config-modal').addEventListener('click',e=>{if(e.target===$('config-modal'))$('config-modal').close();});
 $('hf-token-save').addEventListener('click',()=>{
   const token=$('hf-token').value.trim();
   if(!token){$('hf-token-status').textContent='Enter a token, or choose Remove token.';return;}
   localStorage.setItem('local-image-studio-hf-token',token);
   $('hf-token').value=token;
   $('hf-token-status').textContent='Saved in this browser.';
 });
 $('hf-token-remove').addEventListener('click',()=>{
   localStorage.removeItem('local-image-studio-hf-token');
   $('hf-token').value='';
   $('hf-token-status').textContent='Token removed from this browser.';
 });
function setUI(s){
  lastState=s.state;
  const running=s.state==='running';
  if(running){
    const activity=s.progress
      ?(s.progress.label==='Downloading'
        ?'Downloading · '+Math.round(100*s.progress.cur/s.progress.total)+'%'
        :s.progress.label+' '+s.progress.cur+'/'+s.progress.total)
      :'Job running · preparing image';
    showPreviewSkeleton(s.w,s.h,activity);
  }else if(s.state==='done'&&s.image){
    showImage(s.image);
  }else if(s.state==='error'){
    showPreviewState('Generation failed. See the log for details.');
  }else if(s.state==='cancelled'){
    showPreviewState('Generation cancelled.');
  }else{
    hideRunPreview();
  }
  if(!running)$('generation-section').classList.remove('mobile-form-collapsed');
  syncGenerationControls();
  const m=models.find(x=>x.id===$('model').value);
  $('go').disabled=running||!(m&&m.available);
  $('reset-form').disabled=running;
  $('stop').disabled=!running;
  let label=s.state; if(running||s.elapsed) label+=' · '+duration(s.elapsed);
  $('state').textContent=label;
  $('state').className=s.state==='done'?'ok':(s.state==='error'?'err':'');
  const track=$('track');
  if(running){
    track.style.display='block';
    if(s.progress){
      const ratio=s.progress.cur/s.progress.total;
      $('bar').style.width=(100*ratio)+'%';
      track.setAttribute('aria-valuenow',String(Math.round(100*ratio)));
      $('ptext').textContent=s.progress.label==='Downloading'
        ?'Downloading · '+Math.round(100*ratio)+'%'
        :s.progress.label+' '+s.progress.cur+'/'+s.progress.total;
    }
    else{$('bar').style.width='5%';track.setAttribute('aria-valuenow','5');$('ptext').textContent='Working…';}
  }else{
    track.style.display=s.state==='done'?'block':'none';
    if(s.state==='done'){$('bar').style.width='100%';track.setAttribute('aria-valuenow','100');$('ptext').textContent='Finished in '+duration(s.elapsed);}
    else if(s.state==='error'){$('ptext').textContent='Failed (exit code '+s.returncode+'). See log.';}
    else if(s.state==='cancelled'){$('ptext').textContent='Cancelled.';}
  }
  const log=$('log'); const atBottom=log.scrollTop+log.clientHeight>=log.scrollHeight-20;
  log.textContent=s.log||'Nothing running.'; if(atBottom) log.scrollTop=log.scrollHeight;
}
let timer=null;
async function poll(){
  clearTimeout(timer);
  try{
    const s=await api('/api/status'); const prev=lastState; setUI(s);
    if(s.state==='running'){timer=setTimeout(poll,1000);}
    else if(prev==='running'||(s.state==='done'&&$('preview').style.display==='none')){
      loadGallery();loadStorage();
    }
  }catch{
    showPreviewState('Status unavailable — generation state cannot be confirmed.');
    $('state').textContent='status unavailable';
    $('state').className='err';
    timer=setTimeout(poll,3000);
  }
}
function revealRunPreview(){
  $('result-preview').hidden=false;
  $('result-preview').style.display='block';
}
function hideRunPreview(){
  $('result-preview').hidden=true;
  $('result-preview').style.display='none';
  $('preview-skeleton').hidden=true;
  $('preview').style.display='none';
  $('preview-state').hidden=true;
}
function showPreviewSkeleton(w,h,label){
  if(!w||!h){hideRunPreview();return;}
  revealRunPreview();
  $('preview').style.display='none';
  $('preview-state').hidden=true;
  const skeleton=$('preview-skeleton');
  skeleton.style.aspectRatio=Number(w)+' / '+Number(h);
  $('preview-skeleton-label').textContent=label||'Generating…';
  skeleton.hidden=false;
}
function showPreviewState(message){
  revealRunPreview();
  $('preview-skeleton').hidden=true;
  $('preview').style.display='none';
  $('preview-state').textContent=message;
  $('preview-state').hidden=false;
}
function showImage(name){
  revealRunPreview();
  const p=$('preview');
  $('preview-skeleton').hidden=true;
  $('preview-state').hidden=true;
  p.onload=()=>{p.style.display='block';};
  p.onerror=()=>showPreviewState('Image could not be loaded.');
  p.src='/outputs/'+encodeURIComponent(name)+'?t='+Date.now();
}

let galleryItems=[], lbIndex=0, lbReturnFocus=null;
let nsfwConfigured=false, nsfwUnlocked=false, galleryNsfwFilter='all', screenLocked=false;
function renderNsfwAccess(){
  $('nsfw-status').textContent='NSFW images '+(nsfwUnlocked?'revealed':'blurred')+
    (nsfwConfigured?' · password required':' · no password configured');
  $('gallery-nsfw-unlock').textContent=nsfwConfigured?'Unlock NSFW':'Reveal NSFW';
  $('gallery-nsfw-unlock').title=nsfwConfigured?'Enter the NSFW password to reveal marked images':'Reveal marked images without a password';
  $('gallery-nsfw-unlock').hidden=nsfwUnlocked;
  $('gallery-nsfw-lock').hidden=!nsfwUnlocked;
  $('gallery-nsfw-lock').textContent='Blur NSFW';
}
function applyNsfwFilter(filter){
  if(!['all','hide','only'].includes(filter))filter='all';
  galleryNsfwFilter=filter;
  $('gallery-nsfw-filter').value=filter;
  saveGalleryPrefs();
  renderGalleryCards();
  if($('gallery-image-modal').open)renderGalleryImagePicker();
}
function galleryThumbnailUrl(name,isNsfw){
  const url='/thumbnails/'+encodeURIComponent(name);
  return isNsfw?url+'?view='+(nsfwUnlocked?'full':'blur'):url;
}
function galleryOutputUrl(name,isNsfw){
  const url='/outputs/'+encodeURIComponent(name);
  return isNsfw?url+'?view=full':url;
}
async function refreshNsfwStatus(){
  const status=await api('/api/nsfw/status');
  nsfwConfigured=status.configured===true;
  nsfwUnlocked=status.unlocked===true;
  $('gallery-nsfw-unlock').disabled=false;
  renderNsfwAccess();
}
$('gallery-nsfw-filter').addEventListener('change',()=>applyNsfwFilter($('gallery-nsfw-filter').value));
async function completeNsfwUnlock(){
  nsfwUnlocked=true;
  renderNsfwAccess();
  await loadGallery();
}
async function openNsfwUnlock(){
  if(!nsfwConfigured){
    const result=await api('/api/nsfw/unlock',{});
    if(result.error){$('gallery-summary').textContent=result.error;return;}
    await completeNsfwUnlock();
    return;
  }
  $('nsfw-password').value='';
  $('nsfw-unlock-error').textContent='';
  $('nsfw-unlock-modal').showModal();
  $('nsfw-password').focus();
}
$('gallery-nsfw-unlock').addEventListener('click',openNsfwUnlock);
$('nsfw-unlock-cancel').addEventListener('click',()=>$('nsfw-unlock-modal').close());
$('nsfw-unlock-form').addEventListener('submit',async event=>{
  event.preventDefault();
  const result=await api('/api/nsfw/unlock',{password:$('nsfw-password').value});
  if(result.error){$('nsfw-unlock-error').textContent=result.error;return;}
  $('nsfw-unlock-modal').close();
  await completeNsfwUnlock();
});
$('gallery-nsfw-lock').addEventListener('click',async()=>{
  await api('/api/nsfw/lock',{});
  nsfwUnlocked=false;
  renderNsfwAccess();
  $('compare-modal').close();
  $('compare-grid').replaceChildren();
  if($('nsfw-unlock-modal').open)$('nsfw-unlock-modal').close();
  await loadGallery();
});
async function lockScreen(){
  if(screenLocked||$('screen-lock-dialog').open)return;
  screenLocked=true;
  document.querySelectorAll('dialog[open]').forEach(dialog=>dialog.close());
  if(!$('lightbox').hidden)closeLightbox();
  $('compare-modal').close();
  $('compare-grid').replaceChildren();
  $('screen-lock-error').textContent='';
  $('screen-lock-password').value='';
  $('screen-lock-form').hidden=true;
  $('screen-lock-exit').hidden=true;
  $('screen-lock-message').textContent='Checking password settings…';
  $('screen-lock-dialog').showModal();
  try{
    const status=await api('/api/nsfw/status');
    nsfwConfigured=status.configured===true;
    if(nsfwConfigured){
      $('screen-lock-message').textContent='Enter the NSFW password to unlock the studio. NSFW images will remain hidden until unlocked.';
      $('screen-lock-form').hidden=false;
      await api('/api/nsfw/lock',{});
      nsfwUnlocked=false;
      renderNsfwAccess();
      await loadGallery();
      $('screen-lock-password').focus();
    }else{
      $('screen-lock-message').textContent='No NSFW password is configured. This screen only hides the studio interface; anyone can exit the lock.';
      $('screen-lock-exit').hidden=false;
      $('screen-lock-exit').focus();
    }
  }catch(error){
    $('screen-lock-message').textContent='Could not check the password settings. Check the studio connection and try again. '+(error.message||'');
  }
}
function exitScreenLock(){
  screenLocked=false;
  $('screen-lock-password').value='';
  $('screen-lock-dialog').close();
}
$('screen-lock-dialog').addEventListener('cancel',event=>event.preventDefault());
$('screen-lock-exit').addEventListener('click',exitScreenLock);
$('screen-lock-form').addEventListener('submit',async event=>{
  event.preventDefault();
  const result=await api('/api/nsfw/unlock',{password:$('screen-lock-password').value});
  if(result.error){$('screen-lock-error').textContent=result.error;return;}
  exitScreenLock();
  await completeNsfwUnlock();
});
let gallerySelectMode=false, gallerySelected=new Set();
function galleryHashName(){
  try{return new URLSearchParams(location.hash.slice(1)).get('image');}catch{return null;}
}
function writeGalleryHash(name,replace=false){
  const target=name?'#image='+encodeURIComponent(name):location.pathname+location.search;
  if(replace)history.replaceState(null,'',target);
  else history.pushState(null,'',target);
}
function syncLightboxToHash(){
  const name=galleryHashName();
  if(!name){
    if(!$('lightbox').hidden)closeLightbox(false);
    return;
  }
  const group=galleryDisplayGroups(filteredGallery())
    .find(entry=>entry.members.some(item=>item.name===name));
  if(!group){
    if(!$('lightbox').hidden)closeLightbox(false);
    writeGalleryHash(null,true);
    return;
  }
  const visibleItem=group.item;
  const index=galleryItems.findIndex(item=>item.name===visibleItem.name);
  if(index<0){
    if(!$('lightbox').hidden)closeLightbox(false);
    writeGalleryHash(null,true);
    return;
  }
  if($('lightbox').hidden)openLightbox(index,null,false);
  else if(lbIndex!==index){lbIndex=index;renderLightbox();}
  if(name!==visibleItem.name)writeGalleryHash(visibleItem.name,true);
}
window.addEventListener('hashchange',syncLightboxToHash);
function useMeta(meta,name){
  if(name)showImage(name);
  if(meta.model&&models.find(z=>z.id===meta.model)){$('model').value=meta.model;applyModel();}
  $('prompt').value=meta.prompt||'';$('neg').value=meta.neg||'';
  if(meta.w)$('w').value=meta.w;if(meta.h)$('h').value=meta.h;if(meta.steps)$('steps').value=meta.steps;
  syncRatioControlsFromDimensions(true);
  $('seed').value=(meta.seed===null||meta.seed===undefined)?'':meta.seed;if(meta.cfg)$('cfg').value=meta.cfg;$('extra').value=meta.extra||'';
}
function openLightbox(index,trigger,updateHash=true){
  if(!galleryItems.length)return;
  lbIndex=(index+galleryItems.length)%galleryItems.length;
  lbReturnFocus=trigger||document.activeElement;
  renderLightbox();
  $('lightbox').hidden=false;
  document.body.classList.add('lightbox-open');
  $('lightbox').focus();
  if(updateHash&&galleryHashName()!==galleryItems[lbIndex].name)writeGalleryHash(galleryItems[lbIndex].name,true);
}
function closeLightbox(updateHash=true){
  $('lightbox').hidden=true;
  document.body.classList.remove('lightbox-open');
  if(lbReturnFocus&&lbReturnFocus.focus)lbReturnFocus.focus();
  lbReturnFocus=null;
  if(updateHash&&galleryHashName())writeGalleryHash(null,true);
}
function stepLightbox(delta){
  const visible=visibleLightboxItems();
  if(!visible.length){closeLightbox();return;}
  const currentName=galleryItems[lbIndex]?.name;
  const currentIndex=visible.findIndex(item=>item.name===currentName);
  if(currentIndex<0){closeLightbox();return;}
  const next=visible[(currentIndex+delta+visible.length)%visible.length];
  lbIndex=galleryItems.findIndex(item=>item.name===next.name);
  renderLightbox();
  writeGalleryHash(galleryItems[lbIndex].name,true);
}
function variantsFor(item){
  if(!item)return [];
  const meta=item.meta||{},prompt=String(meta.prompt||'').trim().replace(/\s+/g,' ').toLocaleLowerCase();
  if(!prompt)return [item];
  return galleryItems.filter(candidate=>{
    const candidateMeta=candidate.meta||{};
    return String(candidateMeta.model||'unknown')===String(meta.model||'unknown')&&
      String(candidateMeta.prompt||'').trim().replace(/\s+/g,' ').toLocaleLowerCase()===prompt;
  }).sort((a,b)=>galleryDate(b)-galleryDate(a));
}
function renderLightbox(){
  const it=galleryItems[lbIndex];if(!it)return;
  $('lb-edit-open').disabled=false;
  const meta=it.meta||{},concealedNsfw=meta.nsfw===true&&!nsfwUnlocked;
  $('lb-image').src=concealedNsfw?galleryThumbnailUrl(it.name,true):galleryOutputUrl(it.name,meta.nsfw===true);
  $('lb-image').alt=it.meta.prompt||it.name;
  const visible=visibleLightboxItems();
  const visibleIndex=visible.findIndex(item=>item.name===it.name);
  $('lb-count').textContent=(visibleIndex>=0?visibleIndex+1:0)+' of '+visible.length;
  const stamp=it.name.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-/);
  const created=meta.created?new Date(meta.created):stamp?new Date(+stamp[1],+stamp[2]-1,+stamp[3],+stamp[4],+stamp[5],+stamp[6]):null;
  $('lb-created').textContent=created&&!Number.isNaN(created.getTime())?created.toLocaleString():'Unknown';
  $('lb-duration').textContent=Number.isFinite(Number(meta.seconds))?duration(meta.seconds):'Not recorded';
  $('lb-model').textContent=meta.model_name||modelName(meta.model);
  $('lb-size').textContent=meta.w&&meta.h?meta.w+' × '+meta.h:'—';
  $('lb-steps').textContent=meta.steps||'—';
  const hasCfg=meta.cfg!==null&&meta.cfg!==undefined;
  $('lb-cfg-row').hidden=!hasCfg;
  $('lb-cfg').textContent=hasCfg?meta.cfg:'—';
  $('lb-seed').textContent=meta.seed===null||meta.seed===undefined?'Random':meta.seed;
  $('lb-prompt').textContent=meta.prompt||it.name;
  const variants=variantsFor(it);
  $('lb-compare').hidden=variants.length<2;
  $('lb-compare').textContent='Compare '+variants.length+' variants';
  const favorite=meta.favorite===true;
  $('lb-favorite').setAttribute('aria-pressed',String(favorite));
  $('lb-favorite').textContent=favorite?'★ Remove from favorites':'☆ Add to favorites';
  $('lb-nsfw').setAttribute('aria-pressed',String(meta.nsfw===true));
  $('lb-nsfw').textContent=meta.nsfw===true?'✓ Marked NSFW — click to remove':'Mark NSFW';
  $('lb-tags').value=Array.isArray(meta.tags)?meta.tags.join(', '):'';
  $('lb-collection').value=meta.collection||'';
  $('lb-organize-status').textContent='';
  $('lb-download').href=galleryOutputUrl(it.name,meta.nsfw===true);
  $('lb-download').download=it.name;
  $('lb-download').hidden=concealedNsfw;
  $('lb-edit-open').hidden=concealedNsfw||!models.some(m=>m.image&&m.available);
  $('lb-settings').hidden=concealedNsfw;
  const sources=Array.isArray(meta.source_images)?meta.source_images:[];
  const sourceSection=$('lb-sources'),sourceList=$('lb-source-list');
  sourceList.innerHTML='';
  sourceSection.hidden=!sources.length;
  for(const name of sources){
    const source=galleryItems.find(item=>item.name===name);
    const button=document.createElement('button');button.type='button';button.className='source-thumb';
    button.title=source?'Open original image: '+name:'Original image unavailable: '+name;
    button.disabled=!source;
    if(source){
      const image=document.createElement('img');image.loading='lazy';image.src=galleryThumbnailUrl(name,source.meta&&source.meta.nsfw===true);image.alt='Original source image';
      const caption=document.createElement('span');caption.textContent=name;
      button.append(image,caption);
      button.addEventListener('click',()=>{lbIndex=galleryItems.findIndex(item=>item.name===name);renderLightbox();writeGalleryHash(name,true);});
    }else{
      const caption=document.createElement('span');caption.textContent='Unavailable';
      button.appendChild(caption);
    }
    sourceList.appendChild(button);
  }
}
$('lb-prev').addEventListener('click',()=>stepLightbox(-1));
$('lb-next').addEventListener('click',()=>stepLightbox(1));
$('lb-close').addEventListener('click',closeLightbox);
$('lb-compare').addEventListener('click',()=>{
  const variants=variantsFor(galleryItems[lbIndex]),shown=variants.slice(0,6),host=$('compare-grid');
  host.replaceChildren();
  $('compare-note').textContent=variants.length>shown.length
    ?'Showing the 6 most recent of '+variants.length+' matching variants.'
    :'Matching prompt and model; compare seeds, settings, and outputs.';
  for(const item of shown){
    const meta=item.meta||{},card=document.createElement('article');card.className='compare-item';
    const image=document.createElement('img');image.loading='lazy';image.src=meta.nsfw===true&&!nsfwUnlocked?galleryThumbnailUrl(item.name,true):galleryOutputUrl(item.name,meta.nsfw===true);image.alt=meta.prompt||item.name;
    const title=document.createElement('h3');title.textContent=item.name;
    const details=document.createElement('p');details.textContent='Seed: '+(meta.seed===null||meta.seed===undefined?'Random':meta.seed)+' · '+(meta.w&&meta.h?meta.w+' × '+meta.h:'Size unknown')+' · '+(meta.steps||'Default steps');
    card.append(image,title,details);host.appendChild(card);
  }
  $('compare-modal').showModal();
});
$('compare-close').addEventListener('click',()=>$('compare-modal').close());
$('lb-edit-open').addEventListener('click',()=>{
  $('edit-model-search').value='';
  renderEditModelOptions();
  $('edit-model-modal').showModal();
  $('edit-model-search').focus();
});
$('edit-model-search').addEventListener('input',renderEditModelOptions);
$('edit-model-close').addEventListener('click',()=>$('edit-model-modal').close());
$('lb-settings').addEventListener('click',()=>{const it=galleryItems[lbIndex];if(it){useMeta(it.meta||{},it.name);closeLightbox();setGenerationExpanded(true,true);}});
$('lb-favorite').addEventListener('click',()=>saveCurrentImageOrganization({
  favorite:$('lb-favorite').getAttribute('aria-pressed')!=='true'
}));
$('lb-nsfw').addEventListener('click',()=>saveCurrentImageOrganization({
  nsfw:$('lb-nsfw').getAttribute('aria-pressed')!=='true'
}));
$('lb-save-organize').addEventListener('click',()=>{
  const tags=$('lb-tags').value.split(',').map(tag=>tag.trim()).filter(Boolean);
  saveCurrentImageOrganization({tags,collection:$('lb-collection').value});
});
async function saveCurrentImageOrganization(updates){
  const item=galleryItems[lbIndex];if(!item)return;
  const status=$('lb-organize-status');
  status.textContent='Saving…';
  const result=await api('/api/gallery/update',{name:item.name,...updates});
  if(result.error){status.textContent=result.error;return;}
  const name=item.name;
  await loadGallery();
  lbIndex=galleryItems.findIndex(entry=>entry.name===name);
  if(lbIndex>=0){renderLightbox();$('lb-organize-status').textContent='Saved';}
}
function renderEditModelOptions(){
  const host=$('edit-model-list'),empty=$('edit-model-empty'),query=$('edit-model-search').value.trim().toLowerCase();
  const candidates=models.filter(m=>m.image&&m.available);
  const matches=candidates.filter(m=>(m.label+' '+m.id+' '+(m.cmd||'')).toLowerCase().includes(query));
  const shown=matches.slice(0,30);
  host.replaceChildren();
  for(const editModel of shown){
    const button=document.createElement('button');button.type='button';button.className='edit-model-option';
    const title=document.createElement('span');title.textContent=editModel.label;
    const description=document.createElement('small');
    description.textContent=editModel.description||
      (editModel.requires_images?'Requires the image as an edit input':'Can use the image as an optional reference');
    button.append(title,description);
    button.addEventListener('click',()=>startGalleryEdit(editModel,galleryItems[lbIndex]));
    host.appendChild(button);
  }
  empty.hidden=matches.length>0;
  $('edit-model-count').textContent=matches.length>shown.length
    ?'Showing '+shown.length+' of '+matches.length+' models — refine your search to narrow the list.'
    :matches.length+' editing model'+(matches.length===1?'':'s');
}
async function startGalleryEdit(editModel,it){
  if(!it||!editModel)return;
  $('edit-model-modal').close();
  $('lb-edit-open').disabled=true;
  try{
    const sourceNames=[],visited=new Set([it.name]);
    function collectSources(item){
      for(const name of Array.isArray(item.meta&&item.meta.source_images)?item.meta.source_images:[]){
        if(typeof name!=='string'||!name||name.includes('/')||name.includes('\\')||visited.has(name))continue;
        visited.add(name);sourceNames.push(name);
        const sourceItem=galleryItems.find(candidate=>candidate.name===name);
        if(sourceItem)collectSources(sourceItem);
      }
    }
    collectSources(it);
    const additions=[];
    async function loadEditFile(name,required){
      const sourceItem=galleryItems.find(item=>item.name===name);
      const response=await fetch(galleryOutputUrl(name,sourceItem&&sourceItem.meta&&sourceItem.meta.nsfw===true));
      if(!response.ok){
        if(required)throw new Error('Could not load the gallery image');
        return;
      }
      const blob=await response.blob();
      if(!blob.size)return;
      const file=new File([blob],name,{type:blob.type||'image/png'});
      file.gallerySourceName=name;
      additions.push(file);
    }
    await loadEditFile(it.name,true);
    for(const name of sourceNames)await loadEditFile(name,false);
    const combined=editFiles.slice();
    for(const file of additions){
      if(combined.some(existing=>existing.name===file.name))continue;
      combined.push(file);
    }
    const total=combined.reduce((sum,file)=>sum+file.size,0);
    const maxImages=modelImageLimit(editModel);
    if(combined.length>maxImages||total>20*1024*1024)throw new Error('The selected image and its source images exceed this model’s limit of '+maxImages+' images or 20 MB. Remove some inputs first.');
    editFiles=combined;
    $('model').value=editModel.id;applyModel();
    const originalWidth=Number(it.meta&&it.meta.w),originalHeight=Number(it.meta&&it.meta.h);
    if(editModel.id==='mflux-flux3-edit'&&
       originalWidth>=256&&originalWidth<=2048&&originalWidth%16===0&&
       originalHeight>=256&&originalHeight<=2048&&originalHeight%16===0){
      $('w').value=String(originalWidth);$('h').value=String(originalHeight);
      syncRatioControlsFromDimensions(true);
    }
    $('prompt').value=it.meta.prompt||'';
    renderEditFiles();
    setGenerationExpanded(true,true);
    closeLightbox();
    document.querySelector('.panel').scrollIntoView({behavior:'smooth',block:'start'});
    $('prompt').focus({preventScroll:true});
    $('warn').textContent='';
  }catch(error){
    $('warn').textContent=error.message||'Could not use this image for editing';
  }finally{
    $('lb-edit-open').disabled=false;
  }
}
$('lightbox').addEventListener('click',e=>{if(e.target===$('lightbox'))closeLightbox();});
document.addEventListener('keydown',e=>{
  if((e.metaKey||e.ctrlKey)&&e.shiftKey&&e.key.toLowerCase()==='l'){
    e.preventDefault();
    lockScreen();
    return;
  }
  if(screenLocked){
    if(e.key==='Escape')e.preventDefault();
    return;
  }
  if(!$('lightbox').hidden){
    if(e.key==='Escape'){e.preventDefault();closeLightbox();}
    else if(e.key==='ArrowLeft'){e.preventDefault();stepLightbox(-1);}
    else if(e.key==='ArrowRight'){e.preventDefault();stepLightbox(1);}
    else if(e.key==='Home'){e.preventDefault();lbIndex=0;renderLightbox();writeGalleryHash(galleryItems[lbIndex].name,true);}
    else if(e.key==='End'){e.preventDefault();lbIndex=galleryItems.length-1;renderLightbox();writeGalleryHash(galleryItems[lbIndex].name,true);}
    return;
  }
  if(e.defaultPrevented||e.repeat||e.altKey||e.ctrlKey||e.metaKey||document.querySelector('dialog[open]'))return;
  if(e.target instanceof Element&&e.target.closest('input,textarea,select,[contenteditable=""],[contenteditable="true"],[role="textbox"]'))return;
  const key=e.key.toLowerCase();
  if(key==='g'){
    e.preventDefault();
    if(lastState==='running'&&isMobileViewport()){
      const collapsed=!$('generation-section').classList.contains('mobile-form-collapsed');
      setMobileFormCollapsed(collapsed);
      if(!collapsed)document.querySelector('.panel').scrollIntoView({behavior:'smooth',block:'start'});
      return;
    }
    const expand=$('generation-section').hidden;
    setGenerationExpanded(expand,expand);
  }
});
function galleryDate(item){
  const created=item.meta&&item.meta.created?Date.parse(item.meta.created):NaN;
  if(Number.isFinite(created))return created;
  const match=item.name.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})/);
  return match?new Date(+match[1],+match[2]-1,+match[3],+match[4],+match[5],+match[6]).getTime():0;
}
function updateGalleryFilterOptions(select,values,labels,firstLabel){
  const previous=select.value;
  select.replaceChildren(new Option(firstLabel,''));
  for(const value of values){
    const option=new Option(labels?labels(value):value,value);select.appendChild(option);
  }
  if(values.includes(previous))select.value=previous;
}
function refreshGalleryFilters(){
  const modelIds=[...new Set(galleryItems.map(item=>item.meta&&item.meta.model).filter(Boolean))].sort();
  updateGalleryFilterOptions($('gallery-model-filter'),modelIds,id=>modelName(id),'All models');
  const collections=[...new Set(galleryItems.map(item=>item.meta&&item.meta.collection).filter(Boolean))].sort((a,b)=>a.localeCompare(b));
  updateGalleryFilterOptions($('gallery-collection-filter'),collections,null,'All collections');
  const uniqueTags=new Map();
  for(const tag of galleryItems.flatMap(item=>Array.isArray(item.meta&&item.meta.tags)?item.meta.tags:[])){
    const key=String(tag).toLocaleLowerCase();if(!uniqueTags.has(key))uniqueTags.set(key,String(tag));
  }
  const tags=[...uniqueTags.values()].sort((a,b)=>a.localeCompare(b));
  updateGalleryFilterOptions($('gallery-tag-filter'),tags,null,'All tags');
  const list=$('lb-collection-options');list.replaceChildren();
  for(const collection of collections){const option=document.createElement('option');option.value=collection;list.appendChild(option);}
}
function filteredGallery(){
  const query=$('gallery-search').value.trim().toLocaleLowerCase();
  const model=$('gallery-model-filter').value,dateFilter=$('gallery-date-filter').value;
  const collection=$('gallery-collection-filter').value,tag=$('gallery-tag-filter').value;
  const favoritesOnly=$('gallery-favorites-only').checked;
  const items=galleryItems.filter(item=>{
    const meta=item.meta||{},tags=Array.isArray(meta.tags)?meta.tags:[];
    if(meta.nsfw===true&&galleryNsfwFilter==='hide')return false;
    if(meta.nsfw!==true&&galleryNsfwFilter==='only')return false;
    if(model&&meta.model!==model)return false;
    const age=Date.now()-galleryDate(item);
    if(dateFilter==='7'&&(!galleryDate(item)||age>7*86400000))return false;
    if(dateFilter==='30'&&(!galleryDate(item)||age>30*86400000))return false;
    if(dateFilter==='older'&&(!galleryDate(item)||age<=30*86400000))return false;
    if(collection&&meta.collection!==collection)return false;
    if(tag&&!tags.some(value=>String(value).toLocaleLowerCase()===tag.toLocaleLowerCase()))return false;
    if(favoritesOnly&&meta.favorite!==true)return false;
    const haystack=[item.name,meta.prompt,meta.model,meta.model_name,meta.model&&modelName(meta.model),meta.collection,...tags].filter(Boolean).join(' ').toLocaleLowerCase();
    return !query||haystack.includes(query);
  });
  const sort=$('gallery-sort').value;
  items.sort((a,b)=>{
    if(sort==='favorites'&&(a.meta.favorite===true)!==(b.meta.favorite===true))return a.meta.favorite===true?-1:1;
    if(sort==='model')return String(a.meta.model||'').localeCompare(String(b.meta.model||''))||galleryDate(b)-galleryDate(a);
    return sort==='oldest'?galleryDate(a)-galleryDate(b):galleryDate(b)-galleryDate(a);
  });
  return items;
}
function galleryDisplayGroups(items){
  if(!$('gallery-group-variants').checked)return items.map(item=>({item,members:[item]}));
  const groups=new Map();
  for(const item of items){
    const meta=item.meta||{},prompt=String(meta.prompt||'').trim().replace(/\s+/g,' ').toLocaleLowerCase();
    const key=prompt?String(meta.model||'unknown')+'\u0000'+(meta.nsfw===true?'nsfw':'safe')+'\u0000'+prompt:'single:'+item.name;
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(item);
  }
  return [...groups.values()].map(members=>({item:members[0],members}));
}
function visibleLightboxItems(){
  return galleryDisplayGroups(filteredGallery()).map(group=>group.item);
}
function toggleGallerySelection(names){
  const allSelected=names.every(name=>gallerySelected.has(name));
  for(const name of names){if(allSelected)gallerySelected.delete(name);else gallerySelected.add(name);}
  renderGalleryCards();
}
async function toggleFavorite(name,current){
  const result=await api('/api/gallery/update',{name,favorite:!current});
  if(result.error){$('gallery-summary').textContent=result.error;return;}
  await loadGallery();
}
function renderGalleryCards(){
  const g=$('gallery'),items=filteredGallery(),groups=galleryDisplayGroups(items);
  const favorites=galleryItems.filter(item=>item.meta&&item.meta.favorite===true).length;
  $('gallery-summary').textContent=items.length+' image'+(items.length===1?'':'s')+
    (groups.length!==items.length?' · '+groups.length+' cards':'')+' · '+favorites+' favorites';
  $('gallery-empty').hidden=groups.length>0;
  $('gallery-empty').textContent=galleryItems.length?'No images match these filters.':'No images yet. Generate an image to start your gallery.';
  $('gallery-select-mode').textContent=gallerySelectMode?'Done selecting':'Select';
  $('gallery-delete-selected').hidden=!gallerySelectMode;
  $('gallery-delete-selected').textContent='Delete selected ('+gallerySelected.size+')';
  $('gallery-select-visible').hidden=!gallerySelectMode;
  const visibleNames=items.map(item=>item.name);
  $('gallery-select-visible').textContent=visibleNames.length&&visibleNames.every(name=>gallerySelected.has(name))
    ?'Deselect all shown':'Select all shown';
  $('gallery-include-favorites-wrap').hidden=!gallerySelectMode;
  g.replaceChildren();
  for(const group of groups){
    const it=group.item,meta=it.meta||{},index=galleryItems.findIndex(item=>item.name===it.name);
    const c=document.createElement('div');c.className='card'+(meta.nsfw===true?' nsfw-card':'')+(group.members.some(item=>gallerySelected.has(item.name))?' selected':'');
    c.tabIndex=0;c.setAttribute('role','button');
    c.setAttribute('aria-label','View image: '+(meta.prompt||it.name)+(group.members.length>1?', '+group.members.length+' variants':''));
    const img=document.createElement('img');img.loading='lazy';img.src=galleryThumbnailUrl(it.name,meta.nsfw===true);img.alt=meta.prompt||it.name;
    img.addEventListener('error',()=>{if(!img.dataset.fallback&&!meta.nsfw){img.dataset.fallback='1';img.src='/outputs/'+encodeURIComponent(it.name);}});
    const favorite=document.createElement('button');favorite.type='button';favorite.className='favorite-toggle';
    favorite.textContent=meta.favorite===true?'★':'☆';favorite.title=meta.favorite===true?'Remove from favorites':'Add to favorites';
    favorite.setAttribute('aria-label',favorite.title);favorite.setAttribute('aria-pressed',String(meta.favorite===true));
    favorite.addEventListener('click',event=>{event.stopPropagation();toggleFavorite(it.name,meta.favorite===true);});
    const select=document.createElement('button');select.type='button';select.className='select-toggle';select.hidden=!gallerySelectMode;
    select.textContent=group.members.every(item=>gallerySelected.has(item.name))?'✓':'＋';
    select.setAttribute('aria-label','Select '+(group.members.length>1?group.members.length+' variants':'image'));
    select.addEventListener('click',event=>{event.stopPropagation();toggleGallerySelection(group.members.map(item=>item.name));});
    const sourceNames=Array.isArray(meta.source_images)?meta.source_images:[];
    const sourceBadge=sourceNames.length?document.createElement('span'):null;
    if(sourceBadge){sourceBadge.className='source-badge';sourceBadge.textContent='↶ EDIT';sourceBadge.title='Edited from '+sourceNames.length+' gallery image'+(sourceNames.length===1?'':'s');}
    const cap=document.createElement('small');cap.textContent=meta.prompt||it.name;cap.title=meta.prompt||it.name;
    const remove=document.createElement('button');remove.className='x';remove.textContent='×';remove.title='Delete';remove.hidden=gallerySelectMode;
    remove.setAttribute('aria-label','Delete '+(meta.prompt?meta.prompt.slice(0,60):it.name));
    remove.addEventListener('click',async event=>{
      event.stopPropagation();
      if(confirm('Delete this image?')){
        await api('/api/delete',{name:it.name});gallerySelected.delete(it.name);await loadGallery();
      }
    });
    c.addEventListener('click',()=>gallerySelectMode?toggleGallerySelection(group.members.map(item=>item.name)):openLightbox(index,c));
    c.addEventListener('keydown',event=>{
      if(event.target!==c)return;
      if(event.key==='Enter'||event.key===' '){event.preventDefault();gallerySelectMode?toggleGallerySelection(group.members.map(item=>item.name)):openLightbox(index,c);}
      else if(event.key==='ArrowLeft'||event.key==='ArrowRight'){
        const cards=Array.from(g.querySelectorAll('.card'));
        const next=cards[cards.indexOf(c)+(event.key==='ArrowRight'?1:-1)];
        if(next){event.preventDefault();next.focus();}
      }else if(event.key==='ArrowUp'||event.key==='ArrowDown'){
        const next=galleryCardInDirection(c,event.key==='ArrowUp'?'up':'down');
        if(next){event.preventDefault();next.focus();}
      }
    });
    c.append(img,favorite,select,cap,remove);
    if(sourceBadge)c.appendChild(sourceBadge);
    if(meta.nsfw===true){const badge=document.createElement('span');badge.className='nsfw-badge';badge.textContent='NSFW';c.appendChild(badge);}
    if(group.members.length>1){const count=document.createElement('span');count.className='variant-count';count.textContent=group.members.length+' variants';c.appendChild(count);}
    if((Array.isArray(meta.tags)&&meta.tags.length)||meta.collection){
      const badges=document.createElement('div');badges.className='tag-badges';
      for(const tag of (Array.isArray(meta.tags)?meta.tags:[]).slice(0,3)){const badge=document.createElement('span');badge.className='tag-badge';badge.textContent=tag;badges.appendChild(badge);}
      if(meta.collection){const badge=document.createElement('span');badge.className='tag-badge';badge.textContent='▣ '+meta.collection;badges.appendChild(badge);}
      c.appendChild(badges);
    }
    g.appendChild(c);
  }
  syncLightboxToHash();
}
function galleryCardInDirection(current,direction){
  const origin=current.getBoundingClientRect();
  const originX=(origin.left+origin.right)/2;
  let best=null,bestVertical=Infinity,bestHorizontal=Infinity;
  for(const candidate of $('gallery').querySelectorAll('.card')){
    if(candidate===current)continue;
    const rect=candidate.getBoundingClientRect();
    const isAbove=rect.bottom<=origin.top+1;
    const isBelow=rect.top>=origin.bottom-1;
    if((direction==='up'&&!isAbove)||(direction==='down'&&!isBelow))continue;
    const vertical=direction==='up'?origin.top-rect.bottom:rect.top-origin.bottom;
    const horizontal=Math.abs((rect.left+rect.right)/2-originX);
    if(vertical<bestVertical||(vertical===bestVertical&&horizontal<bestHorizontal)){
      best=candidate;bestVertical=vertical;bestHorizontal=horizontal;
    }
  }
  return best;
}
async function loadGallery(){
  galleryItems=await api('/api/gallery');
  gallerySelected=new Set([...gallerySelected].filter(name=>galleryItems.some(item=>item.name===name)));
  refreshGalleryFilters();
  renderGalleryCards();
  renderStats();
}
const GALLERY_PREFS_KEY='local-image-studio-gallery-prefs-v1';
function restoreGalleryPrefs(){
  try{
    const prefs=JSON.parse(localStorage.getItem(GALLERY_PREFS_KEY)||'{}');
    if(['favorites','newest','oldest','model'].includes(prefs.sort))$('gallery-sort').value=prefs.sort;
    $('gallery-group-variants').checked=prefs.groupVariants===true;
    $('gallery-favorites-only').checked=prefs.favoritesOnly===true;
    if(['all','hide','only'].includes(prefs.nsfwFilter))galleryNsfwFilter=prefs.nsfwFilter;
    else if(['hide','only'].includes(prefs.nsfwView))galleryNsfwFilter=prefs.nsfwView;
    $('gallery-nsfw-filter').value=galleryNsfwFilter;
  }catch{}
}
function saveGalleryPrefs(){
  try{localStorage.setItem(GALLERY_PREFS_KEY,JSON.stringify({
    sort:$('gallery-sort').value,
    groupVariants:$('gallery-group-variants').checked,
    favoritesOnly:$('gallery-favorites-only').checked,
    nsfwFilter:galleryNsfwFilter
  }));}catch{}
}
restoreGalleryPrefs();
const galleryFiltersMedia=window.matchMedia('(max-width:700px)');
let galleryFiltersManuallyToggled=false;
const galleryFiltersDetails=$('gallery-filters');
galleryFiltersDetails.open=!galleryFiltersMedia.matches;
galleryFiltersDetails.querySelector('summary').addEventListener('click',()=>{galleryFiltersManuallyToggled=true;});
galleryFiltersMedia.addEventListener('change',event=>{
  if(!galleryFiltersManuallyToggled)galleryFiltersDetails.open=!event.matches;
});
$('gallery-search').addEventListener('input',renderGalleryCards);
['gallery-model-filter','gallery-date-filter','gallery-collection-filter','gallery-tag-filter','gallery-sort','gallery-favorites-only','gallery-group-variants']
  .forEach(id=>$(id).addEventListener('change',()=>{
    if(['gallery-sort','gallery-favorites-only','gallery-group-variants','gallery-nsfw-filter'].includes(id))saveGalleryPrefs();
    renderGalleryCards();
  }));
$('gallery-select-mode').addEventListener('click',()=>{
  gallerySelectMode=!gallerySelectMode;
  if(!gallerySelectMode){gallerySelected.clear();$('gallery-include-favorites').checked=false;}
  renderGalleryCards();
});
$('gallery-select-visible').addEventListener('click',()=>{
  const names=filteredGallery().map(item=>item.name);
  if(!names.length)return;
  const allSelected=names.every(name=>gallerySelected.has(name));
  for(const name of names){if(allSelected)gallerySelected.delete(name);else gallerySelected.add(name);}
  renderGalleryCards();
});
$('gallery-delete-selected').addEventListener('click',async()=>{
  const names=[...gallerySelected];
  if(!names.length)return;
  const includeFavorites=$('gallery-include-favorites').checked;
  const warning=includeFavorites?'\nFavorite images are included.':'\nFavorite images are protected unless explicitly included.';
  if(!confirm('Delete '+names.length+' selected image(s)?'+warning))return;
  const result=await api('/api/gallery/delete-many',{names,include_favorites:includeFavorites});
  gallerySelected.clear();
  if(result.error){$('gallery-summary').textContent=result.error;return;}
  await loadGallery();
  if(result.skipped_favorites.length)$('gallery-summary').textContent+=' · '+result.skipped_favorites.length+' favorite(s) protected';
});
(async()=>{await loadModels();renderHistory();await refreshNsfwStatus();await loadGallery();await loadStorage();const s=await api('/api/status');if(s.state==='running'){setGenerationExpanded(true);if(isMobileViewport())$('generation-section').classList.add('mobile-form-collapsed');}setUI(s);if(s.state==='running')poll();})();
</script></body></html>
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        print("Could not start on port %d: %s (try PORT=7861)" % (PORT, e))
        sys.exit(1)
    httpd.daemon_threads = True
    url = "http://127.0.0.1:%d" % PORT
    print("Local Image Studio running at %s  (Ctrl+C to stop)" % url)
    print("Images are saved in %s" % OUT_DIR)
    print_startup_qr(studio_access_url())
    for m in MODELS:
        info = model_info(m)
        print("  [%s] %s%s" % ("ok" if info["available"] else "--", m["label"],
                               "" if info["available"] else "  <- " + str(info["hint"])))
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
        cancel_job()
        httpd.shutdown()


if __name__ == "__main__":
    main()
