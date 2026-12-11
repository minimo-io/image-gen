#!/usr/bin/env python3
"""
studio.py: a tiny local web UI for your image-generation scripts.

- Python standard library plus Pillow for built-in WebP conversion.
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
import io
import json
import math
import mimetypes
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import smtplib
import socket
import ssl
import subprocess
import sys
import threading
import tempfile
import time
import uuid
import webbrowser
import zipfile
from email.message import EmailMessage
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen
from studio_db import LOCAL_USER_ID, StudioStore

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
OUT_DIR = HERE / "outputs"
PROMPT_VAULT_PATH = HERE / "prompt-vault.json"
DATA_DIR = Path(os.environ.get("STUDIO_DATA_DIR", HERE / "data")).expanduser()
DATABASE_PATH = DATA_DIR / "studio.sqlite3"
STORE = StudioStore(DATABASE_PATH, OUT_DIR, PROMPT_VAULT_PATH)
LOCAL_HOME = Path(os.environ.get("LOCAL_IMG_HOME", "~/local-img")).expanduser()
if os.environ.get("MODEL_HOME"):
    MODELS_ROOT = Path(os.environ["MODEL_HOME"]).expanduser()
elif os.environ.get("LOCAL_IMG_HOME"):
    # Backwards compatibility with the former LOCAL_IMG_HOME/models layout.
    MODELS_ROOT = LOCAL_HOME / "models"
else:
    MODELS_ROOT = HERE / "models"
HF_HOME = MODELS_ROOT / "hf"
HF_HUB_CACHE = HF_HOME / "hub"
PORT = int(os.environ.get("PORT", "7860"))
HOST = os.environ.get("HOST", "0.0.0.0")
WEBP_MAX_BODY_BYTES = 29 * 1024 * 1024
WEBP_MAX_INPUT_BYTES = 20 * 1024 * 1024
WEBP_MAX_INPUTS = 20
WEBP_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
WEBP_MAX_PIXELS = 40_000_000
WEBP_MAX_TOTAL_PIXELS = 80_000_000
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
        "family": "FLUX",
        "label": "FLUX-3 Klein  (scripts/sd.sh)",
        "kind": "script",
        "script": ["scripts/sd.sh"],
        "env": {"MODEL": "klein"},
        "defaults": {"w": 768, "h": 768, "steps": 8},
        "offload": True,
        "offload_default": False,
        "description": "FLUX.3 Image Klein through sd.cpp with local GGUF weights. The diffusion weights’ censorship status is unverified; the Qwen3-VL-4B text encoder is uncensored. Reference images are optional for editing; choose FLUX-3 Klein Edit for edit-oriented defaults.",
        "image": True,
        "max_images": 10,
        "links": [
            ["Image model", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-GGUF"],
            ["Uncensored text encoder", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"],
        ],
    },
    {
        "id": "flux3-edit",
        "family": "FLUX",
        "label": "FLUX-3 Klein Edit  (scripts/sd.sh)",
        "kind": "script",
        "script": ["scripts/sd.sh"],
        "env": {"MODEL": "klein", "OFFLOAD": "1"},
        "defaults": {"w": 1024, "h": 1024, "steps": 16},
        "offload": True,
        "offload_default": True,
        "description": "Edit one image or compose a result from 1–10 references with FLUX.3 Image Klein through sd.cpp. The diffusion weights’ censorship status is unverified; the Qwen3-VL-4B text encoder is uncensored. The distilled model uses 16 steps at 1024×1024, without CFG or a negative prompt. Write a full caption of the desired final image and fold requested changes into it; JSON bounding boxes are supported. A blank seed means random. Weights inherit the FLUX Kommunity License.",
        "image": True,
        "requires_images": True,
        "max_images": 10,
        "links": [
            ["Image model", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-GGUF"],
            ["Uncensored text encoder", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"],
            ["mflux FLUX.3 editing guide", "https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux3/README.md#image-conditioned-editing"],
            ["Black Forest Labs model card", "https://huggingface.co/black-forest-labs/flux-3-image-klein"],
        ],
    },
    {
        "id": "flux1-abliterated",
        "family": "FLUX",
        "label": "FLUX.1 Dev Abliterated  (scripts/sd.sh)",
        "kind": "script",
        "script": ["scripts/sd.sh"],
        "env": {"MODEL": "flux1"},
        "defaults": {"w": 768, "h": 768, "steps": 20},
        "offload": True,
        "offload_default": False,
        "description": "Experimental FLUX.1-dev abliterated transformer (T8 GGUF Q4_K_M) using standard T5-XXL Q5_K_M and CLIP-L encoders. Encoder weights are not represented as uncensored/abliterated; testing this combination to compare results. Supports text-to-image and optional single-image conditioning, 768×768 and 20 steps by default.",
        "image": True,
        "image_mode": "init",
        "image_strength": True,
        "image_strength_default": 0.8,
        "max_images": 1,
        "links": [
            ["Abliterated FLUX.1 GGUF", "https://huggingface.co/t8star/flux.1-dev-abliterated-V2-GGUF"],
            ["Abliterated FLUX.1 source model", "https://huggingface.co/aoxo/flux.1dev-abliterated"],
            ["T5-XXL Q5_K_M encoder", "https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf"],
            ["CLIP-L encoder", "https://huggingface.co/comfyanonymous/flux_text_encoders"],
        ],
    },
    {
        "id": "moss-image-nsfw",
        "family": "MOSS",
        "label": "MOSS-Image SFT + NSFW LoRA  (scripts/sd.sh)",
        "kind": "script",
        "script": ["scripts/sd.sh"],
        "env": {"MODEL": "moss"},
        "defaults": {"w": 1024, "h": 1024, "steps": 30, "cfg": 3.0},
        "offload": True,
        "offload_default": True,
        "cfg": True,
        "description": "MOSS-Image SFT Q4_K_S with the MOSS NSFW uncensored LoRA (Alternative-1750), applied at scale 0.8. Add the trigger phrase moss_xvstyle to prompts; the runner adds it automatically. For adults and lawful use only; never use for minors, age-ambiguous people, non-consensual imagery, or abuse. Requires about 9 GB of model files and a MOSS-enabled stable-diffusion.cpp build.",
        "links": [
            ["NSFW LoRA", "https://huggingface.co/axiomofmind/Moss-image-nsfw-uncensored-lora-GGUF"],
            ["MOSS-Image SFT GGUF", "https://huggingface.co/axiomofmind/MOSS-Image-SFT-GGUF"],
            ["Qwen3.5-9B GGUF", "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF"],
            ["OpenMOSS MOSS-Image SFT", "https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT"],
        ],
    },
    {
        "id": "moss-image-nsfw-edit",
        "family": "MOSS",
        "label": "MOSS-Image SFT + NSFW LoRA · Reference Edit  (scripts/sd.sh)",
        "kind": "script",
        "script": ["scripts/sd.sh"],
        "env": {"MODEL": "moss-edit"},
        "defaults": {"w": 512, "h": 512, "steps": 20, "cfg": 3.0},
        "offload": True,
        "offload_default": True,
        "cfg": True,
        "description": "Instruction-based editing from one reference image using MOSS-Image-SFT Q4, the NSFW LoRA, and the community armV5 MOSS edit LoRA. Uses the Qwen3.5 vision projector and CPU offload; 512×512 and 20 steps are conservative defaults for 16 GB Apple Silicon. Higher resolution and more steps may improve quality but use more memory and time. The interaction between the two LoRAs is not independently validated. For adults and lawful use only; never use for minors, age-ambiguous people, non-consensual imagery, or abuse.",
        "image": True,
        "requires_images": True,
        "max_images": 1,
        "links": [
            ["MOSS-Image SFT Q4 GGUF", "https://huggingface.co/axiomofmind/Moss-Image-SFT-GGUF"],
            ["NSFW LoRA", "https://huggingface.co/axiomofmind/Moss-image-nsfw-uncensored-lora-GGUF"],
            ["MOSS Edit HQ armV5 LoRA", "https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ"],
            ["Qwen3.5 vision projector", "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF"],
            ["stable-diffusion.cpp MOSS edit guide", "https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/moss_image.md#moss-image-edit"],
        ],
    },
    {
        "id": "qwen",
        "family": "Qwen",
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
        "offload": True,
        "offload_default": True,
        "neg": True,
        "cfg": True,
        "image": True,
    },
    {
        "id": "mflux-flux3",
        "family": "FLUX",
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
        "family": "FLUX",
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
        "family": "FLUX",
        "label": "mflux FLUX.2  (mflux-generate-flux2)",
        "kind": "mflux",
        "cmd": "mflux-generate-flux2",
        "defaults": {"w": 1024, "h": 1024, "steps": 4},
        "description": "FLUX.2 Klein 4B text-to-image generation, with optional image-to-image conditioning from one starting image (--image). This is distinct from the dedicated image-editing workflow, which accepts conditioning images.",
        "image": True,
        "image_mode": "init",
        "image_strength": True,
        "max_images": 1,
        "links": [
            ["mflux model", "https://huggingface.co/ar9av/FLUX.2-klein-4B-mflux-4bit"],
            ["Black Forest Labs model", "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"],
        ],
    },
    {
        "id": "mflux-flux2-edit",
        "family": "FLUX",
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

MODEL_COMPONENTS = {
    "flux3": {
        "full_name": "FLUX-3 Image Klein (AtomicChat GGUF)",
        "model_censorship": "unknown",
        "text_encoder": "Qwen3-VL-4B Instruct Uncensored Q8_0",
        "text_encoder_censorship": "uncensored",
    },
    "flux3-edit": {
        "full_name": "FLUX-3 Image Klein (AtomicChat GGUF, image-conditioned edit)",
        "model_censorship": "unknown",
        "text_encoder": "Qwen3-VL-4B Instruct Uncensored Q8_0",
        "text_encoder_censorship": "uncensored",
    },
    "flux1-abliterated": {
        "full_name": "FLUX.1-dev Abliterated T8 GGUF Q4_K_M",
        "model_censorship": "uncensored",
        "text_encoder": "T5-XXL Q5_K_M GGUF + CLIP-L (standard encoders; modification status unverified)",
        "text_encoder_censorship": "unknown",
    },
    "moss-image-nsfw": {
        "full_name": "MOSS-Image SFT Q4_K_S + NSFW Uncensored LoRA Alternative-1750",
        "model_censorship": "uncensored",
        "text_encoder": "Qwen3.5-9B Q4_K_M",
        "text_encoder_censorship": "unknown",
    },
    "moss-image-nsfw-edit": {
        "full_name": "MOSS-Image SFT Q4 + NSFW LoRA + MOSS Edit HQ armV5",
        "model_censorship": "uncensored",
        "text_encoder": "Qwen3.5-9B Q4_K_M",
        "text_encoder_censorship": "unknown",
        "vision_encoder": "Qwen3.5-9B mmproj-BF16",
        "vision_encoder_censorship": "unknown",
    },
    "qwen": {
        "full_name": "Qwen-Image 2.1 Uncensored GGUF",
        "model_censorship": "uncensored",
        "text_encoder": "Qwen-Image 2.1 Turbo Uncensored AD Q4_K",
        "text_encoder_censorship": "uncensored",
        "vision_encoder": "Qwen3-VL-8B Instruct Q8_0 (reference images)",
        "vision_encoder_censorship": "unknown",
    },
    "mflux-flux3": {
        "full_name": "FLUX.3 Image Klein Q4 (mflux conversion)",
        "model_censorship": "unknown",
        "text_encoder": "Managed internally by mflux",
        "text_encoder_censorship": "unknown",
    },
    "mflux-flux3-edit": {
        "full_name": "FLUX.3 Image Klein Q4 (mflux conversion, image-conditioned edit)",
        "model_censorship": "unknown",
        "text_encoder": "Managed internally by mflux",
        "text_encoder_censorship": "unknown",
    },
    "mflux-flux2": {
        "full_name": "FLUX.2 Klein 4B Q4 (mflux conversion)",
        "model_censorship": "unknown",
        "text_encoder": "Managed internally by mflux",
        "text_encoder_censorship": "unknown",
    },
    "mflux-flux2-edit": {
        "full_name": "FLUX.2 Klein 4B Q4 (mflux conversion, image-conditioned edit)",
        "model_censorship": "unknown",
        "text_encoder": "Managed internally by mflux",
        "text_encoder_censorship": "unknown",
    },
}

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PROGRESS_PATTERNS = [
    # stable-diffusion.cpp: "| 17/18 - 34.92s/it - ETA 00:37"
    ("Sampling", re.compile(
        r"(?P<cur>\d+)/(?P<total>\d+)\s*-\s*[\d.]+\s*(?:s/it|it/s)"
        r"(?:\s*-\s*ETA\s+(?P<eta>\d{1,2}:\d{2}(?::\d{2})?))?")),
    # tqdm (mflux): "| 17/18 [00:12<00:02, 1.44it/s]"
    ("Sampling", re.compile(
        r"\|\s*(?P<cur>\d+)/(?P<total>\d+)\s*\[[\d:]+<(?P<eta>[\d:]+)")),
    ("Downloading", re.compile(r"(?P<cur>\d{1,3})(?:\.\d+)?%\s*\|")),  # Hugging Face tqdm downloads
    ("Setup step", re.compile(r"^\s*\[(?P<cur>\d+)/(?P<total>\d+)\]")),  # installer steps
]
DOWNLOAD_PROGRESS = re.compile(r"(?P<cur>\d{1,3})(?:\.\d+)?%\s*\|")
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
        ("klein", "FLUX-3 Klein", "klein", ["flux3", "flux3-edit"]),
        ("flux1", "FLUX.1 Abliterated", "flux1", ["flux1-abliterated"]),
        ("moss-nsfw", "MOSS-Image SFT + NSFW LoRA", "moss-nsfw",
         ["moss-image-nsfw", "moss-image-nsfw-edit"]),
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
            "flux1": {
                "T8-flux.1-dev-abliterated-V2-GGUF-Q4_K_M.gguf",
                "t5-v1_1-xxl-encoder-Q5_K_M.gguf",
                "clip_l.safetensors",
                "ae.safetensors",
            },
            "moss-nsfw": {
                "MOSS-Image-SFT-Q4_K_S.gguf",
                "Qwen3.5-9B-Q4_K_M.gguf",
                "tokenizer/tokenizer.json",
                "vae/diffusion_pytorch_model.safetensors",
                "lora/MOSS-Image-NSFW-Uncensored-LoRA-Alternative-1750-F16.gguf",
            },
            "qwen-uc": {
                "qwen-image-2.1-UC-Q4_K_M.gguf",
                "Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf",
                "vae/qwen_image_2.1_vae_bf16.safetensors",
                "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
            },
        }[dirname]
        missing = sorted(expected - present)
        optional = {
            "moss-nsfw": {
                "mmproj-BF16.gguf",
                "lora/armV5-moss-edit-lora.safetensors",
            },
        }.get(dirname, set())
        optional_missing = sorted(optional - present)
        groups.append({
            "id": group_id, "name": title, "type": "sd.cpp", "path": str(path),
            "bytes": size, "files": files, "models": model_ids,
            "configured": True,
            "status": "missing" if not size else "partial" if missing else "ready",
            "missing_files": missing,
            "optional_files": sorted(optional),
            "optional_missing_files": optional_missing,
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
        "disk_free_bytes": shutil.disk_usage(MODELS_ROOT if MODELS_ROOT.exists() else HERE).free,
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


def generation_estimate_config(model, data, reference_count=0, reference_bytes=0):
    defaults = model["defaults"]
    width = clamp_int(data.get("w"), 256, 2048, defaults.get("w")) // 16 * 16
    height = clamp_int(data.get("h"), 256, 2048, defaults.get("h")) // 16 * 16
    steps = clamp_int(data.get("steps"), 1, 200, defaults.get("steps"))
    cfg = None
    if model.get("cfg"):
        try:
            cfg = float(data.get("cfg") or defaults.get("cfg"))
            if not math.isfinite(cfg):
                cfg = defaults.get("cfg")
        except (TypeError, ValueError):
            cfg = defaults.get("cfg")
    extra = shlex.join(shlex.split(data.get("extra") or ""))
    image_strength = None
    if model.get("image_strength") and data.get("image_strength") not in (None, ""):
        try:
            candidate = float(data["image_strength"])
            if math.isfinite(candidate) and 0 <= candidate <= 1:
                image_strength = candidate
        except (TypeError, ValueError):
            pass
    config = {
        "model": model["id"],
        "backend": str(model.get("backend") or "local"),
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "extra": extra,
        "edit_mode": bool(
            (reference_count and model.get("image_mode") != "init")
            or model["kind"] == "mflux-edit"
        ),
        "reference_count": clamp_int(reference_count, 0, 20, 0),
        "reference_bytes": clamp_int(reference_bytes, 0, 20 * 1024 * 1024, 0),
    }
    if model.get("offload"):
        raw_offload = data.get("offload", model.get("offload_default", False))
        config["offload"] = raw_offload is True or raw_offload == 1 or raw_offload == "1" or raw_offload == "true"
    if image_strength is not None:
        config["image_strength"] = image_strength
    return config


def current_user_id(handler=None):
    """Authentication can supply a user ID here when interactive users arrive."""
    user_id = getattr(handler, "user_id", None) if handler is not None else None
    return user_id if isinstance(user_id, str) and user_id else LOCAL_USER_ID


def format_duration(seconds):
    seconds = max(0, round(float(seconds or 0)))
    if seconds < 60:
        return "%ss" % seconds
    minutes, remaining = divmod(seconds, 60)
    if minutes < 60:
        return "%sm %ss" % (minutes, remaining) if remaining else "%sm" % minutes
    hours, minutes = divmod(minutes, 60)
    return "%sh %sm" % (hours, minutes) if minutes else "%sh" % hours


def notification_settings_payload(user_id):
    settings = STORE.notification_settings(user_id)
    return {
        key: value for key, value in settings.items()
        if key not in ("telegram_bot_token", "smtp_password", "updated_at")
    } | {
        "telegram_token_set": bool(settings["telegram_bot_token"]),
        "smtp_password_set": bool(settings["smtp_password"]),
    }


def save_user_notification_settings(user_id, data):
    current = STORE.notification_settings(user_id)
    telegram_enabled = data.get("telegram_enabled") is True
    email_enabled = data.get("email_enabled") is True
    telegram_token = (
        "" if data.get("clear_telegram_token") is True else
        data.get("telegram_bot_token") or current["telegram_bot_token"]
    )
    smtp_password = (
        "" if data.get("clear_smtp_password") is True else
        data.get("smtp_password") or current["smtp_password"]
    )
    try:
        smtp_port = int(data.get("smtp_port") or current["smtp_port"] or 587)
    except (TypeError, ValueError):
        return 400, {"error": "SMTP port must be a number between 1 and 65535"}
    if not 1 <= smtp_port <= 65535:
        return 400, {"error": "SMTP port must be a number between 1 and 65535"}
    smtp_security = str(data.get("smtp_security") or current["smtp_security"])
    if smtp_security not in ("starttls", "ssl", "none"):
        return 400, {"error": "Choose STARTTLS, SSL/TLS, or no encryption"}
    telegram_chat_id = str(data.get("telegram_chat_id") or "").strip()
    if telegram_enabled and (not telegram_token or not telegram_chat_id):
        return 400, {"error": "Telegram needs a bot token and chat ID"}
    if telegram_enabled and telegram_token.split(":", 1)[0] == telegram_chat_id:
        return 400, {"error": "Telegram chat ID is the bot's own ID; enter your personal chat ID instead"}
    smtp_host = str(data.get("smtp_host") or "").strip()
    email_from = str(data.get("email_from") or "").strip()
    email_to = str(data.get("email_to") or "").strip()
    if email_enabled and (not smtp_host or not email_from or not email_to):
        return 400, {"error": "Email needs an SMTP server, sender, and recipient"}
    if email_enabled and data.get("smtp_username") and not smtp_password:
        return 400, {"error": "Enter the SMTP password or remove the SMTP username"}
    values = {
        "telegram_enabled": telegram_enabled,
        "telegram_bot_token": data.get("telegram_bot_token") or "",
        "telegram_chat_id": telegram_chat_id,
        "clear_telegram_token": data.get("clear_telegram_token") is True,
        "email_enabled": email_enabled,
        "smtp_host": smtp_host,
        "smtp_port": smtp_port,
        "smtp_security": smtp_security,
        "smtp_username": str(data.get("smtp_username") or "").strip(),
        "smtp_password": data.get("smtp_password") or "",
        "clear_smtp_password": data.get("clear_smtp_password") is True,
        "email_from": email_from,
        "email_to": email_to,
    }
    try:
        STORE.save_notification_settings(user_id, values)
    except Exception:
        return 500, {"error": "Could not save notification settings"}
    return 200, {"ok": True, "settings": notification_settings_payload(user_id)}


def send_telegram_notification(settings, message):
    token = settings.get("telegram_bot_token", "")
    chat_id = settings.get("telegram_chat_id", "")
    request = Request(
        "https://api.telegram.org/bot%s/sendMessage" % token,
        data=json.dumps({"chat_id": chat_id, "text": message, "parse_mode": "MarkdownV2"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=12) as response:
            result = json.loads(response.read(64 * 1024).decode("utf-8"))
        if result.get("ok") is True:
            return True, ""
        return False, str(result.get("description") or "Telegram rejected the message")
    except HTTPError as exc:
        description = _telegram_error_description(exc)
        suffix = ": %s" % description if description else ""
        return False, "Telegram returned HTTP %s%s" % (exc.code, suffix)
    except (URLError, TimeoutError, OSError, ValueError):
        return False, "Could not reach Telegram"


def _telegram_error_description(exc):
    try:
        body = json.loads(exc.read(64 * 1024).decode("utf-8", "replace"))
        return str(body.get("description") or "")
    except (ValueError, OSError):
        return ""


def send_telegram_photo(settings, message, image_path):
    """Send a photo with caption via Telegram sendPhoto (multipart upload)."""
    token = settings.get("telegram_bot_token", "")
    chat_id = settings.get("telegram_chat_id", "")
    path = Path(image_path)
    try:
        photo = path.read_bytes()
    except OSError:
        return False, "Could not read generated image"
    if len(photo) > 10 * 1024 * 1024:
        return False, "Generated image exceeds the Telegram 10 MB photo limit"
    boundary = "----LocalImageStudio" + secrets.token_hex(16)
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    def _field(name, value):
        return (
            "--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
            % (boundary, name, value)
        ).encode("utf-8")
    body = b"".join([
        _field("chat_id", chat_id),
        _field("caption", message[:1024]),
        _field("parse_mode", "MarkdownV2"),
        (
            "--%s\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"%s\"\r\n"
            "Content-Type: %s\r\n\r\n" % (boundary, path.name, content_type)
        ).encode("utf-8"),
        photo,
        ("\r\n--%s--\r\n" % boundary).encode("utf-8"),
    ])
    request = Request(
        "https://api.telegram.org/bot%s/sendPhoto" % token,
        data=body,
        headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.loads(response.read(64 * 1024).decode("utf-8"))
        if result.get("ok") is True:
            return True, ""
        return False, str(result.get("description") or "Telegram rejected the photo")
    except HTTPError as exc:
        description = _telegram_error_description(exc)
        suffix = ": %s" % description if description else ""
        return False, "Telegram returned HTTP %s%s" % (exc.code, suffix)
    except (URLError, TimeoutError, OSError, ValueError):
        return False, "Could not reach Telegram"


def send_email_notification(settings, message, subject="Image Studio notification"):
    email = EmailMessage()
    email["Subject"] = subject
    email["From"] = settings["email_from"]
    email["To"] = settings["email_to"]
    email.set_content(message)
    host, port = settings["smtp_host"], int(settings["smtp_port"])
    security = settings["smtp_security"]
    try:
        if security == "ssl":
            client = smtplib.SMTP_SSL(
                host, port, timeout=12, context=ssl.create_default_context()
            )
        else:
            client = smtplib.SMTP(host, port, timeout=12)
        with client:
            if security == "starttls":
                client.starttls(context=ssl.create_default_context())
            username = settings.get("smtp_username", "")
            if username:
                client.login(username, settings.get("smtp_password", ""))
            client.send_message(email)
        return True, ""
    except (smtplib.SMTPException, OSError, ValueError):
        return False, "Could not send email through the configured SMTP server"


def send_test_notification(user_id, channel):
    settings = STORE.notification_settings(user_id)
    message = "Test notification from Local Image Studio. Notifications are set up."
    if channel == "telegram" and settings["telegram_enabled"]:
        return send_telegram_notification(settings, message)
    if channel == "email" and settings["email_enabled"]:
        return send_email_notification(settings, message, "Image Studio test notification")
    return False, "Configure and enable this notification channel first"


def send_generation_notification(user_id, state, metadata, elapsed, image_path=None):
    settings = STORE.notification_settings(user_id)
    if not settings["telegram_enabled"] and not settings["email_enabled"]:
        return
    status_labels = {
        "done": "Generation completed",
        "error": "Generation failed",
        "cancelled": "Generation cancelled",
    }
    message = "%s\nModel: %s\nTime: %s\nSize: %s × %s" % (
        status_labels.get(state, "Generation finished"),
        metadata.get("model") or "Unknown",
        format_duration(elapsed),
        metadata.get("w") or "—", metadata.get("h") or "—",
    )
    prompt = re.sub(r"\s+", " ", str(metadata.get("prompt") or "")).strip()
    if prompt:
        message += '\nPrompt: "%s"' % prompt

    def telegram_escape(value):
        return re.sub(r"([_*\[\]()~`>#+\-=|{}.!])", r"\\\1", str(value))

    def telegram_message(text):
        # MarkdownV2 with the prompt as a blockquote caption.
        head, sep, tail = text.partition("\nPrompt: ")
        body = telegram_escape(head)
        if sep and tail:
            quoted = "\n".join(
                "> " + telegram_escape(line) if line.strip() else ">"
                for line in tail.strip().splitlines()
            )
            body += "\n\n" + quoted
        return body

    def send_telegram(settings, message):
        formatted = telegram_message(message)
        if state != "done" or not image_path:
            return send_telegram_notification(settings, formatted)
        ok, error = send_telegram_photo(settings, formatted, image_path)
        if ok:
            return ok, error
        print("[notifications] Telegram photo delivery failed for user %s: %s; "
              "sending text instead" % (user_id, error), file=sys.stderr)
        return send_telegram_notification(settings, message)

    for channel, enabled, sender in (
        ("Telegram", settings["telegram_enabled"], send_telegram),
        ("email", settings["email_enabled"], send_email_notification),
    ):
        if not enabled:
            continue
        ok, error = sender(settings, message)
        if not ok:
            print("[notifications] %s delivery failed for user %s: %s" % (channel, user_id, error),
                  file=sys.stderr)


# ----------------------------------------------------------------------------
# job state (one job at a time)
# ----------------------------------------------------------------------------
LOCK = threading.Lock()
JOB = {
    "state": "idle",  # idle | running | done | error | cancelled
    "lines": [], "cur": "", "pending_cr": False,
    "started": 0.0, "ended": 0.0, "image": None, "proc": None,
    "cancelled": False, "returncode": None, "model": None, "w": None, "h": None,
    "run_id": None, "user_id": LOCAL_USER_ID, "snapshot": None,
    "reference_paths": [],
}
QUEUE_LIMIT = 20
LAST_RESULT = {"run_id": None, "state": None, "image": None, "elapsed": 0, "model": None}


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
            return {"label": "Downloading", "cur": int(download.group("cur")),
                    "total": 100, "eta": None}
        for label, rx in PROGRESS_PATTERNS:
            m = rx.search(line)
            if m:
                groups = m.groupdict()
                if groups.get("cur") is None:
                    continue
                a = int(groups["cur"])
                b = int(groups["total"]) if groups.get("total") else 100
                if b > 0:
                    return {"label": label, "cur": a, "total": b,
                            "eta": groups.get("eta")}
    return None


def status_payload(summary=False):
    with LOCK:
        end = JOB["ended"] if JOB["state"] != "running" else time.time()
        if summary:
            return {
                "state": JOB["state"],
                "elapsed": round(end - JOB["started"], 1) if JOB["started"] else 0,
                "progress": _progress() if JOB["state"] == "running" else None,
                "queue_count": len(STORE.queued_runs()),
                "run_id": JOB.get("run_id"),
                "model": JOB["model"],
                "last_result": dict(LAST_RESULT),
            }
        queue = []
        queued_position = 0
        for item in STORE.queue_items():
            snapshot = item["payload"].get("snapshot") or {}
            if item["state"] == "queued":
                queued_position += 1
            queue.append({
                "run_id": item["run_id"], "state": item["state"],
                "position": queued_position if item["state"] == "queued" else 0,
                "model": snapshot.get("model"), "model_label": snapshot.get("model_label"),
                "prompt": snapshot.get("prompt"), "w": snapshot.get("w"), "h": snapshot.get("h"),
                "snapshot": snapshot,
            })
        return {
            "state": JOB["state"],
            "log": "\n".join(JOB["lines"][-300:] + [JOB["cur"]]),
            "progress": _progress() if JOB["state"] == "running" else None,
            "elapsed": round(end - JOB["started"], 1) if JOB["started"] else 0,
            "image": JOB["image"],
            "returncode": JOB["returncode"],
            "model": JOB["model"],
            "w": JOB["w"], "h": JOB["h"],
            "snapshot": dict(JOB["snapshot"]) if JOB.get("snapshot") else None,
            "queue": queue,
            "queue_count": queued_position,
            "run_id": JOB.get("run_id"),
            "last_result": dict(LAST_RESULT),
        }


def _start_next_job():
    """Start the oldest queued generation when no job is running."""
    while True:
        with LOCK:
            if JOB["state"] == "running":
                return False
            item = STORE.next_queued_run()
            if item is None:
                return False
            if not STORE.mark_generation_running(item["run_id"]):
                continue
            payload = item["payload"]
            meta = payload.get("meta") or {}
            cmd = list(payload.get("cmd") or [])
            # A resumed run reuses its original output path; if that file
            # already exists the UNIQUE(output_filename) finish would crash,
            # so uniquify instead of colliding.
            out_path = Path(payload.get("out_path") or "")
            if out_path.name and out_path.exists():
                stamp = time.strftime("%Y%m%d-%H%M%S")
                unique = out_path.with_name(
                    "%s-%s-%s%s" % (out_path.stem, stamp, item["run_id"][:8], out_path.suffix))
                payload["out_path"] = str(unique)
                cmd = [str(unique) if str(part) == str(out_path) else part for part in cmd]
            JOB.update(
                state="running", lines=[], cur="", pending_cr=False,
                started=time.time(), ended=0.0, image=None, proc=None,
                cancelled=False, returncode=None,
                model=meta.get("model"), w=meta.get("w"), h=meta.get("h"),
                run_id=item["run_id"], user_id=payload.get("user_id", LOCAL_USER_ID),
                snapshot=payload.get("snapshot"),
                reference_paths=list(meta.get("_input_paths") or []),
            )
            _append("$ " + " ".join(shlex.quote(str(part)) for part in cmd) + "\n")
            threading.Thread(
                target=run_job,
                args=(cmd, payload.get("env") or {}, Path(payload.get("out_path") or ""), meta),
                daemon=True,
            ).start()
            return True


def _queue_item_from_record(run_id, state, payload):
    snapshot = payload.get("snapshot") or {}
    return {
        "run_id": run_id, "state": state,
        "model": snapshot.get("model"), "model_label": snapshot.get("model_label"),
        "prompt": snapshot.get("prompt"), "w": snapshot.get("w"), "h": snapshot.get("h"),
        "snapshot": snapshot,
    }


def job_status_payload(run_id, user_id=LOCAL_USER_ID):
    """Lookup one generation by run_id for API/agent clients."""
    with LOCK:
        if JOB.get("run_id") == run_id:
            if JOB["state"] == "running":
                return 200, {
                    "run_id": run_id, "state": "running",
                    "snapshot": dict(JOB.get("snapshot") or {}),
                    "progress": _progress(),
                    "elapsed": round(time.time() - JOB["started"], 1) if JOB["started"] else 0,
                    "image": None, "output_url": None,
                }
            state = JOB["state"]
            image = JOB.get("image")
            return 200, {
                "run_id": run_id,
                "state": "succeeded" if state == "done" else state,
                "snapshot": dict(JOB.get("snapshot") or {}),
                "progress": None,
                "elapsed": round(JOB["ended"] - JOB["started"], 1) if JOB["started"] and JOB["ended"] else 0,
                "image": image,
                "output_url": ("/outputs/" + image) if image else None,
                "returncode": JOB.get("returncode"),
            }
        for item in STORE.queue_items(user_id):
            if item["run_id"] == run_id:
                body = _queue_item_from_record(run_id, item["state"], item["payload"])
                return 200, {**body, "image": None, "output_url": None}
        record = STORE.generation_run_record(run_id, user_id)
        if record is None:
            return 404, {"error": "Generation not found", "run_id": run_id}
        payload = record["payload"]
        body = _queue_item_from_record(run_id, record["state"], payload)
        if record["state"] == "succeeded" and not body.get("snapshot"):
            body["snapshot"] = {
                "run_id": run_id, "model": record.get("model"),
                "w": record.get("w"), "h": record.get("h"),
                "prompt": body.get("prompt"),
            }
            body["model"] = record.get("model")
            body["w"] = record.get("w")
            body["h"] = record.get("h")
        image = record.get("output_filename")
        if image and not (OUT_DIR / image).exists():
            image = None
        return 200, {**body, "image": image,
                     "output_url": ("/outputs/" + image) if image else None,
                     "ended_at": record.get("ended_at"),
                     "duration_seconds": record.get("duration_seconds")}


def generation_reference_image(run_id, index, user_id=LOCAL_USER_ID):
    """Return a reference image for the active or a retained queued/failed generation."""
    with LOCK:
        paths = None
        if JOB["state"] == "running" and JOB.get("run_id") == run_id:
            paths = JOB.get("reference_paths") or []
        else:
            record = STORE.generation_run_record(run_id, user_id)
            if record and record["state"] in ("queued", "failed", "cancelled"):
                paths = (record["payload"].get("meta") or {}).get("_input_paths") or []
        if paths is None:
            return None
        if index < 0 or index >= len(paths):
            return None
        path = Path(paths[index])
        if path.parent.resolve() != OUT_DIR.resolve() or not path.name.startswith("studio-input-"):
            return None
        try:
            content = path.read_bytes()
        except OSError:
            return None
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return content, content_type


def reset_job():
    with LOCK:
        if JOB["state"] == "running":
            return 409, {"error": "Cannot reset while a generation is running"}
        JOB.update(
            state="idle", lines=[], cur="", pending_cr=False,
            started=0.0, ended=0.0, image=None, proc=None,
            cancelled=False, returncode=None, model=None, w=None, h=None,
            run_id=None, user_id=LOCAL_USER_ID,
            snapshot=None, reference_paths=[],
        )
    return 200, {"ok": True}


def generated_png_is_complete(path):
    """Avoid reporting a runner's post-save cleanup error as generation failure."""
    try:
        with Path(path).open("rb") as image:
            if image.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            image.seek(-12, os.SEEK_END)
            return image.read(12) == b"\x00\x00\x00\x00IEND\xaeB`\x82"
    except (OSError, ValueError):
        return False


def run_job(cmd, env, out_path, meta):
    run_id = meta.pop("_run_id", None)
    user_id = meta.pop("_user_id", LOCAL_USER_ID)
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
            cwd=str(HERE), start_new_session=True,
        )
    except OSError as e:
        with LOCK:
            _append("Failed to start: %s\n" % e)
            JOB.update(state="error", ended=time.time(), returncode=-1, reference_paths=[])
            elapsed = max(0.0, JOB["ended"] - JOB["started"])
            LAST_RESULT.update(run_id=run_id, state="error", image=None,
                               elapsed=elapsed, model=meta.get("model"))
        if run_id:
            STORE.finish_generation_run(run_id, "failed", elapsed)
        threading.Thread(
            target=send_generation_notification,
            args=(user_id, "error", meta, elapsed), daemon=True,
        ).start()
        _start_next_job()
        return
    with LOCK:
        JOB["proc"] = proc
        cancel_on_start = JOB["cancelled"]
    if cancel_on_start:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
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
        elif (rc == 0 and out_path.exists()) or generated_png_is_complete(out_path):
            if rc != 0:
                _append(
                    "Runner exited with code %s after saving a complete PNG; "
                    "treating the generated image as successful.\n" % rc
                )
            meta["seconds"] = round(JOB["ended"] - JOB["started"], 1)
            meta["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(JOB["ended"]))
            try:
                STORE.register_generated_image(
                    out_path.name, meta, meta.get("_input_paths", []),
                    meta.get("_source_images", []), meta.get("_source_image_names", []),
                    meta.get("_source_asset_ids", []),
                )
                out_path.with_suffix(".json").write_text(json.dumps(
                    {k: v for k, v in meta.items() if not k.startswith("_")}
                ))
                JOB["image"] = out_path.name
                JOB["state"] = "done"
            except Exception as exc:
                _append("Could not save image metadata to SQLite: %s\n" % exc)
                JOB["state"] = "error"
        else:
            JOB["state"] = "error"
        final_state = JOB["state"]
        elapsed = max(0.0, JOB["ended"] - JOB["started"])
        completed_filename = JOB["image"] if final_state == "done" else None
        JOB["reference_paths"] = []
        LAST_RESULT.update(run_id=run_id, state=final_state, image=completed_filename,
                           elapsed=elapsed, model=meta.get("model"))
    try:
        if run_id:
            STORE.finish_generation_run(
                run_id,
                "succeeded" if final_state == "done" else
                "cancelled" if final_state == "cancelled" else "failed",
                elapsed, completed_filename,
            )
    except Exception as exc:
        # Never let bookkeeping kill the worker: the queue must advance.
        print("[jobs] finish_generation_run failed for %s: %s" % (run_id, exc),
              file=sys.stderr)
        try:
            STORE.finish_generation_run(run_id, "failed", elapsed, None)
        except Exception:
            pass
    threading.Thread(
        target=send_generation_notification,
        args=(user_id, final_state, meta, elapsed,
              str(out_path) if final_state == "done" else None), daemon=True,
    ).start()
    if final_state in ("done", "cancelled"):
        for input_path in meta.get("_input_paths", []):
            Path(input_path).unlink(missing_ok=True)
    try:
        _start_next_job()
    except Exception as exc:
        print("[jobs] failed to start next queued job: %s" % exc, file=sys.stderr)


def start_job(data, user_id=LOCAL_USER_ID):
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
            if not math.isfinite(cfg):
                cfg = d.get("cfg")
        except (TypeError, ValueError):
            cfg = d.get("cfg")
    offload = bool(m.get("offload_default", False))
    if m.get("offload"):
        raw_offload = data.get("offload", offload)
        offload = raw_offload is True or raw_offload == 1 or raw_offload == "1" or raw_offload == "true"
    try:
        extra = shlex.split(data.get("extra") or "")
    except (TypeError, ValueError) as e:
        return 400, {"error": "Extra args: %s" % e}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = OUT_DIR / ("%s-%s.png" % (stamp, m["id"]))
    input_paths = []
    image_strength = None
    if m.get("image_strength"):
        raw_strength = data.get("image_strength")
        if raw_strength not in (None, ""):
            try:
                image_strength = float(raw_strength)
            except (TypeError, ValueError):
                return 400, {"error": "Image strength must be a number from 0 to 1"}
            if not math.isfinite(image_strength) or not 0 <= image_strength <= 1:
                return 400, {"error": "Image strength must be a number from 0 to 1"}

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
        if m.get("offload"):
            env["OFFLOAD"] = "1" if offload else "0"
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
        if m.get("image"):
            # Do not let an inherited IMAGES variable accidentally enable edit mode.
            env["IMAGES"] = "\n".join(input_paths)
        if m.get("image_mode") == "init" and image_strength is not None:
            env["IMAGE_STRENGTH"] = str(image_strength)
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
        if m.get("image_mode") == "init" and input_paths:
            cmd += ["--image", input_paths[0]]
            if image_strength is not None:
                cmd.append(str(image_strength))
        cmd += m.get("mflux_args", shlex.split(MFLUX_ARGS)) + extra

    collection = data.get("collection", "")
    if not isinstance(collection, str):
        collection = ""
    collection = re.sub(r"\s+", " ", collection).strip()[:64]
    meta = {"model": m["id"], "prompt": prompt, "neg": neg, "w": w, "h": h,
            "steps": steps, "seed": seed, "cfg": cfg, "extra": data.get("extra") or ""}
    if m.get("offload"):
        meta["offload"] = offload
    if image_strength is not None:
        meta["image_strength"] = image_strength
    if collection:
        meta["collection"] = collection
    source_names = data.get("source_images") or []
    aligned_sources = []
    if isinstance(source_names, list):
        for name in source_names:
            if not isinstance(name, str) or not name or Path(name).name != name:
                aligned_sources.append(None)
                continue
            source_path = OUT_DIR / name
            if source_path.suffix.lower() == ".png" and source_path.is_file():
                aligned_sources.append(name)
            else:
                aligned_sources.append(None)
    input_names = data.get("source_image_names")
    aligned_names = []
    if isinstance(input_names, list):
        aligned_names = [
            Path(name).name[:240] if isinstance(name, str) and name.strip() and Path(name).name else ""
            for name in input_names[:20]
        ]
    if input_paths:
        meta["_input_paths"] = input_paths
        meta["_source_images"] = aligned_sources
        meta["_source_image_names"] = aligned_names
        asset_ids = data.get("source_asset_ids") or []
        if not isinstance(asset_ids, list):
            asset_ids = []
        aligned_asset_ids = []
        for index in range(len(input_paths)):
            asset_id = asset_ids[index] if index < len(asset_ids) else None
            if asset_id is not None and (
                not isinstance(asset_id, str) or not STORE.source_asset(asset_id)
            ):
                for input_path in input_paths:
                    Path(input_path).unlink(missing_ok=True)
                return 400, {"error": "A selected Asset is no longer available"}
            aligned_asset_ids.append(asset_id)
        meta["_source_asset_ids"] = aligned_asset_ids
        if any(aligned_sources):
            meta["source_images"] = [name for name in aligned_sources if name]
        if any(aligned_names):
            meta["source_image_names"] = aligned_names

    reference_bytes = sum(Path(path).stat().st_size for path in input_paths)
    run_config = generation_estimate_config(m, data, len(input_paths), reference_bytes)
    run_id = str(uuid.uuid4())
    references = []
    for index in range(len(input_paths)):
        name = (
            aligned_names[index] if index < len(aligned_names) else ""
        ) or (
            aligned_sources[index] if index < len(aligned_sources) else ""
        ) or ("Reference image %d" % (index + 1))
        references.append({
            "name": name,
            "url": "/api/generation-references/%s/%d" % (run_id, index),
        })
    run_snapshot = {
        "run_id": run_id,
        "model": m["id"],
        "model_label": m["label"],
        "runner": ", ".join(m.get("script", [])) if m["kind"] == "script" else m.get("cmd", "Unknown command"),
        "prompt": prompt,
        "neg": neg,
        "w": w,
        "h": h,
        "steps": steps,
        "seed": seed,
        "cfg": cfg,
        "offload": offload if m.get("offload") else None,
        "image_strength": image_strength,
        "extra": data.get("extra") or "",
        "collection": collection,
        "references": references,
    }
    meta["_run_id"] = run_id
    meta["_user_id"] = user_id
    payload = {"cmd": cmd, "env": env, "out_path": str(out_path), "meta": meta,
               "snapshot": run_snapshot, "user_id": user_id}
    with LOCK:
        if len(STORE.queued_runs(user_id)) >= QUEUE_LIMIT:
            for input_path in input_paths:
                Path(input_path).unlink(missing_ok=True)
            return 409, {"error": "Generation queue is full (%d waiting)" % QUEUE_LIMIT}
        try:
            STORE.enqueue_generation_run(run_config, user_id, payload, run_id)
        except Exception as exc:
            for input_path in input_paths:
                Path(input_path).unlink(missing_ok=True)
            return 500, {"error": "Could not save generation history: %s" % exc}
    if _start_next_job():
        with LOCK:
            started_here = JOB.get("run_id") == run_id
        if started_here:
            return 200, {"ok": True, "run_id": run_id, "started": True,
                         "position": 0, "snapshot": run_snapshot}
    queued = STORE.queued_runs(user_id)
    position = next(
        (index + 1 for index, item in enumerate(queued) if item["run_id"] == run_id),
        len(queued) + 1,
    )
    return 200, {"ok": True, "run_id": run_id, "started": False, "queued": True,
                 "position": position, "snapshot": run_snapshot}


def cancel_job():
    with LOCK:
        proc = JOB["proc"]
        if JOB["state"] != "running":
            return {"ok": False}
        JOB["cancelled"] = True
        if proc is None:
            return {"ok": True, "pending": True}
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    return {"ok": True}


def cancel_queue_item(run_id, user_id=LOCAL_USER_ID):
    if not isinstance(run_id, str) or not run_id:
        return 400, {"error": "run_id is required"}
    active_proc = None
    cancelled_payload = None
    was_active = False
    with LOCK:
        if JOB["state"] == "running" and JOB.get("run_id") == run_id:
            JOB["cancelled"] = True
            active_proc = JOB["proc"]
            was_active = True
        else:
            cancelled_payload = STORE.cancel_queued_run(run_id, user_id)
    if was_active:
        if active_proc is not None:
            try:
                os.killpg(os.getpgid(active_proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        return 200, {"ok": True, "cancelled": run_id, "was": "active"}
    if cancelled_payload is None:
        return 404, {"error": "Queued generation not found"}
    # A deliberate cancel removes the item from the list (unlike a failure,
    # which stays for retry); the cancellation notification still goes out.
    with LOCK:
        STORE.dismiss_retained_run(run_id, user_id)
    meta = cancelled_payload.get("meta") or {}
    for input_path in meta.get("_input_paths", []):
        Path(input_path).unlink(missing_ok=True)
    threading.Thread(
        target=send_generation_notification,
        args=(user_id, "cancelled", meta, 0), daemon=True,
    ).start()
    return 200, {"ok": True, "cancelled": run_id, "was": "queued"}


def _lite_dimensions(width, height):
    width = max(256, int(width or 512))
    height = max(256, int(height or 512))
    longest = max(width, height)
    if longest <= 512:
        return width, height
    scale = 512 / longest
    lite_w = max(256, int(round(width * scale / 16.0)) * 16)
    lite_h = max(256, int(round(height * scale / 16.0)) * 16)
    return lite_w, lite_h


def _retry_queue_item_lite(run_id, user_id):
    with LOCK:
        record = STORE.generation_run_record(run_id, user_id)
    if record is None or record["state"] not in ("failed", "cancelled"):
        return 404, {"error": "Failed or cancelled generation not found"}
    payload = record["payload"]
    if not payload.get("cmd"):
        return 404, {"error": "No saved details for this generation"}
    meta = payload.get("meta") or {}
    snapshot = payload.get("snapshot") or {}
    model_id = snapshot.get("model") or meta.get("model")
    model = get_model(model_id)
    if not model:
        return 400, {"error": "Unknown model"}
    lite_w, lite_h = _lite_dimensions(
        snapshot.get("w") or meta.get("w"), snapshot.get("h") or meta.get("h"))
    images = []
    mime_by_ext = {".png": "image/png", ".jpg": "image/jpeg",
                   ".jpeg": "image/jpeg", ".webp": "image/webp"}
    for path_str in meta.get("_input_paths") or []:
        path = Path(path_str)
        mime = mime_by_ext.get(path.suffix.lower())
        if not mime:
            continue
        try:
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            continue
        images.append("data:%s;base64,%s" % (mime, encoded))
    data = {
        "model": model_id,
        "prompt": snapshot.get("prompt") or meta.get("prompt") or "",
        "neg": meta.get("neg") or snapshot.get("neg") or "",
        "w": lite_w, "h": lite_h,
        "steps": meta.get("steps"),
        "seed": meta.get("seed") if meta.get("seed") is not None else "",
        "cfg": meta.get("cfg"),
        "image_strength": meta.get("image_strength"),
        "offload": True if model.get("offload") else meta.get("offload", False),
        "extra": meta.get("extra") or snapshot.get("extra") or "",
        "collection": snapshot.get("collection") or meta.get("collection") or "",
        "hf_token": (payload.get("env") or {}).get("HF_TOKEN", ""),
        "images": images,
        "source_images": meta.get("source_images") or [],
        "source_image_names": meta.get("source_image_names") or [],
        "source_asset_ids": meta.get("_source_asset_ids") or [],
    }
    code, body = start_job(data, user_id)
    if code == 200:
        body = {**body, "retried_from": run_id, "lite": True}
    return code, body


def retry_queue_item(run_id, user_id=LOCAL_USER_ID, lite=False):
    if not isinstance(run_id, str) or not run_id:
        return 400, {"error": "run_id is required"}
    if lite:
        return _retry_queue_item_lite(run_id, user_id)
    with LOCK:
        record = STORE.generation_run_record(run_id, user_id)
        if record is None:
            return 404, {"error": "Failed or cancelled generation not found"}
        if not record["payload"].get("cmd"):
            return 404, {"error": "No saved details for this generation"}
        retried = STORE.retry_generation_run(run_id, user_id)
    if not retried:
        return 404, {"error": "Failed or cancelled generation not found"}
    _start_next_job()
    return 200, {"ok": True, "run_id": run_id, "queued": True}


def dismiss_queue_item(run_id, user_id=LOCAL_USER_ID):
    if not isinstance(run_id, str) or not run_id:
        return 400, {"error": "run_id is required"}
    with LOCK:
        record = STORE.generation_run_record(run_id, user_id)
        if record is None:
            return 404, {"error": "Generation not found"}
        if record["state"] not in ("failed", "cancelled"):
            return 409, {"error": "Only failed or cancelled generations can be removed from the list"}
        payload = STORE.dismiss_retained_run(run_id, user_id)
    if payload is None:
        return 404, {"error": "Failed or cancelled generation not found"}
    meta = payload.get("meta") or {}
    for input_path in meta.get("_input_paths", []):
        Path(input_path).unlink(missing_ok=True)
    return 200, {"ok": True, "dismissed": run_id}


def reorder_queue(run_ids, user_id=LOCAL_USER_ID):
    if not isinstance(run_ids, list) or not all(isinstance(item, str) for item in run_ids):
        return 400, {"error": "run_ids must be a list of generation IDs"}
    with LOCK:
        reordered = STORE.reorder_queued_runs(user_id, run_ids)
    if not reordered:
        return 400, {"error": "Run IDs must match the current queue"}
    return 200, {"ok": True, "queue": run_ids}


def gallery(user_id="local"):
    return STORE.gallery(user_id)


METADATA_LOCK = threading.Lock()
THUMBNAIL_LOCK = threading.Lock()
NSFW_SESSION_LOCK = threading.Lock()
NSFW_SESSIONS = {}
NSFW_SESSION_SECONDS = 8 * 60 * 60


def get_prompt_vault():
    try:
        return 200, {"items": STORE.prompt_ideas()}
    except Exception as exc:
        return 500, {"error": "Could not read prompt vault: %s" % exc}


def save_prompt_idea(data):
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return 400, {"error": "Enter a prompt idea before saving"}
    prompt = prompt.strip()
    if len(prompt) > 20000:
        return 400, {"error": "Prompt ideas must be 20,000 characters or fewer"}
    title = data.get("title", "")
    if not isinstance(title, str):
        return 400, {"error": "Title must be text"}
    title = re.sub(r"\s+", " ", title).strip()[:120]
    if not title:
        title = re.sub(r"\s+", " ", prompt).strip()[:100]
        if len(prompt) > 100:
            title = title[:97] + "…"
    item = {
        "id": secrets.token_urlsafe(12),
        "title": title,
        "prompt": prompt,
        "created_at": int(time.time()),
    }
    try:
        if not STORE.save_prompt_idea(item):
            return 409, {"error": "Prompt vault is full (500 ideas)"}
    except Exception as exc:
        return 500, {"error": "Could not save prompt idea: %s" % exc}
    return 200, {"ok": True, "item": item}


def delete_prompt_idea(data):
    item_id = data.get("id")
    if not isinstance(item_id, str) or not item_id:
        return 400, {"error": "Prompt idea id is required"}
    try:
        if not STORE.delete_prompt_idea(item_id):
            return 404, {"error": "Prompt idea not found"}
    except Exception as exc:
        return 500, {"error": "Could not delete prompt idea: %s" % exc}
    return 200, {"ok": True}


def list_source_assets(user_id="local"):
    try:
        return 200, {"items": STORE.source_assets(user_id)}
    except Exception as exc:
        return 500, {"error": "Could not read Assets: %s" % exc}


def upload_source_asset(data):
    name = data.get("name")
    encoded = data.get("data")
    if not isinstance(name, str) or not name.strip():
        return 400, {"error": "Asset filename is required"}
    match = re.fullmatch(
        r"data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=]+)",
        encoded or "",
    ) if isinstance(encoded, str) else None
    if not match:
        return 400, {"error": "Choose a PNG, JPEG, or WebP image"}
    try:
        content = base64.b64decode(match.group(2), validate=True)
        asset = STORE.create_source_asset(
            Path(name).name, match.group(1), content,
        )
        return 201, {"ok": True, "item": asset}
    except (ValueError, base64.binascii.Error) as exc:
        return 400, {"error": str(exc) or "Invalid image data"}
    except Exception as exc:
        return 500, {"error": "Could not save Asset: %s" % exc}


def delete_source_asset(data):
    asset_id = data.get("id")
    if not isinstance(asset_id, str) or not re.fullmatch(r"[a-f0-9]{32}", asset_id):
        return 400, {"error": "A valid Asset id is required"}
    try:
        result = STORE.delete_source_asset(asset_id)
        if result is None:
            return 404, {"error": "Asset not found"}
        return 200, {"ok": True, "item": result}
    except Exception as exc:
        return 500, {"error": "Could not delete Asset: %s" % exc}


def webp_converter_status():
    install_command = "python3 -m pip install -r requirements.txt"
    try:
        from PIL import features
        from png2webp import convert_bytes  # noqa: F401
        if not features.check("webp"):
            return {
                "available": False,
                "reason": "The installed Pillow build does not include WebP support.",
                "install_command": install_command,
            }
    except ImportError:
        return {
            "available": False,
            "reason": "Studio's required WebP dependencies are not installed.",
            "install_command": install_command,
        }
    return {"available": True}


def _webp_output_name(source_name, used_names):
    stem = Path(source_name).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip(".-_")[:100] or "image"
    candidate = stem + ".webp"
    suffix = 2
    while candidate.lower() in used_names:
        candidate = "%s-%d.webp" % (stem, suffix)
        suffix += 1
    used_names.add(candidate.lower())
    return candidate


def convert_webp_request(data, user_id, nsfw_unlocked=False):
    """Convert browser uploads, saved Assets, and gallery images in memory."""
    status = webp_converter_status()
    if not status["available"]:
        return 503, {
            "error": status["reason"],
            "install_command": status["install_command"],
        }

    files = data.get("files", [])
    gallery_names = data.get("gallery_names", [])
    asset_ids = data.get("asset_ids", [])
    if (not isinstance(files, list) or not isinstance(gallery_names, list)
            or not isinstance(asset_ids, list)):
        return 400, {"error": "files, gallery_names, and asset_ids must be arrays"}
    if len(files) + len(gallery_names) + len(asset_ids) > WEBP_MAX_INPUTS:
        return 413, {"error": "Choose no more than %d images" % WEBP_MAX_INPUTS}
    if not files and not gallery_names and not asset_ids:
        return 400, {"error": "Choose at least one image"}

    quality = data.get("quality", 90)
    if isinstance(quality, bool) or not isinstance(quality, int) or not 0 <= quality <= 100:
        return 400, {"error": "quality must be a whole number from 0 to 100"}
    mode = data.get("mode", "auto")
    if mode not in ("auto", "lossless", "lossy"):
        return 400, {"error": "mode must be auto, lossless, or lossy"}
    force = data.get("force", False)
    if not isinstance(force, bool):
        return 400, {"error": "force must be true or false"}

    sources = []
    total_input_bytes = 0
    for item in files:
        if not isinstance(item, dict):
            return 400, {"error": "Each uploaded image must include a name and data URL"}
        name, encoded = item.get("name"), item.get("data")
        if (not isinstance(name, str) or not name or len(name) > 240
                or Path(name).name != name
                or Path(name).suffix.lower() not in (".png", ".jpg", ".jpeg")):
            return 400, {"error": "Uploaded image names must be PNG or JPEG filenames"}
        match = re.fullmatch(
            r"data:image/(png|jpeg);base64,([A-Za-z0-9+/=]+)",
            encoded if isinstance(encoded, str) else "",
        )
        if not match:
            return 400, {"error": "Choose PNG or JPEG images"}
        expected_mime = "png" if Path(name).suffix.lower() == ".png" else "jpeg"
        if match.group(1) != expected_mime:
            return 400, {"error": "Image filename and image data type do not match"}
        try:
            image_bytes = base64.b64decode(match.group(2), validate=True)
        except (ValueError, base64.binascii.Error):
            return 400, {"error": "An uploaded image has invalid base64 data"}
        if not image_bytes:
            return 400, {"error": "An uploaded image is empty"}
        total_input_bytes += len(image_bytes)
        if total_input_bytes > WEBP_MAX_INPUT_BYTES:
            return 413, {"error": "Combined source images must be no larger than 20 MB"}
        sources.append((name, image_bytes))

    if gallery_names:
        gallery_items = {
            item["name"]: item
            for item in STORE.gallery(user_id)
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
        for name in gallery_names:
            if not isinstance(name, str) or not name or Path(name).name != name:
                return 400, {"error": "Gallery image names must be plain filenames"}
            item = gallery_items.get(name)
            if item is None:
                return 404, {"error": "Gallery image not found"}
            if (item.get("meta") or {}).get("nsfw") is True and not nsfw_unlocked:
                return 403, {"error": "Unlock NSFW images before converting them"}
            image_path = _safe_image_path(name)
            if image_path is None:
                return 404, {"error": "Gallery image not found"}
            try:
                image_bytes = image_path.read_bytes()
            except OSError:
                return 404, {"error": "Gallery image not found"}
            total_input_bytes += len(image_bytes)
            if total_input_bytes > WEBP_MAX_INPUT_BYTES:
                return 413, {"error": "Combined source images must be no larger than 20 MB"}
            sources.append((name, image_bytes))

    for asset_id in asset_ids:
        if not isinstance(asset_id, str) or not re.fullmatch(r"[a-f0-9]{32}", asset_id):
            return 400, {"error": "Asset ids must be valid Asset identifiers"}
        asset = STORE.source_asset(asset_id, user_id)
        if asset is None:
            return 404, {"error": "Asset not found"}
        image_path, _mime_type, source_name = asset
        try:
            image_bytes = image_path.read_bytes()
        except OSError:
            return 404, {"error": "Asset not found"}
        total_input_bytes += len(image_bytes)
        if total_input_bytes > WEBP_MAX_INPUT_BYTES:
            return 413, {"error": "Combined source images must be no larger than 20 MB"}
        sources.append((source_name, image_bytes))

    try:
        from png2webp import ConversionError, convert_bytes
    except ImportError:
        return 503, {
            "error": "Studio's required WebP dependencies are not installed.",
            "install_command": "python3 -m pip install -r requirements.txt",
        }

    used_names = set()
    results = []
    converted_files = []
    total_output_bytes = 0
    total_pixels = 0
    for source_name, image_bytes in sources:
        output_name = _webp_output_name(source_name, used_names)
        remaining_pixels = WEBP_MAX_TOTAL_PIXELS - total_pixels
        if remaining_pixels < 1:
            results.append({
                "source_name": source_name,
                "output_name": None,
                "converted": False,
                "status": "error",
                "reason": "Batch exceeds the 80-megapixel total limit",
                "source_bytes": len(image_bytes),
            })
            continue
        try:
            result = convert_bytes(
                image_bytes,
                quality=quality,
                mode=mode,
                force=force,
                max_pixels=min(WEBP_MAX_PIXELS, remaining_pixels),
            )
        except ConversionError as exc:
            results.append({
                "source_name": source_name,
                "output_name": None,
                "converted": False,
                "status": "error",
                "reason": str(exc),
                "source_bytes": len(image_bytes),
            })
            continue

        total_pixels += result.width * result.height
        report_item = {
            "source_name": source_name,
            "output_name": output_name if result.converted else None,
            "converted": result.converted,
            "status": "converted" if result.converted else "skipped",
            "mode": result.mode,
            "source_bytes": result.source_size,
            "output_bytes": result.output_size,
            "savings_bytes": result.savings_bytes,
            "savings_percent": round(result.savings_percent, 2),
            "reason": result.reason,
        }
        results.append(report_item)
        if result.converted and result.data is not None:
            total_output_bytes += len(result.data)
            if total_output_bytes > WEBP_MAX_OUTPUT_BYTES:
                return 413, {"error": "Converted results exceed the 64 MB download limit"}
            converted_files.append((output_name, result.data))

    report = {
        "mode": mode,
        "quality": quality,
        "force": force,
        "converted_count": len(converted_files),
        "skipped_count": sum(item["status"] == "skipped" for item in results),
        "error_count": sum(item["status"] == "error" for item in results),
        "results": results,
    }
    report_header = base64.b64encode(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    headers = {
        "Cache-Control": "private, no-store",
        "X-Studio-WebP-Report": report_header,
    }

    if len(sources) == 1 and converted_files:
        output_name, image_bytes = converted_files[0]
        headers["Content-Disposition"] = 'attachment; filename="%s"' % output_name
        return 200, image_bytes, "image/webp", headers
    if not converted_files:
        return 200, report

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as bundle:
        for output_name, image_bytes in converted_files:
            bundle.writestr(output_name, image_bytes)
        bundle.writestr(
            "conversion-report.json",
            json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        )
    archive_bytes = archive.getvalue()
    if len(archive_bytes) > WEBP_MAX_OUTPUT_BYTES:
        return 413, {"error": "Converted results exceed the 64 MB download limit"}
    headers["Content-Disposition"] = 'attachment; filename="webp-conversions.zip"'
    return 200, archive_bytes, "application/zip", headers


def nsfw_marked(name):
    return STORE.is_nsfw(name)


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


def download_gallery_image(name, nsfw_unlocked=False):
    """Read an image and atomically record one authorized download request."""
    with METADATA_LOCK:
        image_path = _safe_image_path(name)
        if image_path is None:
            return 404, {"error": "Image not found"}, None
        try:
            meta, _ = STORE.get_image(name)
            if meta is None:
                return 404, {"error": "Image not found"}, None
            if meta.get("nsfw") is True and not nsfw_unlocked:
                return 403, {"error": "Unlock NSFW images to download this image"}, None
            image = image_path.read_bytes()
            meta, count = STORE.increment_download(name)
            if meta is None:
                return 404, {"error": "Image not found"}, None
        except (OSError, ValueError, RuntimeError) as exc:
            return 500, {"error": "Could not download image: %s" % exc}, None
    return 200, image, count


def update_gallery_metadata(data, nsfw_unlocked=False):
    """POST /api/gallery/update: {name, favorite?, tags?, collection?} -> {ok, item}."""
    name = data.get("name")
    image_path = _safe_image_path(name)
    if image_path is None:
        return 404, {"error": "Image not found"}
    STORE.reconcile_files()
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
    with METADATA_LOCK:
        try:
            meta = STORE.update_image(name, updates)
            if meta is None:
                return 404, {"error": "Image not found"}
        except Exception as exc:
            return 500, {"error": "Could not save image metadata: %s" % exc}
    return 200, {"ok": True, "item": {"name": name, "meta": meta}}


def delete_image(name):
    p = _safe_image_path(name)
    if p is None:
        return False
    p.unlink()
    STORE.delete_image_record(name)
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
    STORE.reconcile_files()
    for name in dict.fromkeys(names):
        path = _safe_image_path(name)
        if path is None:
            missing.append(name if isinstance(name, str) else "")
            continue
        if not include_favorites:
            meta, _ = STORE.get_image(name)
            if meta and meta.get("favorite") is True:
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


def source_thumbnail_path(asset_id):
    asset = STORE.source_asset(asset_id)
    if not asset:
        return None
    source, _content_type, _original_name = asset
    target = OUT_DIR / ".thumbnails" / "sources" / (asset_id + ".jpg")
    with THUMBNAIL_LOCK:
        try:
            if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
                return target
            sips = shutil.which("sips")
            if not sips:
                return source
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.stem + ".tmp.jpg")
            result = subprocess.run(
                [sips, "-s", "format", "jpeg", "-s", "formatOptions", "78",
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


API_DOCS_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local Image Studio — API documentation</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--text:#1c1c1a;--muted:#6b6b66;--line:#dcdcd6;--accent:#3b5bdb;--code:#efefea}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1d1d1b;--text:#ecece8;--muted:#9a9a93;--line:#34342f;--accent:#748ffc;--code:#101010}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:880px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 6px}
h2{font-size:17px;margin:30px 0 8px}
p{color:var(--muted)}
a{color:var(--accent)}
code{background:var(--code);border-radius:5px;padding:1px 6px;font-size:.85em}
pre{background:var(--code);border-radius:10px;padding:14px;overflow:auto;font-size:12.5px}
.ep{display:grid;grid-template-columns:86px 1fr;gap:10px;align-items:baseline;padding:9px 12px;border:1px solid var(--line);border-radius:10px;background:var(--panel);margin:6px 0}
.m{font-weight:700;font-size:11px;text-align:center;border-radius:6px;padding:3px 0}
.m.get{background:#2b8a3e22;color:#2b8a3e}.m.post{background:#3b5bdb22;color:var(--accent)}
.ep .s{color:var(--muted);font-size:13px;display:block}
.ep code{background:none;padding:0}
@media(max-width:560px){.ep{grid-template-columns:64px 1fr}}
</style></head><body><main>
<h1>Local Image Studio — API</h1>
<p>OpenAPI <span id="ver">…</span> · Local and unauthenticated for now; authentication arrives later. The machine-readable spec is at <a href="/api/openapi.json"><code>/api/openapi.json</code></a> and this page is rendered from it, so it stays current. <a href="/">← Back to the studio</a></p>
<div id="ops">Loading…</div>
<h2>Quick start (curl)</h2>
<pre># submit a generation (starts now or joins the queue)
curl -s -X POST http://127.0.0.1:7860/api/generate -H 'Content-Type: application/json' \
  -d '{"model":"flux3","prompt":"a lighthouse at dawn","w":768,"h":768}'

# poll or look up one job
curl -s 'http://127.0.0.1:7860/api/status?summary=1'
curl -s http://127.0.0.1:7860/api/jobs/&lt;run_id&gt;

# queue controls
curl -s -X POST http://127.0.0.1:7860/api/queue/retry -H 'Content-Type: application/json' -d '{"run_id":"&lt;run_id&gt;","lite":true}'
curl -s -X POST http://127.0.0.1:7860/api/queue/cancel -H 'Content-Type: application/json' -d '{"run_id":"&lt;run_id&gt;"}'</pre>
<script>
fetch('/api/openapi.json').then(r=>r.json()).then(spec=>{
  document.getElementById('ver').textContent = 'v' + spec.info.version;
  const host = document.getElementById('ops');
  host.replaceChildren();
  const groups = {};
  for (const [path, ops] of Object.entries(spec.paths)) {
    for (const [method, op] of Object.entries(ops)) {
      const row = document.createElement('div'); row.className = 'ep';
      const badge = document.createElement('span'); badge.className = 'm ' + method; badge.textContent = method.toUpperCase();
      const right = document.createElement('span');
      const sc = document.createElement('code'); sc.textContent = path; right.appendChild(sc);
      if (op.summary) { const s = document.createElement('span'); s.className = 's'; s.textContent = op.summary; right.appendChild(s); }
      row.append(badge, right); host.appendChild(row);
    }
  }
}).catch(()=>{ document.getElementById('ops').textContent = 'Could not load the API specification.'; });
</script>
</main></body></html>
"""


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
        if path == "/api/settings/notifications":
            return self._send(
                200, notification_settings_payload(current_user_id(self))
            )
        if path == "/api/model-help":
            query = urlparse(self.path).query
            mid = unquote(query.removeprefix("model="))
            code, body = model_cli_help(mid)
            return self._send(code, body)
        if path == "/api/models":
            out = []
            groups = storage_groups()
            by_id = {group["id"]: group for group in groups}
            usage_by_model = STORE.model_usage_statistics()
            hidden_model_ids = set(STORE.hidden_model_ids(current_user_id(self)))
            for m in MODELS:
                info = model_info(m)
                components = MODEL_COMPONENTS.get(m["id"], {})
                storage_id = ("hf:mflux-community/flux-3-image-klein-mflux-q4"
                              if m["id"] in ("mflux-flux3", "mflux-flux3-edit")
                              else "hf:ar9av/FLUX.2-klein-4B-mflux-4bit"
                              if m["kind"] in ("mflux", "mflux-edit")
                              else "moss-nsfw" if m["id"] in ("moss-image-nsfw", "moss-image-nsfw-edit")
                              else "flux1" if m["id"] == "flux1-abliterated"
                              else "klein" if m["id"] in ("flux3", "flux3-edit") else "qwen-uc" if m["id"] == "qwen" else None)
                storage = by_id.get(storage_id, {})
                display_name = re.sub(
                    r"\s+\((?:scripts/[^)]*|mflux-generate[^)]*)\)", "", m["label"]
                ).strip()
                statistics = usage_by_model.get(m["id"], {
                    "total_uses": 0, "successful_uses": 0, "average_seconds": None,
                })
                edit_focused = bool(m.get("requires_images")) or m["kind"] == "mflux-edit"
                executor = (
                    "%s%s" % (
                        ", ".join(m.get("script", [])),
                        " · " + ", ".join("%s=%s" % item for item in m.get("env", {}).items())
                        if m.get("env") else "",
                    )
                    if m["kind"] == "script" else m.get("cmd", "Unknown command")
                )
                out.append({"id": m["id"], "label": m["label"],
                            "family": m.get("family", "Other"),
                            "display_name": display_name,
                            "full_name": components.get("full_name", display_name),
                            "runner": ", ".join(m.get("script", [])) if m["kind"] == "script" else m.get("cmd", "Unknown command"),
                            "executor": executor,
                            "model_censorship": components.get("model_censorship", "unknown"),
                            "text_encoder": components.get("text_encoder", "Unknown"),
                            "text_encoder_censorship": components.get("text_encoder_censorship", "unknown"),
                            "vision_encoder": components.get("vision_encoder"),
                            "vision_encoder_censorship": components.get("vision_encoder_censorship", "unknown"),
                            "mflux_args": m.get("mflux_args", []),
                            "workflow": "edit-focused" if edit_focused else "generation",
                            "defaults": m["defaults"],
                            "offload": bool(m.get("offload")),
                            "offload_default": bool(m.get("offload_default", False)),
                            "description": m.get("description", ""),
                            "links": m.get("links", []),
                            "neg": bool(m.get("neg")), "cfg": bool(m.get("cfg")),
                             "image": bool(m.get("image")) or m["kind"] == "mflux-edit",
                              "image_mode": m.get("image_mode"),
                              "image_strength": bool(m.get("image_strength")),
                              "image_strength_default": m.get("image_strength_default"),
                             "requires_images": bool(m.get("requires_images")) or m["kind"] == "mflux-edit",
                             "max_images": min(20, int(m.get("max_images", 20))),
                             "available": info["available"], "hint": info["hint"],
                             "visible": m["id"] not in hidden_model_ids,
                             "storage_bytes": storage.get("bytes", 0),
                              "storage_status": (
                                  "partial" if m["id"] == "moss-image-nsfw-edit"
                                  and storage.get("optional_missing_files")
                                  else storage.get("status", "missing")
                              ),
                             "total_uses": statistics["total_uses"],
                             "successful_uses": statistics["successful_uses"],
                             "average_seconds": statistics["average_seconds"]})
            return self._send(200, out)
        if path == "/api/storage":
            return self._send(200, storage_payload())
        if path == "/api/system":
            return self._send(200, system_info())
        if path == "/api/tools/webp/status":
            return self._send(200, webp_converter_status())
        if path.startswith("/api/generation-references/"):
            parts = path.strip("/").split("/")
            if len(parts) != 4:
                return self._send(404, {"error": "Reference image not found"})
            run_id, raw_index = parts[2], parts[3]
            if not re.fullmatch(r"[0-9a-f-]{36}", run_id) or not raw_index.isdigit():
                return self._send(404, {"error": "Reference image not found"})
            image = generation_reference_image(run_id, int(raw_index), current_user_id(self))
            if image is None:
                return self._send(404, {"error": "Reference image not found"})
            content, content_type = image
            return self._send(200, content, content_type, {
                "Cache-Control": "private, no-store",
            })
        if path == "/api/openapi.json":
            return self._send(200, OPENAPI_SPEC)
        if path == "/api/docs":
            return self._send(200, API_DOCS_PAGE, "text/html; charset=utf-8")
        if path.startswith("/api/jobs/"):
            run_id = unquote(path[len("/api/jobs/"):])
            if not re.fullmatch(r"[0-9a-f-]{36}", run_id):
                return self._send(400, {"error": "Invalid run_id"})
            code, body = job_status_payload(run_id, current_user_id(self))
            return self._send(code, body)
        if path == "/api/status":
            summary = "summary=1" in urlparse(self.path).query.split("&")
            return self._send(200, status_payload(summary=summary))
        if path == "/api/failed-generations":
            limit = 100
            for part in urlparse(self.path).query.split("&"):
                if part.startswith("limit="):
                    try:
                        limit = max(1, min(100, int(part.split("=", 1)[1])))
                    except ValueError:
                        limit = 100
            items = STORE.failed_generations(current_user_id(self), limit)
            for item in items:
                model = get_model(item["model"]) or {}
                item["model_label"] = (
                    (item.get("snapshot") or {}).get("model_label")
                    or model.get("label") or item["model"]
                )
            return self._send(200, items)
        if path == "/api/prompt-vault":
            code, body = get_prompt_vault()
            return self._send(code, body)
        if path == "/api/assets":
            code, body = list_source_assets(current_user_id(self))
            return self._send(code, body)
        if path == "/api/nsfw/status":
            return self._send(200, {"configured": bool(os.environ.get("NSFW_PASSWORD")),
                                    "unlocked": nsfw_session_valid(self)})
        if path == "/api/gallery":
            items = gallery(current_user_id(self))
            if not nsfw_session_valid(self):
                for item in items:
                    meta = item.get("meta", {})
                    if meta.get("nsfw") is True:
                        meta["prompt"] = "NSFW image"
                        meta.pop("neg", None)
                        meta.pop("source_images", None)
                        meta.pop("source_image_names", None)
                        meta.pop("source_assets", None)
                        meta.pop("source_references", None)
            return self._send(200, items)
        if path.startswith("/source-assets/") or path.startswith("/source-thumbnails/"):
            thumbnail = path.startswith("/source-thumbnails/")
            prefix = "/source-thumbnails/" if thumbnail else "/source-assets/"
            asset_id = unquote(path[len(prefix):])
            asset = STORE.source_asset(asset_id, current_user_id(self))
            if not asset:
                return self._send(404, {"error": "Source image not found"})
            try:
                if thumbnail:
                    source_path = source_thumbnail_path(asset_id)
                    if source_path is None:
                        return self._send(404, {"error": "Source image not found"})
                    content_type = "image/jpeg" if source_path.suffix.lower() == ".jpg" else asset[1]
                else:
                    source_path, content_type, _original_name = asset
                return self._send(200, source_path.read_bytes(), content_type,
                                  {"Cache-Control": "private, no-store"})
            except OSError:
                return self._send(404, {"error": "Source image not found"})
        if path.startswith("/downloads/"):
            name = unquote(path[len("/downloads/"):])
            code, body, count = download_gallery_image(name, nsfw_session_valid(self))
            if code != 200:
                return self._send(code, body)
            return self._send(200, body, "image/png", {
                "Cache-Control": "private, no-store", "Content-Disposition": "attachment",
                "X-Download-Count": str(count),
            })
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
        if path == "/api/tools/webp/convert":
            try:
                content_length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._send(400, {"error": "Invalid Content-Length"})
            if content_length < 0:
                return self._send(400, {"error": "Invalid Content-Length"})
            if content_length > WEBP_MAX_BODY_BYTES:
                return self._send(413, {"error": "Request is larger than 29 MB"})
        data = self._json_body()
        if not isinstance(data, dict):
            return self._send(400, {"error": "JSON body must be an object"})
        if path == "/api/tools/webp/convert":
            result = convert_webp_request(
                data,
                current_user_id(self),
                nsfw_unlocked=nsfw_session_valid(self),
            )
            if len(result) == 4:
                code, body, content_type, extra = result
                return self._send(code, body, content_type, extra)
            code, body = result
            return self._send(code, body)
        if path == "/api/generate":
            code, body = start_job(data, current_user_id(self))
            return self._send(code, body)
        if path == "/api/estimate":
            model = get_model(data.get("model"))
            if not model:
                return self._send(400, {"error": "Unknown model"})
            try:
                reference_count = clamp_int(data.get("reference_count"), 0, 20, 0)
                reference_bytes = clamp_int(
                    data.get("reference_bytes"), 0, 20 * 1024 * 1024, 0
                )
                config = generation_estimate_config(
                    model, data, reference_count, reference_bytes
                )
            except (TypeError, ValueError) as exc:
                return self._send(400, {"error": "Invalid generation configuration: %s" % exc})
            return self._send(
                200, STORE.estimate_generation(config, current_user_id(self))
            )
        if path == "/api/settings/notifications":
            code, body = save_user_notification_settings(current_user_id(self), data)
            return self._send(code, body)
        if path == "/api/settings/models/visibility":
            model_id = data.get("model_id")
            if model_id not in {model["id"] for model in MODELS}:
                return self._send(400, {"error": "Unknown model"})
            if not isinstance(data.get("visible"), bool):
                return self._send(400, {"error": "visible must be true or false"})
            try:
                hidden = STORE.set_model_visible(
                    current_user_id(self), model_id, data["visible"]
                )
            except Exception:
                return self._send(500, {"error": "Could not save model visibility"})
            return self._send(200, {
                "ok": True, "model_id": model_id, "visible": data["visible"],
                "hidden_model_ids": hidden,
            })
        if path == "/api/settings/notifications/test":
            channel = data.get("channel")
            if channel not in ("telegram", "email"):
                return self._send(400, {"error": "Unknown notification channel"})
            ok, error = send_test_notification(current_user_id(self), channel)
            return self._send(200 if ok else 400, {"ok": ok, "error": error})
        if path == "/api/assets":
            code, body = upload_source_asset(data)
            return self._send(code, body)
        if path == "/api/assets/delete":
            code, body = delete_source_asset(data)
            return self._send(code, body)
        if path == "/api/prompt-vault/save":
            code, body = save_prompt_idea(data)
            return self._send(code, body)
        if path == "/api/prompt-vault/delete":
            code, body = delete_prompt_idea(data)
            return self._send(code, body)
        if path == "/api/queue/cancel":
            code, body = cancel_queue_item(data.get("run_id"), current_user_id(self))
            return self._send(code, body)
        if path == "/api/queue/reorder":
            code, body = reorder_queue(data.get("run_ids"), current_user_id(self))
            return self._send(code, body)
        if path == "/api/queue/retry":
            code, body = retry_queue_item(
                data.get("run_id"), current_user_id(self),
                lite=data.get("lite") is True,
            )
            return self._send(code, body)
        if path == "/api/queue/dismiss":
            code, body = dismiss_queue_item(data.get("run_id"), current_user_id(self))
            return self._send(code, body)
        if path == "/api/cancel":
            return self._send(200, cancel_job())
        if path == "/api/nsfw/reveal":
            name = data.get("name")
            password = data.get("password", "")
            image_path = _safe_image_path(name)
            if image_path is None or not nsfw_marked(name):
                return self._send(404, {"error": "NSFW image not found"})
            configured = os.environ.get("NSFW_PASSWORD", "")
            if configured and (not isinstance(password, str) or
                               not hmac.compare_digest(password.encode(), configured.encode())):
                return self._send(403, {"error": "Incorrect password"})
            try:
                content = image_path.read_bytes()
            except OSError:
                return self._send(404, {"error": "NSFW image not found"})
            return self._send(200, content, "image/png",
                              {"Cache-Control": "private, no-store"})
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
        if path == "/api/media/favorite":
            media_type, media_id, favorite = (
                data.get("type"), data.get("id"), data.get("favorite")
            )
            if not isinstance(favorite, bool):
                return self._send(400, {"error": "favorite must be a boolean"})
            result = STORE.set_media_favorite(
                media_type, media_id, current_user_id(self), favorite
            )
            if result is None:
                return self._send(404, {"error": "Media not found"})
            return self._send(200, {
                "ok": True, "favorite": result[0], "favorite_count": result[1]
            })
        if path == "/api/gallery/featured":
            name, featured = data.get("name"), data.get("featured")
            if not isinstance(name, str) or not isinstance(featured, bool):
                return self._send(400, {"error": "name and featured are required"})
            result = STORE.set_image_featured(name, current_user_id(self), featured)
            if result is None:
                return self._send(404, {"error": "Image not found"})
            return self._send(200, {"ok": True, "featured": result[0], "like_count": result[1]})
        if path == "/api/gallery/delete-many":
            code, body = delete_gallery_images(data)
            return self._send(code, body)
        if path == "/api/models/delete":
            code, body = delete_model_group(data.get("group", ""))
            return self._send(code, body)
        self._send(404, {"error": "not found"})


OPENAPI_SPEC = {
    "openapi": "3.1.0",
    "info": {
        "title": "Local Image Studio API",
        "version": "1.0.0",
            "description": (
                "Local, unauthenticated API for the image generation studio. "
                "Every action the generation form can do is available here, "
                "including the persistent generation queue: submit jobs, poll "
                "status, cancel, reorder, retry (optionally with lower memory "
                "load), dismiss retained failures, browse the gallery and "
                "manage assets, prompt ideas, model visibility, notifications, "
                "NSFW reveal and optional in-memory WebP conversion. The spec "
                "is served from the studio itself and updates whenever endpoints change."
        ),
    },
    "servers": [{"url": "/", "description": "This studio"}],
    "paths": {
        "/": {"get": {"summary": "Studio web UI", "operationId": "getUi",
                      "responses": {"200": {"description": "HTML page"}}}},
        "/api/docs": {"get": {"summary": "API documentation page (this spec, rendered)",
                              "operationId": "getDocs",
                              "responses": {"200": {"description": "HTML page"}}}},
        "/api/openapi.json": {"get": {"summary": "This OpenAPI specification",
                                      "operationId": "getOpenApi",
                                      "responses": {"200": {"description": "OpenAPI JSON"}}}},
        "/api/status": {"get": {
            "summary": "Full studio status: active job, log, progress and queue",
            "operationId": "getStatus",
            "parameters": [{"name": "summary", "in": "query", "schema": {"type": "string", "enum": ["1"]},
                            "description": "When 1, returns a lightweight summary (state, progress, queue_count, last_result) for cheap polling."}],
            "responses": {"200": {"description": "Status payload"}}}},
        "/api/jobs/{run_id}": {"get": {
            "summary": "Status of one generation by run_id (active, queued, retained or finished)",
            "operationId": "getJob",
            "parameters": [{"name": "run_id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "responses": {"200": {"description": "Job status"},
                          "404": {"description": "Generation not found"}}}},
        "/api/models": {"get": {"summary": "Model catalog with availability and form visibility",
                                "operationId": "listModels",
                                "responses": {"200": {"description": "Array of models"}}}},
        "/api/model-help": {"get": {
            "summary": "CLI help text for a model",
            "operationId": "getModelHelp",
            "parameters": [{"name": "model", "in": "query", "required": True, "schema": {"type": "string"}}],
            "responses": {"200": {"description": "Help payload"}}}},
        "/api/generate": {"post": {
            "summary": "Submit a generation (starts immediately or joins the persistent queue)",
            "operationId": "generate",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/GenerateRequest"}}}},
            "responses": {"200": {"description": "Started or queued job with run_id and position"},
                          "400": {"description": "Invalid request"},
                          "409": {"description": "Queue full"}}}},
        "/api/estimate": {"post": {
            "summary": "Estimate duration/configuration for a generation",
            "operationId": "estimateGeneration",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "properties": {"model": {"type": "string"}}}}}},
            "responses": {"200": {"description": "Estimate payload"}}}},
        "/api/cancel": {"post": {"summary": "Cancel the active generation (queue continues)",
                                 "operationId": "cancelActive",
                                 "responses": {"200": {"description": "Result"}}}},
        "/api/queue/cancel": {"post": {
            "summary": "Cancel a queued generation (removed from the list; notification still sent)",
            "operationId": "cancelQueued",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/RunIdRequest"}}}},
            "responses": {"200": {"description": "Cancelled"},
                          "404": {"description": "Not found"}}}},
        "/api/queue/reorder": {"post": {
            "summary": "Reorder waiting generations",
            "operationId": "reorderQueue",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["run_ids"], "properties": {"run_ids": {"type": "array", "items": {"type": "string"}}}}}}},
            "responses": {"200": {"description": "New queue order"},
                          "400": {"description": "IDs do not match the current queue"}}}},
        "/api/queue/retry": {"post": {
            "summary": "Retry a retained failed/cancelled generation; with lite=true, with lower memory load (<=512px longest side, offload on when supported)",
            "operationId": "retryGeneration",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["run_id"], "properties": {"run_id": {"type": "string"}, "lite": {"type": "boolean"}}}}}},
            "responses": {"200": {"description": "Retried / enqueued"},
                          "404": {"description": "Not found or no saved details"}}}},
        "/api/queue/dismiss": {"post": {
            "summary": "Remove a retained failed/cancelled generation from the list (deletes its saved payload and reference files)",
            "operationId": "dismissGeneration",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/RunIdRequest"}}}},
            "responses": {"200": {"description": "Dismissed"},
                          "404": {"description": "Not found"},
                          "409": {"description": "Only failed/cancelled items can be dismissed"}}}},
        "/api/failed-generations": {"get": {
            "summary": "Latest failed generations (up to 100) for reloading into the form",
            "operationId": "listFailed",
            "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer", "minimum": 1, "maximum": 100}}],
            "responses": {"200": {"description": "Failed generations (newest first)"}}}},
        "/api/gallery": {"get": {"summary": "Gallery images with metadata (NSFW-redacted while locked)",
                                 "operationId": "listGallery",
                                 "responses": {"200": {"description": "Gallery items"}}}},
        "/api/gallery/update": {"post": {"summary": "Update gallery metadata (prompt, favorite, collection, tags, NSFW)",
                                        "operationId": "updateGalleryItem",
                                        "responses": {"200": {"description": "Result"}}}},
        "/api/gallery/delete-many": {"post": {"summary": "Delete gallery images in bulk (favorites protected unless include_favorites)",
                                              "operationId": "deleteMany",
                                              "responses": {"200": {"description": "Result"}}}},
        "/api/delete": {"post": {"summary": "Delete one gallery image",
                                 "operationId": "deleteImage",
                                 "responses": {"200": {"description": "Result"}}}},
        "/api/media/favorite": {"post": {"summary": "Favorite/unfavorite media",
                                         "operationId": "setFavorite",
                                         "responses": {"200": {"description": "Result"}}}},
        "/api/gallery/featured": {"post": {"summary": "Feature/unfeature an image",
                                           "operationId": "setFeatured",
                                           "responses": {"200": {"description": "Result"}}}},
        "/api/assets": {
            "get": {"summary": "List uploaded reference assets", "operationId": "listAssets",
                    "responses": {"200": {"description": "Assets"}}},
            "post": {"summary": "Upload a reference asset", "operationId": "uploadAsset",
                      "responses": {"200": {"description": "Asset"},
                                    "201": {"description": "Created"}}}},
        "/api/tools/webp/status": {"get": {
            "summary": "Check whether Studio's built-in WebP converter is available",
            "operationId": "getWebpConverterStatus",
            "responses": {"200": {"description": "Converter capability and setup hint"}}}},
        "/api/tools/webp/convert": {"post": {
            "summary": "Convert uploaded images, saved Assets, or gallery images to WebP in memory",
            "operationId": "convertWebpImages",
            "requestBody": {"required": True, "content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/WebpConvertRequest"},
            }}},
            "responses": {
                "200": {"description": "A WebP file, a ZIP with a conversion report, or a JSON report if nothing was converted",
                        "content": {"image/webp": {}, "application/zip": {}, "application/json": {}}},
                "400": {"description": "Invalid options or image request"},
                "403": {"description": "A selected NSFW gallery image is locked"},
                "404": {"description": "A selected gallery image or Asset is not found"},
                "413": {"description": "Input or output exceeds the configured limit"},
                "503": {"description": "Optional converter dependency is unavailable"},
            }}},
        "/api/assets/delete": {"post": {"summary": "Delete an asset (keeps a tombstone)",
                                        "operationId": "deleteAsset",
                                        "responses": {"200": {"description": "Result"}}}},
        "/api/prompt-vault": {"get": {"summary": "Saved prompt ideas (shared across clients)",
                                      "operationId": "listPromptIdeas",
                                      "responses": {"200": {"description": "Prompt ideas"}}}},
        "/api/prompt-vault/save": {"post": {"summary": "Save a prompt idea",
                                            "operationId": "savePromptIdea",
                                            "responses": {"200": {"description": "Result"}}}},
        "/api/prompt-vault/delete": {"post": {"summary": "Delete a prompt idea",
                                              "operationId": "deletePromptIdea",
                                              "responses": {"200": {"description": "Result"}}}},
        "/api/settings/models/visibility": {"post": {
            "summary": "Show/hide a model in the generation form",
            "operationId": "setModelVisibility",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["model_id", "visible"], "properties": {"model_id": {"type": "string"}, "visible": {"type": "boolean"}}}}}},
            "responses": {"200": {"description": "Visibility saved"},
                          "400": {"description": "Unknown model or invalid flag"}}}},
        "/api/settings/notifications": {
            "get": {"summary": "Notification settings (secrets never returned)",
                    "operationId": "getNotificationSettings",
                    "responses": {"200": {"description": "Settings"}}},
            "post": {"summary": "Save notification settings (Telegram/SMTP)",
                     "operationId": "saveNotificationSettings",
                     "responses": {"200": {"description": "Saved settings"},
                                   "400": {"description": "Invalid configuration"}}}},
        "/api/settings/notifications/test": {"post": {
            "summary": "Send a test notification on a channel",
            "operationId": "testNotification",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["channel"], "properties": {"channel": {"type": "string", "enum": ["telegram", "email"]}}}}}},
            "responses": {"200": {"description": "Sent"},
                          "400": {"description": "Channel not configured/enabled"}}}},
        "/api/storage": {"get": {"summary": "Model storage and disk usage",
                                 "operationId": "getStorage",
                                 "responses": {"200": {"description": "Storage payload"}}}},
        "/api/models/delete": {"post": {"summary": "Delete a model storage group (downloaded again on next use)",
                                        "operationId": "deleteModelGroup",
                                        "responses": {"200": {"description": "Result"}}}},
        "/api/system": {"get": {"summary": "System information", "operationId": "getSystem",
                                "responses": {"200": {"description": "System info"}}}},
        "/api/nsfw/status": {"get": {"summary": "NSFW password configured / session unlocked",
                                     "operationId": "getNsfwStatus",
                                     "responses": {"200": {"description": "NSFW status"}}}},
        "/api/nsfw/reveal": {"post": {"summary": "Temporarily reveal one NSFW image (password-gated when configured)",
                                      "operationId": "revealNsfw",
                                      "responses": {"200": {"description": "Image bytes"},
                                                    "401": {"description": "Password required/invalid"}}}},
        "/api/nsfw/unlock": {"post": {"summary": "Unlock NSFW gallery for this session",
                                      "operationId": "unlockNsfw",
                                      "responses": {"200": {"description": "Result"}}}},
        "/api/nsfw/lock": {"post": {"summary": "Lock NSFW gallery for this session",
                                    "operationId": "lockNsfw",
                                    "responses": {"200": {"description": "Result"}}}},
        "/api/reset": {"post": {"summary": "Reset job state (not while running)",
                                "operationId": "resetJob",
                                "responses": {"200": {"description": "Result"},
                                              "409": {"description": "A generation is running"}}}},
        "/outputs/{name}": {"get": {"summary": "Generated image file", "operationId": "getOutput",
                                    "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
                                    "responses": {"200": {"description": "Image bytes"}}}},
        "/source-assets/{id}": {"get": {"summary": "Uploaded asset file", "operationId": "getAssetFile",
                                        "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                                        "responses": {"200": {"description": "File bytes"}}}},
        "/thumbnails/{name}": {"get": {"summary": "Cached gallery thumbnail", "operationId": "getThumbnail",
                                       "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
                                       "responses": {"200": {"description": "Image bytes"}}}},
        "/downloads/{name}": {"get": {"summary": "Download an image (records an authorized download)",
                                      "operationId": "downloadImage",
                                      "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
                                      "responses": {"200": {"description": "Image bytes"}}}},
    },
    "components": {"schemas": {
        "RunIdRequest": {
            "type": "object", "required": ["run_id"],
            "properties": {"run_id": {"type": "string", "format": "uuid"}},
        },
        "WebpConvertRequest": {
            "type": "object",
            "properties": {
                "files": {
                    "type": "array", "maxItems": WEBP_MAX_INPUTS,
                    "items": {"type": "object", "required": ["name", "data"],
                              "properties": {"name": {"type": "string"},
                                             "data": {"type": "string",
                                                      "description": "PNG/JPEG data URL with base64-encoded bytes"}}},
                },
                "gallery_names": {
                    "type": "array", "maxItems": WEBP_MAX_INPUTS,
                    "items": {"type": "string"},
                    "description": "Plain filenames of images in the current user's Studio gallery",
                },
                "asset_ids": {
                    "type": "array", "maxItems": WEBP_MAX_INPUTS,
                    "items": {"type": "string", "pattern": "^[a-f0-9]{32}$"},
                    "description": "IDs of saved PNG/JPEG Assets in the current user's Asset library",
                },
                "quality": {"type": "integer", "minimum": 0, "maximum": 100, "default": 90},
                "mode": {"type": "string", "enum": ["auto", "lossless", "lossy"], "default": "auto"},
                "force": {"type": "boolean", "default": False},
            },
            "description": (
                "At least one uploaded file, gallery name, or Asset id is required. "
                "PNG/JPEG files may come from device uploads, saved Assets, or generated gallery images. "
                "At most 20 images may be selected across all three source arrays. "
                "The combined source limit is 20 MB and the request limit is 29 MB. "
                "Successful single-image requests return image/webp; batches return ZIP."
            ),
        },
        "GenerateRequest": {
            "type": "object", "required": ["model", "prompt"],
            "properties": {
                "model": {"type": "string", "description": "Model id from GET /api/models"},
                "prompt": {"type": "string"},
                "neg": {"type": "string", "description": "Negative prompt (models that support it)"},
                "w": {"type": "integer", "minimum": 256, "maximum": 2048},
                "h": {"type": "integer", "minimum": 256, "maximum": 2048},
                "steps": {"type": "integer"},
                "seed": {"type": "integer", "description": "Omit or negative/blank for random"},
                "cfg": {"type": "number"},
                "image_strength": {"type": "number", "minimum": 0, "maximum": 1},
                "offload": {"type": "boolean"},
                "extra": {"type": "string", "description": "Extra runner arguments"},
                "collection": {"type": "string"},
                "hf_token": {"type": "string"},
                "images": {"type": "array", "items": {"type": "string"},
                           "description": "Reference images as data URLs (data:image/png;base64,...)"},
                "source_images": {"type": "array", "items": {"type": "string"}},
                "source_image_names": {"type": "array", "items": {"type": "string"}},
                "source_asset_ids": {"type": "array", "items": {"type": "string"}},
            },
        },
    }},
}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local Image Studio</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--text:#1c1c1a;--muted:#6b6b66;--line:#dcdcd6;--accent:#3b5bdb;--accent-text:#fff;--bad:#c92a2a;--good:#2b8a3e;--code:#efefea}
:root[data-theme="dark"]{--bg:#141413;--panel:#1d1d1b;--text:#ecece8;--muted:#9a9a93;--line:#34342f;--accent:#748ffc;--accent-text:#10101a;--bad:#ff8787;--good:#69db7c;--code:#101010}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141413;--panel:#1d1d1b;--text:#ecece8;--muted:#9a9a93;--line:#34342f;--accent:#748ffc;--accent-text:#10101a;--bad:#ff8787;--good:#69db7c;--code:#101010}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
 header{display:flex;align-items:baseline;gap:14px;padding:16px 24px;border-bottom:1px solid var(--line)}
    #generation-modal{width:min(1120px,calc(100vw - 36px));max-width:none;max-height:92vh;height:min(92vh,920px);padding:0;overflow:hidden;border:1px solid var(--line);border-radius:22px;background:var(--bg);color:var(--text)}
   #generation-modal:not(.is-generating):not(.is-complete):not(.has-run-details){width:min(520px,calc(100vw - 36px));height:fit-content;max-height:92vh}
   #generation-modal:not(.is-generating):not(.is-complete):not(.has-run-details) .generation-dialog-shell{height:auto;max-height:92vh}
   #generation-modal:not(.is-generating):not(.is-complete):not(.has-run-details) #generation-main{grid-template-columns:minmax(0,1fr)}
   #generation-modal:not(.is-generating):not(.is-complete):not(.has-run-details) #generation-result{display:none}
    #generation-modal.is-generating{height:fit-content;min-height:0;max-height:90vh}
    #generation-modal.is-generating .generation-dialog-shell{height:auto;overflow:visible}
    #generation-modal.is-generating #generation-main{display:none}
    #generation-modal.is-generating #generation-running{display:flex}
    #generation-modal.is-generating.show-details{height:min(92vh,920px);max-height:92vh}
    #generation-modal.is-generating.show-details .generation-dialog-shell{height:100%;overflow:auto}
     #generation-modal.is-generating.show-details #generation-main{display:block;grid-template-columns:minmax(0,1fr);padding:12px 20px 24px}
    #generation-modal.is-generating.show-details #generation-panel{display:none}
    #generation-modal.is-generating.show-details #generation-result{display:block}
    #generation-modal.is-generating.show-details #result-preview{display:none!important}
    #generation-modal.is-generating.show-details #track,
    #generation-modal.is-generating.show-details #ptext{display:none!important}
    #generation-modal.is-generating.show-details #generation-running{position:sticky;top:72px;z-index:2;border-bottom:1px solid var(--line);background:var(--bg)}
     #generation-modal.is-generating.show-form{height:min(92vh,920px);max-height:92vh}
     #generation-modal.is-generating.show-form .generation-dialog-shell{height:100%;overflow:auto}
     #generation-modal.is-generating.show-form #generation-main{display:grid;grid-template-columns:minmax(0,640px);justify-content:center;padding:12px 20px 24px}
     #generation-modal.is-generating.show-form #generation-result{display:none!important}
     #generation-modal.is-generating.show-form #generation-running{position:sticky;top:72px;z-index:2;border-bottom:1px solid var(--line);background:var(--bg)}
     #generation-modal.is-generating.show-form #stop{display:none}
    #generation-modal.is-complete #generation-main{display:block;padding:18px 20px 24px}
    #generation-modal.is-complete #generation-panel{display:none}
    #generation-modal.is-complete #generation-result{display:flex;flex-direction:column;gap:14px}
    #generation-modal.is-complete #generation-success{display:flex}
    #generation-modal.is-complete #generation-result #track,
    #generation-modal.is-complete #generation-result #ptext{display:none!important}
    #generation-modal.is-complete #result-preview{display:flex!important;order:1;justify-content:center;align-items:center;min-height:180px;margin:0}
    #generation-modal.is-complete #preview{display:block;width:100%;max-width:100%;max-height:62vh;object-fit:contain}
    #generation-modal.is-complete #generation-result .result-status{order:2}
    #generation-success{display:none;align-items:center;justify-content:space-between;gap:12px;padding:12px 14px;border:1px solid color-mix(in srgb,var(--good) 40%,var(--line));border-radius:12px;background:color-mix(in srgb,var(--good) 10%,var(--panel))}
    #generation-success strong{color:var(--good);font-size:15px}
    #generation-success button{flex:none}
     #generation-running{display:none;flex-direction:column;align-items:stretch;gap:12px;padding:16px 22px}
    #generation-running-copy{flex:1;min-width:0}
    #generation-running-meta{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
    #generation-running-elapsed{display:inline-flex;align-items:center;gap:6px;min-height:27px;padding:3px 10px;border:1px solid color-mix(in srgb,var(--accent) 35%,var(--line));border-radius:999px;background:color-mix(in srgb,var(--accent) 16%,var(--panel));color:var(--accent);font-size:12px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap}
    #generation-running-elapsed::before{width:7px;height:7px;border-radius:50%;background:var(--accent);content:"";box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 18%,transparent)}
    #generation-running-label{display:block;font-weight:650}
   #generation-running-detail{display:block;margin-top:3px;color:var(--muted);font-size:12px}
   #generation-running-track{height:7px;margin-top:12px;overflow:hidden;border-radius:99px;background:var(--line)}
   #generation-running-fill{height:100%;width:5%;border-radius:inherit;background:var(--accent);transition:width .3s ease}
    #generation-running-track.is-indeterminate #generation-running-fill{width:35%;animation:mini-app-progress 1.2s ease-in-out infinite alternate}
     #generation-running-actions{display:flex;flex:none;align-items:center;justify-content:space-between;gap:12px;width:100%}
     #generation-running-actions button{display:inline-flex;align-items:center;justify-content:center;min-height:42px;line-height:1.2}
     #generation-running-cancel{flex:none;border-color:var(--bad);color:var(--bad);font-weight:650}
     #generation-details-toggle{gap:7px}
     #generation-new-toggle{gap:7px}
     #generation-new-toggle[aria-pressed="true"]{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,var(--panel));color:var(--accent)}
    #generation-queue{padding:2px 20px 14px}
    #generation-queue.is-standalone{padding-top:12px}
    #generation-queue-title{font-size:12px;font-weight:650;color:var(--muted);margin-bottom:6px}
    #generation-queue-list{display:grid;grid-template-columns:minmax(0,1fr);gap:6px;max-height:168px;overflow-y:auto}
    .generation-queue-row{display:flex;align-items:center;gap:9px;min-width:0;padding:7px 9px;border:1px solid var(--line);border-radius:10px;background:color-mix(in srgb,var(--panel) 72%,transparent)}
    .generation-queue-row.is-failed{border-color:color-mix(in srgb,var(--bad) 45%,var(--line))}
    .generation-queue-row.is-cancelled{opacity:.75}
    .generation-queue-pos{flex:none;min-width:20px;text-align:center;font-weight:700;font-size:12px;color:var(--muted)}
    .generation-queue-main{flex:1;min-width:0}
    .generation-queue-name{display:block;font-size:12px;font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .generation-queue-meta{display:block;font-size:11px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .generation-queue-actions{display:flex;flex:none;gap:4px}
    .generation-queue-actions button{display:grid;place-items:center;width:32px;height:32px;padding:0}
    .generation-queue-actions .ui-icon{width:15px;height:15px}
    .generation-queue-actions button[disabled]{opacity:.4;cursor:default}
    .failed-generations-open{display:inline-flex;align-items:center;gap:7px;margin:0 0 10px;padding:6px 9px;font-size:12px}
    .failed-generations-open .ui-icon{width:15px;height:15px}
    #failed-generations-modal{width:min(680px,calc(100vw - 32px));max-height:82vh;overflow:auto}
    .failed-generations-note{color:var(--muted);font-size:12px;margin:0 0 4px}
    #failed-generations-list{display:grid;gap:6px;margin-top:10px}
    .failed-gen-load{flex:1;min-width:0;background:none;border:0;padding:0;color:inherit;text-align:left;cursor:pointer}
    .failed-gen-load:disabled{cursor:default;opacity:.65}
    #failed-generations-status{min-height:16px;margin:10px 0 0;color:var(--muted);font-size:12px}
    #generation-details-toggle .ui-icon{transition:transform .15s ease}
    #generation-modal.show-details #generation-details-toggle .ui-icon{transform:rotate(180deg)}
    #generation-running[hidden]{display:none!important}
   #generation-close,.modal-close-icon{display:grid;place-items:center;width:40px;height:40px;padding:0;border:1px solid var(--line);border-radius:50%;background:var(--panel);color:var(--text)}
   #generation-close .ui-icon,.modal-close-icon .ui-icon{width:19px;height:19px}
  .generation-dialog-shell{height:100%;overflow:auto;overscroll-behavior:contain}
  .generation-dialog-header{position:sticky;top:0;z-index:3;display:grid;grid-template-columns:44px 1fr 44px;align-items:center;min-height:72px;padding:8px 20px;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(14px);border-bottom:1px solid var(--line)}
  .generation-dialog-header h2{grid-column:2;grid-row:1;margin:0;text-align:center;color:var(--text);font-size:19px;font-weight:650}
  .generation-dialog-header .sheet-handle{display:none}
  #generation-close{grid-column:3;grid-row:1;width:40px;height:40px;padding:0;border-radius:50%;font-size:20px}
  #generation-section{padding:0}
  #gallery-heading{margin-top:24px}
h1{font-size:18px;margin:0}h2{font-size:15px;margin:28px 24px 10px;color:var(--muted);font-weight:600}
  #state{appearance:none;border:0;background:transparent;padding:0;font:inherit;font-size:13px;color:var(--muted);cursor:pointer}
  #state:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:6px}
 #state.running{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border:1px solid color-mix(in srgb,var(--accent) 34%,var(--line));border-radius:999px;background:color-mix(in srgb,var(--accent) 14%,var(--panel));color:var(--accent);font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap}
 main{display:grid;grid-template-columns:minmax(300px,420px) 1fr;gap:20px;padding:20px 24px}
 @media (max-width:860px){main{grid-template-columns:minmax(0,1fr)}main>.panel,main>.result{min-width:0}}
 .result-status{min-width:0}
  #result-preview{display:none}
  #preview-skeleton{position:relative;width:100%;aspect-ratio:1/1;overflow:hidden;border-radius:8px;border:1px solid var(--line);background:linear-gradient(100deg,var(--code) 20%,color-mix(in srgb,var(--panel) 65%,var(--accent) 35%) 40%,var(--code) 60%);background-size:200% 100%;animation:preview-shimmer 1.6s linear infinite}
  #preview-skeleton span{position:absolute;inset:auto 10px 10px;text-align:center;color:var(--muted);font-size:12px}
  @keyframes preview-shimmer{to{background-position:-200% 0}}
  @media(min-width:1100px){
    main>.result{display:grid;grid-template-columns:minmax(0,1fr) minmax(260px,40%);gap:18px;align-items:start}
    #result-preview:not([hidden]){display:block}
    #preview{display:none;width:100%;max-height:72vh;object-fit:contain;background:var(--code)}
    #preview-state{padding:14px;border:1px solid var(--line);border-radius:8px;color:var(--muted);text-align:center}
  }
  #generation-main{padding:18px 20px 28px}
  #generation-main{grid-template-columns:minmax(300px,420px) minmax(0,1fr);align-items:start}
  #generation-main>.panel,#generation-main>.result{min-width:0}
  .panel,.result{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
  #generation-panel{border-radius:18px;padding:20px}
   .model-info{margin:-4px 0 14px}
   #model[hidden]{display:none!important}
    .model-picker{position:relative;margin:4px 0 14px}
    .model-field-label{display:block;font-size:13px;color:var(--muted);margin:0 0 12px}
   #model-picker-trigger{display:flex;align-items:center;justify-content:space-between;gap:12px;width:100%;min-height:44px;text-align:left}
   #model-picker-trigger .ui-icon{width:16px;height:16px;flex:none}
    #model-picker-popup{position:absolute;top:calc(100% + 6px);left:0;right:0;z-index:30;max-height:min(44vh,420px);padding:8px;border:1px solid var(--line);border-radius:12px;background:var(--panel);box-shadow:0 14px 36px #0005;overflow:auto}
    #model-picker-popup[hidden]{display:none}
     #model-search-toggle{display:inline-flex;align-items:center;gap:7px;margin:0 0 8px;padding:6px 9px;font-size:12px}
     #model-search-toggle .ui-icon{width:15px;height:15px}
     #model-search-toggle[hidden]{display:none!important}
     #model-family-filters{display:flex;gap:6px;overflow-x:auto;margin:0 -2px 8px;padding:2px;scrollbar-width:thin}
     .model-family-filter{flex:none;padding:6px 10px;border-radius:999px;font-size:11px}
     .model-family-filter[aria-pressed="true"]{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,var(--panel));color:var(--accent)}
     #model-search{position:sticky;top:0;z-index:2;margin:0 0 8px;background:var(--bg)}
    #model-options{display:grid;gap:4px}
    #model-options[hidden],#model-search[hidden]{display:none!important}
   .model-option-row{display:grid;grid-template-columns:minmax(0,1fr) 36px 36px;align-items:stretch;gap:5px}
    .model-choice{display:grid;grid-template-columns:minmax(0,1fr);align-items:start;justify-content:stretch;gap:7px;min-width:0;padding:9px 10px;text-align:left}
   .model-choice[aria-selected="true"]{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,var(--panel))}
   .model-choice-main{display:grid;gap:3px;min-width:0}
    .model-choice-name{overflow:visible;color:var(--text);font-size:13px;font-weight:600;text-overflow:clip;white-space:normal;overflow-wrap:anywhere;line-height:1.3}
   .model-choice-meta{color:var(--muted);font-size:11px}
    .model-choice-tags{display:flex;align-items:center;justify-content:flex-start;flex-wrap:wrap;gap:5px;flex:none}
   .model-tag{display:inline-flex;align-items:center;padding:3px 7px;border:1px solid var(--line);border-radius:999px;background:var(--bg);color:var(--muted);font-size:10px;line-height:1.25;white-space:nowrap}
   .model-tag.uncensored{border-color:#4b9c70;background:#e2f4e9;color:#21643b}
   :root[data-theme="dark"] .model-tag.uncensored{background:#173a29;color:#a9e6bc}
   .model-tag.warning{border-color:#d5a12e;background:#fff3cd;color:#765400}
   :root[data-theme="dark"] .model-tag.warning{background:#493a13;color:#ffe08a}
   .model-tag.edit{border-color:color-mix(in srgb,var(--accent) 45%,var(--line));color:var(--accent)}
   .model-option-info,.model-option-hide{display:grid;place-items:center;width:36px;padding:0}
   .model-option-info .ui-icon,.model-option-hide .ui-icon{width:16px;height:16px}
   .model-option-hide[disabled]{opacity:.5;cursor:wait}
   #model-visibility-list{display:grid;gap:4px;margin:10px 0}
   .model-visibility-row{display:flex;align-items:center;gap:9px;margin:0;padding:8px 10px;border:1px solid var(--line);border-radius:10px;background:var(--panel);cursor:pointer;color:var(--text)}
   .model-visibility-row input{flex:none;width:18px;min-width:18px;height:18px;margin:0;padding:0;accent-color:var(--accent)}
   .model-visibility-name{font-weight:600;font-size:13px}
   .model-visibility-meta{color:var(--muted);font-size:11px}
   #model-visibility-status{min-height:16px;margin:6px 0 0;color:var(--muted);font-size:12px}
   #model-picker-empty{padding:12px;color:var(--muted);font-size:12px;text-align:center}
   #model-picker-status{min-height:16px;margin:-10px 0 12px;color:var(--muted);font-size:11px}
   #model-details-panel{padding:4px 2px}
   #model-details-panel[hidden]{display:none}
   .model-details-back{display:inline-flex;align-items:center;gap:6px;margin:0 0 8px;padding:6px 9px;font-size:12px}
   .model-details-back .ui-icon{width:15px;height:15px}
   #model-details-title{margin:4px 42px 8px 0;font-size:17px}
   #model-picker-popup h3#model-details-title{margin:4px 0 8px;color:var(--text)}
   #model-details-content{display:grid;gap:10px;margin-top:12px}
   .model-detail-row{display:grid;grid-template-columns:minmax(110px,1fr) 2fr;gap:12px;padding-bottom:8px;border-bottom:1px solid var(--line);font-size:12px}
   .model-detail-label{color:var(--muted)}
   .model-detail-value{overflow-wrap:anywhere;color:var(--text)}
   #model-detail-links{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}
    #model-detail-links a{color:var(--accent);font-size:12px}
    #model-info-modal{width:min(620px,calc(100vw - 32px));max-height:82vh;overflow:auto}
    #model-info-modal #model-info-links{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
    #model-info-modal #model-info-links a{color:var(--accent);font-size:13px}
    #snapshot-title .snapshot-model-link{display:inline;padding:0;border:0;border-radius:0;background:none;color:inherit;font:inherit;font-weight:inherit;text-align:left;text-decoration:underline;text-decoration-color:color-mix(in srgb,var(--accent) 70%,transparent);text-underline-offset:3px;cursor:pointer}
    #snapshot-title .snapshot-model-link:hover{color:var(--accent)}
   @media(max-width:700px){
      #model-picker-popup{max-height:min(42dvh,380px);overscroll-behavior:contain}
     .model-option-row{align-items:start}
      .model-choice{align-content:start;padding:9px}
     .model-option-info{margin-top:4px}
     .model-detail-row{grid-template-columns:1fr;gap:3px}
     #model-picker-popup h3#model-details-title{font-size:16px}
   }
  .model-info>summary{display:inline-flex;align-items:center;gap:6px;color:var(--muted);font-size:12px}
  .reference-heading{display:flex;align-items:center;justify-content:space-between;margin:4px 0 8px;color:var(--text);font-size:14px;font-weight:600}
  #image-count{color:var(--muted);font-size:12px;font-weight:500}
  #add-images{display:inline-flex;align-items:center;justify-content:center;gap:8px;width:92px;height:92px;margin:0 0 8px;padding:8px;border:1px dashed var(--line);border-radius:14px;background:var(--bg);font-size:12px}
  #add-images svg{width:23px;height:23px}
   #prompt{min-height:150px;padding:14px;border-radius:14px;font-size:16px}
  .generation-actions{position:sticky;bottom:0;z-index:2;display:grid;grid-template-columns:minmax(0,1.6fr) auto;gap:10px;margin:12px -20px -20px;padding:12px 20px calc(12px + env(safe-area-inset-bottom));border-top:1px solid var(--line);background:color-mix(in srgb,var(--panel) 94%,transparent);backdrop-filter:blur(14px)}
   .generation-actions button{min-height:48px}
   #generation-duration-estimate{grid-column:1/-1;margin:-5px 0 0;color:var(--muted);font-size:12px;line-height:1.4}
   #generation-duration-estimate strong{color:var(--text);font-weight:650}
  .collection-field{grid-column:1/-1;position:relative;display:flex;justify-content:flex-start}
  #collection-add-open{display:inline-flex;align-items:center;gap:6px;min-height:32px;padding:5px 10px;font-size:12px;font-weight:600;white-space:nowrap;color:var(--muted);background:transparent;border:1px solid var(--line);border-radius:8px}
  #collection-add-open:hover,#collection-add-open[aria-expanded="true"]{color:var(--text);border-color:color-mix(in srgb,var(--accent) 45%,var(--line));background:color-mix(in srgb,var(--accent) 8%,transparent)}
  #collection-add-open svg{width:15px;height:15px;flex:none}
  #generation-collection-popover{position:absolute;left:0;bottom:calc(100% + 6px);z-index:6;width:min(320px,calc(100vw - 40px));max-height:min(56vh,340px);overflow:auto;padding:12px;border:1px solid var(--line);border-radius:12px;background:var(--panel);box-shadow:0 18px 48px #0008}
  #generation-collection-popover[hidden]{display:none}
  #generation-collection-popover{opacity:1;translate:0 0;transition:opacity 180ms ease,translate 180ms ease,display 180ms allow-discrete}
  #generation-collection-popover[hidden]{opacity:0;translate:0 6px;pointer-events:none}
  @starting-style{#generation-collection-popover:not([hidden]){opacity:0;translate:0 6px}}
  #generation-collection-popover .buttons{flex-wrap:wrap;margin-top:8px}
  #generation-collection-popover label{margin:6px 0}
  #generation-collection-popover button{min-height:34px;padding:6px 10px;font-size:12px}
  #generation-collection-popover .generation-collection-option{font-size:13px}
  #collection-selection{grid-column:1/-1;overflow:hidden;color:var(--muted);font-size:12px;text-overflow:ellipsis;white-space:nowrap}
  #stop{white-space:nowrap}
  .generation-action-utilities{display:flex;align-items:center;gap:8px;min-width:0}
  .generation-action-utilities .collection-field{flex:1;min-width:0}
  #reset-form{min-height:36px;padding:6px 10px;font-size:12px;white-space:nowrap}
  .mini-app-option-content{min-width:0;flex:1}
  .icon-sprite{position:absolute;width:0;height:0;overflow:hidden}
  .ui-icon{display:block;width:18px;height:18px;flex:none;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
   .mini-app-icon .ui-icon{width:22px;height:22px}
   .mini-app-status{display:inline-flex;align-items:center;gap:5px;margin-top:4px;padding:2px 7px;border-radius:99px;background:color-mix(in srgb,var(--accent) 12%,var(--panel));color:var(--accent);font-size:10px;font-weight:650}
   #webp-converter-modal{display:flex;flex-direction:column;width:min(620px,calc(100vw - 32px));max-width:none;height:min(86vh,760px);max-height:86vh;overflow:hidden}
   #webp-converter-modal .config-heading{flex:none}
   #webp-converter-modal .webp-back{display:block;align-self:flex-start;width:max-content;flex:none;margin:-4px 0 8px;padding:0;border:0;background:transparent;color:var(--muted);font-size:12px;text-align:left}
   #webp-converter-content{flex:1;min-height:0;overflow:auto;overscroll-behavior:contain;padding:0 2px}
   #webp-converter-footer{flex:none;margin:0 -20px -20px;padding:12px 20px calc(14px + env(safe-area-inset-bottom));border-top:1px solid var(--line);background:var(--panel);box-shadow:0 -8px 18px color-mix(in srgb,var(--text) 7%,transparent)}
   #webp-converter-footer .buttons{align-items:center;margin:0}
   #webp-convert{flex:1;min-width:120px;min-height:44px}
   #webp-convert-status{flex:1}
   #webp-progress-label{display:block;margin-bottom:6px;color:var(--muted);font-size:12px}
   #webp-progress-label[hidden]{display:none}
   #webp-progress{height:5px;margin:0 0 9px;overflow:hidden;border-radius:99px;background:var(--line)}
   #webp-progress[hidden]{display:none}
   #webp-progress-fill{display:block;width:0;height:100%;border-radius:inherit;background:var(--accent);transition:width .12s linear}
   #webp-progress.is-indeterminate #webp-progress-fill{width:35%;animation:webp-progress-pulse 1.1s ease-in-out infinite alternate}
   @keyframes webp-progress-pulse{to{transform:translateX(185%)}}
   #webp-converter-modal .webp-intro,#webp-install-note{color:var(--muted);font-size:12px;line-height:1.5}
   #webp-install-note{padding:10px;border:1px solid color-mix(in srgb,var(--accent) 35%,var(--line));border-radius:9px;background:color-mix(in srgb,var(--accent) 8%,var(--panel));color:var(--text)}
   #webp-install-note code{font-size:11px;overflow-wrap:anywhere}
   #webp-file-summary,#webp-convert-status{min-height:20px;color:var(--muted);font-size:12px}
    #webp-change-selection{margin:-4px 0 10px}
   #webp-settings{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
   #webp-settings label{margin-bottom:4px}
   #webp-settings input[type=number],#webp-settings select{width:100%}
   #webp-force-wrap{display:flex;align-items:center;gap:8px}
   #webp-force-wrap input{width:auto;margin:0}
   #webp-result-list{display:grid;gap:6px;margin:10px 0}
   .webp-result-row{padding:8px 10px;border-radius:8px;background:var(--code);font-size:12px}
   .webp-result-row small{display:block;margin-top:3px;color:var(--muted)}
   #webp-download{display:inline-flex;align-items:center;justify-content:center;min-height:38px;margin:4px 0;padding:8px 12px;border:1px solid var(--accent);border-radius:8px;background:var(--accent);color:var(--accent-text);font-size:13px;font-weight:650;text-decoration:none}
   #webp-download[hidden],#webp-install-note[hidden]{display:none}
   #webp-converter-footer #webp-download{width:100%;margin:0 0 10px}
   @media(max-width:700px){#webp-converter-modal{width:100%;height:82dvh;height:82svh;max-height:82dvh}#webp-settings{grid-template-columns:1fr}#webp-converter-footer{margin:0 -16px calc(-16px - env(safe-area-inset-bottom));padding:12px 16px calc(14px + env(safe-area-inset-bottom))}#webp-converter-footer .buttons{align-items:stretch;flex-direction:column}#webp-convert-status{width:100%}}
    .mini-app-progress{display:block;width:100%;height:4px;margin-top:6px;overflow:hidden;border-radius:99px;background:var(--line)}
  .mini-app-progress[hidden],.mini-app-status[hidden]{display:none}
  .mini-app-progress-fill{display:block;height:100%;width:0;border-radius:inherit;background:var(--accent);transition:width .3s ease}
  .mini-app-progress.is-indeterminate .mini-app-progress-fill{width:35%;animation:mini-app-progress 1.2s ease-in-out infinite alternate}
  @keyframes mini-app-progress{to{transform:translateX(185%)}}
  #generation-collection-list{display:grid;gap:4px;max-height:min(30vh,200px);overflow:auto;margin:8px 0}
  .generation-collection-option{width:100%;min-height:34px;padding:6px 8px;text-align:left;font-size:13px}
  .generation-collection-option[aria-pressed="true"]{border-color:color-mix(in srgb,var(--accent) 55%,var(--line));background:color-mix(in srgb,var(--accent) 12%,var(--panel));color:var(--text)}
  #assets-modal{display:flex;flex-direction:column;width:min(1100px,calc(100vw - 32px));max-width:none;height:min(88vh,900px);max-height:88vh;overflow:hidden}
   #assets-modal>.config-heading,#media-library-description,#media-library-tabs,#assets-toolbar{flex:none}
   #assets-grid-scroll{flex:1;min-height:0;overflow:auto;overscroll-behavior:contain}
   #assets-modal-footer{flex:none;margin:8px -20px -20px;padding:12px 20px calc(14px + env(safe-area-inset-bottom));border-top:1px solid var(--line);background:var(--panel);box-shadow:0 -8px 18px color-mix(in srgb,var(--text) 7%,transparent)}
   #assets-modal-footer .buttons{margin:0}
   #assets-modal-footer #assets-add-selected{flex:1;width:100%;min-height:44px}
   #assets-status{min-height:18px;margin:0 0 8px;color:var(--muted);font-size:12px}
   #assets-status:empty{display:none}
   #assets-toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0}
   #assets-search{flex:1;min-width:100px}
   #assets-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:12px}
   #media-library-tabs{display:flex;gap:6px;margin:10px 0;overflow:auto}
   #media-library-tabs button{white-space:nowrap}
   #media-library-tabs button[aria-selected="true"]{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,var(--panel));color:var(--text)}
   .media-card{position:relative;display:grid;gap:6px;min-width:0}
   .media-option{position:relative;display:grid;gap:7px;padding:8px;text-align:left}
   .media-option img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:9px;background:var(--code)}
   .media-option span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px}
   .media-option small{color:var(--muted);font-size:11px}
   .media-option:disabled{opacity:.62;cursor:not-allowed}
   .media-option[aria-pressed="true"]{outline:2px solid var(--accent);outline-offset:1px}
   .media-card .media-delete,.media-card .media-preview{position:absolute;top:4px;right:4px;z-index:2;display:grid;width:30px;height:30px;place-items:center;padding:0;border:0;border-radius:50%;background:rgba(0,0,0,.68);color:#fff}
   .media-card .media-preview{right:40px}
   .media-card .media-delete:hover{background:var(--bad);color:#fff}
   .media-card .media-preview:hover{background:var(--accent);color:var(--accent-text)}
   .media-card .media-type{display:block;margin-top:2px;color:var(--muted);font-size:10px}
   #assets-generation-notice{margin:8px 0;padding:9px 11px;border:1px solid color-mix(in srgb,var(--accent) 35%,var(--line));border-radius:8px;background:color-mix(in srgb,var(--accent) 10%,var(--panel));color:var(--text);font-size:12px}
   #assets-generation-notice[hidden]{display:none}
  #source-preview-modal{position:fixed;inset:0;margin:0;display:none;width:100vw;max-width:none;height:100dvh;max-height:none;padding:max(12px,env(safe-area-inset-top)) 16px max(12px,env(safe-area-inset-bottom));overflow:hidden;border:0;border-radius:0;background:#101010;color:#fff}
  #source-preview-modal[open]{display:flex;flex-direction:column}
  #source-preview-modal::backdrop{background:#000}
  #source-preview-head{display:flex;flex:none;align-items:center;gap:12px;padding:0 0 12px}
  #source-preview-title{flex:1;min-width:0;margin:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:15px}
  #source-preview-image{display:block;flex:1 1 auto;width:100%;height:auto;min-height:0;object-fit:contain}
  #source-preview-error{color:var(--bad)}
  @media(max-width:700px){#assets-modal{position:fixed;inset:0;margin:0;width:100%;height:100dvh;max-height:100dvh;border:0;border-radius:0;padding:max(18px,env(safe-area-inset-top)) 14px 0}#assets-modal-footer{margin:8px -14px 0;padding:10px 14px calc(14px + env(safe-area-inset-bottom))}#assets-grid{grid-template-columns:repeat(2,minmax(0,1fr))}#source-preview-modal{padding:max(10px,env(safe-area-inset-top)) 10px max(10px,env(safe-area-inset-bottom))}}
label{display:block;font-size:13px;color:var(--muted);margin:0 0 12px}
.field-title{display:flex;align-items:center;gap:6px}
 .info-button{display:inline-grid;place-items:center;width:20px;height:20px;padding:0;border:0;border-radius:50%;color:var(--muted);vertical-align:middle}
 .info-button .ui-icon{width:16px;height:16px}
    dialog{position:fixed;max-width:min(440px,calc(100vw - 32px));border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--text);padding:20px;box-shadow:0 12px 40px #0004}
    dialog{--dialog-offset:12px;--dialog-scale:.98;opacity:0;transform:translateY(var(--dialog-offset)) scale(var(--dialog-scale));transition:opacity 180ms ease,transform 220ms cubic-bezier(.2,.8,.2,1),display 220ms allow-discrete,overlay 220ms allow-discrete}
    dialog[open]:not(.is-closing){opacity:1;transform:none}
    dialog:not([open]),dialog:not([open])::backdrop{pointer-events:none}
    dialog::backdrop{background:transparent;backdrop-filter:blur(0);transition:background 180ms ease,backdrop-filter 180ms ease,display 220ms allow-discrete,overlay 220ms allow-discrete}
    dialog[open]:not(.is-closing)::backdrop{background:rgb(0 0 0 / 48%);backdrop-filter:blur(5px)}
    @starting-style{
      dialog[open]:not(.is-closing){opacity:0;transform:translateY(var(--dialog-offset)) scale(var(--dialog-scale))}
      dialog[open]:not(.is-closing)::backdrop{background:transparent;backdrop-filter:blur(0)}
    }
    @media(max-width:700px){
      dialog.studio-drawer{position:fixed;inset:auto 0 0;margin:0;width:100%;max-width:none;max-height:82dvh;padding:20px 16px calc(16px + env(safe-area-inset-bottom));border-width:1px 0 0;border-radius:20px 20px 0 0}
      dialog.studio-drawer,#generation-modal{--dialog-offset:100%;--dialog-scale:1}
    }
    @media(max-width:860px){
      #generation-modal,#generation-modal:not(.is-generating):not(.is-complete):not(.has-run-details),
      #generation-modal.is-generating,#generation-modal.is-generating.show-details{
        position:fixed;inset:0;margin:0;width:100vw;height:100vh;height:100dvh;min-height:0;
        max-width:none;max-height:100vh;max-height:100dvh;border:0;border-radius:0;
        --dialog-offset:100%;--dialog-scale:1
      }
      #generation-modal .generation-dialog-shell,
      #generation-modal:not(.is-generating):not(.is-complete):not(.has-run-details) .generation-dialog-shell,
      #generation-modal.is-generating .generation-dialog-shell,
      #generation-modal.is-generating.show-details .generation-dialog-shell{
        height:100%;max-height:100%;overflow-y:auto;overscroll-behavior:contain
      }
      #generation-modal.is-generating:not(.show-details){
        inset:auto 0 0;top:auto;left:0;right:0;margin:0;width:100vw;height:auto;min-height:0;
        max-width:none;max-height:90vh;max-height:90dvh;overflow:hidden;
        border:1px solid var(--line);border-bottom:0;border-radius:24px 24px 0 0
      }
      #generation-modal.is-generating:not(.show-details) .generation-dialog-shell{
        height:auto;max-height:90vh;max-height:90dvh;overflow-y:auto
      }
      #generation-modal.is-generating.show-form{
        inset:0;top:0;bottom:0;left:0;right:0;margin:0;width:100vw;height:100vh;height:100dvh;min-height:0;
        max-width:none;max-height:100vh;max-height:100dvh;overflow:hidden;
        border:0;border-radius:0
      }
      #generation-modal.is-generating.show-form .generation-dialog-shell{
        height:100%;max-height:100vh;max-height:100dvh;overflow-y:auto
      }
      #generation-modal.is-generating.show-form #generation-running{top:76px}
      #generation-queue{padding-left:12px;padding-right:12px}
      #generation-modal .generation-dialog-header{top:0;padding-top:max(8px,env(safe-area-inset-top))}
      #model-picker-modal{position:fixed;inset:0;margin:0;width:100vw;height:100vh;height:100dvh;max-width:none;max-height:100vh;max-height:100dvh;padding:0;overflow:hidden;border:0;border-radius:0;--dialog-offset:100%;--dialog-scale:1}
      .model-picker-dialog-shell{display:flex;flex-direction:column;width:100%;height:100%;padding:max(8px,env(safe-area-inset-top)) 14px max(12px,env(safe-area-inset-bottom));overflow:hidden}
      .model-picker-dialog-header{display:flex;flex:none;align-items:center;justify-content:space-between;gap:12px;min-height:54px;padding:4px 0 10px;border-bottom:1px solid var(--line)}
      .model-picker-dialog-header h2{margin:0;color:var(--text);font-size:18px}
      #model-picker-close{position:static;flex:none}
      #model-picker-modal-content{flex:1;min-height:0;overflow-y:auto;overscroll-behavior:contain;padding-top:12px}
      #model-picker-modal #model-picker-popup{position:static;inset:auto;max-height:none;padding:0;border:0;border-radius:0;background:transparent;box-shadow:none;overflow:visible}
    }
    @media(prefers-reduced-motion:reduce){
      dialog,dialog::backdrop,#lightbox,#lightbox figure,#lb-details,#generation-collection-popover{transition:none!important}
    }
   dialog:not(#generation-modal):not(#source-preview-modal) .modal-close-icon{position:absolute;top:12px;right:12px;z-index:5}
   dialog:not(#generation-modal):not(#source-preview-modal)>h2:first-child,
   dialog:not(#generation-modal):not(#source-preview-modal)>.config-heading h2{padding-right:48px}
   #source-preview-close{position:static}
  dialog::backdrop{background:#0008}
  #screen-lock-dialog::backdrop{background:#08080c;transition:none}
  #screen-lock-dialog{background:#101015;border-color:#34343c;box-shadow:0 0 0 100vmax #08080c,0 20px 80px #000}
   #error-dialog{width:min(480px,calc(100vw - 32px));border-color:var(--bad)}
   #error-dialog p{white-space:pre-wrap;overflow-wrap:anywhere}
   #error-actions{display:flex;align-items:center;justify-content:flex-end;gap:10px;margin-top:16px}
   #error-actions #error-close{margin:0}
   #error-copy{display:grid;place-items:center;width:40px;height:40px;padding:0;border:1px solid var(--line);border-radius:50%;background:var(--panel);color:var(--text);transition:color .18s ease,border-color .18s ease,background .18s ease,transform .18s ease}
   #error-copy .ui-icon{width:19px;height:19px}
   #error-copy.is-copied{border-color:var(--good);background:color-mix(in srgb,var(--good) 16%,var(--panel));color:var(--good);transform:scale(1.08)}
   #error-copy-status{min-width:0;color:var(--good);font-size:12px}
   #error-copy-status:empty{display:none}
dialog h2{margin:0 0 10px;color:var(--text)}
 dialog p{margin:0 0 18px}
 #info-text{white-space:pre-wrap;overflow-wrap:anywhere;max-height:65vh;overflow:auto;font:12px/1.45 ui-monospace,Menlo,monospace}
select,input,textarea{width:100%;margin-top:4px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--text);font:inherit}
textarea{resize:vertical}
 .row{display:grid;grid-template-columns:1fr;gap:10px}
  .size-custom{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin-top:10px}
   .size-custom[hidden],#resolution-wrap[hidden],#advanced-options[hidden],#image-strength-wrap[hidden]{display:none!important}
  #dimension-summary{display:block;margin:-6px 0 12px;color:var(--muted);font-size:12px}
   #advanced-toggle{display:flex;align-items:center;gap:8px;width:100%;margin:2px 0 12px;text-align:left}
   #advanced-toggle .ui-icon{margin-left:auto}
   #advanced-toggle.is-open .ui-icon{transform:rotate(180deg)}
  #advanced-options{padding:12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);margin-bottom:12px}
  #model-links{display:flex;gap:8px;flex-wrap:wrap;margin:-6px 0 12px;font-size:12px}
  #model-links a{color:var(--accent)}
  #model-description{margin:-4px 0 14px;padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);font-size:12px;line-height:1.5;color:var(--muted)}
  #storage-table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12px}
  #storage-table th,#storage-table td{text-align:left;padding:7px 4px;border-bottom:1px solid var(--line);vertical-align:top}
  #storage-table td:first-child{overflow-wrap:anywhere}
  #storage-note{font-size:12px;color:var(--muted)}
     #config-modal{width:min(760px,calc(100vw - 32px));max-height:85vh;overflow:auto;padding-top:0}
     #config-modal h2{margin:0;color:var(--text)}
     .config-heading{display:flex;align-items:center;justify-content:space-between;gap:12px}
     .config-header{position:sticky;top:0;z-index:4;margin:0 -20px 16px;background:var(--panel)}
     #config-modal .config-heading{padding:12px 20px;border-bottom:1px solid var(--line)}
     #config-modal .config-heading button#config-close{position:static;flex:none;padding:0}
     .config-tabs{display:flex;gap:6px;overflow-x:auto;padding:10px 20px;border-bottom:1px solid var(--line);scrollbar-width:thin}
    .config-tab{display:inline-flex;flex:none;align-items:center;gap:7px;padding:8px 11px;border:1px solid transparent;border-radius:10px;background:transparent;color:var(--muted);font-size:13px;font-weight:600;white-space:nowrap}
    .config-tab .ui-icon{width:17px;height:17px}
    .config-tab[aria-selected="true"]{border-color:color-mix(in srgb,var(--accent) 28%,var(--line));background:color-mix(in srgb,var(--accent) 10%,var(--panel));color:var(--accent)}
    .config-panels{min-height:240px}
    .config-panel[hidden]{display:none}
    .config-panel:not([hidden]){animation:config-tab-enter .2s ease both}
    @keyframes config-tab-enter{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
    .config-panel .config-section{margin:0;padding:4px 0 0;border:0}
    .config-section h3{margin:0 0 8px;font-size:15px}
    .notification-channel{margin:14px 0;padding:14px;border:1px solid var(--line);border-radius:12px;background:color-mix(in srgb,var(--panel) 88%,var(--bg))}
    .notification-channel h3{margin:0 0 8px;color:var(--text);font-size:15px}
    .notification-channel-toggle{display:flex;align-items:center;gap:8px;color:var(--text);font-weight:650}
    .notification-channel-toggle input{width:18px;min-width:18px;margin:0;accent-color:var(--accent)}
    .notification-fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 12px}
    .notification-fields .wide{grid-column:1/-1}
    .notification-note{font-size:12px;color:var(--muted)}
    #notification-settings-status{min-height:20px;margin:8px 0;color:var(--muted);font-size:12px}
    @media(max-width:520px){.notification-fields{grid-template-columns:1fr}.notification-fields .wide{grid-column:auto}}
    #storage-heading-row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
    #copy-model-inventory{display:inline-flex;align-items:center;gap:7px}
    #copy-model-inventory .ui-icon{width:16px;height:16px}
    #model-inventory-status{min-height:20px;margin:6px 0;color:var(--muted);font-size:12px}
    @media(max-width:700px){
      #config-modal{
        position:fixed;inset:0;margin:0;width:100vw;height:100vh;height:100dvh;
        max-width:none;max-height:100vh;max-height:100dvh;box-sizing:border-box;
        overflow:auto;overscroll-behavior:contain;border:0;border-radius:0;
         padding:0 12px max(12px,env(safe-area-inset-bottom));
        font-size:13px
      }
      #config-modal *,#config-modal *::before,#config-modal *::after{box-sizing:border-box;min-width:0}
       .config-header{margin:0 -12px 12px;padding-top:env(safe-area-inset-top)}
       #config-modal .config-heading{padding:8px 12px}
       #config-modal .config-heading h2{padding-right:0;font-size:18px;line-height:1.2}
       #config-modal .config-tabs{padding:6px 8px;gap:4px}
      #config-modal .config-tab{padding:7px 8px;gap:5px;font-size:12px}
      #config-modal .config-tab .ui-icon{width:15px;height:15px}
      #config-modal .config-panels,#config-modal .config-panel,
      #config-modal .config-section{width:100%;max-width:100%;min-width:0}
      #config-modal .config-section h3{font-size:14px;line-height:1.3}
      #config-modal .config-section p{font-size:13px;line-height:1.4;margin:0 0 10px}
      #config-modal label{font-size:12px;margin-bottom:9px}
      #config-modal input:not([type=checkbox]),#config-modal select,#config-modal textarea{
        width:100%;max-width:100%;min-width:0;padding:7px 9px;font-size:16px!important
      }
      #config-modal button{min-width:0;max-width:100%;padding:7px 9px;font-size:12px;line-height:1.25}
      #config-modal .notification-channel{margin:10px 0;padding:10px}
      #config-modal .notification-fields{grid-template-columns:minmax(0,1fr);gap:0}
      #config-modal .notification-fields .wide{grid-column:auto}
      #config-modal .notification-fields .buttons{
        display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px
      }
      #config-modal .notification-fields .buttons button:first-child{grid-column:1/-1}
      #config-modal .notification-fields .buttons span{grid-column:1/-1}
      #storage-heading-row{align-items:flex-start}
      #storage-heading-row h3{min-width:0;overflow-wrap:anywhere}
      #copy-model-inventory{font-size:11px!important}
      #storage-content{width:100%;max-width:100%;overflow-x:auto;overscroll-behavior-x:contain}
      #storage-table{min-width:520px;font-size:12px}
      #storage-table th,#storage-table td{padding:6px 5px}
      #storage-table td:first-child{overflow-wrap:anywhere}
    }
   #prompt-vault-open{position:fixed;right:24px;bottom:24px;z-index:40;width:58px;height:58px;padding:0;border:0;border-radius:50%;display:grid;place-items:center;background:var(--accent);color:var(--accent-text);box-shadow:0 4px 14px #0005}
   #prompt-vault-open{position:fixed}
   #prompt-vault-open .mini-app-launch-icon{width:25px;height:25px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
   #prompt-vault-open .launch-progress-ring{position:absolute;inset:-3px;width:calc(100% + 6px);height:calc(100% + 6px);overflow:visible;opacity:0;transform:rotate(-90deg);pointer-events:none}
   #prompt-vault-open.is-running .launch-progress-ring{opacity:1}
    .launch-progress-ring circle{fill:none;stroke:color-mix(in srgb,var(--text) 72%,transparent);stroke-width:3.5}
    .launch-progress-ring .ring-track{opacity:.72}
    .launch-progress-ring .ring-value{stroke:#ffad49}
   .launch-progress-ring .ring-value{stroke-dasharray:201.06;stroke-dashoffset:201.06;transition:stroke-dashoffset .35s ease}
   #prompt-vault-open.is-indeterminate .launch-progress-ring .ring-value{stroke-dashoffset:128;animation:launch-ring-spin 1.4s linear infinite;transform-origin:34px 34px}
   @keyframes launch-ring-spin{to{transform:rotate(360deg)}}
   #prompt-vault-open.is-running{animation:launch-pulse 1.8s ease-in-out infinite}
    @keyframes launch-pulse{50%{box-shadow:0 4px 22px color-mix(in srgb,#ffad49 65%,transparent)}}
   #prompt-vault-open:hover{filter:brightness(1.08);transform:translateY(-1px)}
     #prompt-vault-open>.mini-app-launch-icon{width:26px;height:26px;fill:none}
     #mini-apps-modal{width:min(390px,calc(100vw - 32px));max-height:80vh;overflow:auto;padding:16px;border:1px solid var(--line);border-radius:18px;background:var(--panel);color:var(--text)}
     @media(max-width:700px){
       #mini-apps-modal{width:100%;max-height:82dvh;padding:16px 16px calc(16px + env(safe-area-inset-bottom));border-width:1px 0 0;border-radius:20px 20px 0 0}
     }
    #mini-apps-modal h2{margin:0;font-size:15px}
    #mini-app-list{display:grid;gap:6px;margin:8px 0 0;padding:0;list-style:none}
    .mini-app-option{display:flex;width:100%;align-items:center;gap:12px;padding:10px;border:0;border-radius:12px;background:transparent;color:var(--text);text-align:left}
    .mini-app-option:hover{background:var(--code)}
    .mini-app-icon{display:grid;width:38px;height:38px;flex:none;place-items:center;border-radius:11px;background:var(--code);font-size:18px}
    .mini-app-option strong{display:block;font-size:13px}
    .mini-app-option small{display:block;margin-top:2px;color:var(--muted);font-size:11px}
   #prompt-vault-modal{width:min(760px,calc(100vw - 32px));max-height:88vh;overflow:auto}
   #prompt-vault-modal p{color:var(--muted);font-size:13px}
   #prompt-vault-form{display:grid;gap:8px}
   #prompt-vault-form label{margin:0}
   #prompt-vault-form textarea{min-height:112px;resize:vertical}
   #prompt-vault-actions{display:flex;align-items:center;gap:12px}
   #prompt-vault-status{font-size:13px;color:var(--muted)}
   #prompt-vault-search{margin:18px 0 10px}
   #prompt-vault-list{display:grid;gap:10px;max-height:42vh;overflow:auto}
   .prompt-vault-entry{padding:12px;border:1px solid var(--line);border-radius:10px;background:var(--bg)}
   .prompt-vault-entry h3{margin:0 0 4px;font-size:14px}
   .prompt-vault-entry time{color:var(--muted);font-size:11px}
   .prompt-vault-entry p{margin:8px 0 12px;white-space:pre-wrap;overflow-wrap:anywhere}
   .prompt-vault-entry-actions{display:flex;gap:8px}
   .prompt-vault-entry-actions button{padding:6px 10px;font-size:12px}
   #prompt-vault-empty{margin:12px 0;text-align:center}
   #edit-model-modal{width:min(520px,calc(100vw - 32px));max-height:82vh;overflow:auto}
  #edit-model-modal p{color:var(--muted);font-size:13px;margin:0 0 12px}
  #edit-model-list{display:flex;flex-direction:column;gap:8px;max-height:48vh;overflow:auto;margin:12px 0}
  .edit-model-option{width:100%;min-width:0;text-align:left;display:flex;flex-direction:column;gap:2px}
  .edit-model-option span{font-weight:600}
  .edit-model-option small{color:var(--muted);font-size:12px}
  #edit-model-empty{color:var(--muted);font-size:13px;padding:12px 4px}
  #add-image-source-modal{width:min(440px,calc(100vw - 32px))}
  #add-image-source-actions{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
.row2{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.cfg-value-label{font-size:13px;font-weight:700;font-variant-numeric:tabular-nums}
.cfg-default-note{margin-left:8px;color:var(--muted);font-size:11px;font-weight:400}
#cfg-range{width:100%;margin:8px 0 2px;accent-color:var(--accent)}
.cfg-range-labels{display:flex;justify-content:space-between;color:var(--muted);font-size:11px}
.cfg-custom-label{margin-top:8px;color:var(--muted);font-size:12px}
.offload-control{display:flex;align-items:center;justify-content:space-between;gap:16px;margin:0 0 12px;padding:12px 14px;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
.offload-control[hidden]{display:none!important}
.offload-copy{min-width:0}
.offload-title{display:block;margin:0;color:var(--text);font-size:13px;font-weight:650;line-height:1.3}
.offload-note{display:block;margin-top:4px;color:var(--muted);font-size:11px;line-height:1.4}
.offload-switch{position:relative;display:block;flex:none;width:46px;height:28px;margin:0;cursor:pointer}
.offload-switch input{position:absolute;width:1px;height:1px;margin:0;opacity:0}
.offload-switch-track{position:absolute;inset:0;border:1px solid var(--line);border-radius:999px;background:var(--code);transition:background .16s ease,border-color .16s ease}
.offload-switch-track::after{position:absolute;top:3px;left:3px;width:20px;height:20px;border-radius:50%;background:var(--panel);box-shadow:0 1px 3px #0004;content:"";transition:transform .16s ease}
.offload-switch input:checked+.offload-switch-track{border-color:var(--accent);background:var(--accent)}
.offload-switch input:checked+.offload-switch-track::after{background:var(--accent-text);transform:translateX(18px)}
.offload-switch input:focus-visible+.offload-switch-track{outline:3px solid var(--accent);outline-offset:3px}
.buttons{display:flex;gap:10px;margin-top:4px}
button{padding:9px 16px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--text);font:inherit;cursor:pointer}
button.primary{background:var(--accent);color:var(--accent-text);border-color:var(--accent);flex:1;font-weight:600}
button:disabled{opacity:.45;cursor:default}
 button:focus-visible,select:focus-visible,input:focus-visible,textarea:focus-visible,summary:focus-visible{outline:none}
 :root[data-keyboard-nav="true"] button:focus,
 :root[data-keyboard-nav="true"] select:focus,
 :root[data-keyboard-nav="true"] input:focus,
 :root[data-keyboard-nav="true"] textarea:focus,
 :root[data-keyboard-nav="true"] summary:focus{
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
  .snapshot-reference-name{display:inline-flex;align-items:center;max-width:240px;min-height:32px;padding:5px 8px;overflow-wrap:anywhere;border:1px solid var(--line);border-radius:6px;color:var(--muted);font-size:11px}
  .log-toolbar{display:flex;justify-content:space-between;align-items:center}
  .log-toolbar button{padding:4px 10px;font-size:12px}
  details{margin-top:14px}summary{display:flex;align-items:center;gap:7px;cursor:pointer;color:var(--muted);font-size:13px;list-style:none}
  summary::-webkit-details-marker{display:none}
   summary:before{content:"";width:7px;height:7px;flex:none;border-right:1.5px solid currentColor;border-bottom:1.5px solid currentColor;transform:rotate(-45deg);transition:transform .15s ease}
   details[open]>summary:before{transform:rotate(45deg)}
  summary .log-toolbar{flex:1;min-width:0}
 pre{background:var(--code);padding:10px;border-radius:8px;max-height:260px;overflow:auto;font:12px/1.4 ui-monospace,Menlo,monospace;white-space:pre-wrap;word-break:break-word}
  #log{height:260px;min-height:120px;max-height:70vh;resize:none}
  .log-resize-handle{height:24px;margin:2px 0;display:flex;align-items:center;justify-content:center;cursor:ns-resize;touch-action:none;user-select:none;color:var(--muted)}
  .log-resize-handle:after{content:"";width:42px;height:4px;border-radius:99px;background:currentColor;opacity:.55}
  .log-resize-handle:focus-visible{outline:2px solid var(--accent);outline-offset:1px;border-radius:6px}
#gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;padding:0 24px 40px}
.card{position:relative;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--panel);cursor:pointer}
.card img{display:block;width:100%;aspect-ratio:1;object-fit:cover}
 .card small{display:block;padding:6px 8px;color:var(--muted);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
   .card .x{position:absolute;top:4px;right:4px;z-index:2;display:grid;width:30px;height:30px;place-items:center;padding:0;border-radius:50%;background:rgba(0,0,0,.62);color:#fff;border:0}
   .card .source-badge{position:absolute;top:5px;left:5px;display:inline-flex;align-items:center;gap:3px;padding:2px 6px;border-radius:6px;background:rgba(0,0,0,.68);color:#fff;font-size:10px;font-weight:700;letter-spacing:.04em}
   .card .source-badge .ui-icon{width:12px;height:12px}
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
   #nsfw-reveal-modal{width:min(400px,calc(100vw - 32px))}
  #nsfw-unlock-error{min-height:18px;color:var(--bad);font-size:13px}
   #shortcuts-modal{width:min(560px,calc(100vw - 32px));font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;line-height:1.45}
   #shortcuts-modal h2{margin:0 0 8px;font-family:inherit;font-size:13px;letter-spacing:.01em}
   #shortcuts-list{display:grid;grid-template-columns:auto 1fr;gap:7px 12px;margin:12px 0 16px;font-family:inherit;font-size:11px;line-height:1.45}
   #shortcuts-list dt{font-family:inherit;font-size:10px;font-weight:700;white-space:nowrap;color:var(--text)}
   #shortcuts-list dd{margin:0;color:var(--muted);font:inherit}
   @media(max-width:520px){#shortcuts-modal{font-size:10px}#shortcuts-list{grid-template-columns:auto 1fr;gap:7px 9px;font-size:10px}#shortcuts-list dt{font-size:9px}}
  #screen-lock-dialog{width:min(420px,calc(100vw - 32px));text-align:left}
  #screen-lock-dialog h2{margin:0 0 8px;color:var(--text)}
  #screen-lock-dialog p{color:var(--muted)}
  #screen-lock-error{min-height:18px;color:var(--bad);font-size:13px}
  #lb-nsfw{margin:0 0 8px}
  #gallery-delete-selected{background:var(--bad);border-color:var(--bad);color:#fff}
  .gallery-toolbar #gallery-include-favorites-wrap[hidden]{display:none!important}
   .card .favorite-toggle,.card .select-toggle{position:absolute;top:5px;display:grid;width:32px;height:32px;place-items:center;padding:0;border:0;border-radius:8px;background:#000a;color:#fff}
  .card .favorite-toggle{left:5px;color:#fff}
   .card .select-toggle{right:5px}
   .card .favorite-toggle .ui-icon,.card .select-toggle .ui-icon{width:17px;height:17px}
   .card .favorite-toggle[aria-pressed=true] .ui-icon{fill:#ffd43b;color:#ffd43b}
  .card .variant-count{position:absolute;left:8px;bottom:38px;border-radius:10px;padding:2px 7px;background:#000b;color:#fff;font-size:11px}
  .card .tag-badges{display:flex;gap:4px;flex-wrap:wrap;padding:0 8px 7px}
  .tag-badge{font-size:10px;border-radius:99px;padding:2px 7px;background:var(--code);color:var(--muted);max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .card.selected{outline:3px solid var(--accent);outline-offset:1px}
  .card .select-toggle[hidden]{display:none}
  #lb-organize{border-top:1px solid var(--line);padding-top:10px}
  #lb-organize h3{margin:0 0 8px;font-size:13px}
  #lb-organize .org-actions{display:flex;align-items:center;gap:8px}
    #lb-favorite[aria-pressed=true] .ui-icon{fill:#ffd43b;color:#9a6d00}
   #lb-close.modal-close-icon{width:40px;height:40px;padding:0}
  #lb-organize label{font-size:11px;margin:8px 0}
  #lb-organize input{font-size:13px}
  #lb-organize-status{font-size:12px;color:var(--muted)}
  #compare-modal{width:min(1100px,calc(100vw - 32px));max-height:88vh;overflow:auto}
  #compare-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
  .compare-item{min-width:0;border:1px solid var(--line);border-radius:10px;padding:10px}
  .compare-item img{display:block;width:100%;max-height:55vh;object-fit:contain;background:#111;border-radius:6px}
  .compare-item h3{font-size:13px;margin:8px 0 4px}
  .compare-item p{font-size:12px;color:var(--muted);margin:3px 0;overflow-wrap:anywhere}
   .lb-relations{border-top:1px solid var(--line);padding-top:12px}
   .lb-relations[hidden]{display:none}
   .lb-relations h3{margin:0 0 8px;font-size:12px;color:var(--muted)}
   .lb-relation-list{display:flex;flex-wrap:wrap;gap:8px}
  .source-thumb{width:76px;padding:4px!important;background:var(--code)!important;color:var(--text)!important;font-size:10px!important;overflow:hidden}
  .source-thumb img{display:block;width:64px;height:52px;object-fit:cover;border-radius:4px;margin:0 auto 3px}
  .source-thumb span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .history-row{margin-top:8px}
  .history-actions{display:flex;gap:6px}
  .history-prompt{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:left}
  #config-modal .history-icon{display:grid;place-items:center;flex:none;width:40px;min-height:40px;padding:0}
  .history-icon[aria-expanded=true] .ui-icon{transform:rotate(180deg)}
  .history-icon.is-copied,#copy-log.is-copied{color:var(--good);border-color:var(--good)}
  .history-full{margin:6px 0 12px;padding:10px;border:1px solid var(--line);border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;-webkit-user-select:text}
  #manual-copy-text{display:block;resize:vertical;font-size:16px}
  #manual-copy-dialog .buttons{margin-top:12px}
  .clipboard-buffer{position:fixed;top:0;left:0;width:1px;height:1px;margin:0;padding:0;opacity:0;pointer-events:none;font-size:16px}
 #add-images{margin:6px 0;width:100%}
   .edit-image-row{display:flex;align-items:center;gap:8px;margin:6px 0;font-size:12px;color:var(--muted)}
   .edit-image-thumb{width:56px;height:56px;flex:none;object-fit:cover;border-radius:6px;border:1px solid var(--line);background:var(--code)}
   .edit-image-info{flex:1;min-width:0;display:flex;flex-direction:column;gap:3px}
   .edit-image-info span{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
   .edit-image-dimensions{font-size:11px}
   #edit-draft-status{display:block;min-height:16px;margin:4px 0;color:var(--muted);font-size:11px}
 .card:focus-visible{outline:3px solid var(--accent);outline-offset:3px}
  body.lightbox-open{overflow:hidden}
   #lightbox{position:fixed;inset:0;z-index:50;display:flex;align-items:stretch;justify-content:center;gap:16px;padding:68px clamp(16px,4vw,64px) 28px;background:#101019dd;backdrop-filter:blur(14px)}
   #lightbox[hidden]{display:none}
   #lightbox{opacity:1;transition:opacity 180ms ease,display 180ms allow-discrete}
   #lightbox[hidden],#lightbox.is-closing{opacity:0;pointer-events:none}
   @starting-style{#lightbox:not([hidden]){opacity:0}}
    #lightbox:fullscreen{inset:0;flex-direction:row;gap:0;padding:0;background:#000}
  #lightbox:fullscreen::backdrop{background:#000}
    #lightbox:fullscreen figure{width:100vw;height:100vh;height:100dvh;flex:none;border-radius:0;background:#000;box-shadow:none}
    #lightbox:fullscreen #lb-image{width:100vw;height:100vh;height:100dvh;max-width:none;max-height:none;object-fit:contain;border-radius:0}
    #lightbox:fullscreen .lb-image-actions,#lightbox.lightbox-expanded .lb-image-actions{position:fixed;top:max(12px,env(safe-area-inset-top));right:max(12px,env(safe-area-inset-right));z-index:5}
     #lightbox:fullscreen .lb-top,#lightbox:fullscreen .lb-nav,#lightbox:fullscreen #lb-details,#lightbox:fullscreen .lb-actions{display:none}
   #lightbox.lightbox-expanded{inset:0;gap:0;padding:0;background:#000}
    #lightbox.lightbox-expanded figure{width:100vw;height:100vh;height:100dvh;flex:none;border-radius:0;background:#000;box-shadow:none}
    #lightbox.lightbox-expanded #lb-image{width:100vw;height:100vh;height:100dvh;max-width:none;max-height:none;object-fit:contain}
   #lightbox.lightbox-expanded #lb-details,#lightbox.lightbox-expanded .lb-top,#lightbox.lightbox-expanded .lb-nav,#lightbox.lightbox-expanded .lb-actions{display:none}
    #lightbox figure{position:relative;margin:0;flex:1;min-width:0;min-height:0;display:flex;align-items:center;justify-content:center;overflow:hidden;border-radius:20px;background:radial-gradient(ellipse at center,#43414b,#1b1a22 72%);box-shadow:0 20px 60px #0005}
  .lb-image-actions{position:absolute;top:14px;right:14px;display:flex;align-items:center;gap:8px}
   .lb-image-action{display:grid;place-items:center;width:40px;height:40px;padding:0;border:1px solid #ffffff55;border-radius:50%;background:#18182080;color:#fff;backdrop-filter:blur(12px);box-shadow:0 2px 12px #0004}
   .lb-image-action:hover{background:#181820c9}
   .lb-image-action[hidden]{display:none}
    .lb-image-action svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
    #lb-fullscreen .icon-collapse{display:none}
    #lb-fullscreen.is-expanded .icon-expand{display:none}
    #lb-fullscreen.is-expanded .icon-collapse{display:block}
   .lb-fullscreen-hint{padding:5px 9px;border:1px solid #ffffff40;border-radius:999px;background:#18182080;color:#fff;font-size:11px;backdrop-filter:blur(12px)}
   #lb-image{max-width:100%;max-height:100%;object-fit:contain;background:#111;box-shadow:0 12px 45px #0006;user-select:none;-webkit-user-select:none;-webkit-touch-callout:none}
   .card.nsfw-card img{user-select:none;-webkit-user-select:none;-webkit-touch-callout:none}
   #lb-details{width:min(340px,32vw);flex:none;overflow:auto;align-self:stretch;background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:20px;padding:22px;display:flex;flex-direction:column;gap:16px;box-shadow:0 20px 60px #0005}
   #lightbox:not(.show-info) #lb-details{display:none}
   #lightbox:not(.show-info){gap:0}
   #lightbox.show-info figure,#lightbox.show-info .lb-nav{display:none}
   #lightbox.show-info #lb-details{display:flex;width:min(760px,100%);max-width:100%;min-width:0;flex:0 1 760px;max-height:none;align-self:stretch}
   #lightbox figure,#lb-details{opacity:1;translate:0 0;transition:opacity 180ms ease,translate 220ms cubic-bezier(.2,.8,.2,1)}
   @starting-style{#lightbox:not([hidden]) figure,#lightbox.show-info #lb-details{opacity:0;translate:0 12px}}
   #lb-toast{position:absolute;bottom:max(24px,env(safe-area-inset-bottom));left:50%;translate:-50% 0;z-index:6;padding:8px 14px;border:1px solid var(--line);border-radius:999px;background:var(--panel);color:var(--good);box-shadow:0 4px 16px #0005;pointer-events:none}
   #lb-toast:empty{display:none}
    .lb-actions-trigger{display:grid;place-items:center;width:44px;height:44px;padding:0;border:1px solid #ffffff99;border-radius:50%;background:#181820d9;color:#fff;font-size:24px;line-height:1}
   .lb-actions-trigger:hover{background:#181820}
   #lb-actions-modal{width:min(380px,calc(100vw - 32px));max-height:min(80vh,560px);overflow:auto}
   #lb-actions-modal h2{margin:0 44px 14px 0;font-size:18px}
   #lb-actions-list{display:grid;gap:8px}
   #lb-actions-list button{display:flex;align-items:center;gap:12px;width:100%;min-height:48px;padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:var(--panel);color:var(--text);text-align:left;font:inherit}
   #lb-actions-list button:hover{background:var(--code)}
   #lb-actions-list button .ui-icon{width:19px;height:19px;flex:none}
   #lb-actions-list #lb-delete{color:var(--bad)}
   #lb-featured[aria-pressed=true] .ui-icon{fill:#ff6685;color:#ff6685}
    @media(max-width:700px){
      #lb-actions-modal{position:fixed;inset:auto 0 0;margin:0;width:100%;max-width:none;max-height:min(75dvh,560px);padding:24px 18px calc(18px + env(safe-area-inset-bottom));border:1px solid var(--line);border-bottom:0;border-radius:20px 20px 0 0}
      #lb-actions-modal::before{content:"";display:block;width:36px;height:4px;margin:-12px auto 16px;border-radius:99px;background:var(--muted);opacity:.5}
    }
  #lb-details h2{margin:0;font-size:19px;letter-spacing:-.02em}
  #lb-details dl{margin:0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;font-size:13px}
  #lb-prompt-block{grid-column:1/-1;min-width:0}
  #lb-prompt-copy-row{display:flex;align-items:center;gap:8px;min-width:0}
  #lb-copy-prompt{display:inline-flex;align-items:center;gap:5px;width:auto;min-height:28px;margin-left:auto;padding:4px 8px;border-radius:7px;background:var(--code);color:var(--text);font-size:11px;line-height:1.2;white-space:nowrap}
  #lb-copy-prompt .ui-icon{width:14px;height:14px}
  #lb-copy-prompt.is-copied{color:var(--good);border-color:var(--good)}
  #lb-collection{appearance:auto;background:var(--panel)}
  #lb-new-collection-wrap[hidden]{display:none}
 #lb-details dt{font-size:11px;color:var(--muted)}
 #lb-details dd{margin:1px 0 0;overflow-wrap:anywhere}
  #lb-prompt{white-space:pre-wrap;max-height:24vh;overflow:auto;margin:6px 0 0;padding:12px;border:1px solid var(--line);border-radius:12px;background:var(--bg);font-size:13px;line-height:1.5}
 .lb-detail-actions{display:flex;flex-direction:column;gap:8px;margin-top:auto}
 .lb-detail-actions a,.lb-detail-actions button{display:block;text-align:center;text-decoration:none;padding:9px 12px;border:1px solid var(--line);border-radius:8px;background:var(--accent);color:var(--accent-text);font:inherit;cursor:pointer}
   .lb-nav{position:absolute;top:50%;z-index:1;display:grid;place-items:center;flex:none;width:42px;height:42px;border-radius:50%;border:1px solid #ffffff55;background:#15151bcc;color:#fff;line-height:1;padding:0;transform:translateY(-50%)}
  #lb-prev{left:calc(clamp(16px,4vw,64px) + 12px)}#lb-next{right:calc(clamp(16px,4vw,64px) + min(340px,32vw) + 28px)}
 .lb-nav:hover{background:#000c}
  .lb-top{position:absolute;top:18px;left:clamp(16px,4vw,64px);right:clamp(16px,4vw,64px);display:flex;align-items:center;gap:12px;color:#fff;font-size:13px}
  .lb-top .grow{flex:1}
  .lb-top button,.lb-count-pill{border-radius:999px;border:1px solid #ffffff3d;background:#25242bcc;color:#fff;padding:7px 13px;font-size:12px}
   .lb-fullscreen-hint kbd{padding:1px 4px;border:1px solid #ffffff66;border-radius:4px;font:inherit}
 .lb-actions{position:absolute;bottom:18px;left:50%;transform:translateX(-50%);display:flex;gap:10px}
 .lb-actions button{background:#fff;color:#111;border-color:#fff}
  .header-actions{margin-left:auto;display:flex;align-items:center;gap:12px}
  #avg{font-size:13px;color:var(--muted)}
     #stats-button.header-icon-button,#config-button.header-icon-button,#shortcuts-button.header-icon-button{display:grid;width:36px;height:36px;padding:0;place-items:center;border-radius:50%}
     #stats-button.header-icon-button .ui-icon,#config-button.header-icon-button .ui-icon,#shortcuts-button.header-icon-button .ui-icon{width:19px;height:19px}
 #api-docs-link{display:grid;width:36px;height:36px;padding:0;place-items:center;border:1px solid var(--line);border-radius:50%;background:var(--panel)}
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
        input,textarea,select{font-size:16px!important}
        #prompt-vault-open{right:16px;bottom:16px;width:54px;height:54px}
       #prompt-vault-modal{padding:16px}
       #prompt-vault-list{max-height:48vh}
      main{padding:16px}
      .generation-dialog-shell{padding-bottom:env(safe-area-inset-bottom)}
      .generation-dialog-header{grid-template-columns:42px 1fr 42px;min-height:76px;padding:16px 14px 8px}
      .generation-dialog-header .sheet-handle{position:absolute;top:7px;left:50%;display:block;width:42px;height:4px;border-radius:99px;background:var(--muted);opacity:.45;transform:translateX(-50%)}
      .generation-dialog-header h2{font-size:17px}
      #generation-close{width:38px;height:38px}
      #generation-main{grid-template-columns:minmax(0,1fr);padding:12px 12px 18px}
      #generation-panel{padding:16px 14px;border-radius:16px}
      .generation-actions{grid-template-columns:minmax(0,1fr) auto;gap:8px;margin:12px -14px -16px;padding:10px 14px calc(10px + env(safe-area-inset-bottom))}
       .generation-actions button{min-width:0;padding:9px 8px;font-size:13px}
       #collection-add-open{padding:5px 9px;font-size:12px}
       #generation-modal.keyboard-open{inset:auto 0 auto;top:var(--generation-vv-top,0px);height:var(--generation-vv-height,94dvh);max-height:var(--generation-vv-height,94dvh);border-radius:18px 18px 0 0}
       #generation-modal.keyboard-open .generation-dialog-shell{height:100%;overflow-y:auto;overscroll-behavior:contain}
       #generation-modal.keyboard-open .generation-dialog-header{min-height:54px;padding:8px 14px}
       #generation-modal.keyboard-open .generation-dialog-header .sheet-handle{display:none}
       #generation-modal.keyboard-open #generation-main{padding:8px 10px 0}
       #generation-modal.keyboard-open #generation-panel{padding:10px;border-radius:12px}
       #generation-modal.keyboard-open #prompt{min-height:88px;max-height:28vh;padding:10px}
       #generation-modal.keyboard-open .generation-actions{position:sticky;bottom:0;grid-template-columns:1fr;margin:8px -10px -10px;padding:6px 10px calc(6px + env(safe-area-inset-bottom))}
       #generation-modal.keyboard-open .collection-field,#generation-modal.keyboard-open #stop,#generation-modal.keyboard-open #collection-selection{display:none}
       #generation-modal.keyboard-open #go{min-height:40px;padding:7px 12px}
       #generation-modal.keyboard-open #generation-result{display:none}
         #generation-modal.is-generating.show-details{height:100dvh;max-height:100dvh}
       #generation-modal.is-generating.show-details .generation-dialog-shell{height:100%;overflow-y:auto}
        #generation-modal.is-generating.show-details #generation-main{display:block;padding:18px 10px 18px}
       #generation-modal.is-generating.show-details #generation-running{top:76px;padding:10px}
       #generation-modal.is-generating.show-details #generation-result{padding:10px}
       #generation-modal.is-generating.show-details #generation-result details{margin-top:10px}
        #generation-modal.is-generating #generation-running-copy{flex:1 1 100%;min-width:0}
         #generation-modal.is-generating #generation-running{flex-wrap:wrap;row-gap:14px;padding:12px 12px calc(24px + env(safe-area-inset-bottom))}
         #generation-modal.is-generating #generation-running-meta{justify-content:space-between;gap:8px;width:100%}
         #generation-modal.is-generating #generation-running-label{flex:1 1 auto;min-width:0}
        #generation-running-label{font-size:14px}
        #generation-running-actions{
          display:grid;grid-template-columns:repeat(3,minmax(0,1fr));align-items:stretch;
           width:100%;gap:8px;margin-top:2px
         }
         #generation-new-toggle span{display:none}
         #generation-running-actions #generation-running-cancel{white-space:normal;font-size:12px;padding-left:6px;padding-right:6px}
         #generation-running-actions button{
           flex:none;min-width:0;min-height:46px;padding:8px 10px;font-size:13px;white-space:nowrap
        }
        #generation-details-toggle{gap:5px}
        #generation-details-toggle .ui-icon{width:17px;height:17px;flex:none}
        #generation-modal.is-complete #generation-main{padding:12px 10px 18px}
        #generation-modal.is-complete #generation-result{gap:10px}
        #generation-modal.is-complete #generation-result #result-preview{min-height:120px}
        #generation-modal.is-complete #preview{max-height:52dvh}
        #generation-success{padding:10px 12px}
        #generation-success strong{font-size:14px}
      #generation-result{padding:14px}
      header{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:8px 12px;padding:12px 16px}
    header h1{grid-column:1;grid-row:1;min-width:0;font-size:17px;line-height:1.2;white-space:nowrap}
    #state{grid-column:2;grid-row:1;justify-self:end;white-space:nowrap}
    .header-actions{grid-column:1/-1;grid-row:2;width:100%;margin-left:0;gap:8px}
    #avg{margin-right:auto;font-size:12px;white-space:nowrap}
        #config-button.header-icon-button,#shortcuts-button.header-icon-button{padding:0}
    #gallery-filters>summary{padding:10px 12px}
      #lightbox{flex-direction:column;align-items:stretch;gap:10px;padding:58px 12px 12px}
     #lightbox figure{flex:1 1 auto;min-height:30vh;border-radius:16px}
    #lb-image{max-height:100%;max-width:100%}
     #lightbox:not(:fullscreen) .lb-image-actions{position:absolute;top:12px;right:12px;z-index:2;display:flex;gap:8px}
     #lightbox.lightbox-expanded .lb-image-actions{position:fixed;top:max(12px,env(safe-area-inset-top));right:max(12px,env(safe-area-inset-right));z-index:5}
    #lightbox:not(:fullscreen) .lb-image-action{width:44px;height:44px;background:#181820d9;border-color:#ffffff99}
    #lightbox:not(:fullscreen) .lb-fullscreen-hint{display:inline-flex;align-items:center;gap:5px}
       #lb-details{width:auto;flex:0 1 42vh;min-height:160px;max-height:44vh;align-self:stretch;overflow-y:auto;overscroll-behavior:contain;padding:16px;border-radius:16px}
       #lightbox.show-info{justify-content:stretch;padding:58px 12px 12px}
       #lightbox.show-info #lb-details{width:100%;min-height:0;max-height:none;flex:1;padding:18px;border-radius:16px}
   #lb-details dl{grid-template-columns:repeat(2,minmax(0,1fr))}
   #lb-prompt{max-height:8vh}
    .lb-nav{top:30%;width:40px;height:40px}
    #lb-prev{left:20px}#lb-next{right:20px}
     .lb-actions{display:none}
  }
  @media(max-width:340px){
    header{gap:8px;padding:10px 12px}
    header h1{font-size:15px}
    #state{font-size:12px}
    #avg{font-size:11px}
        #config-button.header-icon-button,#shortcuts-button.header-icon-button{padding:0}
  }
  @media(max-width:360px){
    .panel>.buttons{flex-wrap:wrap}
    .panel>.buttons button{min-width:0}
    .panel>.buttons .primary{flex:1 1 100%}
  }
.ok{color:var(--good)}.err{color:var(--bad)}
</style></head><body>
<svg class="icon-sprite" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
 <symbol id="lucide-image-plus" viewBox="0 0 24 24">
  <path d="M16 5h6"/><path d="M19 2v6"/>
  <path d="M21 11.5V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7.5"/>
  <path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/><circle cx="9" cy="9" r="2"/>
 </symbol>
 <symbol id="lucide-folder-open" viewBox="0 0 24 24">
  <path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>
 </symbol>
 <symbol id="lucide-sparkles" viewBox="0 0 24 24">
  <path d="M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z"/>
  <path d="M20 2v4"/><path d="M22 4h-4"/><circle cx="4" cy="20" r="2"/>
 </symbol>
 <symbol id="lucide-lock-keyhole" viewBox="0 0 24 24">
  <circle cx="12" cy="16" r="1"/><rect x="3" y="10" width="18" height="12" rx="2"/>
  <path d="M7 10V7a5 5 0 0 1 10 0v3"/>
 </symbol>
 <symbol id="lucide-trash" viewBox="0 0 24 24">
  <path d="M10 11v6"/><path d="M14 11v6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/>
  <path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
 </symbol>
 <symbol id="lucide-eye" viewBox="0 0 24 24">
  <path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/>
  <circle cx="12" cy="12" r="3"/>
 </symbol>
 <symbol id="lucide-eye-off" viewBox="0 0 24 24"><path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><path d="m3 3 18 18"/></symbol>
 <symbol id="lucide-x" viewBox="0 0 24 24"><path d="m18 6-12 12"/><path d="m6 6 12 12"/></symbol>
 <symbol id="lucide-circle-help" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.82 1c0 2-3 3-3 3"/><path d="M12 17h.01"/></symbol>
 <symbol id="lucide-settings" viewBox="0 0 24 24"><path d="M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915"/><circle cx="12" cy="12" r="3"/></symbol>
 <symbol id="lucide-keyboard" viewBox="0 0 24 24"><rect x="2" y="5" width="20" height="14" rx="2"/><path d="M6 9h.01M10 9h.01M14 9h.01M18 9h.01M8 13h.01M12 13h.01M16 13h.01M7 16h10"/></symbol>
 <symbol id="lucide-plus" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></symbol>
 <symbol id="lucide-download" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/></symbol>
 <symbol id="lucide-maximize" viewBox="0 0 24 24"><path d="M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m13-5v3a2 2 0 0 1-2 2h-3"/></symbol>
 <symbol id="lucide-minimize" viewBox="0 0 24 24"><path d="M8 3v5H3m13-5v5h5M3 16h5v5m13-5h-5v5"/></symbol>
 <symbol id="lucide-chevron-left" viewBox="0 0 24 24"><path d="m15 18-6-6 6-6"/></symbol>
 <symbol id="lucide-chevron-right" viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"/></symbol>
 <symbol id="lucide-chevron-down" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></symbol>
 <symbol id="lucide-arrow-up" viewBox="0 0 24 24"><path d="m5 12 7-7 7 7"/><path d="M12 19V5"/></symbol>
 <symbol id="lucide-arrow-down" viewBox="0 0 24 24"><path d="M12 5v14"/><path d="m19 12-7 7-7-7"/></symbol>
 <symbol id="lucide-refresh-cw" viewBox="0 0 24 24"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></symbol>
 <symbol id="lucide-gauge" viewBox="0 0 24 24"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></symbol>
  <symbol id="lucide-star" viewBox="0 0 24 24"><path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2-5.6-3-5.6 3 1.1-6.2L3 9.6l6.2-.9L12 3Z"/></symbol>
  <symbol id="lucide-heart" viewBox="0 0 24 24"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78Z"/></symbol>
 <symbol id="lucide-layout-grid" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></symbol>
 <symbol id="lucide-images" viewBox="0 0 24 24"><path d="M2 7V5a2 2 0 0 1 2-2h13"/><rect x="5" y="6" width="17" height="15" rx="2"/><circle cx="10" cy="11" r="1.5"/><path d="m22 16-5-5L8 20"/></symbol>
 <symbol id="lucide-check" viewBox="0 0 24 24"><path d="m20 6-11 11-5-5"/></symbol>
 <symbol id="lucide-pencil" viewBox="0 0 24 24"><path d="m16 4 4 4"/><path d="M4 20h4l11-11a2.8 2.8 0 0 0-4-4L4 16v4Z"/></symbol>
 <symbol id="lucide-history" viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/></symbol>
 <symbol id="lucide-hard-drive" viewBox="0 0 24 24"><path d="M22 12H2"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11Z"/><path d="M6 16h.01M10 16h.01"/></symbol>
  <symbol id="lucide-key-round" viewBox="0 0 24 24"><circle cx="7.5" cy="15.5" r="5.5"/><path d="m21 2-9.6 9.6"/><path d="m15.5 7.5 3 3L22 7l-3-3"/></symbol>
  <symbol id="lucide-clipboard-copy" viewBox="0 0 24 24"><rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/></symbol>
  <symbol id="lucide-chart-column-increasing" viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></symbol>
  <symbol id="lucide-bell" viewBox="0 0 24 24"><path d="M18 8a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9"/><path d="M10 21h4"/></symbol>
 <symbol id="lucide-book-open" viewBox="0 0 24 24"><path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3H3z"/></symbol>
</svg>
  <header><h1>Local Image Studio</h1><button id="state" type="button" aria-controls="generation-modal" aria-haspopup="dialog" aria-label="Open generation form">idle</button><div class="header-actions"><span id="avg"></span><button id="stats-button" class="header-icon-button" type="button" aria-label="Statistics" title="Statistics"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-chart-column-increasing"/></svg></button><button id="shortcuts-button" class="header-icon-button" type="button" aria-label="Keyboard shortcuts" title="Keyboard shortcuts"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-keyboard"/></svg></button><button id="config-button" class="header-icon-button" type="button" aria-label="Configuration" title="Configuration"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-settings"/></svg></button><a id="api-docs-link" class="header-icon-button" href="/api/docs" aria-label="API documentation" title="API documentation"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-book-open"/></svg></a></div></header>
<dialog id="generation-modal" aria-labelledby="generation-title">
  <div class="generation-dialog-shell">
  <div class="generation-dialog-header"><span class="sheet-handle" aria-hidden="true"></span><button id="generation-close" type="button" aria-label="Close generation" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button><h2 id="generation-title">Generate image</h2></div>
   <section id="generation-section">
  <div id="generation-running" role="status" aria-live="polite">
    <div id="generation-running-copy">
      <div id="generation-running-meta"><strong id="generation-running-label">Generation in progress</strong><span id="generation-running-elapsed">Generating · 0s</span></div>
     <span id="generation-running-detail">Preparing…</span>
     <div id="generation-running-track" role="progressbar" aria-label="Generation progress" aria-valuemin="0" aria-valuemax="100">
       <div id="generation-running-fill"></div>
     </div>
   </div>
    <div id="generation-running-actions">
       <button id="generation-details-toggle" type="button" aria-label="Show generation details" aria-expanded="false" aria-controls="generation-result"><span>Details</span><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-chevron-down"/></svg></button>
      <button id="generation-new-toggle" type="button" aria-label="Write another generation" aria-expanded="false" aria-pressed="false" aria-controls="generation-main"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-plus"/></svg><span>New generation</span></button>
       <button id="generation-running-cancel" type="button">Cancel generation</button>
    </div>
 </div>
   <div id="generation-queue" hidden>
     <div id="generation-queue-title">Up next</div>
     <div id="generation-queue-list"></div>
   </div>
 <main id="generation-main">
<section id="generation-panel" class="panel">
   <div class="model-field-label"><span class="field-title">Model<button class="info-button" type="button" data-info="model" aria-label="About model selection"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span></div><select id="model" hidden tabindex="-1" aria-hidden="true"></select><div id="model-picker" class="model-picker"><button id="model-picker-trigger" type="button" aria-haspopup="listbox" aria-expanded="false" aria-controls="model-picker-popup"><span id="model-picker-current">Choose a model</span><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-chevron-down"/></svg></button><div id="model-picker-popup" hidden><div id="model-family-filters" role="group" aria-label="Filter models by family"></div><button id="model-search-toggle" type="button" aria-expanded="false" aria-controls="model-search"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-search"/></svg><span>Search models</span></button><input id="model-search" type="search" placeholder="Search models…" aria-label="Search models" hidden><div id="model-options" role="listbox" aria-label="Available image models"></div><section id="model-details-panel" hidden aria-labelledby="model-details-title"><button id="model-details-back" class="model-details-back" type="button"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-chevron-left"/></svg><span>Back to models</span></button><h3 id="model-details-title"></h3><div id="model-details-content"></div><div id="model-detail-links"></div></section></div></div>
  <p id="model-picker-status" role="status" aria-live="polite"></p>
   <button id="failed-generations-open" class="failed-generations-open" type="button"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-history"/></svg><span>Failed generations</span></button>
  <div id="warn"></div>
  <div id="editwrap" style="display:none"><div class="reference-heading"><span class="field-title"><span id="reference-label">Reference images</span><button class="info-button" type="button" data-info="image" aria-label="About Reference images"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span><span id="image-count">0/20</span></div><button id="add-images" type="button" aria-label="Add reference images"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-plus"/></svg><span>Add</span></button><small id="image-limit-note" style="display:block">Optional for Qwen; required for mflux editing. Up to 20 images, 20 MB combined.</small><small id="edit-draft-status" role="status"></small><div id="selected-images"></div></div>
  <label><span class="field-title">Prompt<button class="info-button" type="button" data-info="prompt" aria-label="About Prompt"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span><textarea id="prompt" rows="6" placeholder="What do you want to see?"></textarea></label>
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
   <button id="advanced-toggle" type="button" aria-expanded="false" aria-controls="advanced-options"><span>Advanced settings</span><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-chevron-down"/></svg></button>
  <div id="advanced-options" hidden>
    <div id="size-custom" class="size-custom" hidden>
      <label>Width<input id="w" type="number" step="16" min="256" max="2048"></label>
      <label>Height<input id="h" type="number" step="16" min="256" max="2048"></label>
    </div>
     <div class="row">
       <label><span class="field-title">Steps<button class="info-button" type="button" data-info="steps" aria-label="About Steps"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span><input id="steps" type="number" min="1" max="200" placeholder="default"></label>
     </div>
     <label id="image-strength-wrap" hidden><span class="field-title">Image strength<button class="info-button" type="button" data-info="image-strength" aria-label="About image strength"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span><input id="image-strength" type="number" min="0" max="1" step="0.05" placeholder="CLI default: 0.4" inputmode="decimal"><small>Optional · leave blank to use mflux’s default (0.4).</small></label>
     <div id="offload-wrap" class="offload-control" hidden><div class="offload-copy"><label id="offload-title" class="offload-title" for="offload">Offload model weights to RAM</label><small id="offload-note" class="offload-note">Use the model’s default unless memory requires a change.</small></div><label class="offload-switch"><input id="offload" type="checkbox" role="switch" aria-labelledby="offload-title" aria-describedby="offload-note"><span class="offload-switch-track" aria-hidden="true"></span></label></div>
    <div class="row2">
      <label><span class="field-title">Seed (blank = random)<button class="info-button" type="button" data-info="seed" aria-label="About Seed"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span><input id="seed" type="number" min="0"></label>
       <label id="cfgwrap" style="display:none"><span class="field-title">CFG<button class="info-button" type="button" data-info="cfg" aria-label="About CFG"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button><small class="cfg-default-note">Studio default: 4</small></span><span id="cfg-value-label" class="cfg-value-label">4</span><input id="cfg-range" type="range" min="0" max="10" step="0.5" value="4" aria-label="CFG scale"><span class="cfg-range-labels"><span>0 · Low guidance</span><span>10 · High guidance</span></span><span class="cfg-custom-label">Custom value</span><input id="cfg" type="number" step="0.5" min="0" max="30" value="4" inputmode="decimal" aria-label="Custom CFG value"></label>
    </div>
    <label id="negwrap" style="display:none"><span class="field-title">Negative prompt<button class="info-button" type="button" data-info="negative" aria-label="About Negative prompt"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span><textarea id="neg" rows="2"></textarea></label>
    <label><span class="field-title">Extra args (optional)<button class="info-button" type="button" data-info="extra" aria-label="About Extra args"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-circle-help"/></svg></button></span><input id="extra" placeholder="e.g. --lora-model-dir ~/loras"></label>
   </div>
   <input id="generation-collection" type="hidden">
     <div class="generation-actions"><div class="generation-action-utilities"><div class="collection-field"><button id="collection-add-open" type="button" aria-haspopup="dialog" aria-expanded="false" aria-controls="generation-collection-popover"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-plus"/></svg><span id="collection-action-label">Add to collection</span></button><div id="generation-collection-popover" role="dialog" aria-label="Choose collection" hidden><label for="generation-collection-search">Search collections<input id="generation-collection-search" type="search" placeholder="Search collections…"></label><div id="generation-collection-list"></div><label for="generation-collection-new">New collection<input id="generation-collection-new" maxlength="64" placeholder="Collection name"></label><div class="buttons"><button id="generation-collection-use" type="button" class="primary">Use</button><button id="generation-collection-clear" type="button">Clear</button></div></div></div><button id="reset-form" type="button">Reset</button></div><button id="go" class="primary" type="button">Generate</button><button id="stop" type="button" disabled>Cancel</button><span id="collection-selection" hidden></span><p id="generation-duration-estimate" role="status" aria-live="polite">Loading generation estimate…</p></div>
</section>
  <section id="generation-result" class="result">
   <div id="generation-success" role="status" aria-live="polite"><strong>Generation complete</strong><button id="generation-again" type="button">Generate another</button></div>
   <div class="result-status">
   <div id="track" role="progressbar" aria-label="Generation progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div id="bar"></div></div><div id="ptext" aria-live="polite"></div>
   <section id="snapshot" aria-live="polite">
     <h3 id="snapshot-title"></h3>
     <div id="snapshot-summary"></div>
     <div id="snapshot-prompt"></div>
     <div id="snapshot-images"></div>
    </section>
        <details id="generation-log-details"><summary><span class="log-toolbar"><span>Log</span><button id="copy-log" type="button">Copy log</button></span></summary><pre id="log">Nothing running.</pre><div id="log-resize-handle" class="log-resize-handle" role="separator" aria-orientation="horizontal" aria-label="Resize log panel" aria-valuemin="120" aria-valuemax="700" aria-valuenow="260" tabindex="0"></div></details>
  </div>
  <div id="result-preview" aria-live="polite" hidden>
    <div id="preview-skeleton" hidden><span id="preview-skeleton-label">Preparing image…</span></div>
    <img id="preview" alt="Generated image">
    <div id="preview-state" hidden></div>
  </div>
 </section>
</main>
  </section>
 </div>
</dialog>
<input id="image" type="file" accept="image/png,image/jpeg,image/webp" multiple hidden>
 <dialog id="model-info-modal" aria-labelledby="model-info-title"><button id="model-info-close" class="modal-close-icon" type="button" aria-label="Close model details" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button><h2 id="model-info-title"></h2><div id="model-info-details"></div><div id="model-info-links"></div></dialog>
 <dialog id="info-modal" aria-labelledby="info-title"><button id="info-close" class="modal-close-icon" type="button" aria-label="Close information" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button><h2 id="info-title"></h2><p id="info-text"></p></dialog>
 <dialog id="manual-copy-dialog" aria-labelledby="manual-copy-title" aria-describedby="manual-copy-help">
   <button class="modal-close-icon" type="button" data-close-dialog aria-label="Close manual copy" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
   <h2 id="manual-copy-title">Copy manually</h2>
   <p id="manual-copy-help">This browser blocked automatic copying. Touch and hold the text, then choose Select All and Copy, or use your keyboard’s copy shortcut.</p>
   <textarea id="manual-copy-text" rows="6" readonly aria-label="Text to copy"></textarea>
   <div class="buttons"><button id="manual-copy-select" type="button">Select all</button></div>
 </dialog>
 <dialog id="model-picker-modal" aria-labelledby="model-picker-title">
   <div class="model-picker-dialog-shell">
     <div class="model-picker-dialog-header">
       <h2 id="model-picker-title">Choose a model</h2>
       <button id="model-picker-close" class="modal-close-icon" type="button" aria-label="Close model selector" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
     </div>
     <div id="model-picker-modal-content"></div>
   </div>
 </dialog>
 <dialog id="error-dialog" aria-labelledby="error-title"><button class="modal-close-icon" type="button" data-close-dialog aria-label="Close error message" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button><h2 id="error-title">Something went wrong</h2><p id="error-message"></p><div id="error-actions"><span id="error-copy-status" role="status" aria-live="polite"></span><button id="error-copy" type="button" aria-label="Copy error details" title="Copy error details"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-clipboard-copy"/></svg></button><button id="error-close" type="button" class="primary">OK</button></div></dialog>
<dialog id="failed-generations-modal" aria-labelledby="failed-generations-title"><button id="failed-generations-close" class="modal-close-icon" type="button" aria-label="Close failed generations" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button><h2 id="failed-generations-title">Failed generations</h2><p class="failed-generations-note">The latest failed generations. Click one to load it back into the generation form and edit it, retry it as-is, or retry it with lower memory load (smaller size, offload on when supported).</p><div id="failed-generations-list"></div><p id="failed-generations-status" role="status" aria-live="polite"></p></dialog>
<dialog id="stats-modal" aria-labelledby="stats-title"><button id="stats-close" class="modal-close-icon" type="button" aria-label="Close statistics" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button><h2 id="stats-title">Run statistics</h2><div id="stats-body"></div><section id="machine-stats"><h3>Machine</h3><p id="machine-loading">Loading machine information…</p><dl id="machine-values"></dl></section></dialog>
 <dialog id="config-modal" aria-labelledby="config-title">
  <div class="config-header">
    <div class="config-heading"><h2 id="config-title">Studio configuration</h2><button id="config-close" class="modal-close-icon" type="button" aria-label="Close configuration" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
   <div class="config-tabs" role="tablist" aria-label="Configuration sections">
     <button id="config-tab-appearance" class="config-tab" type="button" role="tab" aria-selected="true" aria-controls="config-panel-appearance" tabindex="0"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-settings"/></svg>Appearance</button>
     <button id="config-tab-history" class="config-tab" type="button" role="tab" aria-selected="false" aria-controls="config-panel-history" tabindex="-1"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-history"/></svg>Recent prompts</button>
      <button id="config-tab-models" class="config-tab" type="button" role="tab" aria-selected="false" aria-controls="config-panel-models" tabindex="-1"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-hard-drive"/></svg>Models &amp; disk</button>
      <button id="config-tab-token" class="config-tab" type="button" role="tab" aria-selected="false" aria-controls="config-panel-token" tabindex="-1"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-key-round"/></svg>Hugging Face</button>
      <button id="config-tab-notifications" class="config-tab" type="button" role="tab" aria-selected="false" aria-controls="config-panel-notifications" tabindex="-1"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-bell"/></svg>Notifications</button>
    </div>
  </div>
    <div class="config-panels">
    <section id="config-panel-appearance" class="config-panel" role="tabpanel" aria-labelledby="config-tab-appearance">
     <section class="config-section" aria-labelledby="theme-title">
       <h3 id="theme-title">Appearance</h3>
       <label for="theme-select">Theme<select id="theme-select"><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select></label>
     </section>
    </section>
    <section id="config-panel-history" class="config-panel" role="tabpanel" aria-labelledby="config-tab-history" hidden>
     <section class="config-section" aria-labelledby="history-title">
       <h3 id="history-title">Recent prompts</h3>
       <div class="buttons"><button id="clearhistory" type="button">Clear all</button></div>
       <div id="history"></div>
     </section>
    </section>
    <section id="config-panel-models" class="config-panel" role="tabpanel" aria-labelledby="config-tab-models" hidden>
      <section class="config-section" aria-labelledby="model-visibility-title">
       <h3 id="model-visibility-title">Models shown in generation form</h3>
       <p>Only checked models appear in the generation form model picker. You can also hide a model with the eye-off button in the picker. Changes save immediately and apply on this studio for everyone.</p>
       <div id="model-visibility-list"></div>
       <p id="model-visibility-status" role="status" aria-live="polite"></p>
      </section>
     <section class="config-section" aria-labelledby="storage-summary">
       <div id="storage-heading-row"><h3 id="storage-summary">Models &amp; disk</h3><button id="copy-model-inventory" type="button" disabled><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-clipboard-copy"/></svg>Copy model list as Markdown</button></div>
       <p id="storage-note">Loading model storage…</p>
       <p id="model-inventory-status" role="status" aria-live="polite"></p>
       <div id="storage-content"></div>
     </section>
    </section>
     <section id="config-panel-token" class="config-panel" role="tabpanel" aria-labelledby="config-tab-token" hidden>
     <section class="config-section" aria-labelledby="hf-token-title">
       <h3 id="hf-token-title">Hugging Face token</h3>
       <p>Optional. Saved only in this browser and sent with generation requests so Hugging Face downloads can use your account.</p>
       <label for="hf-token">Access token<input id="hf-token" type="password" autocomplete="off" placeholder="hf_…" spellcheck="false"></label>
       <div class="buttons"><button id="hf-token-save" type="button">Save token</button><button id="hf-token-remove" type="button">Remove token</button><span id="hf-token-status" role="status"></span></div>
      </section>
     </section>
     <section id="config-panel-notifications" class="config-panel" role="tabpanel" aria-labelledby="config-tab-notifications" hidden>
      <section class="config-section" aria-labelledby="notifications-title">
       <h3 id="notifications-title">Generation notifications</h3>
       <p>Choose one or both channels. Alerts are sent when a generation completes, fails, or is cancelled.</p>
       <div class="notification-channel">
        <label class="notification-channel-toggle" for="notify-telegram-enabled"><input id="notify-telegram-enabled" type="checkbox">Telegram</label>
        <div class="notification-fields">
         <label for="notify-telegram-token" class="wide">Bot token<input id="notify-telegram-token" type="password" autocomplete="new-password" placeholder="Enter bot token"></label>
         <label for="notify-telegram-chat">Chat ID<input id="notify-telegram-chat" type="text" autocomplete="off" placeholder="e.g. 123456789"></label>
         <div class="buttons wide"><button id="notify-settings-save" type="button">Save settings</button><button id="notify-telegram-test" type="button">Test Telegram</button><button id="notify-telegram-remove" type="button">Clear token</button><span id="notify-telegram-token-status" class="notification-note"></span></div>
        </div>
       </div>
       <div class="notification-channel">
        <label class="notification-channel-toggle" for="notify-email-enabled"><input id="notify-email-enabled" type="checkbox">Email (SMTP)</label>
        <div class="notification-fields">
         <label for="notify-smtp-host">Outgoing mail server<input id="notify-smtp-host" type="text" autocomplete="off" placeholder="smtp.example.com"></label>
         <label for="notify-smtp-port">Port<input id="notify-smtp-port" type="number" min="1" max="65535" value="587"></label>
         <label for="notify-smtp-security">Connection security<select id="notify-smtp-security"><option value="starttls">STARTTLS</option><option value="ssl">SSL/TLS</option><option value="none">None</option></select></label>
         <label for="notify-smtp-username">Username (optional)<input id="notify-smtp-username" type="text" autocomplete="username"></label>
         <label for="notify-smtp-password">Password<input id="notify-smtp-password" type="password" autocomplete="new-password" placeholder="Enter SMTP password"></label>
         <label for="notify-email-from">From address<input id="notify-email-from" type="email" autocomplete="email" placeholder="studio@example.com"></label>
         <label for="notify-email-to" class="wide">Send alerts to<input id="notify-email-to" type="email" autocomplete="email" placeholder="you@example.com"></label>
         <div class="buttons wide"><button id="notify-email-test" type="button">Save &amp; test email</button><button id="notify-email-remove" type="button">Clear password</button><span id="notify-smtp-password-status" class="notification-note"></span></div>
        </div>
       </div>
       <p id="notification-settings-status" role="status" aria-live="polite"></p>
       <p class="notification-note">Credentials are saved on this studio and are never sent back to the browser. Leave a password field blank to keep its saved value.</p>
      </section>
     </section>
   </div>
  </dialog>
  <dialog id="prompt-vault-modal" aria-labelledby="prompt-vault-heading">
    <div class="config-heading"><h2 id="prompt-vault-heading">Prompt vault</h2><button id="prompt-vault-close" class="modal-close-icon" type="button" aria-label="Close prompt vault" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
   <p>Saved on this studio and shared with browsers connected to it.</p>
   <form id="prompt-vault-form">
     <label for="prompt-vault-name">Idea title (optional)<input id="prompt-vault-name" maxlength="120" placeholder="e.g. Rain-soaked neon market"></label>
     <label for="prompt-vault-text">Prompt idea<textarea id="prompt-vault-text" maxlength="20000" rows="5" required placeholder="Write a prompt to save for later…"></textarea></label>
     <div id="prompt-vault-actions"><button id="prompt-vault-save" class="primary" type="submit">Save idea</button><span id="prompt-vault-status" role="status"></span></div>
   </form>
   <label for="prompt-vault-search">Search saved ideas<input id="prompt-vault-search" type="search" placeholder="Search titles and prompts…"></label>
   <div id="prompt-vault-list"></div>
   <p id="prompt-vault-empty" hidden>No saved ideas yet. Add one above, or open the vault while a prompt is in the editor to start with that prompt.</p>
  </dialog>
  <dialog id="mini-apps-modal" aria-labelledby="mini-apps-heading">
     <div class="config-heading"><h2 id="mini-apps-heading">Mini apps</h2><button id="mini-apps-close" class="modal-close-icon" type="button" aria-label="Close Mini apps" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
      <ul id="mini-app-list">
        <li><button id="mini-app-generation" class="mini-app-option" type="button"><span class="mini-app-icon" aria-hidden="true"><svg class="ui-icon" viewBox="0 0 24 24"><use href="#lucide-image-plus"/></svg></span><span class="mini-app-option-content"><strong>Generate image</strong><small>Write a prompt and create an image</small><span id="mini-app-generation-status" class="mini-app-status" hidden></span><span id="mini-app-generation-progress" class="mini-app-progress" role="progressbar" aria-label="Image generation progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" hidden><span id="mini-app-generation-progress-fill" class="mini-app-progress-fill"></span></span></span></button></li>
        <li><button id="mini-app-assets" class="mini-app-option" type="button"><span class="mini-app-icon" aria-hidden="true"><svg class="ui-icon" viewBox="0 0 24 24"><use href="#lucide-folder-open"/></svg></span><span><strong>Assets</strong><small>Browse uploaded reference images</small></span></button></li>
        <li><button id="mini-app-webp" class="mini-app-option" type="button"><span class="mini-app-icon" aria-hidden="true"><svg class="ui-icon" viewBox="0 0 24 24"><use href="#lucide-images"/></svg></span><span><strong>Convert to WebP</strong><small>Compress PNG/JPEG images and download the results</small><span id="mini-app-webp-status" class="mini-app-status" hidden></span></span></button></li>
        <li><button id="mini-app-prompts" class="mini-app-option" type="button"><span class="mini-app-icon" aria-hidden="true"><svg class="ui-icon" viewBox="0 0 24 24"><use href="#lucide-sparkles"/></svg></span><span><strong>Prompt ideas</strong><small>Save and reuse ideas from your prompt vault</small></span></button></li>
        <li><button id="mini-app-lock" class="mini-app-option" type="button"><span class="mini-app-icon" aria-hidden="true"><svg class="ui-icon" viewBox="0 0 24 24"><use href="#lucide-lock-keyhole"/></svg></span><span><strong>Lock screen</strong><small>Hide the studio while you step away</small></span></button></li>
     </ul>
   </dialog>
    <dialog id="webp-converter-modal" aria-labelledby="webp-converter-heading">
      <div class="config-heading"><h2 id="webp-converter-heading">Convert to WebP</h2><button id="webp-converter-close" class="modal-close-icon" type="button" aria-label="Close WebP converter" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
      <button id="webp-converter-back" class="webp-back" type="button">← Back</button>
      <div id="webp-converter-content">
        <p class="webp-intro">Conversion uses the selected media in the shared library. Originals are unchanged; converted files are downloads, not added to the gallery.</p>
        <p id="webp-install-note" role="status" aria-live="polite" hidden></p>
        <p id="webp-file-summary" aria-live="polite">No images selected.</p>
       <button id="webp-change-selection" type="button">Change selection</button>
     <div id="webp-settings">
       <label for="webp-mode">Encoding mode<select id="webp-mode"><option value="auto">Automatic — keep the smaller result</option><option value="lossless">Lossless only</option><option value="lossy">Lossy only</option></select></label>
       <label for="webp-quality">Lossy quality (0–100)<input id="webp-quality" type="number" min="0" max="100" step="1" value="90"></label>
       <label id="webp-force-wrap"><input id="webp-force" type="checkbox"> Keep WebP even if larger</label>
       <span></span>
      </div>
      <p class="webp-intro">Automatic mode tries lossless and lossy encoding, then picks the smaller file. By default, images that would get larger are skipped. Limit: 20 images, 20 MB of source files, 40 megapixels per image, and 80 megapixels per batch.</p>
      <div id="webp-result-list" aria-live="polite"></div>
      </div>
      <div id="webp-converter-footer">
        <a id="webp-download" class="button" href="#" hidden>Download converted image</a>
        <span id="webp-progress-label" role="status" aria-live="polite" hidden></span>
        <div id="webp-progress" class="webp-progress" role="progressbar" aria-label="WebP conversion and download progress" aria-valuemin="0" aria-valuemax="100" hidden><span id="webp-progress-fill"></span></div>
        <div class="buttons"><button id="webp-convert" class="primary" type="button">Convert</button><span id="webp-convert-status" role="status" aria-live="polite"></span></div>
      </div>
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
 <label><input id="gallery-featured-only" type="checkbox"> Liked</label>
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
<button id="prompt-vault-open" type="button" aria-label="Open mini apps" title="Mini apps">
  <svg class="mini-app-launch-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-layout-grid"/></svg>
  <svg class="launch-progress-ring" viewBox="0 0 68 68" aria-hidden="true"><circle class="ring-track" cx="34" cy="34" r="32"/><circle class="ring-value" cx="34" cy="34" r="32"/></svg>
</button>
<div id="lightbox" role="dialog" aria-modal="true" aria-label="Gallery image viewer" tabindex="-1" hidden>
  <div class="lb-top"><button id="lb-info-back" type="button" hidden>← Back to image</button><span id="lb-count" class="lb-count-pill" aria-live="polite"></span><span class="grow"></span><button id="lb-close" class="modal-close-icon" type="button" aria-label="Close gallery viewer" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
  <button class="lb-nav" id="lb-prev" type="button" aria-label="Previous image" title="Previous (←)"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-chevron-left"/></svg></button>
  <figure><img id="lb-image" alt=""><div class="lb-image-actions">
      <button id="lb-download" class="lb-image-action" type="button" aria-label="Download image" title="Download image"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-download"/></svg></button>
      <button id="lb-fullscreen" class="lb-image-action" type="button" aria-label="Maximize image" title="Maximize image"><svg class="ui-icon icon-expand" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-maximize"/></svg><svg class="ui-icon icon-collapse" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-minimize"/></svg></button>
      <button id="lb-info-open" class="lb-image-action" type="button" aria-label="Image information" title="Image information">ⓘ</button>
      <button id="lb-featured" class="lb-image-action" type="button" aria-pressed="false" aria-label="Like image" title="Like image"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-heart"/></svg></button>
      <button id="lb-favorite" class="lb-image-action" type="button" aria-pressed="false" aria-label="Add to favorites" title="Add to favorites"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-star"/></svg></button>
       <button id="lb-actions-open" class="lb-actions-trigger" type="button" aria-label="More image actions" title="More actions">⋮</button>
  </div></figure>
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
        <div><dt>Downloads</dt><dd id="lb-download-count">0</dd></div>
        <div><dt>Likes</dt><dd id="lb-like-count">0</dd></div>
    </dl>
       <div id="lb-prompt-block"><div id="lb-prompt-copy-row"><dt>Prompt</dt><button id="lb-copy-prompt" type="button" aria-live="polite"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-clipboard-copy"/></svg><span>Copy</span></button></div><dd id="lb-prompt"></dd></div>
       <section id="lb-sources" class="lb-relations" hidden><h3>Generated from</h3><div id="lb-source-list" class="lb-relation-list"></div><ul id="lb-source-names"></ul></section>
      <section id="lb-derived" class="lb-relations" hidden><h3>Edits made from this image</h3><div id="lb-derived-list" class="lb-relation-list"></div></section>
      <section id="lb-organize" aria-label="Organize image">
        <h3>Organize</h3>
        <button id="lb-nsfw-organize" type="button" aria-pressed="false">Mark NSFW</button>
        <label>Tags<input id="lb-tags" placeholder="Comma-separated tags"></label>
        <label>Collection<select id="lb-collection"></select></label>
        <label id="lb-new-collection-wrap" hidden>New collection name<input id="lb-new-collection" maxlength="64"></label>
        <div class="org-actions"><button id="lb-save-organize" type="button">Save</button><span id="lb-organize-status" aria-live="polite"></span></div>
      </section>
      <div class="lb-detail-actions"><button id="lb-compare" type="button" hidden>Compare variants</button></div>
 </aside>
 <button class="lb-nav" id="lb-next" type="button" aria-label="Next image" title="Next (→)"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-chevron-right"/></svg></button>
 <div id="lb-toast" role="status"></div>
</div>
<dialog id="lb-actions-modal" aria-labelledby="lb-actions-title">
  <button class="modal-close-icon" type="button" data-close-dialog aria-label="Close image actions" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
  <h2 id="lb-actions-title">Image actions</h2>
  <div id="lb-actions-list">
    <button id="lb-edit-open" type="button"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-pencil"/></svg><span>Edit image…</span></button>
    <button id="lb-settings" type="button"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-settings"/></svg><span>Use prompt &amp; settings</span></button>
    <button id="lb-webp" type="button"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-images"/></svg><span>Convert to WebP</span></button>
    <button id="lb-nsfw" type="button"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-eye"/></svg><span>Mark NSFW</span></button>
    <button id="lb-delete" type="button"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-trash"/></svg><span>Delete image</span></button>
  </div>
</dialog>
<dialog id="compare-modal" aria-labelledby="compare-title">
  <button id="compare-close" class="modal-close-icon" type="button" aria-label="Close comparison" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
  <h2 id="compare-title">Compare variants</h2>
  <p id="compare-note"></p>
  <div id="compare-grid"></div>
</dialog>
<dialog id="edit-model-modal" aria-labelledby="edit-model-title">
  <button class="modal-close-icon" type="button" data-close-dialog aria-label="Close model selection" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
  <h2 id="edit-model-title">Choose an editing model</h2>
  <p>Choose an available model to edit this image.</p>
  <label for="edit-model-search">Search models</label>
  <input id="edit-model-search" type="search" placeholder="Filter by model name…" autocomplete="off">
  <p id="edit-model-count" aria-live="polite"></p>
  <p id="edit-model-status" role="status" hidden></p>
  <div id="edit-model-list"></div>
  <div id="edit-model-empty" hidden>No available editing models match your search.</div>
  <button id="edit-model-close" type="button">Cancel</button>
</dialog>
<dialog id="add-image-source-modal" aria-labelledby="add-image-source-title">
  <button class="modal-close-icon" type="button" data-close-dialog aria-label="Close image source options" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
  <h2 id="add-image-source-title">Add reference images</h2>
  <p>Browse saved Assets and generated images in one library, or upload a new reference.</p>
  <div id="add-image-source-actions"><button id="add-from-device" type="button">Upload new Asset…</button><button id="browse-media" type="button">Browse media library…</button></div>
  <button id="add-image-source-close" type="button">Cancel</button>
</dialog>
 <dialog id="assets-modal" aria-labelledby="assets-title" tabindex="-1">
   <div class="config-heading"><h2 id="assets-title">Media library</h2><button id="assets-close" class="modal-close-icon" type="button" aria-label="Close media library" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
   <p id="media-library-description">Browse saved reference Assets and generated images in one place.</p>
   <div id="media-library-tabs" role="tablist" aria-label="Media source">
     <button type="button" role="tab" id="media-tab-all" aria-selected="true" data-media-filter="all">All media</button>
     <button type="button" role="tab" id="media-tab-assets" aria-selected="false" data-media-filter="asset">Assets</button>
     <button type="button" role="tab" id="media-tab-gallery" aria-selected="false" data-media-filter="gallery">Generated</button>
     <button type="button" role="tab" id="media-tab-device" aria-selected="false" data-media-filter="device" hidden>Device</button>
   </div>
   <div id="assets-toolbar">
     <input id="assets-search" type="search" placeholder="Search names and prompts…" aria-label="Search media library">
     <button id="assets-upload" type="button">Upload Asset…</button>
     <button id="media-device-upload" type="button" hidden>Choose device images…</button>
     <input id="media-device-files" type="file" accept=".png,.jpg,.jpeg,image/png,image/jpeg" multiple hidden>
   </div>
   <div id="assets-grid-scroll">
   <div id="assets-grid"></div>
   </div>
   <div id="assets-modal-footer">
   <p id="assets-generation-notice" role="status" aria-live="polite" hidden></p>
   <p id="assets-status" role="status" aria-live="polite"></p>
   <div class="buttons"><button id="assets-add-selected" type="button" class="primary">Use selected images</button></div>
   </div>
 </dialog>
<dialog id="source-preview-modal" aria-labelledby="source-preview-title">
  <div id="source-preview-head"><button id="asset-preview-info-back" type="button" hidden>← Back to image</button><h2 id="source-preview-title">Asset preview</h2><button id="asset-preview-info-open" type="button" aria-label="Asset information">ⓘ</button><button id="asset-preview-favorite" type="button" aria-pressed="false">☆ <span id="asset-preview-favorite-count">0</span></button><button id="source-preview-close" class="modal-close-icon" type="button" aria-label="Close Asset preview" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
  <img id="source-preview-image" alt="">
  <section id="asset-preview-info" hidden></section>
  <p id="source-preview-error" role="status" hidden>Asset preview is unavailable.</p>
</dialog>
<dialog id="nsfw-unlock-modal" aria-labelledby="nsfw-unlock-title">
  <button class="modal-close-icon" type="button" data-close-dialog aria-label="Close NSFW unlock" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
  <h2 id="nsfw-unlock-title">Unlock NSFW images</h2>
  <p>Enter the studio’s NSFW password to reveal marked images for this browser session.</p>
  <form id="nsfw-unlock-form">
    <label for="nsfw-password">Password<input id="nsfw-password" type="password" autocomplete="current-password" required></label>
    <p id="nsfw-unlock-error" aria-live="polite"></p>
    <div class="buttons"><button type="submit" class="primary">Unlock</button><button id="nsfw-unlock-cancel" type="button">Cancel</button></div>
  </form>
</dialog>
<dialog id="nsfw-reveal-modal" aria-labelledby="nsfw-reveal-title">
  <button class="modal-close-icon" type="button" data-close-dialog aria-label="Close temporary image reveal" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button>
  <h2 id="nsfw-reveal-title">Reveal this image</h2>
  <p>Enter the NSFW password to reveal only this image temporarily.</p>
  <form id="nsfw-reveal-form">
    <label for="nsfw-reveal-password">Password<input id="nsfw-reveal-password" type="password" autocomplete="current-password" required></label>
    <p id="nsfw-reveal-error" aria-live="polite"></p>
    <div class="buttons"><button type="submit" class="primary">Reveal temporarily</button><button id="nsfw-reveal-cancel" type="button">Cancel</button></div>
  </form>
</dialog>
<dialog id="shortcuts-modal" aria-labelledby="shortcuts-title">
  <h2 id="shortcuts-title">Keyboard shortcuts</h2>
  <dl id="shortcuts-list">
    <dt>G</dt><dd>Show or hide image generation. While a job runs on mobile, show or hide the form.</dd>
    <dt>Enter / Space</dt><dd>Open the focused gallery image.</dd>
     <dt>← / →</dt><dd>Move between images in the lightbox; on a focused gallery card, move focus to the previous or next card.</dd>
     <dt>Home / End</dt><dd>Jump to the first or last image in the lightbox.</dd>
     <dt>F</dt><dd>Toggle image-only full screen while viewing a gallery image. Press Esc to leave full screen.</dd>
     <dt>Esc</dt><dd>Exit full screen, or close the lightbox when not in full screen.</dd>
    <dt>⌘ / Ctrl + Shift + L</dt><dd>Lock the studio screen. (Browsers may reserve some key combinations.)</dd>
  </dl>
  <div class="buttons"><button id="shortcuts-close" class="modal-close-icon" type="button" aria-label="Close keyboard shortcuts" title="Close"><svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="#lucide-x"/></svg></button></div>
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
document.addEventListener('keydown',event=>{
  if(event.key==='Tab')document.documentElement.dataset.keyboardNav='true';
},true);
document.addEventListener('pointerdown',()=>{
  delete document.documentElement.dataset.keyboardNav;
},true);
document.addEventListener('click',event=>{
  const closeButton=event.target instanceof Element?event.target.closest('[data-close-dialog]'):null;
  const dialog=closeButton&&closeButton.closest('dialog');
  if(dialog&&dialog.open)closeStudioModal(dialog);
});
function iconMarkup(name){
  return '<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><use href="#lucide-'+name+'"/></svg>';
}
['mini-apps-modal','lb-actions-modal','edit-model-modal','prompt-vault-modal',
 'nsfw-reveal-modal','nsfw-unlock-modal','add-image-source-modal',
 'webp-converter-modal']
  .forEach(id=>$(id)?.classList.add('studio-drawer'));
const overlayExitTimers=new WeakMap();
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');
function cancelOverlayExit(element){
  clearTimeout(overlayExitTimers.get(element));
  overlayExitTimers.delete(element);
  element.classList.remove('is-closing');
}
function animateOverlayExit(element,finish){
  if(overlayExitTimers.has(element))return;
  if(reducedMotion.matches){finish();return;}
  element.classList.add('is-closing');
  overlayExitTimers.set(element,setTimeout(()=>{
    finish();
    cancelOverlayExit(element);
  },220));
}
function openStudioModal(dialog,focusTarget=null){
  cancelOverlayExit(dialog);
  if(!dialog.open)dialog.showModal();
  if(focusTarget)focusTarget.focus();
}
function closeStudioModal(dialog){
  if(dialog.open)animateOverlayExit(dialog,()=>dialog.close());
}
async function copyStudioText(text,button){
  try{
    if(navigator.clipboard?.writeText&&window.isSecureContext){
      await navigator.clipboard.writeText(text);
      return true;
    }
  }catch{
    // Clipboard permissions can fail even on HTTPS. Try the selection fallback.
  }
  if(!button.getClientRects().length)return false;
  const area=document.createElement('textarea');
  area.className='clipboard-buffer';
  area.readOnly=true;
  area.value=text;
  (button.closest('dialog, #lightbox')||document.body).appendChild(area);
  try{
    area.focus({preventScroll:true});
    area.select();
    area.setSelectionRange(0,area.value.length);
    if(document.execCommand('copy'))return true;
  }catch{
    // Some browsers block copying entirely; let the user copy the text directly.
  }finally{
    area.remove();
    button.focus({preventScroll:true});
  }
  $('manual-copy-text').value=text;
  openStudioModal($('manual-copy-dialog'),$('manual-copy-select'));
  return false;
}
$('manual-copy-select').addEventListener('click',()=>{
  const area=$('manual-copy-text');
  area.focus({preventScroll:true});
  area.select();
  area.setSelectionRange(0,area.value.length);
});
$('manual-copy-dialog').addEventListener('close',()=>{
  if(!$('manual-copy-dialog').open)$('manual-copy-text').value='';
});
document.addEventListener('cancel',event=>{
  if(!(event.target instanceof HTMLDialogElement)||event.target.id==='screen-lock-dialog')return;
  event.preventDefault();
  closeStudioModal(event.target);
},true);
function confirmMediaDelete(kind,name,useCount=0){
  const usage=Number(useCount)||0;
  const warning=usage
    ?'\n\nThis '+kind+' has been used in '+usage+' generated result'+(usage===1?'':'s')+'. Those results will remain, but the original '+kind+' will become unavailable.'
    :'';
  return confirm('Delete '+kind+' “'+name+'”?'+warning);
}
function showErrorAlert(message,title='Something went wrong'){
  if(window.errorCopyResetTimer)clearTimeout(window.errorCopyResetTimer);
  $('error-title').textContent=title;
  $('error-message').textContent=message||'An unexpected error occurred.';
  $('error-copy-status').textContent='';
  $('error-copy').classList.remove('is-copied');
  $('error-copy').innerHTML=iconMarkup('clipboard-copy');
  $('error-copy').setAttribute('aria-label','Copy error details');
  const dialog=$('error-dialog');
  openStudioModal(dialog);
  $('error-close').focus();
}
$('error-close').addEventListener('click',()=>closeStudioModal($('error-dialog')));
$('error-copy').addEventListener('click',async()=>{
  const button=$('error-copy'),status=$('error-copy-status');
  const text=$('error-title').textContent+'\n\n'+$('error-message').textContent;
  if(await copyStudioText(text,button)){
    button.classList.add('is-copied');
    button.innerHTML=iconMarkup('check');
    button.setAttribute('aria-label','Error details copied');
    status.textContent='Copied';
    if(window.errorCopyResetTimer)clearTimeout(window.errorCopyResetTimer);
    window.errorCopyResetTimer=window.setTimeout(()=>{
      button.classList.remove('is-copied');
      button.innerHTML=iconMarkup('clipboard-copy');
      button.setAttribute('aria-label','Copy error details');
      status.textContent='';
    },1600);
  }
});
let models=[], lastState='idle', selectedModelFamily='all';
let editFiles=[];
let editObjectUrls=[];
let snapshotObjectUrls=[];
function modelCensorshipBadge(model){
  const main=model.model_censorship||'unknown';
  const encoder=model.text_encoder_censorship||'unknown';
  if(main==='uncensored'&&encoder==='uncensored')return {label:'Uncensored',className:'uncensored'};
  if(main==='uncensored'&&encoder==='unknown')return {label:'Uncensored · encoder unverified',className:'uncensored'};
  if(main!==encoder)return {label:'Check censorship',className:'warning'};
  if(main==='censored')return {label:'Censored',className:''};
  return {label:'Censorship unknown',className:''};
}
function formatModelDuration(seconds){
  seconds=Math.max(0,Math.round(Number(seconds)||0));
  if(seconds<60)return seconds+' sec';
  const minutes=Math.floor(seconds/60),remainder=seconds%60;
  return minutes+' min'+(remainder?' '+remainder+' sec':'');
}
function modelPickerSorted(){
  return models.map((model,index)=>({model,index}))
    .sort((a,b)=>(Number(b.model.total_uses)||0)-(Number(a.model.total_uses)||0)||a.index-b.index)
    .map(entry=>entry.model);
}
function visibleModels(){return models.filter(model=>model.visible!==false);}
function ensureVisibleModelSelection(){
  const current=models.find(model=>model.id===$('model').value);
  if(current&&current.visible!==false)return;
  const fallback=visibleModels().find(model=>model.available)||visibleModels()[0];
  if(fallback){$('model').value=fallback.id;applyModel();}
  else{$('model').value='';syncModelPickerSelection();}
}
async function setModelVisibility(model,visible){
  const result=await api('/api/settings/models/visibility',{model_id:model.id,visible});
  if(result.error)throw new Error(result.error);
  model.visible=visible;
  ensureVisibleModelSelection();
  renderModelPicker($('model-search').value);
  return result;
}
function renderModelVisibilitySettings(){
  const host=$('model-visibility-list');if(!host)return;
  const status=$('model-visibility-status');
  host.replaceChildren();
  for(const model of models){
    const row=document.createElement('label');row.className='model-visibility-row';
    const input=document.createElement('input');input.type='checkbox';input.checked=model.visible!==false;
    input.setAttribute('aria-label','Show '+(model.display_name||model.label)+' in the generation form');
    const name=document.createElement('span');name.className='model-visibility-name';name.textContent=model.display_name||model.label;
    const meta=document.createElement('span');meta.className='model-visibility-meta';meta.textContent=(model.family||'Other')+(model.available?'':' · unavailable');
    input.addEventListener('change',async()=>{
      input.disabled=true;
      try{
        await setModelVisibility(model,input.checked);
        if(status)status.textContent=(model.display_name||model.label)+(input.checked?' shown in the generation form.':' hidden from the generation form.');
      }catch(error){
        input.checked=model.visible!==false;
        if(status)status.textContent=error.message||'Could not save model visibility.';
      }finally{input.disabled=false;}
    });
    row.append(input,name,meta);host.appendChild(row);
  }
}
function renderModelFamilyFilters(){
  const host=$('model-family-filters');
  const families=['all',...new Set(visibleModels().map(model=>model.family||'Other').sort())];
  host.replaceChildren();
  for(const family of families){
    const button=document.createElement('button');
    button.type='button';button.className='model-family-filter';
    button.textContent=family==='all'?'All models':family;
    button.setAttribute('aria-pressed',String(selectedModelFamily===family));
    button.addEventListener('click',()=>{
      selectedModelFamily=family;
      renderModelPicker($('model-search').value);
    });
    host.appendChild(button);
  }
}
function renderModelPicker(query=''){
  const host=$('model-options'),needle=query.trim().toLocaleLowerCase();
  renderModelFamilyFilters();
  const ordered=modelPickerSorted().filter(model=>model.visible!==false&&
    (selectedModelFamily==='all'||(model.family||'Other')===selectedModelFamily)&&
    [model.display_name,model.full_name,model.id,model.description,model.executor]
      .join(' ').toLocaleLowerCase().includes(needle));
  host.replaceChildren();
  for(const model of ordered){
    const row=document.createElement('div');row.className='model-option-row';
    const choice=document.createElement('button');choice.type='button';choice.className='model-choice';
    choice.setAttribute('role','option');choice.setAttribute('aria-selected',String(model.id===$('model').value));
    choice.disabled=!model.available;
    choice.title=model.available?'':(model.hint||'Required generation command or script not found');
    const main=document.createElement('span');main.className='model-choice-main';
    const name=document.createElement('span');name.className='model-choice-name';name.textContent=model.display_name||model.label;
    const meta=document.createElement('span');meta.className='model-choice-meta';
    meta.textContent=(model.family||'Other')+(model.available?'':' · Unavailable');
    main.append(name,meta);
    const tags=document.createElement('span');tags.className='model-choice-tags';
    const censorship=modelCensorshipBadge(model);
    const censorshipTag=document.createElement('span');censorshipTag.className='model-tag'+(censorship.className?' '+censorship.className:'');
    censorshipTag.textContent=censorship.label;tags.appendChild(censorshipTag);
    const editTag=document.createElement('span');editTag.className='model-tag'+(model.workflow==='edit-focused'?' edit':'');
    editTag.textContent=model.workflow==='edit-focused'?'Edit-focused':model.image?'Generation + references':'Generation';
    tags.appendChild(editTag);
    choice.append(main,tags);
     choice.addEventListener('click',event=>{
       event.stopPropagation();
       $('model').value=model.id;
      $('model').dispatchEvent(new Event('change',{bubbles:true}));
      syncModelPickerSelection();
      closeModelPicker();
    });
    const info=document.createElement('button');info.type='button';info.className='model-option-info';
    info.setAttribute('aria-label','Details for '+(model.display_name||model.label));
    info.dataset.modelId=model.id;
    info.title='Model details';info.innerHTML=iconMarkup('circle-help');
     info.addEventListener('click',event=>{event.stopPropagation();openModelDetails(model);});
    const hide=document.createElement('button');hide.type='button';hide.className='model-option-hide';
    hide.setAttribute('aria-label','Hide '+(model.display_name||model.label)+' from the generation form');
    hide.title='Hide model';hide.innerHTML=iconMarkup('eye-off');
    hide.addEventListener('click',async event=>{
      event.stopPropagation();
      hide.disabled=true;
      try{
        await setModelVisibility(model,false);
        $('model-picker-status').textContent=(model.display_name||model.label)+' hidden. Re-enable it in Configuration → Models & disk.';
      }catch(error){
        hide.disabled=false;
        $('model-picker-status').textContent=error.message||'Could not hide model.';
      }
    });
    row.append(choice,info,hide);host.appendChild(row);
  }
  if(!ordered.length){
    const empty=document.createElement('div');empty.id='model-picker-empty';
    empty.textContent=visibleModels().length
      ?'No models match your search.'
      :'No models are selected to show. Enable models in Configuration → Models & disk.';
    host.appendChild(empty);
  }
}
function syncModelPickerSelection(){
  const model=models.find(item=>item.id===$('model').value);
  $('model-picker-current').textContent=model
    ?(model.display_name||model.label)+(model.available?'':' · unavailable')
    :'Choose a model';
  $('model-picker-status').textContent=model&&!model.available
    ?(model.hint||'This model is currently unavailable.'):'';
  renderModelPicker($('model-search').value);
}
function closeModelPicker(){
  closeModelDetails();
  if($('model-picker-modal').open){
    $('model-picker-trigger').setAttribute('aria-expanded','false');
    closeStudioModal($('model-picker-modal'));
    return;
  }
  $('model-picker-popup').hidden=true;
  $('model-picker-trigger').setAttribute('aria-expanded','false');
}
function openModelPicker(){
  const popup=$('model-picker-popup');
  renderModelPicker('');
  $('model-search').value='';
  $('model-search').hidden=true;
  $('model-search-toggle').hidden=false;
  $('model-search-toggle').setAttribute('aria-expanded','false');
  $('model-picker-trigger').setAttribute('aria-expanded','true');
  if(isMobileViewport()){
    popup.hidden=false;
    $('model-picker-modal-content').appendChild(popup);
    openStudioModal($('model-picker-modal'));
    $('model-picker-close').focus({preventScroll:true});
  }else popup.hidden=false;
}
function restoreModelPicker(){
  $('model-picker-popup').hidden=true;
  $('model-picker').appendChild($('model-picker-popup'));
  $('model-picker-trigger').setAttribute('aria-expanded','false');
  if($('generation-modal').open)$('model-picker-trigger').focus({preventScroll:true});
}
$('model-picker-modal').addEventListener('close',restoreModelPicker);
$('model-picker-close').addEventListener('click',closeModelPicker);
$('model-picker-modal').addEventListener('click',event=>{
  if(event.target===$('model-picker-modal'))closeModelPicker();
});
function closeModelDetails(){
  $('model-details-panel').hidden=true;
  $('model-search').hidden=true;
  $('model-search-toggle').hidden=false;
  $('model-search-toggle').setAttribute('aria-expanded','false');
  $('model-search').value='';
  $('model-options').hidden=false;
}
function openModelDetails(model){
  $('model-info-title').textContent=model.display_name||model.label;
  const host=$('model-info-details');host.replaceChildren();
  const workflow=model.workflow==='edit-focused'?'Image editing (conditioning image required)':
    model.image_mode==='init'?'Text-to-image with optional img2img starting image':
    model.image?'Generation with optional reference images':'General text-to-image model';
  const encoderStatus=value=>value==='uncensored'?'Uncensored':value==='censored'?'Censored':'Unknown / not verified';
  const average=model.average_seconds===null||model.average_seconds===undefined
    ?'No successful timing data'
    :formatModelDuration(model.average_seconds)+' average across '+(Number(model.successful_uses)||0)+' successful run'+(Number(model.successful_uses)===1?'':'s');
  const details=[
    ['Family',model.family||'Other'],
    ['Description',model.description||'No description available.'],
    ['Full model name',model.full_name||model.display_name||model.id],
    ['Workflow',workflow],
    ['Availability',model.available?'Available':(model.hint||'Not available')],
    ['Model censorship',encoderStatus(model.model_censorship)],
    ['Text encoder',model.text_encoder||'Unknown'],
    ['Text encoder censorship',encoderStatus(model.text_encoder_censorship)],
    ...(model.vision_encoder?[['Vision encoder',model.vision_encoder],['Vision encoder censorship',encoderStatus(model.vision_encoder_censorship)]]:[]),
    ['Runner / script',model.executor||'Unknown'],
    ['Command arguments',Array.isArray(model.mflux_args)?model.mflux_args.join(' '):'—'],
    ['Total uses (all users)',(Number(model.total_uses)||0).toLocaleString()],
    ['Successful runs', (Number(model.successful_uses)||0).toLocaleString()],
    ['Average successful time',average],
    ['Model files on disk',formatBytes(model.storage_bytes||0)+' · '+(model.storage_status||'unknown')],
    ['Default settings',JSON.stringify(model.defaults||{})],
    ['Maximum input images',model.image?(model.max_images||20):'Not supported'],
  ];
  for(const [labelText,valueText] of details){
    const row=document.createElement('div');row.className='model-detail-row';
    const label=document.createElement('span');label.className='model-detail-label';label.textContent=labelText;
    const value=document.createElement('span');value.className='model-detail-value';value.textContent=valueText;
    row.append(label,value);host.appendChild(row);
  }
  const links=$('model-info-links');links.replaceChildren();
  for(const [labelText,url] of (model.links||[])){
    const link=document.createElement('a');link.href=url;link.target='_blank';link.rel='noopener noreferrer';
    link.textContent=labelText;links.appendChild(link);
  }
  closeModelPicker();
  openStudioModal($('model-info-modal'),$('model-info-close'));
  $('model-info-close').focus();
}
$('model-info-close').addEventListener('click',()=>closeStudioModal($('model-info-modal')));
$('model-info-modal').addEventListener('click',event=>{
  if(event.target===$('model-info-modal'))closeStudioModal($('model-info-modal'));
});
$('model-picker-trigger').addEventListener('click',()=>{
  if($('model-picker-popup').hidden)openModelPicker();
  else closeModelPicker();
});
$('model-search-toggle').addEventListener('click',()=>{
  const opening=$('model-search').hidden;
  $('model-search').hidden=!opening;
  $('model-search-toggle').setAttribute('aria-expanded',String(opening));
  if(opening)$('model-search').focus();
});
$('model-search').addEventListener('input',()=>renderModelPicker($('model-search').value));
$('model-search').addEventListener('keydown',event=>{
  if(event.key==='Escape'){event.preventDefault();closeModelPicker();$('model-picker-trigger').focus();}
  else if(event.key==='ArrowDown'){
    const first=$('model-options').querySelector('.model-choice:not(:disabled)');
    if(first){event.preventDefault();first.focus();}
  }else if(event.key==='Enter'){
    const first=$('model-options').querySelector('.model-choice:not(:disabled)');
    if(first){event.preventDefault();first.click();}
  }
});
document.addEventListener('click',event=>{
  if(!event.target.closest('#model-picker')&&!event.target.closest('#model-picker-modal'))closeModelPicker();
});
$('model-details-back').addEventListener('click',()=>{
  const activeModel=$('model-details-panel').dataset.modelId;
  closeModelDetails();
  const info=Array.from($('model-options').querySelectorAll('.model-option-info'))
    .find(button=>button.dataset.modelId===activeModel);
  if(info)info.focus();
});
const INFO={
  model:'Choose which local image-generation engine to run. Availability depends on its command or script being installed and discoverable by the studio.',
  prompt:'Describe the image or the change you want. More specific descriptions of subject, setting, style, lighting, and composition usually give the model clearer guidance.',
  image:'Add an optional starting image for FLUX.2 img2img, or optional/required conditioning images for other models. Img2img is distinct from the dedicated image-editing workflow. PNG, JPEG, and WebP are accepted; each model sets its own image count limit.',
  'image-strength':'Controls how strongly the starting image influences FLUX.2 img2img output (0–1). This is not a prompt-guidance or multi-reference control. Leave blank to use mflux’s default of 0.4.',
  negative:'Describe content or qualities to avoid. This is only passed to models that support negative prompts.',
  steps:'Number of denoising/inference steps. More steps can take longer and may improve detail, but the useful range depends on the selected model.',
  seed:'A fixed seed makes runs repeatable with the same model and settings. Leave blank for a random seed: FLUX-3 and Qwen pass --seed -1 to stable-diffusion.cpp; mflux uses its time-based random default.',
  cfg:'CFG (classifier-free guidance) controls how strongly the model follows the text prompt; it is not an image-edit or remix-strength control. Lower CFG gives the model more freedom and may make it follow details less precisely. Higher CFG pushes harder toward the prompt, but very high values can make results harsh, oversaturated, or less natural. For this studio’s local Qwen GGUF setup, 4 is the configured starting value (from scripts/qwen.sh), not a universal creator-recommended value. The official Qwen pipeline uses different defaults, so compare values with the same prompt, reference, and seed. Use the slider for 0–10 or enter a custom value.',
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
      openStudioModal($('info-modal'));
     try{
       const result=await api('/api/model-help?model='+encodeURIComponent(modelId));
       if($('info-modal').open&&$('model').value===modelId)
         $('info-text').textContent=(INFO.extra||'')+'\n\n'+(result.help||'No options reported.');
     }catch{
       if($('info-modal').open)$('info-text').textContent='Could not load CLI options. '+(INFO.extra||'');
     }
     return;
   }
    openStudioModal($('info-modal'));
  }));
$('info-close').addEventListener('click',()=>closeStudioModal($('info-modal')));
$('info-modal').addEventListener('click',e=>{if(e.target===$('info-modal'))closeStudioModal($('info-modal'));});
async function api(path,body){const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return r.json();}
const THEME_KEY='local-image-studio-theme-v1';
const systemTheme=window.matchMedia('(prefers-color-scheme: dark)');
function applyTheme(theme){
  if(!['system','light','dark'].includes(theme))theme='system';
  document.documentElement.dataset.theme=theme;
  document.documentElement.style.colorScheme=theme==='system'
    ?(systemTheme.matches?'dark':'light'):theme;
  try{localStorage.setItem(THEME_KEY,theme);}catch{}
  const select=$('theme-select');
  if(select&&select.value!==theme)select.value=theme;
}
let savedTheme='system';
try{savedTheme=localStorage.getItem(THEME_KEY)||'system';}catch{}
applyTheme(savedTheme);
systemTheme.addEventListener?.('change',()=>{if(document.documentElement.dataset.theme==='system')applyTheme('system');});
$('theme-select').addEventListener('change',()=>applyTheme($('theme-select').value));
let storageData=null;
function storageLabel(group){
  if(group.status==='missing')return 'Not downloaded';
  if(group.status==='empty')return 'Empty cache';
  if(group.status==='partial')return 'Partial ('+group.missing_files.length+' missing)';
  if(group.optional_missing_files?.length)return 'Downloaded · '+group.optional_missing_files.length+' edit files missing';
  return group.configured?'Downloaded':'Not used here';
}
async function loadStorage(){
  const note=$('storage-note'),host=$('storage-content');
  $('copy-model-inventory').disabled=true;
  try{
    storageData=await api('/api/storage');
    $('storage-summary').textContent='Models & disk — '+formatBytes(storageData.total_bytes)+' used · '+formatBytes(storageData.disk_free_bytes)+' free';
    const groupById=Object.fromEntries(storageData.groups.map(group=>[group.id,group]));
    for(const model of models){
       const storageId=model.id==='flux3'||model.id==='flux3-edit'?'klein':model.id==='qwen'?'qwen-uc':
         (model.id==='moss-image-nsfw'||model.id==='moss-image-nsfw-edit')?'moss-nsfw':
         (model.id==='mflux-flux3'||model.id==='mflux-flux3-edit')?'hf:mflux-community/flux-3-image-klein-mflux-q4':
        model.id==='flux1-abliterated'?'flux1':
        (model.id==='mflux-flux2'||model.id==='mflux-flux2-edit')?'hf:ar9av/FLUX.2-klein-4B-mflux-4bit':null;
      const group=groupById[storageId];
       if(group){
         model.storage_bytes=group.bytes;
         model.storage_status=model.id==='moss-image-nsfw-edit'&&group.optional_missing_files?.length
           ?'partial':group.status;
       }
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
  }finally{
    $('copy-model-inventory').disabled=!models.length;
  }
}
function isMobileViewport(){return window.matchMedia('(max-width:860px)').matches;}
let latestJobStatus=null;
let cancelRequested=false;
function setGenerationDetailsExpanded(expanded){
  const modal=$('generation-modal'),toggle=$('generation-details-toggle');
  const beforeHeight=modal.open?modal.getBoundingClientRect().height:0;
  modal.classList.toggle('show-details',expanded);
  toggle.setAttribute('aria-expanded',String(expanded));
  toggle.setAttribute('aria-label',expanded?'Hide generation details':'Show generation details');
  if(expanded){
    modal.classList.remove('show-form');
    syncGenerationNewToggle();
    $('generation-log-details').open=true;
  }
  requestAnimationFrame(()=>{
    if(!modal.open)return;
    const afterHeight=modal.getBoundingClientRect().height;
    if(Math.abs(afterHeight-beforeHeight)>2){
      modal.animate(
        [{height:beforeHeight+'px'},{height:afterHeight+'px'}],
        {duration:240,easing:'cubic-bezier(.2,.8,.2,1)'}
      );
    }
    if(expanded)modal.scrollTo({top:0,behavior:'smooth'});
  });
}
async function cancelGeneration(){
  if(cancelRequested)return;
  cancelRequested=true;
  syncGenerationControls();
  try{
    const result=await api('/api/cancel',{});
    if(result.error||!result.ok){
      cancelRequested=false;
      syncGenerationControls();
      showErrorAlert(result.error||'The generation could not be cancelled. It may have already finished.','Could not cancel generation');
    }
  }catch(error){
    cancelRequested=false;
    syncGenerationControls();
    showErrorAlert(error.message||'The generation could not be cancelled.','Could not cancel generation');
  }
}
function openGenerationModal(showPreviousResult=false){
  const modal=$('generation-modal');
  if(modal.classList.contains('is-complete')&&!showPreviousResult)
    resetCompletedGenerationView();
  openStudioModal(modal);
  $('generation-close').focus({preventScroll:true});
  syncGenerationControls();
  if(latestJobStatus?.state==='running'&&!isMobileViewport()&&!modal.classList.contains('show-form'))
    setGenerationDetailsExpanded(true);
}
function updateGenerationKeyboardLayout(){
  const modal=$('generation-modal');
  if(!modal.open||!modal.classList.contains('keyboard-open'))return;
  const viewport=window.visualViewport;
  const height=viewport?viewport.height:window.innerHeight;
  const offset=viewport?viewport.offsetTop:0;
  modal.style.setProperty('--generation-vv-height',Math.max(260,Math.floor(height))+'px');
  modal.style.setProperty('--generation-vv-top',Math.max(0,Math.floor(offset))+'px');
}
function clearGenerationKeyboardLayout(){
  const modal=$('generation-modal');
  modal.classList.remove('keyboard-open');
  modal.style.removeProperty('--generation-vv-height');
  modal.style.removeProperty('--generation-vv-top');
}
const promptField=$('prompt');
promptField.addEventListener('focus',()=>{
  if(!isMobileViewport()||!$('generation-modal').open)return;
  $('generation-modal').classList.add('keyboard-open');
  updateGenerationKeyboardLayout();
  requestAnimationFrame(updateGenerationKeyboardLayout);
  window.setTimeout(()=>{
    if(document.activeElement===promptField&&$('generation-modal').open)
      promptField.scrollIntoView({block:'center',behavior:'smooth'});
  },250);
});
promptField.addEventListener('blur',()=>window.setTimeout(()=>{
  if(document.activeElement!==promptField)clearGenerationKeyboardLayout();
},120));
if(window.visualViewport){
  window.visualViewport.addEventListener('resize',updateGenerationKeyboardLayout);
  window.visualViewport.addEventListener('scroll',updateGenerationKeyboardLayout);
}
window.addEventListener('resize',updateGenerationKeyboardLayout);
function closeGenerationModal(){
  const modal=$('generation-modal');
  closeStudioModal(modal);
}
$('generation-modal').addEventListener('close',()=>{
  const modal=$('generation-modal');
  if(modal.open)return;
  clearGenerationKeyboardLayout();
  if(modal.classList.contains('is-complete'))resetCompletedGenerationView();
});
function resetCompletedGenerationView(){
  const modal=$('generation-modal'),toggle=$('generation-details-toggle');
  modal.classList.remove('is-complete','show-details','has-run-details','show-form');
  $('generation-title').textContent='Generate image';
  $('state').setAttribute('aria-label','Open generation form. Last generation completed');
  toggle.setAttribute('aria-expanded','false');
  toggle.setAttribute('aria-label','Show generation details');
  syncGenerationNewToggle();
  snapshotObjectUrls.forEach(url=>URL.revokeObjectURL(url));snapshotObjectUrls=[];
  $('snapshot').style.display='none';
  $('snapshot').dataset.runId='';
  $('snapshot-title').textContent='';
  $('snapshot-summary').replaceChildren();
  $('snapshot-prompt').textContent='';
  $('snapshot-images').replaceChildren();
  $('generation-log-details').open=false;
  $('log').textContent='Nothing running.';
  $('track').style.display='none';
  $('bar').style.width='0';
  $('ptext').textContent='';
  $('preview').onload=null;
  $('preview').onerror=null;
  $('preview').removeAttribute('src');
  hideRunPreview();
}
function setGenerationExpanded(expanded,scroll=false){
  if(expanded){
    openGenerationModal();
    if(scroll)$('generation-modal').scrollTo({top:0,behavior:'smooth'});
  }else closeGenerationModal();
}
let latestQueue=[],queueSignature='',seenCompletedRunId=null;
function syncGenerationNewToggle(){
  const modal=$('generation-modal'),toggle=$('generation-new-toggle');
  if(!modal||!toggle)return;
  const showForm=modal.classList.contains('show-form');
  toggle.setAttribute('aria-expanded',String(showForm));
  toggle.setAttribute('aria-pressed',String(showForm));
  toggle.setAttribute('aria-label',showForm?'Hide generation form':'Write another generation');
  const label=toggle.querySelector('span');
  if(label)label.textContent=showForm?'Hide form':'New generation';
}
function queueItemName(item){
  const snap=item.snapshot||item;
  return snap.model_label||item.model_label||snap.model||item.model||'Generation';
}
function renderQueue(s){
  latestQueue=s&&Array.isArray(s.queue)?s.queue:[];
  const container=$('generation-queue'),list=$('generation-queue-list');
  if(!container||!list)return;
  container.hidden=!latestQueue.length;
  container.classList.toggle('is-standalone',!s||s.state!=='running');
  const queuedTotal=latestQueue.filter(item=>(item.state||'queued')==='queued').length;
  const title=$('generation-queue-title');
  if(title)title.textContent=queuedTotal?'Up next':'Failed / cancelled';
  const signature=latestQueue.map(item=>item.run_id+':'+(item.state||'queued')).join('|');
  if(signature===queueSignature)return;
  queueSignature=signature;
  list.replaceChildren();
  let queuedIndex=0;
  latestQueue.forEach(item=>{
    const state=item.state==='failed'||item.state==='cancelled'?item.state:'queued';
    const isQueued=state==='queued';
    const myQueuedIndex=isQueued?queuedIndex++:-1;
    const snap=item.snapshot||item;
    const name=queueItemName(item);
    const row=document.createElement('div');
    row.className='generation-queue-row'+(isQueued?'':' is-'+state);
    const pos=document.createElement('span');pos.className='generation-queue-pos';
    pos.textContent=isQueued?String(myQueuedIndex+1):(state==='failed'?'!':'–');
    const main=document.createElement('span');main.className='generation-queue-main';
    const nameEl=document.createElement('span');nameEl.className='generation-queue-name';nameEl.textContent=name;
    const promptText=String(snap.prompt||item.prompt||'').replace(/\s+/g,' ').trim();
    const dims=(snap.w||item.w)&& (snap.h||item.h)?' · '+snap.w+'×'+snap.h:'';
    const meta=document.createElement('span');meta.className='generation-queue-meta';
    const prefix=state==='failed'?'Failed · ':state==='cancelled'?'Cancelled · ':'';
    meta.textContent=prefix+(promptText?promptText.slice(0,70):'No prompt preview')+dims;
    meta.title=promptText;
    main.append(nameEl,meta);
    const actions=document.createElement('span');actions.className='generation-queue-actions';
    const makeButton=(action,icon,label,disabled)=>{
      const button=document.createElement('button');button.type='button';
      button.dataset.action=action;button.dataset.runId=item.run_id;
      button.setAttribute('aria-label',label);button.title=label;button.disabled=!!disabled;
      button.innerHTML=iconMarkup(icon);return button;
    };
    if(isQueued){
      actions.append(
        makeButton('up','arrow-up','Move '+name+' earlier in the queue',myQueuedIndex===0),
        makeButton('down','arrow-down','Move '+name+' later in the queue',myQueuedIndex===queuedTotal-1),
        makeButton('cancel','x','Cancel queued generation '+name,false),
      );
    }else{
      actions.append(
        makeButton('retry-lite','gauge','Retry '+name+' with lower memory load',false),
        makeButton('retry','refresh-cw','Retry '+name,false),
        makeButton('dismiss','x','Remove '+name+' from the list',false),
      );
    }
    row.append(pos,main,actions);list.appendChild(row);
  });
}
$('generation-queue-list').addEventListener('click',async event=>{
  const button=event.target.closest('button[data-action]');
  if(!button||button.disabled)return;
  const runId=button.dataset.runId,action=button.dataset.action;
  button.disabled=true;
  try{
    if(action==='cancel'){
      const result=await api('/api/queue/cancel',{run_id:runId});
      if(result.error)throw new Error(result.error);
    }else if(action==='retry'){
      const result=await api('/api/queue/retry',{run_id:runId});
      if(result.error)throw new Error(result.error);
    }else if(action==='retry-lite'){
      const result=await api('/api/queue/retry',{run_id:runId,lite:true});
      if(result.error)throw new Error(result.error);
      $('model-picker-status').textContent='Retrying with lower memory load — added to the generation queue.';
    }else if(action==='dismiss'){
      const result=await api('/api/queue/dismiss',{run_id:runId});
      if(result.error)throw new Error(result.error);
    }else{
      const ids=latestQueue.filter(item=>(item.state||'queued')==='queued').map(item=>item.run_id);
      const index=ids.indexOf(runId);
      const swap=action==='up'?index-1:index+1;
      if(index<0||swap<0||swap>=ids.length)return;
      [ids[index],ids[swap]]=[ids[swap],ids[index]];
      const result=await api('/api/queue/reorder',{run_ids:ids});
      if(result.error)throw new Error(result.error);
    }
    poll();
  }catch(error){
    showErrorAlert(error.message||'Could not update the generation queue','Generation queue');
    poll();
  }
});
let failedGenerations=[];
function renderFailedGenerations(){
  const list=$('failed-generations-list');if(!list)return;
  list.replaceChildren();
  for(const item of failedGenerations){
    const snap=item.snapshot||{};
    const name=item.model_label||snap.model_label||item.model||'Generation';
    const row=document.createElement('div');row.className='generation-queue-row is-failed failed-gen-row';
    const loadBtn=document.createElement('button');loadBtn.type='button';loadBtn.className='failed-gen-load';
    loadBtn.dataset.action='load';loadBtn.dataset.runId=item.run_id;loadBtn.disabled=!item.has_payload;
    loadBtn.setAttribute('aria-label',item.has_payload?('Load failed generation '+name+' into the generation form'):'No saved details for this generation');
    const nameEl=document.createElement('span');nameEl.className='generation-queue-name';nameEl.textContent=name;
    const when=item.ended_at?new Date(item.ended_at*1000).toLocaleString([],{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}):'';
    const promptText=String(snap.prompt||item.prompt||'').replace(/\s+/g,' ').trim();
    const dims=(item.w||snap.w)&&(item.h||snap.h)?String(item.w||snap.w)+'×'+String(item.h||snap.h):'';
    const meta=document.createElement('span');meta.className='generation-queue-meta';
    meta.textContent=[when,item.duration_seconds?duration(item.duration_seconds):'',dims,promptText?promptText.slice(0,60):(item.has_payload?'No prompt preview':'No saved details')].filter(Boolean).join(' · ');
    loadBtn.append(nameEl,meta);
    const actions=document.createElement('span');actions.className='generation-queue-actions';
    const makeButton=(action,icon,label,disabled)=>{
      const button=document.createElement('button');button.type='button';
      button.dataset.action=action;button.dataset.runId=item.run_id;
      button.setAttribute('aria-label',label);button.title=label;button.disabled=!!disabled;
      button.innerHTML=iconMarkup(icon);return button;
    };
    actions.append(
      makeButton('retry-lite','gauge','Retry '+name+' with lower memory load',!item.has_payload),
      makeButton('retry','refresh-cw','Retry '+name,!item.has_payload),
      makeButton('dismiss','x','Remove '+name+' from the failed generations list',false),
    );
    row.append(loadBtn,actions);list.appendChild(row);
  }
}
async function refreshFailedGenerations(){
  const status=$('failed-generations-status');
  failedGenerations=await api('/api/failed-generations?limit=100');
  if(!Array.isArray(failedGenerations))throw new Error('Could not load failed generations.');
  renderFailedGenerations();
  if(status)status.textContent=failedGenerations.length
    ?failedGenerations.length+' failed generation'+(failedGenerations.length===1?'':'s')+' — click one to load it into the form.'
    :'No failed generations recorded.';
}
function openFailedGenerations(){
  openStudioModal($('failed-generations-modal'));
  $('failed-generations-status').textContent='Loading failed generations…';
  refreshFailedGenerations().catch(()=>{$('failed-generations-status').textContent='Could not load failed generations.';});
}
async function loadFailedGeneration(item){
  if(!item||!item.has_payload)return;
  const snap=item.snapshot||{};
  closeStudioModal($('failed-generations-modal'));
  const modal=$('generation-modal');
  openGenerationModal();
  setGenerationDetailsExpanded(false);
  if(latestJobStatus?.state==='running'){modal.classList.add('show-form');syncGenerationNewToggle();}
  const modelId=snap.model||item.model;
  if(modelId&&models.some(model=>model.id===modelId)){$('model').value=modelId;applyModel();}
  if(snap.w)$('w').value=String(snap.w);
  if(snap.h)$('h').value=String(snap.h);
  syncRatioControlsFromDimensions(true);
  $('steps').value=snap.steps===null||snap.steps===undefined?'':String(snap.steps);
  $('seed').value=snap.seed===null||snap.seed===undefined?'':String(snap.seed);
  $('cfg').value=snap.cfg===null||snap.cfg===undefined?'':String(snap.cfg);
  syncCfgControls('cfg');
  $('neg').value=snap.neg||'';
  $('extra').value=snap.extra||'';
  if(snap.image_strength!==null&&snap.image_strength!==undefined)$('image-strength').value=String(snap.image_strength);
  if(snap.offload!==null&&snap.offload!==undefined)$('offload').checked=Boolean(snap.offload);
  $('prompt').value=snap.prompt||'';
  $('generation-collection').value=snap.collection||'';
  renderGenerationCollectionSelection();
  editFiles=[];
  const refs=Array.isArray(snap.references)?snap.references:[];
  const sourceImages=Array.isArray(item.source_images)?item.source_images:[];
  for(let index=0;index<refs.length;index++){
    if(!refs[index]||!refs[index].url)continue;
    try{
      const response=await fetch(refs[index].url);
      if(!response.ok)continue;
      const blob=await response.blob();
      const file=new File([blob],refs[index].name||('reference-'+(index+1)),{type:blob.type||'image/png'});
      if(sourceImages[index])file.gallerySourceName=sourceImages[index];
      editFiles.push(file);
    }catch{}
  }
  renderEditFiles();
  saveFormState();void saveEditDraft();
  $('model-picker-status').textContent='Loaded failed generation — edit it and press Generate to retry.';
  $('warn').textContent='';
  if(!isMobileViewport())$('prompt').focus({preventScroll:true});
}
$('failed-generations-open').addEventListener('click',openFailedGenerations);
$('failed-generations-close').addEventListener('click',()=>closeStudioModal($('failed-generations-modal')));
$('failed-generations-modal').addEventListener('click',event=>{
  if(event.target===$('failed-generations-modal'))closeStudioModal($('failed-generations-modal'));
});
$('failed-generations-list').addEventListener('click',async event=>{
  const button=event.target.closest('button[data-action]');
  if(!button||button.disabled)return;
  const item=failedGenerations.find(entry=>entry.run_id===button.dataset.runId);
  if(!item)return;
  const action=button.dataset.action;
  if(action==='load'){loadFailedGeneration(item);return;}
  button.disabled=true;
  try{
    let result;
    if(action==='retry')result=await api('/api/queue/retry',{run_id:item.run_id});
    else if(action==='retry-lite')result=await api('/api/queue/retry',{run_id:item.run_id,lite:true});
    else if(action==='dismiss')result=await api('/api/queue/dismiss',{run_id:item.run_id});
    else return;
    if(result.error)throw new Error(result.error);
    await refreshFailedGenerations();
    poll();
  }catch(error){
    showErrorAlert(error.message||'Could not update the failed generation','Failed generation');
    button.disabled=false;
  }
});
function syncMiniAppGenerationStatus(){
  const status=$('mini-app-generation-status'),progress=$('mini-app-generation-progress');
  const fill=$('mini-app-generation-progress-fill'),s=latestJobStatus;
  const running=s&&s.state==='running';
  const queued=s&&Array.isArray(s.queue)?s.queue.filter(item=>(item.state||'queued')==='queued').length:0;
  const launcher=$('prompt-vault-open');
  const compact=$('generation-modal');
  const compactView=$('generation-running');
  compact.classList.toggle('is-generating',!!running);
  compactView.setAttribute('aria-hidden',String(!running));
  status.hidden=!running&&!queued;
  progress.hidden=!running;
  const cancelButton=$('generation-running-cancel');
  cancelButton.disabled=!running||cancelRequested;
  cancelButton.textContent=cancelRequested?'Cancelling…':'Cancel generation';
  launcher.classList.toggle('is-running',!!running);
  launcher.classList.toggle('is-indeterminate',!!running&&!(s.progress&&Number(s.progress.total)>0));
  if(!running){
    if(queued){
      status.textContent=queued+' generation'+(queued===1?'':'s')+' waiting in queue';
      launcher.setAttribute('aria-label','Open mini apps. '+queued+' generation'+(queued===1?'':'s')+' waiting in queue');
      launcher.title=queued+' waiting';
    }else{
      launcher.setAttribute('aria-label','Open mini apps');
      launcher.title='Mini apps';
    }
    return;
  }
  const p=s.progress;
  const ratio=p&&Number(p.total)>0?Math.max(0,Math.min(1,Number(p.cur)/Number(p.total))):null;
  status.textContent=progressText(p);
  progress.classList.toggle('is-indeterminate',ratio===null);
  fill.style.width=ratio===null?'35%':(ratio*100)+'%';
  if(ratio!==null)progress.setAttribute('aria-valuenow',String(Math.round(ratio*100)));
  else progress.removeAttribute('aria-valuenow');
  progress.setAttribute('aria-label',status.textContent);
  $('generation-running-label').textContent='Generation in progress';
  $('generation-running-elapsed').textContent='Generating · '+duration(s.elapsed||0);
  $('generation-running-detail').textContent=status.textContent+(queued?' · '+queued+' waiting in queue':'');
  const track=$('generation-running-track'),compactFill=$('generation-running-fill');
  track.classList.toggle('is-indeterminate',ratio===null);
  compactFill.style.width=ratio===null?'35%':(ratio*100)+'%';
  if(ratio!==null)track.setAttribute('aria-valuenow',String(Math.round(ratio*100)));
  else track.removeAttribute('aria-valuenow');
  const ring=launcher.querySelector('.ring-value');
  ring.style.strokeDashoffset=ratio===null?'128':String(201.06*(1-ratio));
  launcher.setAttribute('aria-label','Open mini apps. Generation in progress'+(ratio===null?'':', '+Math.round(ratio*100)+' percent')+(queued?', '+queued+' waiting in queue':''));
  launcher.title='Generation in progress'+(ratio===null?'':' · '+Math.round(ratio*100)+'%')+(queued?' · '+queued+' waiting':'');
}
function syncGenerationControls(){
  syncMiniAppGenerationStatus();
}
$('generation-close').addEventListener('click',closeGenerationModal);
$('generation-running-cancel').addEventListener('click',cancelGeneration);
$('generation-details-toggle').addEventListener('click',()=>{
  setGenerationDetailsExpanded(!$('generation-modal').classList.contains('show-details'));
});
$('generation-new-toggle').addEventListener('click',()=>{
  const modal=$('generation-modal');
  const beforeHeight=modal.open?modal.getBoundingClientRect().height:0;
  const showForm=!modal.classList.contains('show-form');
  modal.classList.toggle('show-form',showForm);
  if(showForm)setGenerationDetailsExpanded(false);
  syncGenerationNewToggle();
  requestAnimationFrame(()=>{
    if(!modal.open)return;
    const afterHeight=modal.getBoundingClientRect().height;
    if(Math.abs(afterHeight-beforeHeight)>2){
      modal.animate(
        [{height:beforeHeight+'px'},{height:afterHeight+'px'}],
        {duration:240,easing:'cubic-bezier(.2,.8,.2,1)'}
      );
    }
    if(showForm&&!isMobileViewport())$('prompt').focus({preventScroll:true});
  });
});
$('state').addEventListener('click',()=>{
  openGenerationModal(true);
});
$('generation-again').addEventListener('click',()=>{
  resetCompletedGenerationView();
  const modal=$('generation-modal');
  modal.scrollTo({top:0,behavior:'smooth'});
});
$('generation-modal').addEventListener('cancel',event=>{event.preventDefault();closeGenerationModal();});
$('generation-modal').addEventListener('click',event=>{
  if(event.target===$('generation-modal'))closeGenerationModal();
});
function renderGenerationCollectionSelection(){
  const value=$('generation-collection').value.trim();
  $('collection-selection').hidden=!value;
  $('collection-selection').textContent=value?'Selected collection · '+value:'';
  $('collection-action-label').textContent=value?'Change collection':'Add to collection';
}
function renderGenerationCollectionOptions(){
  const host=$('generation-collection-list'),query=$('generation-collection-search').value.trim().toLocaleLowerCase();
  const names=[...new Set(galleryItems.map(item=>item.meta&&item.meta.collection).filter(Boolean))]
    .sort((a,b)=>a.localeCompare(b));
  const matches=names.filter(name=>name.toLocaleLowerCase().includes(query));
  host.replaceChildren();
  if(!matches.length){
    const empty=document.createElement('p');empty.className='muted';
    empty.textContent=query?'No matching collections.':'No collections yet. Enter a name below to create one.';
    host.appendChild(empty);
  }
  for(const name of matches){
    const button=document.createElement('button');button.type='button';
    button.className='generation-collection-option';button.textContent=name;
    button.setAttribute('aria-pressed',String($('generation-collection-new').value.trim()?false:$('generation-collection').value===name));
    button.addEventListener('click',()=>applyCollection(name));
    host.appendChild(button);
  }
}
const collectionPopover=$('generation-collection-popover');
function openCollectionPopover(){
  $('generation-collection-search').value='';
  $('generation-collection-new').value='';
  renderGenerationCollectionOptions();
  collectionPopover.hidden=false;
  $('collection-add-open').setAttribute('aria-expanded','true');
  $('generation-collection-search').focus();
}
function closeCollectionPopover(){
  collectionPopover.hidden=true;
  $('collection-add-open').setAttribute('aria-expanded','false');
}
function applyCollection(value){
  $('generation-collection').value=value;
  $('generation-collection-new').value='';
  renderGenerationCollectionSelection();
  saveFormState();
  closeCollectionPopover();
}
$('collection-add-open').addEventListener('click',event=>{
  event.stopPropagation();
  if(collectionPopover.hidden)openCollectionPopover();else closeCollectionPopover();
});
document.addEventListener('pointerdown',event=>{
  if(collectionPopover.hidden)return;
  if(collectionPopover.contains(event.target)||$('collection-add-open').contains(event.target))return;
  closeCollectionPopover();
});
document.addEventListener('keydown',event=>{
  if(event.key!=='Escape'||collectionPopover.hidden)return;
  event.preventDefault();event.stopPropagation();
  closeCollectionPopover();$('collection-add-open').focus();
});
$('generation-collection-search').addEventListener('input',renderGenerationCollectionOptions);
$('generation-collection-new').addEventListener('input',()=>{
  $('generation-collection').value='';
  renderGenerationCollectionSelection();renderGenerationCollectionOptions();
});
$('generation-collection-new').addEventListener('keydown',event=>{
  if(event.key!=='Enter')return;
  event.preventDefault();
  const newName=$('generation-collection-new').value.trim().slice(0,64);
  if(newName)applyCollection(newName);
});
$('generation-collection-use').addEventListener('click',()=>{
  const newName=$('generation-collection-new').value.trim().slice(0,64);
  applyCollection(newName||$('generation-collection').value);
});
$('generation-collection-clear').addEventListener('click',()=>applyCollection(''));
renderGenerationCollectionSelection();

const FORM_STATE_KEY='local-image-studio-form-v1';
const OFFLOAD_STATE_KEY='local-image-studio-offload-by-model-v1';
const FORM_FIELDS=['model','prompt','neg','aspect-ratio','resolution','w','h','steps','seed','cfg','extra','image-strength'];
let activeOffloadModelId=null;
function readOffloadPreferences(){
  try{
    const value=JSON.parse(localStorage.getItem(OFFLOAD_STATE_KEY)||'{}');
    return value&&typeof value==='object'&&!Array.isArray(value)?value:{};
  }catch{return {};}
}
function saveOffloadPreference(modelId,value){
  if(!modelId)return;
  try{
    const preferences=readOffloadPreferences();
    preferences[modelId]=Boolean(value);
    localStorage.setItem(OFFLOAD_STATE_KEY,JSON.stringify(preferences));
  }catch{}
}
function resetOffloadPreference(modelId){
  if(!modelId)return;
  try{
    const preferences=readOffloadPreferences();
    delete preferences[modelId];
    localStorage.setItem(OFFLOAD_STATE_KEY,JSON.stringify(preferences));
  }catch{}
}
function syncCfgControls(source){
  const value=Number($(source).value);
  if(!Number.isFinite(value)||value<0)return;
  const normalized=String(value);
  $('cfg').value=normalized;
  $('cfg-value-label').textContent=normalized;
  $('cfg-range').value=String(Math.max(0,Math.min(10,value)));
  saveFormState();
}
$('cfg-range').addEventListener('input',()=>syncCfgControls('cfg-range'));
$('cfg').addEventListener('input',()=>syncCfgControls('cfg'));
function saveFormState(){
  try{
    const state=Object.fromEntries(FORM_FIELDS.map(id=>[id,$(id).value]));
    state.collection=$('generation-collection').value;
    localStorage.setItem(FORM_STATE_KEY,JSON.stringify(state));
    saveOffloadPreference(activeOffloadModelId,$('offload').checked);
  }catch{}
}
function restoreFormState(){
  let state;
  try{state=JSON.parse(localStorage.getItem(FORM_STATE_KEY)||'null');}catch{return;}
  if(!state||typeof state!=='object')return;
  if(state.model&&models.some(model=>model.id===state.model&&model.available&&model.visible!==false)){
    $('model').value=state.model;
    applyModel();
  }
  for(const id of FORM_FIELDS){
    if(id==='model'||typeof state[id]!=='string')continue;
    const element=$(id);
    if(element){
      if(id==='offload')element.checked=state[id]==='true';
      else element.value=state[id];
    }
  }
  syncCfgControls('cfg');
  if(typeof state.collection==='string'){
    $('generation-collection').value=state.collection.slice(0,64);
    renderGenerationCollectionSelection();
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
const EDIT_DRAFT_DB='local-image-studio-edit-draft-v1';
const SUBMITTED_DRAFT_KEY='local-image-studio-submitted-draft-v1';
let submittedDraftRunId;
try{submittedDraftRunId=localStorage.getItem(SUBMITTED_DRAFT_KEY);}catch{}
function rememberSubmittedDraft(runId){
  submittedDraftRunId=runId;
  try{
    if(runId)localStorage.setItem(SUBMITTED_DRAFT_KEY,runId);
    else localStorage.removeItem(SUBMITTED_DRAFT_KEY);
  }catch{}
}
function resetSuccessfulDraft(){
  for(const id of ['prompt','neg','seed','extra','generation-collection','image'])$(id).value='';
  renderGenerationCollectionSelection();
  editFiles=[];
  applyModel();
  renderEditFiles();
  saveFormState();
  void saveEditDraft();
}
let editDraftDbPromise;
function openEditDraftDb(){
  if(!window.indexedDB)return Promise.reject(new Error('Persistent image storage is unavailable'));
  if(!editDraftDbPromise){
    editDraftDbPromise=new Promise((resolve,reject)=>{
      const request=indexedDB.open(EDIT_DRAFT_DB,1);
      request.onupgradeneeded=()=>request.result.createObjectStore('references',{keyPath:'position'});
      request.onsuccess=()=>resolve(request.result);
      request.onerror=()=>reject(request.error||new Error('Could not open image storage'));
    });
  }
  return editDraftDbPromise;
}
async function saveEditDraft(){
  $('edit-draft-status').textContent=editFiles.length?'Saving reference images on this device…':'';
  try{
    const db=await openEditDraftDb();
    await new Promise((resolve,reject)=>{
      const tx=db.transaction('references','readwrite'),store=tx.objectStore('references');
      store.clear();
      editFiles.forEach((file,position)=>store.put({
        position,name:file.name,type:file.type,lastModified:file.lastModified,
        blob:file.slice(0,file.size,file.type),gallerySourceName:file.gallerySourceName||null,
        assetId:file.assetId||null
      }));
      tx.oncomplete=resolve;
      tx.onerror=()=>reject(tx.error||new Error('Could not save reference images'));
      tx.onabort=()=>reject(tx.error||new Error('Could not save reference images'));
    });
    $('edit-draft-status').textContent=editFiles.length
      ?'Reference images saved on this device for reload.':'';
  }catch(error){
    $('edit-draft-status').textContent='Could not save reference images for reload in this browser.';
    console.warn('Could not persist edit references:',error);
  }
}
async function restoreEditDraft(){
  try{
    const db=await openEditDraftDb();
    const records=await new Promise((resolve,reject)=>{
      const tx=db.transaction('references','readonly'),request=tx.objectStore('references').getAll();
      request.onsuccess=()=>resolve(request.result||[]);
      request.onerror=()=>reject(request.error||new Error('Could not restore reference images'));
    });
    editFiles=records.map(record=>{
      const file=new File([record.blob],record.name,{type:record.type||'image/png',lastModified:record.lastModified||Date.now()});
      if(record.gallerySourceName)file.gallerySourceName=record.gallerySourceName;
      if(record.assetId)file.assetId=record.assetId;
      return file;
    });
    const total=editFiles.reduce((sum,file)=>sum+file.size,0);
    if(editFiles.length>modelImageLimit()||total>20*1024*1024){
      editFiles=[];
      await saveEditDraft();
      $('edit-draft-status').textContent='Saved edit inputs exceeded the current model’s limits and were cleared.';
      return;
    }
    renderEditFiles();
    if(editFiles.length){
      $('prompt').placeholder='Describe the change you want for the selected image'+(editFiles.length>1?'s':'')+'…';
      $('edit-draft-status').textContent='Restored '+editFiles.length+' reference image'+(editFiles.length===1?'':'s')+' from this device.';
    }
  }catch(error){
    $('edit-draft-status').textContent='Saved reference images could not be restored in this browser.';
    console.warn('Could not restore edit references:',error);
  }
}
for(const id of FORM_FIELDS){
  if(id==='model')continue;
  $(id).addEventListener('input',saveFormState);
  $(id).addEventListener('change',saveFormState);
  if(['w','h','steps','cfg','extra','image-strength','offload'].includes(id)){
    $(id).addEventListener('input',scheduleDurationEstimate);
    $(id).addEventListener('change',scheduleDurationEstimate);
  }
}
 $('model').addEventListener('change',()=>{applyModel();saveFormState();scheduleDurationEstimate();});

function applyModel(){
  const m=models.find(x=>x.id===$('model').value); if(!m) return;
  const d=m.defaults;
  $('w').value=d.w||''; $('h').value=d.h||''; $('steps').value=d.steps||''; $('cfg').value=d.cfg??'';
  syncCfgControls('cfg');
  syncRatioControlsFromDimensions();
  $('negwrap').style.display=m.neg?'block':'none';
  $('cfgwrap').style.display=m.cfg?'block':'none';
  $('editwrap').style.display=m.image?'block':'none';
  const isFlux1Reference=m.id==='flux1-abliterated';
  $('reference-label').textContent=isFlux1Reference?'Reference image':m.image_mode==='init'?'Starting image (img2img)':'Reference images';
  $('add-images').setAttribute('aria-label',isFlux1Reference?'Add reference image':m.image_mode==='init'?'Add starting image':'Add reference images');
  $('add-images').querySelector('span').textContent=isFlux1Reference?'Add reference':m.image_mode==='init'?'Add starting image':'Add';
  $('image-strength-wrap').hidden=!m.image_strength;
  $('image-strength').value=m.image_strength_default??'';
  $('image-strength').placeholder=m.image_strength_default===undefined?'CLI default':'Model default: '+m.image_strength_default;
  $('image-strength-wrap').querySelector('small').textContent=m.image_strength_default===undefined
    ?'Optional · leave blank to use the runner default.'
    :'Optional · default for this model: '+m.image_strength_default+'.';
  if(activeOffloadModelId&&activeOffloadModelId!==m.id)
    saveOffloadPreference(activeOffloadModelId,$('offload').checked);
  activeOffloadModelId=m.id;
  const offloadPreferences=readOffloadPreferences();
  $('offload-wrap').hidden=!m.offload;
  $('offload').checked=Object.prototype.hasOwnProperty.call(offloadPreferences,m.id)
    ?Boolean(offloadPreferences[m.id]):Boolean(m.offload_default);
  $('offload-note').textContent='Default for this model: '+(m.offload_default?'On':'Off')+'. Applies to this generation only.';
  if(m.id==='moss-image-nsfw'||m.id==='moss-image-nsfw-edit')setAdvancedOpen(true);
  const imageLimit=modelImageLimit(m);
  $('image-limit-note').textContent=isFlux1Reference
    ?'Optional reference image · one image, 20 MB maximum.'
    :m.image_mode==='init'
    ?'Optional · one starting image for image-to-image generation. This is not multi-image editing.'
    :m.requires_images
    ?'Required for this edit model · up to '+imageLimit+' reference images, 20 MB combined.'
    :'Optional reference images · up to '+imageLimit+' images, 20 MB combined.';
  $('prompt').placeholder=isFlux1Reference
    ?'Describe the image to generate using the reference image…'
    :m.image_mode==='init'
    ?'Describe the new image and how it should transform the starting image…'
    :m.image?(m.requires_images?'Describe the change you want for the selected image(s)…':'Describe the image, or describe how to edit the selected reference image(s)…'):'Describe the image. Klein and Qwen reward long, detailed prompts.';
  const tooManyImages=editFiles.length>imageLimit;
  $('warn').textContent=!m.available?(m.hint||'Unavailable')
    :tooManyImages?'This model accepts up to '+imageLimit+' reference images. Remove some before generating.':'';
  $('go').disabled=!m.available||tooManyImages;
  syncModelPickerSelection();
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
  $('advanced-toggle').classList.toggle('is-open',open);
  $('advanced-toggle').querySelector('span').textContent=open?'Hide advanced settings':'Advanced settings';
}
$('aspect-ratio').addEventListener('change',()=>{applyAspectAndResolution(true);scheduleDurationEstimate();});
$('resolution').addEventListener('change',()=>{applyAspectAndResolution();scheduleDurationEstimate();});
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
    o.textContent=m.display_name||m.label;
    sel.appendChild(o);
  }
  const first=models.find(m=>m.available&&m.visible!==false)||models.find(m=>m.visible!==false); if(first) sel.value=first.id;
  $('model-search').value='';
  renderModelPicker('');
  applyModel();
  restoreFormState();
  ensureVisibleModelSelection();
  await restoreEditDraft();
  scheduleDurationEstimate();
}
$('reset-form').addEventListener('click',async()=>{
  const result=await api('/api/reset',{});
  if(result.error){$('warn').textContent=result.error;showErrorAlert(result.error,'Could not reset the form');return;}
  $('prompt').value='';
  $('neg').value='';
  $('seed').value='';
  $('extra').value='';
  $('generation-collection').value='';
  renderGenerationCollectionSelection();
  try{localStorage.removeItem(FORM_STATE_KEY);}catch{}
  resetOffloadPreference($('model').value);
  $('image').value='';
  editFiles=[];
  renderEditFiles();
  await saveEditDraft();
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
    cfg:$('cfg').value,extra:$('extra').value,image_strength:$('image-strength').value,
    offload:$('offload').checked,
    collection:$('generation-collection').value.trim(),
    hf_token:localStorage.getItem('local-image-studio-hf-token')||''};
  const selected=models.find(x=>x.id===payload.model);
  if(selected&&selected.image&&editFiles.length){
    payload.images=await Promise.all(editFiles.map(file=>new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result);r.onerror=reject;r.readAsDataURL(file);})));
      payload.source_images=editFiles.map(file=>file.gallerySourceName||null);
      payload.source_image_names=editFiles.map(file=>file.gallerySourceName||file.name);
      payload.source_asset_ids=editFiles.map(file=>file.assetId||null);
  }else if(selected&&selected.requires_images){
    $('warn').textContent='Add one or more images to edit';return;
  }
  $('generation-modal').classList.remove('is-complete','show-details');
  $('generation-title').textContent='Generate image';
  const res=await api('/api/generate',payload);
  if(res.error){$('warn').textContent=res.error;showErrorAlert(res.error,'Could not start generation');return;}
  savePrompt(payload.prompt);
  if(res.run_id&&res.started){
    $('snapshot').dataset.runId=res.run_id;
    rememberSubmittedDraft(res.run_id);
    renderRunSnapshot(payload,selected,editFiles.slice());
    $('generation-modal').classList.remove('show-form');syncGenerationNewToggle();
    latestJobStatus={...(latestJobStatus||{}),state:'running',progress:null};
    syncGenerationControls();
    setGenerationExpanded(true);
    $('warn').textContent='';hideRunPreview();poll();
  }else if(res.run_id){
    $('model-picker-status').textContent='Added to generation queue at position '+res.position+'. It will run automatically.';
    $('prompt').value='';$('neg').value='';$('seed').value='';$('extra').value='';
    editFiles=[];renderEditFiles();
    rememberSubmittedDraft(null);
    saveFormState();void saveEditDraft();
    scheduleDurationEstimate();
    poll();
    $('prompt').focus({preventScroll:true});
  }
});
$('copy-log').addEventListener('click',async event=>{
  event.preventDefault();event.stopPropagation();
  const button=$('copy-log'),text=$('log').textContent||'';
  if(!await copyStudioText(text,button))return;
  button.textContent='Copied';
  button.classList.add('is-copied');
  setTimeout(()=>{
    button.textContent='Copy log';
    button.classList.remove('is-copied');
  },1500);
});
function renderRunSnapshot(payload,model,files){
  const box=$('snapshot');
  box.dataset.runId=payload.run_id||'';
  snapshotObjectUrls.forEach(url=>URL.revokeObjectURL(url));snapshotObjectUrls=[];
  const references=files.length
    ?files.map(file=>({name:file.name,file}))
    :Array.isArray(payload.references)?payload.references:[];
  const editing=references.length>0;
  const modelName=model?.display_name||model?.label||payload.model_label||payload.model;
  const title=$('snapshot-title');title.replaceChildren();
  title.append(document.createTextNode(editing
    ?'Editing '+files.length+' reference image'+(files.length===1?'':'s')+' with '
    :'Generating an image with '));
  if(model){
    const modelLink=document.createElement('button');modelLink.type='button';
    modelLink.className='snapshot-model-link';modelLink.textContent=modelName;
    modelLink.setAttribute('aria-label','Show details for '+modelName);
    modelLink.addEventListener('click',()=>openModelDetails(model));
    title.appendChild(modelLink);
  }else title.append(document.createTextNode(modelName||'Unknown model'));
  const entries=[
    ['Task',editing?'Image edit':'Text to image'],
    ['Command / script',payload.runner||model?.runner||'Unknown'],
    ['Size',(payload.w||'—')+' × '+(payload.h||'—')],
    ['Steps',payload.steps||'Model default'],
    ['Seed',payload.seed!==''&&payload.seed!==null?payload.seed:'Random']
  ];
  if(payload.cfg!==null&&payload.cfg!==undefined&&payload.cfg!=='')
    entries.push(['CFG',payload.cfg]);
  if(model?.offload)entries.push(['Offload to RAM',payload.offload?'On':'Off']);
  if(payload.neg)entries.push(['Negative prompt',payload.neg]);
  if(payload.extra)entries.push(['Extra args',payload.extra]);
  if(payload.collection)entries.push(['Collection',payload.collection]);
  const summary=$('snapshot-summary');summary.innerHTML='';
  for(const [label,value] of entries){
    const span=document.createElement('span');span.textContent=label+': '+value;summary.appendChild(span);
  }
  $('snapshot-prompt').textContent='Prompt: '+(payload.prompt||'—');
  const images=$('snapshot-images');images.innerHTML='';
  for(const reference of references){
    if(!reference.file&&!reference.url){
      const name=document.createElement('span');
      name.className='snapshot-reference-name';
      name.textContent=reference.name||'Reference image';
      images.appendChild(name);
      continue;
    }
    const img=document.createElement('img');img.className='snapshot-image';
    img.alt=reference.name||'Reference image';img.title=reference.name||'Reference image';
    if(reference.file){
      const url=URL.createObjectURL(reference.file);snapshotObjectUrls.push(url);img.src=url;
    }else if(reference.url){
      img.src=reference.url;
    }
    images.appendChild(img);
  }
  box.style.display='block';
}
$('stop').addEventListener('click',cancelGeneration);
$('image').addEventListener('change',()=>{
  const additions=Array.from($('image').files);
  $('image').value='';
  void addUploadedAssets(additions);
});

$('add-images').addEventListener('click',()=>openStudioModal($('add-image-source-modal')));
$('add-image-source-close').addEventListener('click',()=>closeStudioModal($('add-image-source-modal')));
$('add-from-device').addEventListener('click',()=>{
  closeStudioModal($('add-image-source-modal'));
  $('image').click();
});
const mediaLibrarySelection=new Set();
let mediaLibraryPurpose='generation',mediaLibraryFilter='all',mediaDeviceFiles=[];
let sourceAssetItems=[];
let assetsOpenedFromGeneration=false;
let assetsRouteActive=false;
let assetGenerationStatusUnavailable=false;
async function refreshAssetGenerationState(){
  try{
    const status=await api('/api/status');
    if(!status||!status.state)throw new Error('Could not confirm generation status');
    if(latestJobStatus?.state==='running'&&status.state!=='running'&&
       submittedDraftRunId&&status.snapshot?.run_id===submittedDraftRunId)setUI(status);
    lastState=status.state;
    assetGenerationStatusUnavailable=false;
    syncAssetPickerAvailability();
    return status.state;
  }catch(error){
    assetGenerationStatusUnavailable=true;
    syncAssetPickerAvailability();
    throw error;
  }
}
function syncAssetPickerAvailability(){
  const running=lastState==='running';
  const notice=$('assets-generation-notice');
  if(!notice)return;
  const selected=mediaLibrarySelection.size;
  const isWebp=mediaLibraryPurpose==='webp';
  $('assets-add-selected').textContent=isWebp
    ?'Continue to WebP settings ('+(selected+mediaDeviceFiles.length)+')'
    :modelImageLimit()===1&&editFiles.length&&selected
      ?'Replace reference image'
      :'Add selected as references ('+selected+')';
  notice.hidden=isWebp||(!running&&!assetGenerationStatusUnavailable);
  notice.textContent=running
    ?'A generation is running. You can browse or upload Assets, but cannot add references until it finishes.'
    :'Could not confirm generation status. Try again before adding references.';
  $('assets-add-selected').disabled=isWebp
    ?selected+mediaDeviceFiles.length===0
    :running||assetGenerationStatusUnavailable||!selected;
  $('assets-grid').querySelectorAll('.media-option').forEach(button=>{
    button.disabled=button.dataset.selectable!=='true'||(!isWebp&&running);
  });
}
function generationRunningNotice(){
  $('assets-generation-notice').hidden=false;
  $('assets-generation-notice').textContent=
    'A generation is running. You can browse or upload Assets, but cannot add references until it finishes.';
}
function fileAsDataUrl(file){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>{
      const extension=file.name.split('.').pop().toLowerCase();
      const mime=file.type==='image/png'||file.type==='image/jpeg'
        ?file.type:extension==='png'?'image/png':'image/jpeg';
      resolve(String(reader.result||'').replace(/^data:[^;,]+;base64,/,'data:'+mime+';base64,'));
    };
    reader.onerror=()=>reject(reader.error||new Error('Could not read image'));
    reader.readAsDataURL(file);
  });
}
async function addUploadedAssets(files){
  if(!files.length)return;
  const saveOnlyToLibrary=$('assets-modal').open;
  let generationBusy=false;
  try{generationBusy=await refreshAssetGenerationState()==='running';}
  catch{generationBusy=true;}
  if(!generationBusy){
    const combined=editFiles.concat(files);
    const total=combined.reduce((sum,file)=>sum+file.size,0);
    if(combined.length>modelImageLimit()){
      $('warn').textContent='The selected model accepts up to '+modelImageLimit()+' reference images';
      $('assets-status').textContent=$('warn').textContent;return;
    }
    if(total>20*1024*1024){
      $('warn').textContent='Combined input images must be smaller than 20 MB';
      $('assets-status').textContent=$('warn').textContent;return;
    }
  }
  $('assets-status').textContent='Saving uploaded image'+(files.length===1?'':'s')+' to Assets…';
  try{
    for(const file of files){
      const extension=file.name.split('.').pop().toLocaleLowerCase();
      const mime=file.type||({png:'image/png',jpg:'image/jpeg',jpeg:'image/jpeg',webp:'image/webp'}[extension]||'');
      if(!/^image\/(png|jpeg|webp)$/.test(mime))throw new Error('Choose a PNG, JPEG, or WebP image');
      const uploadFile=file.type?file:new File([file],file.name,{type:mime,lastModified:file.lastModified});
      const result=await api('/api/assets',{name:file.name,data:await fileAsDataUrl(uploadFile)});
      if(result.error)throw new Error(result.error);
      file.assetId=result.item.id;
      sourceAssetItems.unshift(result.item);
    }
    if(saveOnlyToLibrary){
      $('assets-status').textContent=files.length+' Asset'+(files.length===1?'':'s')+' saved to your library.';
      renderAssetsLibrary();
      return;
    }
    try{generationBusy=await refreshAssetGenerationState()==='running';}
    catch{generationBusy=true;}
    if(generationBusy){
      const message='Asset'+(files.length===1?'':'s')+' saved to your library, but not added as generation references because a generation is running or its status could not be confirmed.';
      $('warn').textContent=message;
      $('assets-status').textContent=message;
      if($('assets-modal').open)renderAssetsLibrary();
      return;
    }
    const combined=editFiles.concat(files);
    const total=combined.reduce((sum,file)=>sum+file.size,0);
    if(combined.length>modelImageLimit()||total>20*1024*1024){
      const message='Asset'+(files.length===1?'':'s')+' saved to your library, but could not be added because the reference limit was exceeded.';
      $('warn').textContent=message;
      $('assets-status').textContent=message;
      if($('assets-modal').open)renderAssetsLibrary();
      return;
    }
    editFiles=combined;
    renderEditFiles();
    await saveEditDraft();
    $('warn').textContent='';
    $('assets-status').textContent=files.length+' Asset'+(files.length===1?'':'s')+' saved and added to references.';
    if($('assets-modal').open){
      const returnToGeneration=!assetsOpenedFromGeneration;
      closeStudioModal($('assets-modal'));
      assetsOpenedFromGeneration=false;
      if(returnToGeneration)openGenerationModal();
    }
  }catch(error){
    $('warn').textContent=error.message||'Could not save uploaded Asset.';
    $('assets-status').textContent=$('warn').textContent;
    if($('assets-modal').open)renderAssetsLibrary();
  }
}
async function loadSourceAssets(){
  const [assets,gallery]=await Promise.all([api('/api/assets'),api('/api/gallery')]);
  if(assets.error)throw new Error(assets.error);
  sourceAssetItems=Array.isArray(assets.items)?assets.items:[];
  galleryItems=Array.isArray(gallery)?gallery:[];
}
function mediaItemKey(item){
  return item.type==='asset'?'asset:'+item.id:
    item.type==='device'?'device:'+item.index:'gallery:'+item.name;
}
function mediaItemSupportedForWebp(item){
  const name=String(item.name||'').toLowerCase();
  const mime=String(item.mime_type||'').toLowerCase();
  const expected=name.endsWith('.png')?'image/png':
    (name.endsWith('.jpg')||name.endsWith('.jpeg'))?'image/jpeg':'';
  return Boolean(expected)&&(!mime||mime===expected);
}
function mediaMimeFromName(name){
  const lower=String(name||'').toLowerCase();
  return lower.endsWith('.png')?'image/png':
    (lower.endsWith('.jpg')||lower.endsWith('.jpeg'))?'image/jpeg':'';
}
function mediaLibraryItems(){
  const assets=sourceAssetItems.map(item=>({...item,type:'asset'}));
  const gallery=galleryItems.map(item=>({
    ...item,type:'gallery',mime_type:mediaMimeFromName(item.name),available:true,
    thumbnail_url:galleryThumbnailUrl(item.name,item.meta?.nsfw===true),
  }));
  const device=mediaLibraryPurpose==='webp'
    ?mediaDeviceFiles.map((file,index)=>({
      type:'device',index,name:file.name,mime_type:file.type,available:true,
      byte_size:file.size,thumbnail_url:null,file,
    }))
    :[];
  return [...assets,...gallery,...device];
}
function renderAssetsLibrary(){
  const host=$('assets-grid'),query=$('assets-search').value.trim().toLocaleLowerCase();
  if(!nsfwUnlocked){
    galleryItems.filter(item=>item.meta?.nsfw===true)
      .forEach(item=>mediaLibrarySelection.delete('gallery:'+item.name));
  }
  const items=mediaLibraryItems();
  const matches=items.filter(item=>{
    if(mediaLibraryFilter!=='all'&&mediaLibraryFilter!==item.type)return false;
    if(item.type==='gallery'&&item.meta?.nsfw===true&&!nsfwUnlocked)return false;
    return [item.name,item.mime_type,item.meta?.prompt,item.meta?.model_name]
      .filter(Boolean).join(' ').toLocaleLowerCase().includes(query);
  });
  mediaLibraryObjectUrls.forEach(url=>URL.revokeObjectURL(url));
  mediaLibraryObjectUrls=[];
  host.replaceChildren();
  for(const item of matches){
    const key=mediaItemKey(item),isAsset=item.type==='asset',isGallery=item.type==='gallery';
    const locked=isGallery&&item.meta?.nsfw===true&&!nsfwUnlocked;
    const supported=mediaLibraryPurpose!=='webp'||mediaItemSupportedForWebp(item);
    const available=item.available!==false;
    const card=document.createElement('article');card.className='media-card';
    const button=document.createElement('button');
    button.type='button';button.className='media-option';
    button.dataset.selectable=String(available&&supported&&!locked);
    button.dataset.available=String(available);
    button.disabled=!available||!supported||locked||
      (mediaLibraryPurpose!=='webp'&&(lastState==='running'||assetGenerationStatusUnavailable));
    button.setAttribute('aria-pressed',String(mediaLibrarySelection.has(key)));
    const image=document.createElement('img');image.loading='lazy';image.alt='';
    if(item.type==='device'){
      const url=URL.createObjectURL(item.file);mediaLibraryObjectUrls.push(url);image.src=url;
    }else if(item.thumbnail_url)image.src=item.thumbnail_url;
    const name=document.createElement('span');name.textContent=item.name;name.title=item.name;
    const detail=document.createElement('small');
    const typeLabel=isAsset?'Asset':isGallery?'Generated':'Device upload';
    const restriction=locked?'NSFW · unlock to select':
      !available?'Unavailable':
      !supported?((item.mime_type==='image/webp'||item.name.toLowerCase().endsWith('.webp'))?'WebP · not convertible':'Unsupported format · PNG/JPEG only'):'';
    const description=restriction||(isGallery
      ?(mediaMimeFromName(item.name).replace('image/','').toUpperCase()||'Generated image')
      :formatBytes(item.byte_size));
    detail.textContent=[typeLabel,description].filter(Boolean).join(' · ');
    detail.className='media-type';
    button.append(image,name,detail);
    button.addEventListener('click',()=>{
      if(mediaLibraryPurpose!=='webp'&&(lastState==='running'||assetGenerationStatusUnavailable)){
        syncAssetPickerAvailability();return;
      }
      if(mediaLibrarySelection.has(key))mediaLibrarySelection.delete(key);
      else{
        if(mediaLibraryPurpose==='generation'&&modelImageLimit()===1){
          mediaLibrarySelection.clear();
        }
        mediaLibrarySelection.add(key);
      }
      button.setAttribute('aria-pressed',String(mediaLibrarySelection.has(key)));
      syncAssetPickerAvailability();
    });
    card.append(button);
    if(isAsset){
      const preview=document.createElement('button');
      preview.type='button';preview.className='media-preview';preview.title='Preview Asset';
      preview.setAttribute('aria-label','Preview Asset '+item.name);
      preview.innerHTML=iconMarkup('eye');preview.disabled=!available;
      preview.addEventListener('click',()=>openSourceAssetPreview(item.id,item.name));
      const remove=document.createElement('button');
      remove.type='button';remove.className='media-delete delete-overlay';remove.title='Delete Asset';
      remove.setAttribute('aria-label','Delete Asset '+item.name);remove.innerHTML=iconMarkup('trash');
      remove.addEventListener('click',async()=>{
        if(!confirmMediaDelete('Asset',item.name,item.use_count))return;
        remove.disabled=true;
        try{
          const result=await api('/api/assets/delete',{id:item.id});
          if(result.error)throw new Error(result.error);
          sourceAssetItems=sourceAssetItems.filter(asset=>asset.id!==item.id);
          mediaLibrarySelection.delete(key);
          $('assets-status').textContent='Asset deleted. Generated results and their history were kept.';
          renderAssetsLibrary();await loadGallery();
        }catch(error){
          remove.disabled=false;$('assets-status').textContent=error.message||'Could not delete Asset.';
        }
      });
      card.append(preview,remove);
    }else if(isGallery){
      const preview=document.createElement('button');
      preview.type='button';preview.className='media-preview';preview.title='Open generated image';
      preview.setAttribute('aria-label','Open generated image '+item.name);
      preview.innerHTML=iconMarkup('eye');preview.disabled=locked;
      preview.addEventListener('click',()=>{
        const index=galleryItems.findIndex(entry=>entry.name===item.name);
        if(index<0)return;
        closeStudioModal($('assets-modal'));lbIndex=index;renderLightbox();writeGalleryHash(item.name,true);
      });
      card.append(preview);
    }
    host.appendChild(card);
  }
  if(!matches.length){
    const empty=document.createElement('p');
    empty.textContent=query?'No media matches your search.':'No images in this section yet.';
    host.appendChild(empty);
  }
  syncAssetPickerAvailability();
}
let mediaLibraryObjectUrls=[];
function openMediaLibrary(purpose='generation',updateRoute=false,preserveSelection=false){
  mediaLibraryPurpose=purpose;
  mediaLibraryFilter='all';
  $('assets-search').value='';
  if(!preserveSelection){
    mediaLibrarySelection.clear();
    mediaDeviceFiles=[];
    $('media-device-files').value='';
  }
  assetsOpenedFromGeneration=$('generation-modal').open;
  $('assets-status').textContent='';
  $('assets-generation-notice').hidden=true;
  $('assets-title').textContent=purpose==='webp'?'Select images to convert':'Media library';
  $('assets-close').setAttribute('aria-label',purpose==='webp'?'Close image selection':'Close media library');
  $('assets-close').title=purpose==='webp'?'Close image selection':'Close media library';
  $('media-library-description').textContent=purpose==='webp'
    ?'Choose supported PNG/JPEG images from Assets, generated images, or this device to convert to WebP.'
    :'Select saved Assets or generated images to use as generation references.';
  $('media-device-upload').hidden=purpose!=='webp';
  $('assets-upload').hidden=purpose==='webp';
  $('media-tab-device').hidden=purpose!=='webp';
  document.querySelectorAll('#media-library-tabs [data-media-filter]').forEach(tab=>{
    const selected=tab.dataset.mediaFilter===mediaLibraryFilter;
    tab.setAttribute('aria-selected',String(selected));
  });
  $('assets-grid').innerHTML='<p>Loading media…</p>';
  syncAssetPickerAvailability();
  openStudioModal($('assets-modal'));
  $('assets-modal').focus({preventScroll:true});
  assetsRouteActive=purpose!=='webp'&&(updateRoute||location.hash==='#assets');
  if(updateRoute&&location.hash!=='#assets')history.pushState({assets:true},'','#assets');
  loadSourceAssets().then(()=>{
    if(!$('assets-modal').open)return;
    renderAssetsLibrary();
  }).catch(error=>{
    $('assets-status').textContent=error.message||'Could not load the media library.';
  });
  if(purpose!=='webp')refreshAssetGenerationState().catch(()=>{});
}
function openAssetsLibrary(updateRoute=false){
  openMediaLibrary('generation',updateRoute);
}
$('browse-media').addEventListener('click',()=>{
  closeStudioModal($('add-image-source-modal'));
  openMediaLibrary('generation');
});
$('media-tab-all').addEventListener('click',()=>setMediaLibraryFilter('all'));
$('media-tab-assets').addEventListener('click',()=>setMediaLibraryFilter('asset'));
$('media-tab-gallery').addEventListener('click',()=>setMediaLibraryFilter('gallery'));
$('media-tab-device').addEventListener('click',()=>setMediaLibraryFilter('device'));
function setMediaLibraryFilter(filter){
  mediaLibraryFilter=filter;
  document.querySelectorAll('#media-library-tabs [data-media-filter]').forEach(tab=>{
    tab.setAttribute('aria-selected',String(tab.dataset.mediaFilter===filter));
  });
  renderAssetsLibrary();
}
$('media-device-upload').addEventListener('click',()=>$('media-device-files').click());
$('media-device-files').addEventListener('change',()=>{
  mediaDeviceFiles=[...$('media-device-files').files];
  $('media-device-files').value='';
  for(const key of [...mediaLibrarySelection])if(key.startsWith('device:'))mediaLibrarySelection.delete(key);
  mediaDeviceFiles.forEach((_file,index)=>mediaLibrarySelection.add('device:'+index));
  $('assets-status').textContent='';
  renderAssetsLibrary();
});
$('assets-add-selected').addEventListener('click',async()=>{
  if(mediaLibraryPurpose==='webp'){
    const files=[...mediaLibrarySelection]
      .filter(key=>key.startsWith('device:'))
      .map(key=>mediaDeviceFiles[Number(key.slice(7))]).filter(Boolean);
    const refs=[...mediaLibrarySelection].filter(key=>!key.startsWith('device:'));
    if(!refs.length&&!files.length)return;
    closeStudioModal($('assets-modal'));
    openWebpConverter({selection:refs,files,returnToLibrary:true});
    return;
  }
  try{
    if(await refreshAssetGenerationState()==='running'){
      generationRunningNotice();return;
    }
    const refs=[...mediaLibrarySelection];
    if(!refs.length){$('assets-status').textContent='Select at least one image.';return;}
    const combined=modelImageLimit()===1&&refs.length===1?[]:editFiles.slice();
    for(const key of refs){
      if(key.startsWith('asset:')){
        const id=key.slice(6);
        if(combined.some(file=>file.assetId===id))continue;
        const asset=sourceAssetItems.find(item=>item.id===id);
        if(!asset||!asset.available)throw new Error('A selected Asset is unavailable.');
        const response=await fetch(asset.url);
        if(!response.ok)throw new Error('Could not load '+asset.name);
        const blob=await response.blob();
        const file=new File([blob],asset.name,{type:blob.type||asset.mime_type});
        file.assetId=asset.id;combined.push(file);
      }else if(key.startsWith('gallery:')){
        const name=key.slice(8);
        if(combined.some(file=>file.gallerySourceName===name||file.name===name))continue;
        const sourceItem=galleryItems.find(item=>item.name===name);
        if(!sourceItem)throw new Error('A selected gallery image is unavailable.');
        if(sourceItem.meta?.nsfw===true&&!nsfwUnlocked)throw new Error('Unlock NSFW images before using them.');
        const response=await fetch(galleryOutputUrl(name,sourceItem.meta?.nsfw===true));
        if(!response.ok)throw new Error('Could not load '+name);
        const blob=await response.blob();
        const file=new File([blob],name,{type:blob.type||'image/png'});
        file.gallerySourceName=name;combined.push(file);
      }
    }
    if(await refreshAssetGenerationState()==='running'){
      generationRunningNotice();return;
    }
    const total=combined.reduce((sum,file)=>sum+file.size,0);
    if(combined.length>modelImageLimit()||total>20*1024*1024){
      $('assets-status').textContent='Selection exceeds the limit of '+modelImageLimit()+' images or 20 MB combined.';
      return;
    }
    if($('generation-modal').classList.contains('is-complete'))resetCompletedGenerationView();
    editFiles=combined;renderEditFiles();await saveEditDraft();
    const returnToGeneration=!assetsOpenedFromGeneration;
    closeStudioModal($('assets-modal'));closeStudioModal($('add-image-source-modal'));
    assetsOpenedFromGeneration=false;
    if(returnToGeneration)openGenerationModal();
    $('warn').textContent='';
  }catch(error){
    $('assets-status').textContent=error.message||'Could not load selected media.';
  }
});
$('assets-search').addEventListener('input',renderAssetsLibrary);
$('assets-upload').addEventListener('click',()=>{
  $('image').click();
});
$('assets-close').addEventListener('click',()=>closeStudioModal($('assets-modal')));
$('assets-modal').addEventListener('close',()=>{
  mediaLibraryObjectUrls.forEach(url=>URL.revokeObjectURL(url));
  mediaLibraryObjectUrls=[];
  if(assetsRouteActive){
    assetsRouteActive=false;
    if(location.hash==='#assets')history.replaceState(null,'',location.pathname+location.search);
  }
});
function syncAssetsRoute(){
  if(location.hash==='#assets'){
    if(!$('assets-modal').open)openAssetsLibrary(false);
    else if($('assets-modal').classList.contains('is-closing')){
      cancelOverlayExit($('assets-modal'));
      assetsRouteActive=true;
    }
  }else if(assetsRouteActive&&$('assets-modal').open){
    assetsRouteActive=false;
    closeStudioModal($('assets-modal'));
  }
}
window.addEventListener('hashchange',syncAssetsRoute);
window.addEventListener('popstate',syncAssetsRoute);
if(location.hash==='#assets')openAssetsLibrary(false);
function renderEditFiles(){
  $('image-count').textContent=editFiles.length+'/'+modelImageLimit();
  const host=$('selected-images');host.innerHTML='';
  editObjectUrls.forEach(url=>URL.revokeObjectURL(url));editObjectUrls=[];
  editFiles.forEach((file,index)=>{
    const row=document.createElement('div');row.className='edit-image-row';
    const thumb=document.createElement('img');thumb.className='edit-image-thumb';thumb.alt='Preview of '+file.name;
    const url=URL.createObjectURL(file);editObjectUrls.push(url);thumb.src=url;
    const info=document.createElement('div');info.className='edit-image-info';
    const name=document.createElement('span');name.textContent=file.name+' ('+(file.size/1024/1024).toFixed(1)+' MB)';
    const dimensions=document.createElement('span');dimensions.className='edit-image-dimensions';dimensions.textContent='Reading source dimensions…';
    const useRatio=document.createElement('button');useRatio.type='button';useRatio.hidden=true;
    thumb.addEventListener('load',()=>{
      const width=thumb.naturalWidth,height=thumb.naturalHeight;
      const ratio=knownImageAspectRatio(width,height);
      dimensions.textContent='Source: '+width+' × '+height+' px · '+formatImageAspectRatio(width,height);
      if(ratio){
        useRatio.textContent='Use '+ratio;
        useRatio.title='Set output dimensions to the source image’s '+ratio+' aspect ratio';
        useRatio.hidden=false;
        useRatio.onclick=()=>{
          $('aspect-ratio').value=ratio;
          applyAspectAndResolution(true);
          scheduleDurationEstimate();
        };
      }
    });
    thumb.addEventListener('error',()=>{dimensions.textContent='Image dimensions unavailable';});
    info.append(name,dimensions);
    const remove=document.createElement('button');remove.type='button';remove.textContent='Remove';remove.setAttribute('aria-label','Remove '+file.name);
    remove.addEventListener('click',()=>{editFiles.splice(index,1);renderEditFiles();void saveEditDraft();});
    row.append(thumb,info,useRatio,remove);host.appendChild(row);
  });
  scheduleDurationEstimate();
}
function knownImageAspectRatio(width,height){
  const known=Object.entries(ASPECT_RATIOS).find(([,parts])=>
    Math.abs(width/height-parts[0]/parts[1])<0.005);
  return known?known[0]:null;
}
function formatImageAspectRatio(width,height){
  return knownImageAspectRatio(width,height)||(width/height).toFixed(2)+':1';
}
const HISTORY_KEY='local-image-studio-prompts-v1';
function getHistory(){try{return JSON.parse(localStorage.getItem(HISTORY_KEY)||'[]');}catch{return [];}}
function savePrompt(text){
  text=text.trim();if(!text)return;
  const items=getHistory().filter(x=>x!==text);items.unshift(text);
  localStorage.setItem(HISTORY_KEY,JSON.stringify(items.slice(0,50)));renderHistory();
}
function renderHistory(){
  const host=$('history'),items=getHistory();
  host.replaceChildren();
  items.forEach((text,index)=>{
    const row=document.createElement('div');row.className='history-row';
    const actions=document.createElement('div');actions.className='history-actions';
    const use=document.createElement('button');use.textContent=text;use.title=text;use.className='history-prompt';
    use.addEventListener('click',()=>$('prompt').value=text);
    const full=document.createElement('div');
    full.id='history-prompt-'+index;full.className='history-full';full.textContent=text;full.hidden=true;
    const expand=document.createElement('button');
    expand.className='history-icon';expand.innerHTML=iconMarkup('chevron-down');
    expand.setAttribute('aria-controls',full.id);
    expand.setAttribute('aria-expanded','false');
    expand.title='Expand prompt';
    expand.setAttribute('aria-label',expand.title);
    expand.addEventListener('click',()=>{
      full.hidden=!full.hidden;
      use.textContent=full.hidden?text:'Use prompt';
      expand.title=full.hidden?'Expand prompt':'Collapse prompt';
      expand.setAttribute('aria-label',expand.title);
      expand.setAttribute('aria-expanded',String(!full.hidden));
    });
    const copy=document.createElement('button');
    copy.className='history-icon';copy.innerHTML=iconMarkup('clipboard-copy');
    copy.title='Copy prompt';copy.setAttribute('aria-label',copy.title);
    copy.setAttribute('aria-live','polite');
    let copyTimer;
    copy.addEventListener('click',async()=>{
      if(!await copyStudioText(text,copy))return;
      clearTimeout(copyTimer);
      copy.classList.add('is-copied');
      copy.innerHTML=iconMarkup('check');
      copy.title='Copied';copy.setAttribute('aria-label',copy.title);
      copyTimer=setTimeout(()=>{
        copy.classList.remove('is-copied');
        copy.innerHTML=iconMarkup('clipboard-copy');
        copy.title='Copy prompt';copy.setAttribute('aria-label',copy.title);
      },1600);
    });
    const del=document.createElement('button');del.textContent='Delete';del.addEventListener('click',()=>{localStorage.setItem(HISTORY_KEY,JSON.stringify(getHistory().filter(x=>x!==text)));renderHistory();});
    actions.append(use,expand,copy,del);
    row.append(actions,full);host.appendChild(row);
  });
  $('clearhistory').disabled=items.length===0;
}
$('clearhistory').addEventListener('click',()=>{localStorage.removeItem(HISTORY_KEY);renderHistory();});
let promptVaultItems=[];
function renderPromptVault(){
  const host=$('prompt-vault-list'),query=$('prompt-vault-search').value.trim().toLocaleLowerCase();
  const matches=promptVaultItems.filter(item=>
    (item.title+' '+item.prompt).toLocaleLowerCase().includes(query));
  host.replaceChildren();
  for(const item of matches){
    const card=document.createElement('article');card.className='prompt-vault-entry';
    const title=document.createElement('h3');title.textContent=item.title||'Untitled idea';
    const created=document.createElement('time');
    const date=new Date(Number(item.created_at||0)*1000);
    created.textContent=Number.isFinite(date.getTime())?date.toLocaleString():'Saved prompt';
    const text=document.createElement('p');text.textContent=item.prompt;
    const actions=document.createElement('div');actions.className='prompt-vault-entry-actions';
    const use=document.createElement('button');use.type='button';use.textContent='Use prompt';
    use.addEventListener('click',()=>{
      $('prompt').value=item.prompt;
      saveFormState();
      closeStudioModal($('prompt-vault-modal'));
      setGenerationExpanded(true,true);
      $('prompt').focus({preventScroll:true});
      $('prompt').scrollIntoView({behavior:'smooth',block:'center'});
    });
    const remove=document.createElement('button');remove.type='button';remove.textContent='Delete';
    remove.addEventListener('click',async()=>{
      remove.disabled=true;
      try{
        const result=await api('/api/prompt-vault/delete',{id:item.id});
        if(result.error)throw new Error(result.error);
        $('prompt-vault-status').textContent='Idea deleted.';
        await loadPromptVault();
      }catch(error){
        remove.disabled=false;
        $('prompt-vault-status').textContent=error.message||'Could not delete idea.';
      }
    });
    actions.append(use,remove);card.append(title,created,text,actions);host.appendChild(card);
  }
  $('prompt-vault-empty').hidden=matches.length>0;
  if(!matches.length)$('prompt-vault-empty').textContent=query
    ?'No saved ideas match that search.'
    :promptVaultItems.length?'No saved ideas yet.':'No saved ideas yet. Add one above, or open the vault while a prompt is in the editor to start with that prompt.';
}
async function loadPromptVault(){
  try{
    const result=await api('/api/prompt-vault');
    if(result.error)throw new Error(result.error);
    promptVaultItems=Array.isArray(result.items)?result.items:[];
    renderPromptVault();
    return true;
  }catch(error){
    $('prompt-vault-status').textContent=error.message||'Could not load prompt vault.';
    return false;
  }
}
function closeMiniApps(){closeStudioModal($('mini-apps-modal'));}
function openMiniApps(){
  const dialog=$('mini-apps-modal');
  syncGenerationControls();
  openStudioModal(dialog,$('mini-apps-close'));
}
$('prompt-vault-open').addEventListener('click',openMiniApps);
$('mini-apps-close').addEventListener('click',()=>closeMiniApps());
$('mini-apps-modal').addEventListener('click',event=>{
  if(event.target===$('mini-apps-modal'))closeMiniApps();
});
$('mini-app-generation').addEventListener('click',()=>{
  openGenerationModal();
});
$('mini-app-assets').addEventListener('click',()=>{
  closeMiniApps();
  openAssetsLibrary();
});
$('mini-app-webp').addEventListener('click',()=>{
  closeMiniApps();
  openWebpLibrary();
});
$('mini-app-prompts').addEventListener('click',openPromptVault);
$('mini-app-lock').addEventListener('click',()=>{
  requestScreenLock();
});
let webpLocalFiles=[],webpSelectionRefs=[],webpReturnToLibrary=false,webpDownloadUrl=null;
let webpSessionId=0,webpRequestId=0,webpAbortController=null;
function clearWebpDownload(){
  if(webpDownloadUrl)URL.revokeObjectURL(webpDownloadUrl);
  webpDownloadUrl=null;
  $('webp-download').hidden=true;
  $('webp-download').removeAttribute('href');
  $('webp-download').removeAttribute('download');
  $('webp-download').textContent='Download converted image';
}
function hideWebpProgress(){
  const progress=$('webp-progress');
  progress.hidden=true;
  progress.classList.remove('is-indeterminate');
  progress.removeAttribute('aria-valuenow');
  progress.removeAttribute('aria-valuetext');
  $('webp-progress-fill').style.width='0';
  $('webp-progress-label').hidden=true;
  $('webp-progress-label').textContent='';
}
function showWebpProgress(message){
  const progress=$('webp-progress');
  progress.hidden=false;
  progress.classList.add('is-indeterminate');
  progress.removeAttribute('aria-valuenow');
  progress.setAttribute('aria-valuetext',message);
  $('webp-progress-fill').style.width='';
  $('webp-progress-label').hidden=false;
  $('webp-progress-label').textContent=message;
}
function updateWebpTransferProgress(loaded,total){
  const progress=$('webp-progress');
  progress.hidden=false;
  $('webp-progress-label').hidden=false;
  if(total>0){
    const percent=Math.min(100,Math.round(loaded/total*100));
    progress.classList.remove('is-indeterminate');
    progress.setAttribute('aria-valuenow',String(percent));
    progress.setAttribute('aria-valuetext','Preparing download · '+percent+'%');
    $('webp-progress-fill').style.width=percent+'%';
    $('webp-progress-label').textContent='Preparing download · '+percent+'%';
  }else{
    progress.classList.add('is-indeterminate');
    progress.removeAttribute('aria-valuenow');
    progress.setAttribute('aria-valuetext','Preparing download');
    $('webp-progress-fill').style.width='';
    $('webp-progress-label').textContent='Preparing download…';
  }
}
function invalidateWebpSession(){
  webpSessionId++;
  webpRequestId++;
  webpAbortController?.abort();
  webpAbortController=null;
  hideWebpProgress();
  return webpSessionId;
}
function setWebpInstallNote(status){
  const note=$('webp-install-note'),entryStatus=$('mini-app-webp-status');
  const unavailable=!status||status.available!==true;
  note.hidden=!unavailable;
  entryStatus.hidden=!unavailable;
  if(unavailable){
    const reason=status?.reason||'Could not check Studio WebP support.';
    const command=status?.install_command||'python3 -m pip install -r requirements.txt';
    note.replaceChildren();
    const message=document.createElement('span');
    message.textContent=reason+' Install Studio dependencies in the same Python environment, then restart the server: ';
    const code=document.createElement('code');code.textContent=command;
    note.append(message,code);
    entryStatus.textContent='Setup required';
  }
  $('webp-convert').disabled=unavailable;
}
function openWebpLibrary(){
  webpSelectionRefs=[];webpLocalFiles=[];
  openMediaLibrary('webp');
}
function webpSelectionName(key){
  if(key.startsWith('asset:'))return sourceAssetItems.find(item=>item.id===key.slice(6))?.name||'Saved Asset';
  if(key.startsWith('gallery:'))return key.slice(8);
  return 'Image';
}
function updateWebpFileSummary(){
  const names=[...webpSelectionRefs.map(webpSelectionName),...webpLocalFiles.map(file=>file.name)];
  $('webp-file-summary').textContent=names.length
    ?names.length+' selected · '+names.slice(0,4).join(', ')+(names.length>4?' and '+(names.length-4)+' more':'')
    :'No images selected.';
}
async function openWebpConverter(options={}){
  const sessionId=invalidateWebpSession();
  webpSelectionRefs=Array.isArray(options.selection)?options.selection.slice():[];
  webpLocalFiles=Array.isArray(options.files)?options.files.slice():[];
  webpReturnToLibrary=options.returnToLibrary===true;
  $('webp-result-list').replaceChildren();$('webp-convert-status').textContent='';
  $('webp-mode').value='auto';$('webp-quality').value='90';$('webp-quality').disabled=false;
  $('webp-force').checked=false;
  $('webp-mode').disabled=false;$('webp-force').disabled=false;$('webp-change-selection').disabled=false;
  clearWebpDownload();updateWebpFileSummary();
  $('webp-install-note').hidden=true;$('mini-app-webp-status').hidden=true;
  $('webp-convert').disabled=false;
  $('webp-converter-back').textContent=webpReturnToLibrary?'← Back to media library':'← Back';
  openStudioModal($('webp-converter-modal'),$('webp-converter-close'));
  try{
    const status=await api('/api/tools/webp/status');
    if(sessionId!==webpSessionId||!$('webp-converter-modal').open)return;
    setWebpInstallNote(status);
    if(options.autoRun&&status.available===true)await runWebpConversion(sessionId);
  }catch(error){
    if(sessionId===webpSessionId&&$('webp-converter-modal').open)
      $('webp-convert-status').textContent=error.message||'Could not check the WebP converter.';
  }
}
function closeWebpConverter(){
  invalidateWebpSession();
  closeStudioModal($('webp-converter-modal'));
}
$('webp-converter-close').addEventListener('click',closeWebpConverter);
$('webp-converter-back').addEventListener('click',()=>{
  const returnToLibrary=webpReturnToLibrary;
  closeWebpConverter();
  if(returnToLibrary)openMediaLibrary('webp',false,true);
});
$('webp-change-selection').addEventListener('click',()=>{
  mediaLibrarySelection.clear();
  webpSelectionRefs.forEach(key=>mediaLibrarySelection.add(key));
  mediaDeviceFiles=webpLocalFiles.slice();
  mediaDeviceFiles.forEach((_file,index)=>mediaLibrarySelection.add('device:'+index));
  closeWebpConverter();
  openMediaLibrary('webp',false,true);
});
$('webp-converter-modal').addEventListener('click',event=>{
  if(event.target===$('webp-converter-modal'))closeWebpConverter();
});
$('webp-converter-modal').addEventListener('close',()=>{
  invalidateWebpSession();
  clearWebpDownload();
  $('webp-result-list').replaceChildren();
  $('webp-convert-status').textContent='';
});
$('webp-mode').addEventListener('change',()=>{
  $('webp-quality').disabled=$('webp-mode').value==='lossless';
});
function decodeWebpReport(value){
  const binary=atob(value),bytes=Uint8Array.from(binary,char=>char.charCodeAt(0));
  return JSON.parse(new TextDecoder().decode(bytes));
}
async function webpResponseBlob(response,requestId,sessionId){
  const total=Number(response.headers.get('Content-Length'))||0;
  if(!response.body?.getReader)return response.blob();
  const reader=response.body.getReader(),chunks=[];
  let loaded=0;
  try{
    while(true){
      const {done,value}=await reader.read();
      if(done)break;
      chunks.push(value);loaded+=value.byteLength;
      if(sessionId!==webpSessionId||requestId!==webpRequestId)throw new DOMException('Superseded WebP request','AbortError');
      updateWebpTransferProgress(loaded,total);
    }
  }finally{
    reader.releaseLock();
  }
  return new Blob(chunks,{type:response.headers.get('Content-Type')||'application/octet-stream'});
}
function showWebpReport(report){
  const host=$('webp-result-list');host.replaceChildren();
  const converted=Number(report.converted_count||0),skipped=Number(report.skipped_count||0),errors=Number(report.error_count||0);
  $('webp-convert-status').textContent=converted+' converted · '+skipped+' skipped · '+errors+' error'+(errors===1?'':'s');
  for(const item of report.results||[]){
    const row=document.createElement('div');row.className='webp-result-row';
    const title=document.createElement('strong');title.textContent=item.source_name||'Image';
    const detail=document.createElement('small');
    if(item.status==='converted'){
      detail.textContent=formatBytes(item.source_bytes)+' → '+formatBytes(item.output_bytes)+' · '+item.mode+' · '+(item.savings_percent>=0?item.savings_percent.toFixed(1)+'% smaller':Math.abs(item.savings_percent).toFixed(1)+'% larger');
    }else{
      detail.textContent=(item.status==='error'?'Error: ':'Skipped: ')+(item.reason||'No output was written.');
    }
    row.append(title,detail);host.appendChild(row);
  }
}
async function runWebpConversion(sessionId=webpSessionId){
  if(sessionId!==webpSessionId||!$('webp-converter-modal').open)return;
  webpAbortController?.abort();
  webpAbortController=null;
  const requestId=++webpRequestId;
  const button=$('webp-convert');
  const localFiles=webpLocalFiles.slice();
  const selectionRefs=webpSelectionRefs.slice();
  const assetIds=selectionRefs.filter(key=>key.startsWith('asset:')).map(key=>key.slice(6));
  const galleryNames=selectionRefs.filter(key=>key.startsWith('gallery:')).map(key=>key.slice(8));
  const count=localFiles.length+assetIds.length+galleryNames.length;
  const localBytes=localFiles.reduce((sum,file)=>sum+file.size,0);
  const mode=$('webp-mode').value,quality=Number($('webp-quality').value),force=$('webp-force').checked;
  $('webp-result-list').replaceChildren();clearWebpDownload();hideWebpProgress();
  $('webp-convert-status').textContent='';
  if(!count){$('webp-convert-status').textContent='Choose at least one image in the media library.';return;}
  if(count>20){$('webp-convert-status').textContent='Choose no more than 20 images.';return;}
  if(localBytes>20*1024*1024){$('webp-convert-status').textContent='Device uploads must total no more than 20 MB.';return;}
  if(!Number.isInteger(quality)||quality<0||quality>100){$('webp-convert-status').textContent='Quality must be a whole number from 0 to 100.';return;}
  const controller=new AbortController();
  webpAbortController=controller;
  button.disabled=true;$('webp-mode').disabled=true;$('webp-quality').disabled=true;
  $('webp-force').disabled=true;$('webp-change-selection').disabled=true;
  showWebpProgress('Converting images…');
  try{
    const files=[];
    for(const file of localFiles){
      files.push({name:file.name,data:await fileAsDataUrl(file)});
      if(sessionId!==webpSessionId||requestId!==webpRequestId)return;
    }
    const response=await fetch('/api/tools/webp/convert',{
      method:'POST',cache:'no-store',signal:controller.signal,headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        files,asset_ids:assetIds,gallery_names:galleryNames,quality,
        mode,force
      })
    });
    if(sessionId!==webpSessionId||requestId!==webpRequestId)return;
    const contentType=response.headers.get('Content-Type')||'';
    if(!response.ok){
      const error=await response.json().catch(()=>({}));
      throw new Error(error.error||'Conversion failed (HTTP '+response.status+').');
    }
    let report;
    const encodedReport=response.headers.get('X-Studio-WebP-Report');
    if(encodedReport)report=decodeWebpReport(encodedReport);
    else if(contentType.includes('application/json'))report=await response.json();
    else throw new Error('The Studio returned an unreadable conversion result.');
    if(sessionId!==webpSessionId||requestId!==webpRequestId)return;
    showWebpReport(report);
    if(contentType.includes('image/webp')||contentType.includes('application/zip')){
      const singleWebp=contentType.includes('image/webp');
      const successful=report.results?.filter(item=>item.status==='converted')||[];
      if(singleWebp&&(successful.length!==1||report.results?.length!==1))
        throw new Error('The Studio returned a WebP file that does not match this conversion report.');
      showWebpProgress('Preparing download…');
      const blob=await webpResponseBlob(response,requestId,sessionId);
      if(sessionId!==webpSessionId||requestId!==webpRequestId)return;
      if(singleWebp&&(!blob.type.includes('image/webp')||blob.size<12))
        throw new Error('The Studio response was not a valid WebP download.');
      webpDownloadUrl=URL.createObjectURL(blob);
      const link=$('webp-download');
      link.href=webpDownloadUrl;
      link.download=singleWebp&&report.results?.length===1&&report.results[0].output_name
        ?report.results[0].output_name
        :'webp-conversions.zip';
      link.textContent=singleWebp?'Download WebP':'Download converted images (ZIP)';
      link.hidden=false;
    }
  }catch(error){
    if(error.name!=='AbortError'&&sessionId===webpSessionId&&requestId===webpRequestId)
      $('webp-convert-status').textContent=error.message||'Could not convert these images.';
  }finally{
    if(sessionId===webpSessionId&&requestId===webpRequestId){
      hideWebpProgress();
      button.disabled=!$('webp-install-note').hidden;
      $('webp-mode').disabled=false;
      $('webp-quality').disabled=$('webp-mode').value==='lossless';
      $('webp-force').disabled=false;
      $('webp-change-selection').disabled=false;
      webpAbortController=null;
    }
  }
}
$('webp-convert').addEventListener('click',runWebpConversion);
async function openPromptVault(){
  $('prompt-vault-name').value='';
  $('prompt-vault-text').value=$('prompt').value.trim();
  $('prompt-vault-search').value='';
  $('prompt-vault-status').textContent='';
  openStudioModal($('prompt-vault-modal'));
  await loadPromptVault();
}
$('prompt-vault-close').addEventListener('click',()=>closeStudioModal($('prompt-vault-modal')));
$('prompt-vault-modal').addEventListener('click',event=>{
  if(event.target===$('prompt-vault-modal'))closeStudioModal($('prompt-vault-modal'));
});
$('prompt-vault-search').addEventListener('input',renderPromptVault);
$('prompt-vault-form').addEventListener('submit',async event=>{
  event.preventDefault();
  const button=$('prompt-vault-save');
  button.disabled=true;
  $('prompt-vault-status').textContent='Saving…';
  try{
    const result=await api('/api/prompt-vault/save',{
      title:$('prompt-vault-name').value,
      prompt:$('prompt-vault-text').value
    });
    if(result.error)throw new Error(result.error);
    $('prompt-vault-name').value='';
    $('prompt-vault-text').value='';
    $('prompt-vault-status').textContent='Idea saved for all studio clients.';
    await loadPromptVault();
  }catch(error){
    $('prompt-vault-status').textContent=error.message||'Could not save idea.';
  }finally{
    button.disabled=false;
  }
});

function duration(seconds){
  seconds=Math.max(0,Math.round(seconds));
  if(seconds<60)return seconds+'s';
  const minutes=Math.floor(seconds/60);
  if(minutes<60){const secs=seconds%60;return secs?minutes+'m '+secs+'s':minutes+'m';}
  const hours=Math.floor(minutes/60), mins=minutes%60;
  return mins?hours+'h '+mins+'m':hours+'h';
}
function progressText(p,fallback){
  if(!p)return fallback||'Preparing…';
  if(p.label==='Downloading')return 'Downloading · '+Math.round(100*p.cur/p.total)+'%';
  let text=p.label+' '+p.cur+'/'+p.total;
  if(p.eta&&Number(p.cur)<Number(p.total))text+=' · ETA '+p.eta;
  return text;
}
let durationEstimateTimer=null,durationEstimateSequence=0;
function scheduleDurationEstimate(){
  const sequence=++durationEstimateSequence;
  clearTimeout(durationEstimateTimer);
  $('generation-duration-estimate').textContent='Updating estimated duration…';
  durationEstimateTimer=window.setTimeout(()=>loadDurationEstimate(sequence),250);
}
async function loadDurationEstimate(sequence){
  const model=$('model').value;
  if(!model){
    $('generation-duration-estimate').textContent='Choose a model to see its estimated duration.';
    return;
  }
  const payload={
    model,w:$('w').value,h:$('h').value,steps:$('steps').value,
    cfg:$('cfg').value,extra:$('extra').value,
    reference_count:editFiles.length,
    reference_bytes:editFiles.reduce((sum,file)=>sum+(Number(file.size)||0),0),
  };
  try{
    const estimate=await api('/api/estimate',payload);
    if(sequence!==durationEstimateSequence)return;
    if(estimate.error)throw new Error(estimate.error);
    if(!estimate.available){
      $('generation-duration-estimate').textContent='No completed runs for this model and task yet; an estimate will appear as history builds.';
      return;
    }
    const samples=estimate.sample_count;
    const scope=estimate.scope==='configuration'
      ?'matching configurations'
      :'this model and generation type';
    $('generation-duration-estimate').textContent=
      'Estimated average: about '+duration(estimate.seconds)+' · based on '+samples+
      ' successful '+(samples===1?'run':'runs')+' for '+scope+
      (samples<3?' · limited history; actual time may vary':'');
  }catch(error){
    if(sequence===durationEstimateSequence)
      $('generation-duration-estimate').textContent='Estimated duration unavailable right now.';
  }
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
$('stats-button').addEventListener('click',()=>{renderStatsBody();openStudioModal($('stats-modal'));loadMachineStats();});
$('stats-close').addEventListener('click',()=>closeStudioModal($('stats-modal')));
$('stats-modal').addEventListener('click',e=>{if(e.target===$('stats-modal'))closeStudioModal($('stats-modal'));});
$('shortcuts-button').addEventListener('click',()=>openStudioModal($('shortcuts-modal')));
$('shortcuts-close').addEventListener('click',()=>closeStudioModal($('shortcuts-modal')));
function requestScreenLock(){
  lockScreen();
}
  $('config-button').addEventListener('click',()=>{
    renderHistory();
    $('hf-token').value=localStorage.getItem('local-image-studio-hf-token')||'';
    $('hf-token-status').textContent=$('hf-token').value?'Token saved in this browser.':'';
    activateConfigTab('appearance');
    openStudioModal($('config-modal'));
    renderModelVisibilitySettings();
    loadStorage();
    loadNotificationSettings();
  });
const configTabNames=['appearance','history','models','token','notifications'];
function activateConfigTab(name,focus=false){
  const index=configTabNames.indexOf(name);
  if(index<0)return;
  for(const tabName of configTabNames){
    const active=tabName===name;
    const tab=$('config-tab-'+tabName),panel=$('config-panel-'+tabName);
    tab.setAttribute('aria-selected',String(active));
    tab.tabIndex=active?0:-1;
    panel.hidden=!active;
  }
  if(focus)$('config-tab-'+name).focus({preventScroll:true});
}
for(const [index,name] of configTabNames.entries()){
  const tab=$('config-tab-'+name);
  tab.addEventListener('click',()=>activateConfigTab(name));
  tab.addEventListener('keydown',event=>{
    let next=index;
    if(event.key==='ArrowRight')next=(index+1)%configTabNames.length;
    else if(event.key==='ArrowLeft')next=(index+configTabNames.length-1)%configTabNames.length;
    else if(event.key==='Home')next=0;
    else if(event.key==='End')next=configTabNames.length-1;
    else return;
    event.preventDefault();
    activateConfigTab(configTabNames[next],true);
  });
}
function showNotificationSettingsSaved(settings){
  $('notify-telegram-token').value='';
  $('notify-telegram-token-status').textContent=settings.telegram_token_set
    ?'A bot token is saved; leave blank to keep it.':'No bot token saved.';
  $('notify-smtp-password').value='';
  $('notify-smtp-password-status').textContent=settings.smtp_password_set
    ?'An SMTP password is saved; leave blank to keep it.':'No SMTP password saved.';
}
async function loadNotificationSettings(){
  const status=$('notification-settings-status');
  status.textContent='Loading notification settings…';
  try{
    const settings=await api('/api/settings/notifications');
    $('notify-telegram-enabled').checked=settings.telegram_enabled===true;
    $('notify-telegram-chat').value=settings.telegram_chat_id||'';
    $('notify-email-enabled').checked=settings.email_enabled===true;
    $('notify-smtp-host').value=settings.smtp_host||'';
    $('notify-smtp-port').value=settings.smtp_port||587;
    $('notify-smtp-security').value=settings.smtp_security||'starttls';
    $('notify-smtp-username').value=settings.smtp_username||'';
    $('notify-email-from').value=settings.email_from||'';
    $('notify-email-to').value=settings.email_to||'';
    showNotificationSettingsSaved(settings);
    status.textContent='';
  }catch{
    status.textContent='Could not load notification settings.';
  }
}
async function saveNotificationSettings(overrides={}){
  const status=$('notification-settings-status');
  status.textContent='Saving notification settings…';
  const values={
    telegram_enabled:overrides.telegram_enabled??$('notify-telegram-enabled').checked,
    telegram_bot_token:$('notify-telegram-token').value,
    telegram_chat_id:$('notify-telegram-chat').value,
    email_enabled:overrides.email_enabled??$('notify-email-enabled').checked,
    smtp_host:$('notify-smtp-host').value,
    smtp_port:$('notify-smtp-port').value,
    smtp_security:$('notify-smtp-security').value,
    smtp_username:$('notify-smtp-username').value,
    smtp_password:$('notify-smtp-password').value,
    email_from:$('notify-email-from').value,
    email_to:$('notify-email-to').value,
    ...overrides,
  };
  const result=await api('/api/settings/notifications',values);
  if(result.error)throw new Error(result.error);
  showNotificationSettingsSaved(result.settings);
  status.textContent='Notification settings saved on this studio.';
  return result.settings;
}
async function testNotificationChannel(channel){
  const status=$('notification-settings-status');
  try{
    await saveNotificationSettings();
    status.textContent='Sending test notification…';
    const result=await api('/api/settings/notifications/test',{channel});
    if(result.error)throw new Error(result.error);
    status.textContent=channel==='email'?'Test email sent.':'Test Telegram message sent.';
  }catch(error){
    status.textContent=error.message||'Could not send the test notification.';
  }
}
$('notify-telegram-test').addEventListener('click',()=>testNotificationChannel('telegram'));
$('notify-email-test').addEventListener('click',()=>testNotificationChannel('email'));
$('notify-settings-save').addEventListener('click',async()=>{
  try{await saveNotificationSettings();}
  catch(error){$('notification-settings-status').textContent=error.message||'Could not save notification settings.';}
});
$('notify-telegram-remove').addEventListener('click',async()=>{
  try{
    await saveNotificationSettings({
      telegram_enabled:false,telegram_bot_token:'',clear_telegram_token:true,
    });
    $('notify-telegram-chat').value='';
  }catch(error){$('notification-settings-status').textContent=error.message||'Could not remove Telegram settings.';}
});
$('notify-email-remove').addEventListener('click',async()=>{
  try{
    await saveNotificationSettings({email_enabled:false,smtp_password:'',clear_smtp_password:true});
  }catch(error){$('notification-settings-status').textContent=error.message||'Could not remove SMTP password.';}
});
function markdownCell(value){
  return String(value??'—').replace(/\|/g,'\\|').replace(/[\r\n]+/g,' ');
}
function modelInventoryMarkdown(){
  const modelRows=models.map(model=>{
    const capabilities=model.image
      ?(model.requires_images?'Image editing (input required)':'Image editing (optional input)')
      :'Text-to-image';
    const downloadState=model.storage_status==='downloaded'||model.storage_status==='ready'?'Downloaded':
      model.storage_status==='partial'?'Partial':
      model.storage_status==='empty'?'Empty cache':
      model.storage_status==='missing'?'Not downloaded':
      model.storage_status||'Unknown';
    return '| '+[
      model.label,model.id,model.family||'Other',capabilities,model.available?'Yes':'No',
      JSON.stringify(model.defaults||{}),model.max_images||'—',
      formatBytes(model.storage_bytes||0),downloadState,
    ].map(markdownCell).join(' | ')+' |';
  });
  const details=models.map(model=>{
    const lines=['### '+markdownCell(model.label),'',
      '- **ID:** `'+markdownCell(model.id)+'`',
      '- **Family:** '+markdownCell(model.family||'Other'),
      '- **Description:** '+markdownCell(model.description||'No description provided.'),
      '- **Available:** '+(model.available?'Yes':'No')+(model.available?'':' — '+markdownCell(model.hint||'Unavailable')),
      '- **Capabilities:** '+(model.image?(model.requires_images?'Image editing; references required':'Image editing; references optional'):'Text-to-image'),
      '- **Default parameters:** `'+JSON.stringify(model.defaults||{})+'`',
      '- **Maximum reference images:** '+(model.image?(model.max_images||'—'):'Not applicable'),
      '- **Model storage:** '+formatBytes(model.storage_bytes||0)+' · '+(model.storage_status||'unknown'),
    ];
    if(model.links?.length){
      lines.push('- **References:** '+model.links.map(([label,url])=>'['+markdownCell(label)+']('+markdownCell(url)+')').join(', '));
    }
    return lines.join('\n');
  });
  const groupRows=(storageData?.groups||[]).map(group=>
    '| '+[group.name,group.type,formatBytes(group.bytes),storageLabel(group)]
      .map(markdownCell).join(' | ')+' |');
  return [
    '# Local Image Studio model inventory',
    '',
    `Models: ${models.length} · Model/cache data: ${formatBytes(storageData?.total_bytes||0)} · Free disk: ${formatBytes(storageData?.disk_free_bytes||0)}`,
    '',
    '| Model | ID | Family | Capabilities | Available | Default parameters | Max reference images | Model storage | Download state |',
    '| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |',
    ...modelRows,
    '',
    '## Model details',
    '',
    ...details.flatMap((detail,index)=>index?['',detail]:[detail]),
    '',
    '## Downloaded model files and caches',
    '',
    '| Model/cache | Type | Size | Status |',
    '| --- | --- | ---: | --- |',
    ...(groupRows.length?groupRows:['| None | — | 0 B | No downloaded files |']),
    '',
  ].join('\n');
}
async function copyModelInventory(){
  const button=$('copy-model-inventory'),status=$('model-inventory-status');
  status.textContent='';
  if(await copyStudioText(modelInventoryMarkdown(),button)){
    status.textContent='Copied '+models.length+' models and storage details as Markdown.';
  }
}
$('copy-model-inventory').addEventListener('click',copyModelInventory);
const logResizeHandle=$('log-resize-handle'),logPanel=$('log');
const LOG_HEIGHT_KEY='local-image-studio-log-height';
function setLogHeight(height){
  const max=Math.max(120,Math.floor(window.innerHeight*.7));
  height=Math.max(120,Math.min(max,height));
  logPanel.style.height=`${height}px`;
  logResizeHandle.setAttribute('aria-valuenow',String(height));
  logResizeHandle.setAttribute('aria-valuemax',String(max));
  try{localStorage.setItem(LOG_HEIGHT_KEY,String(height));}catch{}
}
try{const saved=Number(localStorage.getItem(LOG_HEIGHT_KEY));if(saved>=120)setLogHeight(saved);}catch{}
logResizeHandle.setAttribute('aria-valuemax',String(Math.floor(window.innerHeight*.7)));
let logDragStart=null;
logResizeHandle.addEventListener('pointerdown',event=>{
  if(event.button!==undefined&&event.button!==0)return;
  logDragStart={y:event.clientY,height:logPanel.getBoundingClientRect().height};
  logResizeHandle.setPointerCapture(event.pointerId);
  event.preventDefault();
});
logResizeHandle.addEventListener('pointermove',event=>{
  if(logDragStart)setLogHeight(logDragStart.height+event.clientY-logDragStart.y);
});
const stopLogResize=()=>{logDragStart=null;};
logResizeHandle.addEventListener('pointerup',stopLogResize);
logResizeHandle.addEventListener('pointercancel',stopLogResize);
logResizeHandle.addEventListener('keydown',event=>{
  const step=event.shiftKey?60:20;
  if(event.key==='ArrowUp'||event.key==='ArrowDown'){
    event.preventDefault();setLogHeight(logPanel.getBoundingClientRect().height+(event.key==='ArrowUp'?step:-step));
  }else if(event.key==='Home'){event.preventDefault();setLogHeight(120);}
  else if(event.key==='End'){event.preventDefault();setLogHeight(window.innerHeight*.7);}
});
$('config-close').addEventListener('click',()=>closeStudioModal($('config-modal')));
 $('config-modal').addEventListener('click',e=>{if(e.target===$('config-modal'))closeStudioModal($('config-modal'));});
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
  const previousState=latestJobStatus?.state||lastState;
  lastState=s.state;
  latestJobStatus=s;
  const running=s.state==='running';
  if(!running&&submittedDraftRunId&&s.snapshot?.run_id===submittedDraftRunId){
    if(s.state==='done'&&s.image)resetSuccessfulDraft();
    rememberSubmittedDraft(null);
  }
  if(running&&s.snapshot&&$('snapshot').dataset.runId!==s.snapshot.run_id){
    const snapshotModel=models.find(model=>model.id===s.snapshot.model);
    renderRunSnapshot(s.snapshot,snapshotModel,[]);
  }
  if(!running){
    cancelRequested=false;
    if($('generation-modal').classList.contains('show-details'))setGenerationDetailsExpanded(false);
  }
  const generationModal=$('generation-modal');
  generationModal.classList.toggle('has-run-details',s.state==='error'||s.state==='cancelled');
  if(running){
    generationModal.classList.remove('is-complete');
    $('generation-title').textContent='Generate image';
  }else if(s.state==='done'&&s.image){
    generationModal.classList.add('is-complete');
    $('generation-title').textContent='Generation complete';
  }else{
    generationModal.classList.remove('is-complete');
    $('generation-title').textContent='Generate image';
  }
  if(running){
    const activity=progressText(s.progress,'Job running · preparing image');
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
  renderQueue(s);
  syncGenerationControls();
  if(running&&previousState!=='running'&&generationModal.open&&!isMobileViewport()&&!generationModal.classList.contains('show-form'))
    setGenerationDetailsExpanded(true);
  const m=models.find(x=>x.id===$('model').value);
  $('go').disabled=!(m&&m.available);
  $('reset-form').disabled=running;
  $('stop').disabled=!running;
  let label=s.state; if(running||s.elapsed) label+=' · '+duration(s.elapsed);
  const queuedCount=(s.queue||[]).filter(item=>(item.state||'queued')==='queued').length;
  if(queuedCount)label+=' · +'+queuedCount+' queued';
  $('state').textContent=label;
  $('state').className=running?'running':(s.state==='done'?'ok':(s.state==='error'?'err':''));
  $('state').setAttribute(
    'aria-label',
    running?'Open generation details. Generation in progress, '+duration(s.elapsed||0)
      :s.state==='done'?'Open generated image and generation result'
      :s.state==='error'?'Open generation form. Last generation failed'
      :s.state==='cancelled'?'Open generation form. Last generation was cancelled'
      :'Open generation form'
  );
  syncAssetPickerAvailability();
  const track=$('track');
  if(running){
    track.style.display='block';
    if(s.progress){
      const ratio=s.progress.cur/s.progress.total;
      $('bar').style.width=(100*ratio)+'%';
      track.setAttribute('aria-valuenow',String(Math.round(100*ratio)));
      $('ptext').textContent=progressText(s.progress);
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
    const s=await api('/api/status'); const prev=latestJobStatus?.state||lastState; setUI(s);
    if(s.last_result&&s.last_result.run_id&&s.last_result.run_id!==seenCompletedRunId){
      seenCompletedRunId=s.last_result.run_id;
      loadGallery();loadStorage();
    }
    if(s.state==='error'&&prev==='running'&&!((s.queue||[]).some(item=>(item.state||'queued')==='queued'))){
      const details=(s.log||'').trim().slice(-1600);
      showErrorAlert('Image generation failed (exit code '+s.returncode+').'+(details?'\n\nLast log output:\n'+details:''),'Generation failed');
    }
    if(s.state==='done'&&s.image&&prev==='running'){
      openGenerationModal(true);
    }
    if(s.state==='running'||(s.queue||[]).some(item=>(item.state||'queued')==='queued')){timer=setTimeout(poll,1000);}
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
let remoteWatchTimer=null;
async function watchRemoteGeneration(){
  if(document.hidden)return;
  try{
    const s=await api('/api/status?summary=1');
    if(!s||s.error||!s.state)return;
    const remoteActive=s.state==='running'||(s.queue_count||0)>0;
    const localStatus=latestJobStatus;
    const localActive=!!localStatus&&(localStatus.state==='running'||(Array.isArray(localStatus.queue)&&localStatus.queue.some(item=>(item.state||'queued')==='queued')));
    if(localActive)return;
    const queueChanged=(s.queue_count||0)!==(localStatus?.queue_count||0);
    const finishedChanged=s.last_result&&s.last_result.run_id&&s.last_result.run_id!==seenCompletedRunId;
    if(remoteActive){
      const modal=$('generation-modal');
      if(modal.open&&!modal.classList.contains('show-details')&&!modal.classList.contains('is-complete')){
        modal.classList.add('show-form');syncGenerationNewToggle();
      }
      poll();
    }else if(queueChanged||finishedChanged){
      poll();
    }
  }catch{}
}
function startRemoteGenerationWatcher(){
  if(remoteWatchTimer)return;
  remoteWatchTimer=setInterval(watchRemoteGeneration,5000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)watchRemoteGeneration();});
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
  if($('assets-modal').open)renderAssetsLibrary();
}
function galleryThumbnailUrl(name,isNsfw){
  const url='/thumbnails/'+encodeURIComponent(name);
  return isNsfw?url+'?view='+(nsfwUnlocked?'full':'blur'):url;
}
function galleryOutputUrl(name,isNsfw){
  const url='/outputs/'+encodeURIComponent(name);
  return isNsfw?url+'?view=full':url;
}
let activeNsfwReveal=null,pendingNsfwReveal=null,lastNsfwTap=null;
function resetTemporaryNsfwReveal(){
  const reveal=activeNsfwReveal;
  activeNsfwReveal=null;
  if(!reveal)return;
  clearTimeout(reveal.timer);
  if(reveal.image.isConnected&&reveal.image.src===reveal.objectUrl)
    reveal.image.src=reveal.baseSrc;
  URL.revokeObjectURL(reveal.objectUrl);
}
async function requestTemporaryNsfwReveal(name,image,password='',holdState=null,durationMs=0){
  resetTemporaryNsfwReveal();
  try{
    const response=await fetch('/api/nsfw/reveal',{
      method:'POST',cache:'no-store',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name,password}),
    });
    if(!response.ok){
      let message='Could not reveal this image.';
      try{message=(await response.json()).error||message;}catch{}
      throw new Error(message);
    }
    const blob=await response.blob();
    if(holdState&&!holdState.active)return;
    const objectUrl=URL.createObjectURL(blob),baseSrc=image.src;
    const reveal={image,objectUrl,baseSrc,timer:null};
    activeNsfwReveal=reveal;
    image.src=objectUrl;
    if(durationMs>0)reveal.timer=window.setTimeout(resetTemporaryNsfwReveal,durationMs);
  }catch(error){
    if(pendingNsfwReveal&&pendingNsfwReveal.name===name)
      $('nsfw-reveal-error').textContent=error.message||'Could not reveal this image.';
    else $('gallery-summary').textContent=error.message||'Could not reveal this image.';
  }
}
function triggerNsfwReveal(image,name,clickOwner=null,holdState=null){
  if(clickOwner){
    clickOwner.dataset.suppressNsfwClick='true';
    window.setTimeout(()=>delete clickOwner.dataset.suppressNsfwClick,900);
  }
  if(nsfwConfigured){
    pendingNsfwReveal={name,image};
    $('nsfw-reveal-password').value='';
    $('nsfw-reveal-error').textContent='';
    openStudioModal($('nsfw-reveal-modal'),$('nsfw-reveal-password'));
  }else requestTemporaryNsfwReveal(name,image,'',holdState,holdState?0:7000);
}
function bindNsfwRevealGesture(image,name,clickOwner=null){
  if(!name||!image)return;
  image.dataset.nsfwRevealName=name;
  image._nsfwRevealClickOwner=clickOwner;
  image.style.touchAction='manipulation';
  if(image._nsfwRevealGestureBound)return;
  image._nsfwRevealGestureBound=true;
  let hold=null;
  const cancel=()=>{
    if(!hold)return;
      const state=hold;
    clearTimeout(state.timer);
    hold=null;
    state.active=false;
    if(activeNsfwReveal?.image===image)resetTemporaryNsfwReveal();
  };
  image.addEventListener('pointerdown',event=>{
    if(event.button!==undefined&&event.button!==0)return;
    if(event.pointerType==='touch')return;
    cancel();
    try{image.setPointerCapture(event.pointerId);}catch{}
    hold={active:true,triggered:false,timer:null};
    const state=hold;
    state.timer=window.setTimeout(()=>{
      if(!state.active)return;
      state.triggered=true;
      const owner=image._nsfwRevealClickOwner,revealName=image.dataset.nsfwRevealName;
      triggerNsfwReveal(image,revealName,owner,state);
    },520);
  });
  image.addEventListener('pointerup',event=>{
    if(event.pointerType!=='touch'){cancel();return;}
    const now=performance.now(),previous=lastNsfwTap,revealName=image.dataset.nsfwRevealName;
    if(previous&&previous.name===revealName&&now-previous.at<=420){
      event.preventDefault();
      lastNsfwTap=null;
      triggerNsfwReveal(image,revealName,image._nsfwRevealClickOwner);
    }else lastNsfwTap={name:revealName,at:now};
  });
  image.addEventListener('pointercancel',cancel);
  image.addEventListener('contextmenu',event=>event.preventDefault());
}
document.addEventListener('visibilitychange',()=>{
  if(document.hidden)resetTemporaryNsfwReveal();
});
$('nsfw-reveal-cancel').addEventListener('click',()=>{
  pendingNsfwReveal=null;
  closeStudioModal($('nsfw-reveal-modal'));
});
$('nsfw-reveal-modal').addEventListener('close',()=>{pendingNsfwReveal=null;});
$('nsfw-reveal-form').addEventListener('submit',async event=>{
  event.preventDefault();
  const pending=pendingNsfwReveal;
  if(!pending)return;
  const submit=$('nsfw-reveal-form').querySelector('[type="submit"]');
  submit.disabled=true;
  $('nsfw-reveal-error').textContent='';
  try{
    await requestTemporaryNsfwReveal(
      pending.name,pending.image,$('nsfw-reveal-password').value,null,7000
    );
    if(activeNsfwReveal?.image===pending.image)closeStudioModal($('nsfw-reveal-modal'));
  }finally{
    submit.disabled=false;
  }
});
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
  if($('assets-modal').open)renderAssetsLibrary();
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
  openStudioModal($('nsfw-unlock-modal'),$('nsfw-password'));
}
$('gallery-nsfw-unlock').addEventListener('click',openNsfwUnlock);
$('nsfw-unlock-cancel').addEventListener('click',()=>closeStudioModal($('nsfw-unlock-modal')));
$('nsfw-unlock-form').addEventListener('submit',async event=>{
  event.preventDefault();
  const result=await api('/api/nsfw/unlock',{password:$('nsfw-password').value});
  if(result.error){$('nsfw-unlock-error').textContent=result.error;return;}
  closeStudioModal($('nsfw-unlock-modal'));
  await completeNsfwUnlock();
});
$('gallery-nsfw-lock').addEventListener('click',async()=>{
  await api('/api/nsfw/lock',{});
  nsfwUnlocked=false;
  renderNsfwAccess();
  closeStudioModal($('compare-modal'));
  $('compare-grid').replaceChildren();
  if($('nsfw-unlock-modal').open)closeStudioModal($('nsfw-unlock-modal'));
  await loadGallery();
  if($('assets-modal').open)renderAssetsLibrary();
});
async function lockScreen(){
  if(screenLocked||$('screen-lock-dialog').open)return;
  screenLocked=true;
  document.querySelectorAll('dialog[open]').forEach(dialog=>dialog.close());
  if(!$('lightbox').hidden)closeLightbox();
  $('compare-grid').replaceChildren();
  $('screen-lock-error').textContent='';
  $('screen-lock-password').value='';
  $('screen-lock-form').hidden=true;
  $('screen-lock-exit').hidden=true;
  $('screen-lock-message').textContent='Checking password settings…';
  openStudioModal($('screen-lock-dialog'));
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
      if($('assets-modal').open)renderAssetsLibrary();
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
  closeStudioModal($('screen-lock-dialog'));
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
  if($('lightbox').hidden||$('lightbox').classList.contains('is-closing'))openLightbox(index,null,false);
  else if(lbIndex!==index){lbIndex=index;renderLightbox();}
  const info=new URLSearchParams(location.hash.slice(1)).get('view')==='info';
  if($('lightbox').classList.contains('show-info')!==info)setLightboxInfo(info);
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
  saveFormState();
}
function openLightbox(index,trigger,updateHash=true){
  if(!galleryItems.length)return;
  cancelOverlayExit($('lightbox'));
  lbIndex=(index+galleryItems.length)%galleryItems.length;
  $('lightbox').classList.remove('show-info');
  $('lb-info-back').hidden=true;
  lbReturnFocus=trigger||document.activeElement;
  renderLightbox();
  $('lightbox').hidden=false;
  document.body.classList.add('lightbox-open');
  $('lightbox').focus();
  if(updateHash&&galleryHashName()!==galleryItems[lbIndex].name)writeGalleryHash(galleryItems[lbIndex].name);
}
function closeLightbox(updateHash=true){
  const lightbox=$('lightbox');
  if(lightbox.hidden)return;
  closeStudioModal($('edit-model-modal'));
  closeStudioModal($('lb-actions-modal'));
  resetTemporaryNsfwReveal();
  if(document.fullscreenElement===$('lightbox'))document.exitFullscreen().catch(()=>{});
  $('lightbox').classList.remove('lightbox-expanded');
  syncLightboxFullscreenButton();
  animateOverlayExit(lightbox,()=>{
    lightbox.hidden=true;
    document.body.classList.remove('lightbox-open');
    if(!document.querySelector('dialog[open]'))lbReturnFocus?.focus();
    lbReturnFocus=null;
  });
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
function openSourceAssetPreview(assetId,name){
  const dialog=$('source-preview-modal'),image=$('source-preview-image');
  const asset=sourceAssetItems.find(item=>item.id===assetId);
  dialog.dataset.assetId=assetId;
  $('asset-preview-info').hidden=true;
  image.hidden=false;
  $('asset-preview-info-back').hidden=true;
  $('source-preview-title').textContent=name||'Asset preview';
  $('asset-preview-favorite').setAttribute('aria-pressed',String(asset?.favorite===true));
  $('asset-preview-favorite').innerHTML=(asset?.favorite===true?'★':'☆')+' <span id="asset-preview-favorite-count">'+(asset?.favorite_count||0)+'</span>';
  $('asset-preview-info').textContent=asset
    ? `${asset.mime_type} · ${formatBytes(asset.byte_size)} · Uploaded ${new Date(asset.created_at*1000).toLocaleString()} · Used ${asset.use_count||0}×`
    : 'Asset information unavailable';
  image.onload=()=>{
    if(dialog.dataset.assetId!==assetId)return;
    $('asset-preview-info').textContent=asset
      ? `${image.naturalWidth} × ${image.naturalHeight} · ${asset.mime_type} · ${formatBytes(asset.byte_size)} · Uploaded ${new Date(asset.created_at*1000).toLocaleString()} · Used ${asset.use_count||0}×`
      : 'Asset information unavailable';
  };
  $('source-preview-error').hidden=true;
  image.hidden=false;
  image.alt=name||'Asset reference image';
  image.onerror=()=>{
    image.hidden=true;
    $('source-preview-error').hidden=false;
  };
  image.src='/source-assets/'+encodeURIComponent(assetId);
  openStudioModal(dialog);
}
$('asset-preview-info-back').addEventListener('click',()=>{
  $('asset-preview-info').hidden=true;$('source-preview-image').hidden=false;
  $('asset-preview-info-back').hidden=true;
});
$('asset-preview-favorite').addEventListener('click',async()=>{
  const id=$('source-preview-modal').dataset.assetId;
  const asset=sourceAssetItems.find(item=>item.id===id);if(!asset)return;
  const result=await api('/api/media/favorite',{type:'asset',id,favorite:asset.favorite!==true});
  if(result.error){alert(result.error);return;}
  asset.favorite=result.favorite;asset.favorite_count=result.favorite_count;
  $('asset-preview-favorite').setAttribute('aria-pressed',String(result.favorite));
  $('asset-preview-favorite').innerHTML=(result.favorite?'★':'☆')+' <span id="asset-preview-favorite-count">'+result.favorite_count+'</span>';
  renderAssetsLibrary();
});
$('asset-preview-info-open').addEventListener('click',()=>{
  const asset=sourceAssetItems.find(item=>item.id===$('source-preview-modal').dataset.assetId);
  if(!asset)return;
  $('source-preview-image').hidden=true;$('asset-preview-info').hidden=false;
  $('asset-preview-info-back').hidden=false;
});
$('source-preview-close').addEventListener('click',()=>closeStudioModal($('source-preview-modal')));
$('source-preview-modal').addEventListener('click',event=>{
  if(event.target===$('source-preview-modal'))closeStudioModal($('source-preview-modal'));
});
 function renderLightbox(){
  const it=galleryItems[lbIndex];if(!it)return;
  resetTemporaryNsfwReveal();
  $('lb-edit-open').disabled=false;
  const meta=it.meta||{},concealedNsfw=meta.nsfw===true&&!nsfwUnlocked;
  $('lb-image').src=concealedNsfw?galleryThumbnailUrl(it.name,true):galleryOutputUrl(it.name,meta.nsfw===true);
  $('lb-image').alt=it.meta.prompt||it.name;
   $('lb-image').title=meta.nsfw===true?'Double-tap to temporarily reveal this NSFW image':'';
   if(meta.nsfw===true)bindNsfwRevealGesture($('lb-image'),it.name);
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
  $('lb-download-count').textContent=Number.isSafeInteger(meta.downloads)&&meta.downloads>=0?meta.downloads:0;
  $('lb-like-count').textContent=meta.like_count??0;
  $('lb-toast').textContent='';
  resetPromptCopy();
  $('lb-prompt').textContent=meta.prompt||it.name;
  const variants=variantsFor(it);
  $('lb-compare').hidden=variants.length<2;
  $('lb-compare').textContent='Compare '+variants.length+' variants';
  const favorite=meta.favorite===true;
   $('lb-favorite').setAttribute('aria-pressed',String(favorite));
   $('lb-favorite').setAttribute('aria-label',favorite?'Remove from favorites':'Add to favorites');
   $('lb-favorite').title=favorite?'Remove from favorites':'Add to favorites';
   updateLightboxLike(meta);
   const nsfwLabel=meta.nsfw===true?'Remove NSFW mark':'Mark NSFW';
   $('lb-nsfw').setAttribute('aria-pressed',String(meta.nsfw===true));
   $('lb-nsfw').querySelector('span').textContent=nsfwLabel;
   $('lb-nsfw-organize').setAttribute('aria-pressed',String(meta.nsfw===true));
   $('lb-nsfw-organize').textContent=meta.nsfw===true?'Remove NSFW mark':'Mark NSFW';
  $('lb-tags').value=Array.isArray(meta.tags)?meta.tags.join(', '):'';
  $('lb-collection').value=meta.collection||'';
  $('lb-new-collection').value='';
  $('lb-new-collection-wrap').hidden=true;
  $('lb-organize-status').textContent='';
  $('lb-download').hidden=concealedNsfw;
  $('lb-edit-open').hidden=concealedNsfw||!models.some(m=>m.image&&m.available);
  $('lb-settings').hidden=concealedNsfw;
  $('lb-webp').hidden=concealedNsfw;
  const sources=Array.isArray(meta.source_images)?meta.source_images:[];
  const sourceNames=Array.isArray(meta.source_image_names)?meta.source_image_names:[];
  const sourceAssets=Array.isArray(meta.source_assets)?meta.source_assets:[];
  const sourceSection=$('lb-sources'),sourceList=$('lb-source-list');
  sourceList.innerHTML='';
  const references=Array.isArray(meta.source_references)?meta.source_references:[
    ...sources.map(name=>({type:'gallery',filename:name,name})),
    ...sourceAssets.map(source=>({type:'uploaded',id:source.id,name:source.name})),
    ...sourceNames.filter(name=>!sources.includes(name)&&!sourceAssets.some(source=>source.name===name))
      .map(name=>({type:'legacy',name}))
  ];
  const sourceNameList=$('lb-source-names');sourceNameList.replaceChildren();
  sourceSection.hidden=references.length===0;
  for(const reference of references){
    if(reference.type==='legacy'){
      const li=document.createElement('li');
      li.textContent=(reference.name||'Unknown source')+' (original unavailable)';
      sourceNameList.appendChild(li);
      continue;
    }
    const button=document.createElement('button');button.type='button';button.className='source-thumb';
    const image=document.createElement('img');image.loading='lazy';
    const caption=document.createElement('span');
    if(reference.type==='uploaded'&&typeof reference.id==='string'){
      const unavailable=reference.deleted===true;
      button.disabled=unavailable;
      button.title=unavailable?'This Asset was deleted':'Preview Asset: '+(reference.name||'source image');
     if(!unavailable){
        image.dataset.originalUrl='/source-assets/'+encodeURIComponent(reference.id);
        image.addEventListener('error',()=>{
          if(image.dataset.fallbackTried!=='true'){
            image.dataset.fallbackTried='true';
            image.src=image.dataset.originalUrl;
          }else{
            image.hidden=true;
            caption.textContent+=' · preview unavailable';
          }
        });
        image.src='/source-thumbnails/'+encodeURIComponent(reference.id);
        image.alt='Asset reference image';
        button.addEventListener('click',()=>openSourceAssetPreview(reference.id,reference.name||'Asset'));
      }else image.alt='Deleted Asset';
      caption.textContent='Asset · '+(reference.name||'Uploaded original')+(unavailable?' · unavailable':'');
    }else if(reference.type==='gallery'&&typeof reference.filename==='string'){
      const name=reference.filename,source=galleryItems.find(item=>item.name===name);
      button.title=source?'Open original image: '+name:'Original image unavailable: '+name;
      button.disabled=!source;
      if(source){
        image.src=galleryThumbnailUrl(name,source.meta&&source.meta.nsfw===true);
        image.alt='Original source image';
        button.addEventListener('click',()=>{lbIndex=galleryItems.findIndex(item=>item.name===name);renderLightbox();writeGalleryHash(name,true);});
      }
       caption.textContent=source?'Gallery · '+name:'Gallery · Unavailable';
    }else continue;
    button.append(image,caption);
    sourceList.appendChild(button);
  }
  // Derive outgoing links from the saved metadata rather than duplicating it.
  // Locked NSFW metadata is redacted by the server, so it cannot leak links.
  const derived=galleryItems.filter(candidate=>
    Array.isArray(candidate.meta?.source_images)&&candidate.meta.source_images.includes(it.name));
  const derivedSection=$('lb-derived'),derivedList=$('lb-derived-list');
  derivedList.replaceChildren();
  derivedSection.hidden=derived.length===0;
  for(const child of derived){
    const button=document.createElement('button');button.type='button';button.className='source-thumb';
    button.title='Open edit: '+child.name;
    const image=document.createElement('img');image.loading='lazy';
    image.src=galleryThumbnailUrl(child.name,child.meta?.nsfw===true);image.alt='Edited image';
    const caption=document.createElement('span');caption.textContent=child.name;
    button.append(image,caption);
    button.addEventListener('click',()=>{
      lbIndex=galleryItems.findIndex(item=>item.name===child.name);
      renderLightbox();writeGalleryHash(child.name,true);
    });
    derivedList.appendChild(button);
  }
}
$('lb-prev').addEventListener('click',()=>stepLightbox(-1));
$('lb-next').addEventListener('click',()=>stepLightbox(1));
$('lb-download').addEventListener('click',async()=>{
  const item=galleryItems[lbIndex];if(!item)return;
  const button=$('lb-download');button.disabled=true;
  try{
    const response=await fetch('/downloads/'+encodeURIComponent(item.name));
    if(!response.ok){
      let message='Download failed.';
      try{message=(await response.json()).error||message;}catch{}
      throw new Error(message);
    }
    const blob=await response.blob();
    const count=Number(response.headers.get('X-Download-Count'));
    if(Number.isSafeInteger(count)&&count>=0){
      item.meta=item.meta||{};item.meta.downloads=count;
      if(galleryItems[lbIndex]?.name===item.name)$('lb-download-count').textContent=count;
    }
    const url=URL.createObjectURL(blob);
    const link=document.createElement('a');link.href=url;link.download=item.name;
    document.body.appendChild(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),60000);
  }catch(error){alert(error.message||'Could not download image.');}
  finally{button.disabled=false;}
});
let promptCopyTimer,likeToastTimer;
function resetPromptCopy(){
  clearTimeout(promptCopyTimer);
  const button=$('lb-copy-prompt');
  button.classList.remove('is-copied');
  button.innerHTML=iconMarkup('clipboard-copy')+'<span>Copy</span>';
}
$('lb-copy-prompt').addEventListener('click',async()=>{
  const button=$('lb-copy-prompt'),item=galleryItems[lbIndex];
  resetPromptCopy();
  const label=button.querySelector('span');
  const text=$('lb-prompt').textContent||'';
  if(!await copyStudioText(text,button)||item!==galleryItems[lbIndex]||!label.isConnected)return;
  button.classList.add('is-copied');
  button.querySelector('svg').outerHTML=iconMarkup('check');
  label.textContent='Copied';
  promptCopyTimer=window.setTimeout(resetPromptCopy,1800);
});
$('lb-fullscreen').addEventListener('click',toggleLightboxFullscreen);
$('lb-close').addEventListener('click',closeLightbox);
function syncLightboxFullscreenButton(){
  const expanded=document.fullscreenElement===$('lightbox')||$('lightbox').classList.contains('lightbox-expanded');
  const button=$('lb-fullscreen');
  button.classList.toggle('is-expanded',expanded);
  button.setAttribute('aria-label',expanded?'Restore image size':'Maximize image');
  button.title=expanded?'Restore image size':'Maximize image';
}
document.addEventListener('fullscreenchange',syncLightboxFullscreenButton);
async function toggleLightboxFullscreen(){
  const lightbox=$('lightbox');
  const fullscreenAvailable=Boolean(document.fullscreenEnabled&&lightbox.requestFullscreen);
  if(!fullscreenAvailable){
    lightbox.classList.toggle('lightbox-expanded');
    syncLightboxFullscreenButton();
    return;
  }
  try{
    if(document.fullscreenElement===lightbox)await document.exitFullscreen();
    else await lightbox.requestFullscreen();
    syncLightboxFullscreenButton();
  }catch(error){
    console.warn('Could not toggle full screen:',error);
  }
}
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
  openStudioModal($('compare-modal'));
});
$('compare-close').addEventListener('click',()=>closeStudioModal($('compare-modal')));
$('lb-edit-open').addEventListener('click',event=>{
  $('edit-model-search').value='';
  $('edit-model-status').hidden=true;
  renderEditModelOptions();
  event.currentTarget.focus({preventScroll:true});
  openStudioModal($('edit-model-modal'));
});
$('edit-model-search').addEventListener('input',renderEditModelOptions);
$('edit-model-close').addEventListener('click',()=>closeStudioModal($('edit-model-modal')));
$('lb-actions-open').addEventListener('click',event=>{
  event.currentTarget.focus({preventScroll:true});
  openStudioModal($('lb-actions-modal'));
});
$('lb-actions-modal').addEventListener('click',event=>{
  if(event.target===$('lb-actions-modal'))closeStudioModal($('lb-actions-modal'));
});
$('lb-webp').addEventListener('click',()=>{
  const item=galleryItems[lbIndex];
  if(!item)return;
  closeStudioModal($('lb-actions-modal'));
  void openWebpConverter({
    selection:['gallery:'+item.name],files:[],autoRun:true,returnToLibrary:false,
  });
});
$('lb-settings').addEventListener('click',()=>{const it=galleryItems[lbIndex];if(it){useMeta(it.meta||{},it.name);closeLightbox();setGenerationExpanded(true,true);}});
$('lb-favorite').addEventListener('click',()=>saveCurrentImageOrganization({
  favorite:$('lb-favorite').getAttribute('aria-pressed')!=='true'
}));
 $('lb-info-open').addEventListener('click',async()=>{
  const lightbox=$('lightbox');
  if(document.fullscreenElement===lightbox){
    try{await document.exitFullscreen();}catch{}
  }
  lightbox.classList.remove('lightbox-expanded');
  if(lightbox.hidden||!galleryItems[lbIndex])return;
  const url='#image='+encodeURIComponent(galleryItems[lbIndex].name)+'&view=info';
  history.pushState({galleryInfo:true},'',url);
  setLightboxInfo(true);
  syncLightboxFullscreenButton();
});
function setLightboxInfo(show){
  resetTemporaryNsfwReveal();
  $('lightbox').classList.toggle('show-info',show);
  $('lb-info-back').hidden=!show;
  if(show)$('lb-details').scrollTop=0;
  $(show?'lb-info-back':'lb-info-open').focus({preventScroll:true});
}
function backToLightboxImage(){
  if(history.state?.galleryInfo)history.back();
  else writeGalleryHash(galleryItems[lbIndex].name,true);
  setLightboxInfo(false);
}
$('lb-info-back').addEventListener('click',backToLightboxImage);
function updateLightboxLike(meta){
  const button=$('lb-featured');
  button.setAttribute('aria-pressed',String(meta.featured===true));
  button.title=meta.featured===true?'Unlike image':'Like image';
  button.setAttribute('aria-label',button.title);
}
$('lb-featured').addEventListener('click',async()=>{
  const item=galleryItems[lbIndex];if(!item)return;
  const button=$('lb-featured');
  const featured=item.meta?.featured!==true;
  button.disabled=true;
  try{
    const result=await api('/api/gallery/featured',{name:item.name,featured});
    if(result.error)throw new Error(result.error);
    item.meta.featured=result.featured;
    item.meta.like_count=result.like_count;
    if(!$('lightbox').hidden&&galleryItems[lbIndex]===item){
      updateLightboxLike(item.meta);
      $('lb-like-count').textContent=result.like_count;
      clearTimeout(likeToastTimer);
      $('lb-toast').textContent=result.featured?'Image liked':'Like removed';
      likeToastTimer=window.setTimeout(()=>$('lb-toast').textContent='',2000);
    }
    renderGalleryCards();
  }catch(error){showErrorAlert(error.message,'Could not update like');}
  finally{button.disabled=false;}
});
$('lb-delete').addEventListener('click',async()=>{
  const item=galleryItems[lbIndex];if(!item)return;
  if(!confirmMediaDelete('image',item.name,item.meta?.favorite_count||0))return;
  const result=await api('/api/delete',{name:item.name});
  if(result.error){alert(result.error);return;}
  closeLightbox();
  await loadGallery();
});
$('lb-nsfw').addEventListener('click',()=>saveCurrentImageOrganization({
  nsfw:$('lb-nsfw').getAttribute('aria-pressed')!=='true'
}));
$('lb-nsfw-organize').addEventListener('click',()=>saveCurrentImageOrganization({
  nsfw:$('lb-nsfw-organize').getAttribute('aria-pressed')!=='true'
}));
$('lb-save-organize').addEventListener('click',()=>{
  const tags=$('lb-tags').value.split(',').map(tag=>tag.trim()).filter(Boolean);
  const adding=$('lb-collection').selectedOptions[0]?.dataset.newCollection!==undefined;
  const collection=adding?$('lb-new-collection').value.trim():$('lb-collection').value;
  if(adding&&!collection){
    $('lb-organize-status').textContent='Enter a collection name.';
    $('lb-new-collection').focus();
    return;
  }
  saveCurrentImageOrganization({tags,collection});
});
$('lb-collection').addEventListener('change',()=>{
  const adding=$('lb-collection').selectedOptions[0]?.dataset.newCollection!==undefined;
  $('lb-new-collection-wrap').hidden=!adding;
  if(adding)$('lb-new-collection').focus();
});
async function saveCurrentImageOrganization(updates){
  const item=galleryItems[lbIndex];if(!item)return;
  const status=$('lb-organize-status');
  status.textContent='Saving…';
  if(Object.keys(updates).length===1&&typeof updates.favorite==='boolean'){
    const result=await api('/api/media/favorite',{
      type:'gallery',id:item.name,favorite:updates.favorite
    });
    if(result.error){status.textContent=result.error;return;}
    item.meta.favorite=result.favorite;
    item.meta.favorite_count=result.favorite_count;
    $('lb-favorite').setAttribute('aria-pressed',String(result.favorite));
    $('lb-favorite').setAttribute('aria-label',result.favorite?'Remove from favorites':'Add to favorites');
    $('lb-favorite').title=result.favorite?'Remove from favorites':'Add to favorites';
    renderGalleryCards();
    status.textContent='Saved';
    return;
  }
  const result=await api('/api/gallery/update',{name:item.name,...updates});
  if(result.error){status.textContent=result.error;return;}
  const name=item.name;
  await loadGallery();
  lbIndex=galleryItems.findIndex(entry=>entry.name===name);
  if(lbIndex>=0){renderLightbox();$('lb-organize-status').textContent='Saved';}
}
function renderEditModelOptions(){
  const host=$('edit-model-list'),empty=$('edit-model-empty'),query=$('edit-model-search').value.trim().toLowerCase();
  const candidates=models.filter(m=>m.visible!==false&&m.image&&m.available);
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
  const dialog=$('edit-model-modal'),list=$('edit-model-list'),status=$('edit-model-status');
  if(!it||!editModel||list.inert)return;
  list.inert=true;
  status.textContent='Preparing the reference image…';
  status.hidden=false;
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
    async function loadEditFile(name){
      const sourceItem=galleryItems.find(item=>item.name===name);
      const response=await fetch(galleryOutputUrl(name,sourceItem?.meta?.nsfw===true),{
        signal:AbortSignal.timeout(15000)
      });
      if(!response.ok)throw new Error('Could not load the gallery image (HTTP '+response.status+').');
      const blob=await response.blob();
      if(!blob.size)throw new Error('The gallery image is empty.');
      const file=new File([blob],name,{type:blob.type||'image/png'});
      file.gallerySourceName=name;
      return file;
    }
    const selected=await loadEditFile(it.name);
    const maxImages=modelImageLimit(editModel),maxBytes=20*1024*1024;
    if(selected.size>maxBytes)throw new Error('The selected image exceeds the 20 MB reference limit.');
    const combined=[selected];
    let bytes=selected.size,skipped=0;
    function addReference(file){
      if(combined.some(existing=>existing.name===file.name))return;
      if(combined.length>=maxImages||bytes+file.size>maxBytes){skipped++;return;}
      combined.push(file);
      bytes+=file.size;
    }
    for(const file of editFiles)addReference(file);
    collectSources(it);
    for(const name of sourceNames){
      if(!dialog.open||dialog.classList.contains('is-closing'))return;
      if(combined.some(file=>file.name===name))continue;
      if(combined.length>=maxImages){skipped++;continue;}
      try{addReference(await loadEditFile(name));}catch{skipped++;}
    }
    if(!dialog.open||dialog.classList.contains('is-closing'))return;
    if($('generation-modal').classList.contains('is-complete'))resetCompletedGenerationView();
    editFiles=combined;
    $('model').value=editModel.id;applyModel();
    const originalWidth=Number(it.meta&&it.meta.w),originalHeight=Number(it.meta&&it.meta.h);
    if((editModel.id==='mflux-flux3-edit'||editModel.id==='flux3-edit')&&
       originalWidth>=256&&originalWidth<=2048&&originalWidth%16===0&&
       originalHeight>=256&&originalHeight<=2048&&originalHeight%16===0){
      $('w').value=String(originalWidth);$('h').value=String(originalHeight);
      syncRatioControlsFromDimensions(true);
    }
    $('prompt').value=it.meta?.prompt||'';
    renderEditFiles();
    saveFormState();
    closeLightbox();
    setGenerationExpanded(true,true);
    $('warn').textContent=skipped?'Some additional references could not be included. The selected image is ready to edit.':'';
    void saveEditDraft();
  }catch(error){
    status.textContent=error.name==='TimeoutError'?'Loading the gallery image timed out. Try again.':
      error.message||'Could not use this image for editing.';
  }finally{
    list.inert=false;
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
  if(document.querySelector('dialog[open]'))return;
  if(!$('lightbox').hidden){
    if($('lightbox').classList.contains('show-info')){
      if(e.key==='Escape'){e.preventDefault();backToLightboxImage();}
      return;
    }
     if(e.key==='Escape'){
       if(document.fullscreenElement===$('lightbox')){
         e.preventDefault();
         document.exitFullscreen().catch(()=>{});
       }else if($('lightbox').classList.contains('lightbox-expanded')){
         e.preventDefault();$('lightbox').classList.remove('lightbox-expanded');syncLightboxFullscreenButton();
       }else{e.preventDefault();closeLightbox();}
    }
    else if(e.key==='ArrowLeft'){e.preventDefault();stepLightbox(-1);}
    else if(e.key==='ArrowRight'){e.preventDefault();stepLightbox(1);}
    else if(e.key==='Home'){e.preventDefault();lbIndex=0;renderLightbox();writeGalleryHash(galleryItems[lbIndex].name,true);}
    else if(e.key==='End'){e.preventDefault();lbIndex=galleryItems.length-1;renderLightbox();writeGalleryHash(galleryItems[lbIndex].name,true);}
    else if(e.key.toLowerCase()==='f'&&!e.altKey&&!e.ctrlKey&&!e.metaKey&&
      !(e.target instanceof Element&&e.target.closest('input,textarea,select,[contenteditable=""],[contenteditable="true"],[role="textbox"]'))){
      e.preventDefault();toggleLightboxFullscreen();
    }
    return;
  }
  if(e.defaultPrevented||e.repeat||e.altKey||e.ctrlKey||e.metaKey||document.querySelector('dialog[open]'))return;
  if(e.target instanceof Element&&e.target.closest('input,textarea,select,[contenteditable=""],[contenteditable="true"],[role="textbox"]'))return;
  const key=e.key.toLowerCase();
  if(key==='g'){
    e.preventDefault();
    setGenerationExpanded(!$('generation-modal').open,true);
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
  const select=$('lb-collection');
  updateGalleryFilterOptions(select,collections,null,'No collection');
  const createOption=new Option('New collection…','');
  createOption.dataset.newCollection='';
  select.appendChild(createOption);
}
function filteredGallery(){
  const query=$('gallery-search').value.trim().toLocaleLowerCase();
  const model=$('gallery-model-filter').value,dateFilter=$('gallery-date-filter').value;
  const collection=$('gallery-collection-filter').value,tag=$('gallery-tag-filter').value;
  const favoritesOnly=$('gallery-favorites-only').checked;
  const featuredOnly=$('gallery-featured-only').checked;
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
    if(featuredOnly&&meta.featured!==true)return false;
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
  resetTemporaryNsfwReveal();
  g.replaceChildren();
  for(const group of groups){
    const it=group.item,meta=it.meta||{},index=galleryItems.findIndex(item=>item.name===it.name);
    const c=document.createElement('div');c.className='card'+(meta.nsfw===true?' nsfw-card':'')+(group.members.some(item=>gallerySelected.has(item.name))?' selected':'');
    c.tabIndex=0;c.setAttribute('role','button');
    c.setAttribute('aria-label','View image: '+(meta.prompt||it.name)+(group.members.length>1?', '+group.members.length+' variants':''));
     const img=document.createElement('img');img.loading='lazy';img.src=galleryThumbnailUrl(it.name,meta.nsfw===true);img.alt=meta.prompt||it.name;
     if(meta.nsfw===true){img.title='Double-tap to temporarily reveal this NSFW image';bindNsfwRevealGesture(img,it.name,c);}
    img.addEventListener('error',()=>{if(!img.dataset.fallback&&!meta.nsfw){img.dataset.fallback='1';img.src='/outputs/'+encodeURIComponent(it.name);}});
    const favorite=document.createElement('button');favorite.type='button';favorite.className='favorite-toggle';
    favorite.innerHTML=iconMarkup('star');favorite.title=meta.favorite===true?'Remove from favorites':'Add to favorites';
    favorite.setAttribute('aria-label',favorite.title);favorite.setAttribute('aria-pressed',String(meta.favorite===true));
    favorite.addEventListener('click',event=>{event.stopPropagation();toggleFavorite(it.name,meta.favorite===true);});
    const select=document.createElement('button');select.type='button';select.className='select-toggle';select.hidden=!gallerySelectMode;
    select.innerHTML=iconMarkup(group.members.every(item=>gallerySelected.has(item.name))?'check':'plus');
    select.setAttribute('aria-label','Select '+(group.members.length>1?group.members.length+' variants':'image'));
    select.addEventListener('click',event=>{event.stopPropagation();toggleGallerySelection(group.members.map(item=>item.name));});
    const sourceNames=Array.isArray(meta.source_images)?meta.source_images:[];
    const sourceBadge=sourceNames.length?document.createElement('span'):null;
    if(sourceBadge){sourceBadge.className='source-badge';sourceBadge.innerHTML=iconMarkup('pencil')+'<span>EDIT</span>';sourceBadge.title='Edited from '+sourceNames.length+' gallery image'+(sourceNames.length===1?'':'s');}
    const cap=document.createElement('small');cap.textContent=meta.prompt||it.name;cap.title=meta.prompt||it.name;
     const remove=document.createElement('button');remove.className='x delete-overlay';remove.innerHTML=iconMarkup('trash');remove.title='Delete';remove.hidden=gallerySelectMode;
    remove.setAttribute('aria-label','Delete '+(meta.prompt?meta.prompt.slice(0,60):it.name));
    remove.addEventListener('click',async event=>{
      event.stopPropagation();
       if(confirmMediaDelete('image',meta.prompt?meta.prompt.slice(0,60):it.name,meta.source_use_count)){
        await api('/api/delete',{name:it.name});gallerySelected.delete(it.name);await loadGallery();
      }
    });
     c.addEventListener('click',()=>{
       if(c.dataset.suppressNsfwClick==='true'){delete c.dataset.suppressNsfwClick;return;}
       gallerySelectMode?toggleGallerySelection(group.members.map(item=>item.name)):openLightbox(index,c);
     });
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
     $('gallery-featured-only').checked=prefs.featuredOnly===true;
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
     featuredOnly:$('gallery-featured-only').checked,
    nsfwFilter:galleryNsfwFilter
  }));}catch{}
}
restoreGalleryPrefs();
const galleryFiltersDetails=$('gallery-filters');
galleryFiltersDetails.open=false;
$('gallery-search').addEventListener('input',renderGalleryCards);
['gallery-model-filter','gallery-date-filter','gallery-collection-filter','gallery-tag-filter','gallery-sort','gallery-favorites-only','gallery-featured-only','gallery-group-variants']
  .forEach(id=>$(id).addEventListener('change',()=>{
    if(['gallery-sort','gallery-favorites-only','gallery-featured-only','gallery-group-variants','gallery-nsfw-filter'].includes(id))saveGalleryPrefs();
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
(async()=>{await loadModels();renderHistory();await refreshNsfwStatus();await loadGallery();await loadStorage();const s=await api('/api/status');setUI(s);startRemoteGenerationWatcher();if(s.state==='running'||(s.queue||[]).some(item=>(item.state||'queued')==='queued'))poll();})();
</script></body></html>
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        STORE.initialize()
    except Exception as e:
        print("Could not initialize the studio database: %s" % e)
        sys.exit(1)
    try:
        httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        print("Could not start on port %d: %s (try PORT=7861)" % (PORT, e))
        sys.exit(1)
    httpd.daemon_threads = True
    url = "http://127.0.0.1:%d" % PORT
    print("Local Image Studio running at %s  (Ctrl+C to stop)" % url)
    print("Images are saved in %s" % OUT_DIR)
    print("Metadata database: %s" % DATABASE_PATH)
    print_startup_qr(studio_access_url())
    for m in MODELS:
        info = model_info(m)
        print("  [%s] %s%s" % ("ok" if info["available"] else "--", m["label"],
                               "" if info["available"] else "  <- " + str(info["hint"])))
    if _start_next_job():
        print("Resuming queued generation from the saved queue")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
        cancel_job()
        httpd.shutdown()


if __name__ == "__main__":
    main()
