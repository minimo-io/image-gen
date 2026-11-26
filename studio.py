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
import json
import mimetypes
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import tempfile
import time
import webbrowser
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
        "label": "FLUX-3 Klein  (sd.py)",
        "kind": "script",
        "script": ["sd.py"],
        "env": {"MODEL": "klein"},
        "defaults": {"w": 768, "h": 768, "steps": 8},
        "image": True,
        "links": [
            ["Image model", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-GGUF"],
            ["Uncensored text encoder", "https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"],
        ],
    },
    {
        "id": "qwen",
        "label": "Qwen-Image 2.1 Uncensored  (qwen.py)",
        "kind": "script",
        "script": ["qwen.py"],
        "env": {},
        "defaults": {"w": 768, "h": 768, "steps": 20, "cfg": 4.0},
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
        "id": "mflux-flux2",
        "label": "mflux FLUX.2  (mflux-generate-flux2)",
        "kind": "mflux",
        "cmd": "mflux-generate-flux2",
        "defaults": {"w": 1024, "h": 1024, "steps": 4},
        "links": [["mflux model", "https://huggingface.co/ar9av/FLUX.2-klein-4B-mflux-4bit"]],
    },
    {
        "id": "mflux-flux2-edit",
        "label": "mflux FLUX.2 Edit  (mflux-generate-flux2-edit)",
        "kind": "mflux-edit",
        "cmd": "mflux-generate-flux2-edit",
        "defaults": {"w": 768, "h": 768, "steps": 4},
        "links": [["mflux model", "https://huggingface.co/ar9av/FLUX.2-klein-4B-mflux-4bit"]],
    },
]

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PROGRESS_PATTERNS = [
    ("Sampling", re.compile(r"(\d+)/(\d+)\s*-\s*[\d.]+\s*(?:s/it|it/s)")),  # stable-diffusion.cpp
    ("Sampling", re.compile(r"\|\s*(\d+)/(\d+)\s*\[")),                      # tqdm (mflux)
    ("Setup step", re.compile(r"^\s*\[(\d+)/(\d+)\]")),                      # installer steps
]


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


HF_REPOS = {
    "ar9av/FLUX.2-klein-4B-mflux-4bit": {"models": ["mflux-flux2", "mflux-flux2-edit"]},
    "mflux-community/flux-1-schnell-mflux-q4": {"models": []},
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
    "cancelled": False, "returncode": None, "model": None,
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
        }


def reset_job():
    with LOCK:
        if JOB["state"] == "running":
            return 409, {"error": "Cannot reset while a generation is running"}
        JOB.update(
            state="idle", lines=[], cur="", pending_cr=False,
            started=0.0, ended=0.0, image=None, proc=None,
            cancelled=False, returncode=None, model=None,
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
        if not isinstance(encoded_images, list) or (m.get("requires_images") and not encoded_images):
            return 400, {"error": "Choose one or more PNG, JPEG, or WebP images to edit"}
        if len(encoded_images) > 20:
            return 400, {"error": "Choose no more than 20 images"}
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
    if m["kind"] == "script":
        env.update(m.get("env", {}))
        env["W"], env["H"] = str(w), str(h)
        if steps:
            env["STEPS"] = str(steps)
        if seed is not None:
            env["SEED"] = str(seed)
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
        cmd += shlex.split(MFLUX_ARGS) + extra
    else:
        cmd = [info["path"], "--prompt", prompt, "--output", str(out_path),
               "--width", str(w), "--height", str(h)]
        if steps:
            cmd += ["--steps", str(steps)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        cmd += shlex.split(MFLUX_ARGS) + extra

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
                   cancelled=False, returncode=None, model=m["id"])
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
        items.append({"name": p.name, "meta": meta})
    return items


def delete_image(name):
    p = OUT_DIR / Path(name).name
    if p.suffix != ".png" or not p.exists():
        return False
    p.unlink()
    jp = p.with_suffix(".json")
    if jp.exists():
        jp.unlink()
    return True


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
        if path == "/api/models":
            out = []
            groups = storage_groups()
            by_id = {group["id"]: group for group in groups}
            for m in MODELS:
                info = model_info(m)
                storage_id = ("hf:ar9av/FLUX.2-klein-4B-mflux-4bit"
                              if m["kind"] in ("mflux", "mflux-edit")
                              else "klein" if m["id"] == "flux3" else "qwen-uc" if m["id"] == "qwen" else None)
                storage = by_id.get(storage_id, {})
                out.append({"id": m["id"], "label": m["label"], "defaults": m["defaults"],
                            "links": m.get("links", []),
                            "neg": bool(m.get("neg")), "cfg": bool(m.get("cfg")),
                            "image": bool(m.get("image")) or m["kind"] == "mflux-edit",
                            "requires_images": bool(m.get("requires_images")) or m["kind"] == "mflux-edit",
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
        if path == "/api/gallery":
            return self._send(200, gallery())
        if path.startswith("/outputs/"):
            name = Path(unquote(path[len("/outputs/"):])).name
            p = OUT_DIR / name
            if p.suffix == ".png" and p.is_file():
                ctype = mimetypes.guess_type(name)[0] or "image/png"
                return self._send(200, p.read_bytes(), ctype, {"Cache-Control": "max-age=3600"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        data = self._json_body()
        if path == "/api/generate":
            code, body = start_job(data)
            return self._send(code, body)
        if path == "/api/cancel":
            return self._send(200, cancel_job())
        if path == "/api/reset":
            code, body = reset_job()
            return self._send(code, body)
        if path == "/api/delete":
            return self._send(200, {"ok": delete_image(data.get("name", ""))})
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
 #header-progress{display:none;padding:5px 10px;font-size:12px;background:var(--code);border:1px solid var(--line);border-radius:99px}
 #generation-section{padding-top:16px}
 .generation-toolbar{display:flex;align-items:center;gap:12px;padding:0 24px 10px}
 .generation-toolbar h2{margin:0;font-size:16px;color:var(--text)}
 .generation-toolbar button{margin-left:auto;padding:6px 12px;font-size:13px}
 #show-generation{display:block;margin:18px 24px 12px}
 #gallery-heading{margin-top:24px}
h1{font-size:18px;margin:0}h2{font-size:15px;margin:28px 24px 10px;color:var(--muted);font-weight:600}
#state{font-size:13px;color:var(--muted)}
main{display:grid;grid-template-columns:minmax(300px,420px) 1fr;gap:20px;padding:20px 24px}
@media (max-width:860px){main{grid-template-columns:1fr}}
.panel,.result{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
label{display:block;font-size:13px;color:var(--muted);margin:0 0 12px}
.field-title{display:flex;align-items:center;gap:6px}
.info-button{width:18px;height:18px;padding:0;border-radius:50%;font-size:12px;line-height:16px;color:var(--muted)}
dialog{max-width:min(440px,calc(100vw - 32px));border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--text);padding:20px;box-shadow:0 12px 40px #0004}
dialog::backdrop{background:#0008}
dialog h2{margin:0 0 10px;color:var(--text)}
dialog p{margin:0 0 18px}
select,input,textarea{width:100%;margin-top:4px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--text);font:inherit}
textarea{resize:vertical}
 .row{display:grid;grid-template-columns:1fr;gap:10px}
 .size-custom{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
 #model-links{display:flex;gap:8px;flex-wrap:wrap;margin:-6px 0 12px;font-size:12px}
 #model-links a{color:var(--accent)}
 #storage-panel{margin:18px 0;border-top:1px solid var(--line);padding-top:12px}
 #storage-panel summary{cursor:pointer;font-weight:600}
 #storage-table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12px}
 #storage-table th,#storage-table td{text-align:left;padding:7px 4px;border-bottom:1px solid var(--line);vertical-align:top}
 #storage-table td:first-child{overflow-wrap:anywhere}
 #storage-note{font-size:12px;color:var(--muted)}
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
 #stats-button{padding:6px 12px;font-size:13px}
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
.ok{color:var(--good)}.err{color:var(--bad)}
</style></head><body>
<header><h1>Local Image Studio</h1><span id="state">idle</span><button id="header-progress" type="button" aria-label="Show generation progress"></button><div class="header-actions"><span id="avg"></span><button id="stats-button" type="button">Stats</button></div></header>
<button id="show-generation" type="button">Generate image</button>
<section id="generation-section" hidden>
<div class="generation-toolbar"><h2>Image generation</h2><button id="collapse-generation" type="button">Hide generation</button></div>
<main>
<section class="panel">
  <label><span class="field-title">Model<button class="info-button" type="button" data-info="model" aria-label="About Model">i</button></span><select id="model"></select></label>
  <div id="model-links" aria-label="Model references"></div>
  <div id="warn"></div>
  <label><span class="field-title">Prompt<button class="info-button" type="button" data-info="prompt" aria-label="About Prompt">i</button></span><textarea id="prompt" rows="6" placeholder="Describe the image. Klein and Qwen reward long, detailed prompts."></textarea></label>
  <div id="editwrap" style="display:none"><div class="field-title">Reference images<button class="info-button" type="button" data-info="image" aria-label="About Reference images">i</button></div><input id="image" type="file" accept="image/png,image/jpeg,image/webp" multiple hidden><button id="add-images" type="button">+ Add images</button><small style="display:block">Optional for Qwen; required for mflux editing. Up to 20 images, 20 MB combined.</small><div id="selected-images"></div></div>
  <label id="negwrap" style="display:none"><span class="field-title">Negative prompt<button class="info-button" type="button" data-info="negative" aria-label="About Negative prompt">i</button></span><textarea id="neg" rows="2"></textarea></label>
  <label>Size<select id="size">
    <option value="512">512 × 512</option><option value="768">768 × 768</option>
    <option value="1024">1024 × 1024</option><option value="1536">1536 × 1536</option>
    <option value="2048">2048 × 2048</option><option value="custom">Custom…</option>
  </select></label>
  <div id="size-custom" class="size-custom" style="display:none">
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
  <label><span class="field-title">Extra args (optional)<button class="info-button" type="button" data-info="extra" aria-label="About Extra args">i</button></span><input id="extra" placeholder="e.g. --lora-model-dir ~/loras"></label>
  <div class="buttons"><button id="go" class="primary">Generate</button><button id="reset-form" type="button">Reset form</button><button id="stop" disabled>Cancel</button></div>
  <details id="historywrap"><summary>Recent prompts</summary><div class="buttons"><button id="clearhistory" type="button">Clear all</button></div><div id="history"></div></details>
  <details id="storage-panel"><summary id="storage-summary">Models &amp; disk</summary><div id="storage-note">Loading model storage…</div><div id="storage-content"></div></details>
</section>
<section class="result">
  <div id="track"><div id="bar"></div></div><div id="ptext"></div>
  <img id="preview" alt="">
   <section id="snapshot" aria-live="polite">
     <h3 id="snapshot-title"></h3>
     <div id="snapshot-summary"></div>
     <div id="snapshot-prompt"></div>
     <div id="snapshot-images"></div>
   </section>
   <details open><summary><span class="log-toolbar"><span>Log</span><button id="copy-log" type="button">Copy log</button></span></summary><pre id="log">Nothing running.</pre></details>
</section>
</main>
 </section>
<dialog id="info-modal" aria-labelledby="info-title"><h2 id="info-title"></h2><p id="info-text"></p><button id="info-close" type="button">Close</button></dialog>
<dialog id="stats-modal" aria-labelledby="stats-title"><h2 id="stats-title">Run statistics</h2><div id="stats-body"></div><section id="machine-stats"><h3>Machine</h3><p id="machine-loading">Loading machine information…</p><dl id="machine-values"></dl></section><button id="stats-close" type="button">Close</button></dialog>
<h2 id="gallery-heading">Gallery</h2><div id="gallery"></div>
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
      <div><dt>Seed</dt><dd id="lb-seed">—</dd></div>
    </dl>
     <div><dt>Prompt</dt><dd id="lb-prompt"></dd></div>
     <section id="lb-sources" hidden><h3>Generated from</h3><div id="lb-source-list"></div></section>
    <div class="lb-detail-actions"><a id="lb-download" class="button" download>Download image</a><span id="lb-edit-buttons"></span><button id="lb-settings" type="button">Use prompt &amp; settings</button></div>
  </aside>
  <button class="lb-nav" id="lb-next" type="button" aria-label="Next image" title="Next (→)">›</button>
</div>
<script>
const $=id=>document.getElementById(id);
let models=[], lastState='idle';
let editFiles=[];
let editObjectUrls=[];
let snapshotObjectUrls=[];
const INFO={
  model:'Choose which local image-generation engine to run. Availability depends on its command or script being installed and discoverable by the studio.',
  prompt:'Describe the image or the change you want. More specific descriptions of subject, setting, style, lighting, and composition usually give the model clearer guidance.',
  image:'Add optional reference images for Qwen editing, or required source images for mflux editing. PNG, JPEG, and WebP are accepted; total limit is 20 images and 20 MB.',
  negative:'Describe content or qualities to avoid. This is only passed to models that support negative prompts.',
  steps:'Number of denoising/inference steps. More steps can take longer and may improve detail, but the useful range depends on the selected model.',
  seed:'A fixed seed makes generations more repeatable with the same model and settings. Leave blank to let the command choose a seed.',
  cfg:'Classifier-free guidance scale, when supported. It controls how strongly the output follows the prompt; model-specific defaults are usually a good starting point.',
  extra:'Optional command-line arguments appended to the selected generation command. Use only flags supported by that model’s CLI.'
};
document.querySelectorAll('[data-info]').forEach(button=>button.addEventListener('click',()=>{
  $('info-title').textContent=button.closest('label').querySelector('.field-title').firstChild.textContent.trim();
  $('info-text').textContent=INFO[button.dataset.info]||'';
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
  $('show-generation').hidden=expanded;
  $('show-generation').textContent=lastState==='running'?'Show progress':'Generate image';
  $('header-progress').style.display=(!expanded&&lastState==='running')?'inline-flex':'none';
  if(scroll&&expanded)section.scrollIntoView({behavior:'smooth',block:'start'});
}
$('show-generation').addEventListener('click',()=>setGenerationExpanded(true,true));
$('collapse-generation').addEventListener('click',()=>setGenerationExpanded(false));
$('header-progress').addEventListener('click',()=>setGenerationExpanded(true,true));

function applyModel(){
  const m=models.find(x=>x.id===$('model').value); if(!m) return;
  const d=m.defaults;
  $('w').value=d.w||''; $('h').value=d.h||''; $('steps').value=d.steps||''; $('cfg').value=d.cfg||'';
  $('size').value=d.w===d.h&&['512','768','1024','1536','2048'].includes(String(d.w))?String(d.w):'custom';
  syncSizeControls();
  const linkBox=$('model-links');linkBox.innerHTML='';
  for(const [label,url] of (m.links||[])){
    const a=document.createElement('a');a.href=url;a.target='_blank';a.rel='noopener noreferrer';a.textContent=label;a.title=url;linkBox.appendChild(a);
  }
  $('negwrap').style.display=m.neg?'block':'none';
  $('cfgwrap').style.display=m.cfg?'block':'none';
  $('editwrap').style.display=m.image?'block':'none';
  $('prompt').placeholder=m.image?(m.requires_images?'Describe the change you want for the selected image(s)…':'Describe the image, or describe how to edit the selected reference image(s)…'):'Describe the image. Klein and Qwen reward long, detailed prompts.';
  $('warn').textContent=m.available?'':(m.hint||'Unavailable');
  $('go').disabled=!m.available||lastState==='running';
}
function syncSizeControls(){
  const custom=$('size').value==='custom';
  $('size-custom').style.display=custom?'grid':'none';
  if(!custom){$('w').value=$('size').value;$('h').value=$('size').value;}
}
function updateSizePreset(){
  const w=String($('w').value),h=String($('h').value);
  $('size').value=w===h&&['512','768','1024','1536','2048'].includes(w)?w:'custom';
  syncSizeControls();
}
$('size').addEventListener('change',syncSizeControls);
['w','h'].forEach(id=>$(id).addEventListener('input',updateSizePreset));
async function loadModels(){
  models=await api('/api/models');
  const sel=$('model'); sel.innerHTML='';
  for(const m of models){const o=document.createElement('option');o.value=m.id;o.textContent=m.label+' · '+(m.storage_bytes?formatBytes(m.storage_bytes):'not downloaded')+(m.available?'':'  (not found)');sel.appendChild(o);}
  const first=models.find(m=>m.available); if(first) sel.value=first.id;
  applyModel();
}
$('model').addEventListener('change',applyModel);
$('reset-form').addEventListener('click',async()=>{
  const result=await api('/api/reset',{});
  if(result.error){$('warn').textContent=result.error;return;}
  $('prompt').value='';
  $('neg').value='';
  $('seed').value='';
  $('extra').value='';
  $('image').value='';
  editFiles=[];
  renderEditFiles();
  applyModel();
  $('warn').textContent='';
  lastState='idle';
  $('state').textContent='idle';
  $('state').className='';
  $('header-progress').style.display='none';
  $('show-generation').textContent='Generate image';
  $('track').style.display='none';
  $('bar').style.width='0';
  $('ptext').textContent='';
  $('preview').removeAttribute('src');
  $('preview').style.display='none';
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
    cfg:$('cfg').value,extra:$('extra').value};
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
  $('warn').textContent=''; $('preview').style.display='none'; poll();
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
  if(combined.length>20){$('warn').textContent='You can add up to 20 images';}
  else if(total>20*1024*1024){$('warn').textContent='Combined input images must be smaller than 20 MB';}
  else{$('warn').textContent='';editFiles=combined;$('prompt').placeholder='Describe the change you want for the selected image'+ (editFiles.length>1?'s':'') + '…';}
  $('image').value='';
  renderEditFiles();
});

$('add-images').addEventListener('click',()=>$('image').click());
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
function setUI(s){
  lastState=s.state;
  const running=s.state==='running';
  $('show-generation').hidden=!$('generation-section').hidden;
  $('show-generation').textContent=running?'Show progress':'Generate image';
  const m=models.find(x=>x.id===$('model').value);
  $('go').disabled=running||!(m&&m.available);
  $('reset-form').disabled=running;
  $('stop').disabled=!running;
  let label=s.state; if(running||s.elapsed) label+=' · '+duration(s.elapsed);
  $('state').textContent=label;
  $('state').className=s.state==='done'?'ok':(s.state==='error'?'err':'');
  const headerProgress=$('header-progress');
  if(running){
    const progress=s.progress?s.progress.label+' '+s.progress.cur+'/'+s.progress.total:'Working…';
    headerProgress.textContent='Show generation · '+progress;
    headerProgress.title='Show generation progress: '+progress;
    headerProgress.style.display=$('generation-section').hidden?'inline-flex':'none';
  }else{
    headerProgress.style.display='none';
  }
  const track=$('track');
  if(running){
    track.style.display='block';
    if(s.progress){$('bar').style.width=(100*s.progress.cur/s.progress.total)+'%';$('ptext').textContent=s.progress.label+' '+s.progress.cur+'/'+s.progress.total;}
    else{$('bar').style.width='5%';$('ptext').textContent='Working…';}
  }else{
    track.style.display=s.state==='done'?'block':'none';
    if(s.state==='done'){$('bar').style.width='100%';$('ptext').textContent='Finished in '+duration(s.elapsed);}
    else if(s.state==='error'){$('ptext').textContent='Failed (exit code '+s.returncode+'). See log.';}
    else if(s.state==='cancelled'){$('ptext').textContent='Cancelled.';}
  }
  const log=$('log'); const atBottom=log.scrollTop+log.clientHeight>=log.scrollHeight-20;
  log.textContent=s.log||'Nothing running.'; if(atBottom) log.scrollTop=log.scrollHeight;
}
let timer=null;
async function poll(){
  clearTimeout(timer);
  const s=await api('/api/status'); const prev=lastState; setUI(s);
  if(s.state==='running'){timer=setTimeout(poll,1000);}
  else if(prev==='running'||(s.state==='done'&&$('preview').style.display==='none')){
    if(s.state==='done'&&s.image){showImage(s.image);} loadGallery();loadStorage();
  }
}
function showImage(name){const p=$('preview');p.src='/outputs/'+encodeURIComponent(name)+'?t='+Date.now();p.style.display='block';}

let galleryItems=[], lbIndex=0, lbReturnFocus=null;
function useMeta(meta,name){
  if(name)showImage(name);
  if(meta.model&&models.find(z=>z.id===meta.model)){$('model').value=meta.model;applyModel();}
  $('prompt').value=meta.prompt||'';$('neg').value=meta.neg||'';
  if(meta.w)$('w').value=meta.w;if(meta.h)$('h').value=meta.h;if(meta.steps)$('steps').value=meta.steps;
  updateSizePreset();
  $('seed').value=(meta.seed===null||meta.seed===undefined)?'':meta.seed;if(meta.cfg)$('cfg').value=meta.cfg;$('extra').value=meta.extra||'';
}
function openLightbox(index,trigger){
  if(!galleryItems.length)return;
  lbIndex=(index+galleryItems.length)%galleryItems.length;
  lbReturnFocus=trigger||document.activeElement;
  renderLightbox();
  $('lightbox').hidden=false;
  document.body.classList.add('lightbox-open');
  $('lightbox').focus();
}
function closeLightbox(){
  $('lightbox').hidden=true;
  document.body.classList.remove('lightbox-open');
  if(lbReturnFocus&&lbReturnFocus.focus)lbReturnFocus.focus();
  lbReturnFocus=null;
}
function stepLightbox(delta){
  if(!galleryItems.length)return;
  lbIndex=(lbIndex+delta+galleryItems.length)%galleryItems.length;
  renderLightbox();
}
function renderLightbox(){
  const it=galleryItems[lbIndex];if(!it)return;
  $('lb-image').src='/outputs/'+encodeURIComponent(it.name);
  $('lb-image').alt=it.meta.prompt||it.name;
  $('lb-count').textContent=(lbIndex+1)+' of '+galleryItems.length;
  const meta=it.meta||{};
  const stamp=it.name.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-/);
  const created=meta.created?new Date(meta.created):stamp?new Date(+stamp[1],+stamp[2]-1,+stamp[3],+stamp[4],+stamp[5],+stamp[6]):null;
  $('lb-created').textContent=created&&!Number.isNaN(created.getTime())?created.toLocaleString():'Unknown';
  $('lb-duration').textContent=Number.isFinite(Number(meta.seconds))?duration(meta.seconds):'Not recorded';
  $('lb-model').textContent=modelName(meta.model);
  $('lb-size').textContent=meta.w&&meta.h?meta.w+' × '+meta.h:'—';
  $('lb-steps').textContent=meta.steps||'—';
  $('lb-seed').textContent=meta.seed===null||meta.seed===undefined?'Random':meta.seed;
  $('lb-prompt').textContent=meta.prompt||it.name;
  $('lb-download').href='/outputs/'+encodeURIComponent(it.name);
  $('lb-download').download=it.name;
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
      const image=document.createElement('img');image.loading='lazy';image.src='/outputs/'+encodeURIComponent(name);image.alt='Original source image';
      const caption=document.createElement('span');caption.textContent=name;
      button.append(image,caption);
      button.addEventListener('click',()=>{lbIndex=galleryItems.findIndex(item=>item.name===name);renderLightbox();});
    }else{
      const caption=document.createElement('span');caption.textContent='Unavailable';
      button.appendChild(caption);
    }
    sourceList.appendChild(button);
  }
  const host=$('lb-edit-buttons');host.innerHTML='';
  for(const editModel of models.filter(m=>m.image&&m.available)){
    const button=document.createElement('button');button.type='button';button.textContent='Edit with '+editModel.label;
    button.addEventListener('click',()=>startGalleryEdit(editModel,it));
    host.appendChild(button);
  }
}
$('lb-prev').addEventListener('click',()=>stepLightbox(-1));
$('lb-next').addEventListener('click',()=>stepLightbox(1));
$('lb-close').addEventListener('click',closeLightbox);
$('lb-settings').addEventListener('click',()=>{const it=galleryItems[lbIndex];if(it){useMeta(it.meta||{},it.name);closeLightbox();setGenerationExpanded(true,true);}});
async function startGalleryEdit(editModel,it){
  if(!it||!editModel)return;
  const buttons=$('lb-edit-buttons').querySelectorAll('button');
  buttons.forEach(button=>button.disabled=true);
  try{
    const response=await fetch('/outputs/'+encodeURIComponent(it.name));
    if(!response.ok)throw new Error('Could not load the gallery image');
    const blob=await response.blob();
    if(blob.size>20*1024*1024)throw new Error('This image exceeds the 20 MB edit-input limit');
    const file=new File([blob],it.name,{type:blob.type||'image/png'});
    file.gallerySourceName=it.name;
    const total=editFiles.reduce((sum,f)=>sum+f.size,0)+file.size;
    if(editFiles.length>=20||total>20*1024*1024)throw new Error('Remove some selected images first; edit inputs are limited to 20 images and 20 MB total');
    if(!editFiles.some(f=>f.name===file.name&&f.size===file.size))editFiles.push(file);
    $('model').value=editModel.id;applyModel();
    $('prompt').value=it.meta.prompt||'';
    renderEditFiles();
    setGenerationExpanded(true,true);
    closeLightbox();
    document.querySelector('.panel').scrollIntoView({behavior:'smooth',block:'start'});
    $('prompt').focus({preventScroll:true});
    $('warn').textContent='';
  }catch(error){
    $('warn').textContent=error.message||'Could not use this image for editing';
    buttons.forEach(button=>button.disabled=false);
  }
}
$('lightbox').addEventListener('click',e=>{if(e.target===$('lightbox'))closeLightbox();});
document.addEventListener('keydown',e=>{
  if($('lightbox').hidden)return;
  if(e.key==='Escape'){e.preventDefault();closeLightbox();}
  else if(e.key==='ArrowLeft'){e.preventDefault();stepLightbox(-1);}
  else if(e.key==='ArrowRight'){e.preventDefault();stepLightbox(1);}
  else if(e.key==='Home'){e.preventDefault();lbIndex=0;renderLightbox();}
  else if(e.key==='End'){e.preventDefault();lbIndex=galleryItems.length-1;renderLightbox();}
});
async function loadGallery(){
  galleryItems=await api('/api/gallery'); const g=$('gallery'); g.innerHTML='';
  galleryItems.forEach((it,index)=>{
    const c=document.createElement('div');c.className='card';c.tabIndex=0;c.setAttribute('role','button');
    c.setAttribute('aria-label','View image: '+(it.meta.prompt||it.name));
    const img=document.createElement('img');img.loading='lazy';img.src='/outputs/'+encodeURIComponent(it.name);
    const sourceNames=Array.isArray(it.meta.source_images)?it.meta.source_images:[];
    const sourceBadge=sourceNames.length?document.createElement('span'):null;
    if(sourceBadge){sourceBadge.className='source-badge';sourceBadge.textContent='↶ EDIT';sourceBadge.setAttribute('aria-label','Edited from '+sourceNames.length+' gallery image'+(sourceNames.length===1?'':'s'));sourceBadge.title='Edited from '+sourceNames.length+' gallery image'+(sourceNames.length===1?'':'s');}
    const cap=document.createElement('small');cap.textContent=(it.meta.prompt||it.name);cap.title=it.meta.prompt||it.name;
    const x=document.createElement('button');x.className='x';x.textContent='×';x.title='Delete';x.setAttribute('aria-label','Delete '+(it.meta.prompt?it.meta.prompt.slice(0,60):it.name));
    x.addEventListener('click',async e=>{e.stopPropagation();if(confirm('Delete this image?')){await api('/api/delete',{name:it.name});loadGallery();}});
    c.addEventListener('click',()=>openLightbox(index,c));
    c.addEventListener('keydown',e=>{
      if(e.target!==c)return;
      if(e.key==='Enter'||e.key===' '){e.preventDefault();openLightbox(index,c);}
      else if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
        const cards=Array.from(g.querySelectorAll('.card'));
        const next=cards[cards.indexOf(c)+(e.key==='ArrowRight'?1:-1)];
        if(next){e.preventDefault();next.focus();}
      }
    });
    c.append(img,cap,x);if(sourceBadge)c.appendChild(sourceBadge);g.appendChild(c);
  });
  if(!$('lightbox').hidden){
    if(!galleryItems.length)closeLightbox();
    else{lbIndex=Math.min(lbIndex,galleryItems.length-1);renderLightbox();}
  }
  renderStats();
}
(async()=>{await loadModels();renderHistory();await loadGallery();await loadStorage();const s=await api('/api/status');if(s.state==='running')setGenerationExpanded(true);setUI(s);if(s.state==='running')poll();})();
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
