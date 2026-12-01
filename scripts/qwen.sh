#!/usr/bin/env bash
# qwen-uc-img.sh: install everything (first run only) and generate an image with the
# Qwen-Image 2.1 "UC" GGUF (abenzerps / KasugaiSakura release), using stable-diffusion.cpp
# on Apple Silicon (tuned for 16 GB unified memory).
#
# Usage:   ./qwen-uc-img.sh "your prompt" output.png [extra sd-cli args]
# Env:     QUANT=Q4_K_M|Q4_0|Q5_K_M|Q6_K|Q8_0   W=768 H=768 STEPS=30 CFG=4.0
#          NEG="negative prompt" SEED=42 LORA_DIR=/path OFFLOAD=1 NO_OPEN=1
#          IMAGES="/path/one.png\n/path/two.png" for reference-image editing
# Example: STEPS=25 NEG="blurry, low quality" ./qwen-uc-img.sh "a lighthouse at sunset" out.png

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 \"prompt\" output.png [extra sd-cli args]" >&2
  exit 1
fi
PROMPT="$1"
OUTFILE="$2"
shift 2

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
# LOCAL_IMG_HOME remains the location for the sd.cpp checkout and Python venv.
BASE="${LOCAL_IMG_HOME:-$HOME/local-img}"
if [ -n "${MODEL_HOME:-}" ]; then
  MODEL_ROOT="$MODEL_HOME"
elif [ -n "${LOCAL_IMG_HOME:-}" ]; then
  # Backwards compatibility: LOCAL_IMG_HOME historically contained a models/ folder.
  MODEL_ROOT="$LOCAL_IMG_HOME/models"
else
  MODEL_ROOT="$REPO_ROOT/models"
fi
MODELS="$MODEL_ROOT/qwen-uc"
SD_DIR="$BASE/stable-diffusion.cpp"
VENV="$BASE/venv"

QUANT="${QUANT:-Q4_K_M}"
W="${W:-768}"
H="${H:-768}"
STEPS="${STEPS:-30}"     # base (non-Turbo) model: typical Qwen-Image value, not from the model card
CFG="${CFG:-4.0}"        # base model uses real CFG; this doubles compute per step
NEG="${NEG:-}"
OFFLOAD="${OFFLOAD:-1}"

# Image model repo (override with IMAGE_REPO=...). The exact filename is looked up from the
# repo's real file list in step 5, so it doesn't matter what the model card calls the files.
IMAGE_REPO="${IMAGE_REPO:-KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF}"
VAE_REPO="Comfy-Org/Qwen-Image-2.1"
VAE_FILE="vae/qwen_image_2.1_vae_bf16.safetensors"
# Text encoder: the repo's own encoders are ComfyUI safetensors (17.5 GB bf16 / 9.35 GB int8_convrot),
# too big or not loadable by stable-diffusion.cpp. This GGUF Qwen3-VL-8B encoder is the same family
# and is the one used with sd.cpp for Qwen-Image 2.1.
LLM_REPO="AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF"
LLM_FILE="Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
VISION_REPO="Qwen/Qwen3-VL-8B-Instruct-GGUF"
VISION_FILE="mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"

TOTAL=6
step() { printf '\n\033[1;36m[%s/%s]\033[0m %s\n' "$1" "$TOTAL" "$2"; }
ok()   { printf '      \033[32m✓\033[0m %s\n' "$1"; }
die()  { printf '\n\033[1;31mError:\033[0m %s\n' "$1" >&2; exit 1; }
START=$(date +%s)

# ---------- 1. system checks ----------
step 1 "Checking system"
[ "$(uname -s)" = "Darwin" ] || die "This script is for macOS."
[ "$(uname -m)" = "arm64" ] || die "This script expects Apple Silicon (arm64)."
xcode-select -p >/dev/null 2>&1 || die "Xcode command line tools missing. Run: xcode-select --install"
command -v brew >/dev/null 2>&1 || die "Homebrew missing. Install from https://brew.sh then re-run."
command -v python3 >/dev/null 2>&1 || die "python3 not found (brew install python)."
ok "macOS arm64, Homebrew, Python found"

# ---------- 2. build tools ----------
step 2 "Installing build tools (cmake, git)"
for pkg in cmake git; do
  if command -v "$pkg" >/dev/null 2>&1; then ok "$pkg already installed"; else brew install "$pkg"; fi
done
mkdir -p "$MODELS"

# ---------- 3. Hugging Face CLI ----------
step 3 "Setting up Hugging Face downloader"
if [ ! -x "$VENV/bin/hf" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install --quiet --upgrade pip huggingface_hub
fi
[ -x "$VENV/bin/hf" ] || die "Could not install the 'hf' CLI in $VENV"
ok "hf CLI ready"

# ---------- 4. build stable-diffusion.cpp ----------
step 4 "Building stable-diffusion.cpp with Metal (first run takes a few minutes)"
find_sd() {
  for c in "$SD_DIR/build/bin/sd-cli" "$SD_DIR/build/bin/sd"; do
    [ -x "$c" ] && { echo "$c"; return 0; }
  done
  return 1
}
if SD_BIN="$(find_sd)"; then
  ok "already built: $SD_BIN"
else
  [ -d "$SD_DIR" ] || git clone --recursive https://github.com/leejet/stable-diffusion.cpp "$SD_DIR"
  cmake -S "$SD_DIR" -B "$SD_DIR/build" -DSD_METAL=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build "$SD_DIR/build" --config Release -j "$(sysctl -n hw.ncpu)"
  SD_BIN="$(find_sd)" || die "Build finished but no sd-cli/sd binary found in $SD_DIR/build/bin"
  ok "built: $SD_BIN"
fi

# ---------- 5. download models ----------
step 5 "Downloading models (~10 GB the first time; resumes if interrupted)"
dl() { # repo file label
  if [ -s "$MODELS/$2" ]; then
    ok "$3 already downloaded"
  else
    echo "      Downloading $3 ..."
    "$VENV/bin/hf" download "$1" "$2" --local-dir "$MODELS" \
      || die "Download failed for $1/$2. Check that repo's Files tab for the exact filename and edit the config at the top of this script."
  fi
}
# Find the base (non-Turbo) GGUF for $QUANT by listing the repo's actual files.
pick_file() { # repo quant
  "$VENV/bin/python" - "$1" "$2" <<'PY'
import sys
from huggingface_hub import list_repo_files
repo, quant = sys.argv[1], sys.argv[2].lower()
ggufs = [f for f in list_repo_files(repo) if f.lower().endswith(".gguf")]
match = [f for f in ggufs if quant in f.lower() and "turbo" not in f.lower()]
match.sort(key=lambda f: ("uc" not in f.lower(), len(f)))  # prefer UC files, then shortest name
if match:
    print(match[0])
else:
    sys.stderr.write("GGUF files in %s:\n" % repo)
    for f in ggufs:
        sys.stderr.write("  " + f + "\n")
    if not ggufs:
        sys.stderr.write("  (none)\n")
PY
}
echo "      Looking up files in $IMAGE_REPO ..."
DIFF_FILE="$(pick_file "$IMAGE_REPO" "$QUANT")" || DIFF_FILE=""
[ -n "$DIFF_FILE" ] \
  || die "No non-Turbo $QUANT GGUF found in $IMAGE_REPO (files listed above). Try another QUANT=..., IMAGE_REPO=..., or use the Turbo model: MODEL=qwen ./local-img.sh"
dl "$IMAGE_REPO" "$DIFF_FILE" "image model ($DIFF_FILE)"
dl "$LLM_REPO"  "$LLM_FILE"  "text encoder (GGUF Q4_K)"
dl "$VAE_REPO"  "$VAE_FILE"  "VAE"
if [ -n "${IMAGES:-}" ]; then
  dl "$VISION_REPO" "$VISION_FILE" "Qwen3-VL vision encoder (for editing)"
fi

# ---------- 6. generate ----------
step 6 "Generating ${W}x${H}, $STEPS steps, CFG $CFG (slow on 16 GB; lower STEPS to speed up)"
mkdir -p "$(dirname "$OUTFILE")"

EXTRA=()
[ "$OFFLOAD" = "1" ] && EXTRA+=(--offload-to-cpu)
[ -n "$NEG" ] && EXTRA+=(-n "$NEG")
if [ -n "${SEED:-}" ]; then EXTRA+=(--seed "$SEED"); else EXTRA+=(--seed -1); fi
[ -n "${LORA_DIR:-}" ] && EXTRA+=(--lora-model-dir "$LORA_DIR")
if [ -n "${IMAGES:-}" ]; then
  EXTRA+=(--llm_vision "$MODELS/$VISION_FILE")
  while IFS= read -r image; do
    [ -n "$image" ] && EXTRA+=(-r "$image")
  done <<< "$IMAGES"
fi

"$SD_BIN" \
  --diffusion-model "$MODELS/$DIFF_FILE" \
  --llm "$MODELS/$LLM_FILE" \
  --vae "$MODELS/$VAE_FILE" \
  -p "$PROMPT" \
  --steps "$STEPS" --cfg-scale "$CFG" --sampling-method euler \
  -W "$W" -H "$H" \
  --diffusion-fa --vae-tiling \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@" \
  -o "$OUTFILE"

[ -s "$OUTFILE" ] || die "No output file was produced."
ELAPSED=$(( $(date +%s) - START ))
printf '\n\033[1;32mDone\033[0m in %dm%02ds → %s\n' $((ELAPSED/60)) $((ELAPSED%60)) "$OUTFILE"
[ -z "${NO_OPEN:-}" ] && open "$OUTFILE" || true
