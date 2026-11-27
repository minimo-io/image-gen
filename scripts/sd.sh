#!/usr/bin/env bash
# local-img.sh: install everything (first run only) and generate an image locally
# on Apple Silicon with stable-diffusion.cpp. Supports two models:
#
#   MODEL=klein  FLUX 3 Image Klein + uncensored Qwen3-VL-4B encoder (default, lighter, ~9 GB)
#   MODEL=qwen   Qwen-Image 2.1 Turbo + uncensored Qwen3-VL-8B encoder (~10 GB, tighter on 16 GB)
#
# Usage:   ./local-img.sh "your prompt" output.png [extra sd-cli args]
# Env:     MODEL=klein|qwen  W=1024 H=1024 SEED=42 STEPS=16 OFFLOAD=1 LORA_DIR=/path NO_OPEN=1
#          IMAGES="/path/one.png\n/path/two.png" for reference-image editing
# Example: MODEL=klein ./local-img.sh "a detailed long scene caption..." out.png

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 \"prompt\" output.png [extra sd-cli args]" >&2
  exit 1
fi
PROMPT="$1"
OUTFILE="$2"
shift 2

MODEL="${MODEL:-klein}"
BASE="${LOCAL_IMG_HOME:-$HOME/local-img}"
MODELS="$BASE/models/$MODEL"
SD_DIR="$BASE/stable-diffusion.cpp"
VENV="$BASE/venv"

# ---------- per-model config ----------
SAMPLER_ARGS=()
case "$MODEL" in
  klein)
    DIFF_REPO="AtomicChat/FLUX-3-Image-Klein-GGUF"
    DIFF_FILE="FLUX-3-Image-Klein-AD-Q5_K.gguf"
    LLM_REPO="AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
    LLM_FILE="Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
    VAE_REPO="AtomicChat/FLUX-3-Image-Klein-GGUF"
    VAE_FILE="vae/ae.safetensors"
    W="${W:-1024}"; H="${H:-1024}"; STEPS="${STEPS:-16}"
    OFFLOAD="${OFFLOAD:-0}"
    SAMPLER_ARGS=(--cfg-scale 1.0 --sampling-method euler)
    ;;
  qwen)
    DIFF_REPO="AtomicChat/Qwen-Image-2.1-Turbo-GGUF"
    DIFF_FILE="Qwen-Image-2.1-Turbo-AD-Q4_K.gguf"
    LLM_REPO="AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF"
    LLM_FILE="Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
    VAE_REPO="Comfy-Org/Qwen-Image-2.1"
    VAE_FILE="vae/qwen_image_2.1_vae_bf16.safetensors"
    W="${W:-768}"; H="${H:-768}"; STEPS="${STEPS:-8}"
    OFFLOAD="${OFFLOAD:-1}"
    SAMPLER_ARGS=(--cfg-scale 1.0 --sampling-method euler
      --sigmas 1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0)
    ;;
  *)
    echo "Unknown MODEL='$MODEL' (use klein or qwen)" >&2; exit 1 ;;
esac

TOTAL=6
step() { printf '\n\033[1;36m[%s/%s]\033[0m %s\n' "$1" "$TOTAL" "$2"; }
ok()   { printf '      \033[32m✓\033[0m %s\n' "$1"; }
die()  { printf '\n\033[1;31mError:\033[0m %s\n' "$1" >&2; exit 1; }
START=$(date +%s)

# ---------- 1. system checks ----------
step 1 "Checking system (model: $MODEL)"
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
step 5 "Downloading models (resumes if interrupted)"
dl() { # repo file label
  if [ -s "$MODELS/$2" ]; then
    ok "$3 already downloaded"
  else
    echo "      Downloading $3 ..."
    "$VENV/bin/hf" download "$1" "$2" --local-dir "$MODELS" \
      || die "Download failed for $1/$2. Check that repo's Files tab for the exact filename and edit the config at the top of this script."
  fi
}
dl "$DIFF_REPO" "$DIFF_FILE" "image model"
dl "$LLM_REPO"  "$LLM_FILE"  "text encoder (uncensored)"
dl "$VAE_REPO"  "$VAE_FILE"  "VAE"

# ---------- 6. generate ----------
step 6 "Generating ${W}x${H} image, $STEPS steps"
mkdir -p "$(dirname "$OUTFILE")"

EXTRA=()
[ "$OFFLOAD" = "1" ] && EXTRA+=(--offload-to-cpu)
if [ -n "${SEED:-}" ]; then EXTRA+=(--seed "$SEED"); else EXTRA+=(--seed -1); fi
[ -n "${LORA_DIR:-}" ] && EXTRA+=(--lora-model-dir "$LORA_DIR")
if [ -n "${IMAGES:-}" ]; then
  while IFS= read -r image; do
    [ -n "$image" ] && EXTRA+=(-r "$image")
  done <<< "$IMAGES"
fi

"$SD_BIN" \
  --diffusion-model "$MODELS/$DIFF_FILE" \
  --llm "$MODELS/$LLM_FILE" \
  --vae "$MODELS/$VAE_FILE" \
  -p "$PROMPT" \
  --steps "$STEPS" \
  "${SAMPLER_ARGS[@]}" \
  -W "$W" -H "$H" \
  --diffusion-fa --vae-tiling \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@" \
  -o "$OUTFILE"

[ -s "$OUTFILE" ] || die "No output file was produced."
ELAPSED=$(( $(date +%s) - START ))
printf '\n\033[1;32mDone\033[0m in %dm%02ds → %s\n' $((ELAPSED/60)) $((ELAPSED%60)) "$OUTFILE"
[ -z "${NO_OPEN:-}" ] && open "$OUTFILE" || true
