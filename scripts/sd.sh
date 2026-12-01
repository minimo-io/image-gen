#!/usr/bin/env bash
# sd.sh: install everything (first run only) and generate an image locally
# on Apple Silicon with stable-diffusion.cpp. Supports FLUX.3 Klein, FLUX.1-dev,
# MOSS-Image, and Qwen:
#
#   MODEL=klein  FLUX 3 Image Klein + uncensored Qwen3-VL-4B encoder
#   MODEL=flux1  FLUX.1-dev abliterated GGUF + standard T5-XXL and CLIP-L
#   MODEL=moss   MOSS-Image SFT Q4 + NSFW LoRA + Qwen3.5-9B Q4
#   MODEL=moss-edit  MOSS-Image SFT + NSFW LoRA + reference-edit LoRA and vision projector
#   MODEL=qwen   Qwen-Image 2.1 Turbo + uncensored Qwen3-VL-8B encoder
#
# Usage:   ./sd.sh "your prompt" output.png [extra sd-cli args]
# Env:     MODEL=klein|flux1|moss|moss-edit|qwen  W=1024 H=1024 SEED=42 STEPS=16 OFFLOAD=0|1 LORA_DIR=/path NO_OPEN=1
#          IMAGES="/path/one.png\n/path/two.png" for reference-image editing
# Example: MODEL=klein ./sd.sh "a detailed long scene caption..." out.png

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 \"prompt\" output.png [extra sd-cli args]" >&2
  exit 1
fi
PROMPT="$1"
OUTFILE="$2"
shift 2

MODEL="${MODEL:-klein}"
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
MODEL_DIR="$MODEL"
case "$MODEL" in
  moss|moss-edit) MODEL_DIR="moss-nsfw" ;;
esac
MODELS="$MODEL_ROOT/$MODEL_DIR"
SD_DIR="$BASE/stable-diffusion.cpp"
VENV="$BASE/venv"

# ---------- per-model config ----------
SAMPLER_ARGS=()
MODEL_ARGS=()
case "$MODEL" in
  klein)
    DIFF_REPO="AtomicChat/FLUX-3-Image-Klein-GGUF"
    DIFF_FILE="FLUX-3-Image-Klein-AD-Q5_K.gguf"
    LLM_REPO="AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
    LLM_FILE="Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
    VAE_REPO="AtomicChat/FLUX-3-Image-Klein-GGUF"
    VAE_FILE="vae/ae.safetensors"
    ENCODER_ARGS=(--llm "$MODELS/$LLM_FILE")
    W="${W:-1024}"; H="${H:-1024}"; STEPS="${STEPS:-16}"
    OFFLOAD="${OFFLOAD:-0}"
    SAMPLER_ARGS=(--cfg-scale 1.0 --sampling-method euler)
    ;;
  flux1)
    DIFF_REPO="t8star/flux.1-dev-abliterated-V2-GGUF"
    DIFF_FILE="T8-flux.1-dev-abliterated-V2-GGUF-Q4_K_M.gguf"
    CLIP_REPO="comfyanonymous/flux_text_encoders"
    CLIP_FILE="clip_l.safetensors"
    T5_REPO="city96/t5-v1_1-xxl-encoder-gguf"
    T5_FILE="t5-v1_1-xxl-encoder-Q5_K_M.gguf"
    VAE_REPO="raidenzeke/flux.1dev-abliterated-gguf"
    VAE_FILE="ae.safetensors"
    W="${W:-768}"; H="${H:-768}"; STEPS="${STEPS:-20}"
    OFFLOAD="${OFFLOAD:-0}"
    ENCODER_ARGS=(--clip_l "$MODELS/$CLIP_FILE" --t5xxl "$MODELS/$T5_FILE")
    SAMPLER_ARGS=(--cfg-scale 1.0 --guidance 3.5 --sampling-method euler)
    ;;
  moss|moss-edit)
    DIFF_REPO="axiomofmind/MOSS-Image-SFT-GGUF"
    DIFF_FILE="MOSS-Image-SFT-Q4_K_S.gguf"
    LLM_REPO="unsloth/Qwen3.5-9B-GGUF"
    LLM_FILE="Qwen3.5-9B-Q4_K_M.gguf"
    VAE_REPO="OpenMOSS-Team/MOSS-Image-SFT"
    VAE_FILE="vae/diffusion_pytorch_model.safetensors"
    TOKENIZER_REPO="OpenMOSS-Team/MOSS-Image-SFT"
    TOKENIZER_FILE="tokenizer/tokenizer.json"
    LORA_REPO="axiomofmind/Moss-image-nsfw-uncensored-lora-GGUF"
    LORA_FILE="MOSS-Image-NSFW-Uncensored-LoRA-Alternative-1750-F16.gguf"
    ENCODER_ARGS=(--llm "$MODELS/$LLM_FILE")
    MODEL_ARGS=(--tokenizer "$MODELS/$TOKENIZER_FILE"
      --lora-model-dir "$MODELS/lora" --lora-apply-mode at_runtime
      --scheduler discrete --flow-shift 5 --rng cpu --sampler-rng cpu)
    if [ "$MODEL" = "moss-edit" ]; then
      VISION_REPO="unsloth/Qwen3.5-9B-GGUF"
      VISION_FILE="mmproj-BF16.gguf"
      EDIT_LORA_REPO="akhaliq/MOSS-Image-Edit-HQ"
      EDIT_LORA_FILE="armV5-moss-edit-lora.safetensors"
      ENCODER_ARGS+=(--llm_vision "$MODELS/$VISION_FILE")
      PROMPT="moss_xvstyle, $PROMPT <lora:MOSS-Image-NSFW-Uncensored-LoRA-Alternative-1750-F16:0.8><lora:armV5-moss-edit-lora:1.0>"
      W="${W:-512}"; H="${H:-512}"; STEPS="${STEPS:-20}"
    else
      PROMPT="moss_xvstyle, $PROMPT <lora:MOSS-Image-NSFW-Uncensored-LoRA-Alternative-1750-F16:0.8>"
      W="${W:-1024}"; H="${H:-1024}"; STEPS="${STEPS:-30}"
    fi
    OFFLOAD="${OFFLOAD:-1}"
    SAMPLER_ARGS=(--cfg-scale 3 --sampling-method euler)
    ;;
  qwen)
    DIFF_REPO="AtomicChat/Qwen-Image-2.1-Turbo-GGUF"
    DIFF_FILE="Qwen-Image-2.1-Turbo-AD-Q4_K.gguf"
    LLM_REPO="AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF"
    LLM_FILE="Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
    VAE_REPO="Comfy-Org/Qwen-Image-2.1"
    VAE_FILE="vae/qwen_image_2.1_vae_bf16.safetensors"
    ENCODER_ARGS=(--llm "$MODELS/$LLM_FILE")
    W="${W:-768}"; H="${H:-768}"; STEPS="${STEPS:-8}"
    OFFLOAD="${OFFLOAD:-1}"
    SAMPLER_ARGS=(--cfg-scale 1.0 --sampling-method euler
      --sigmas 1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0)
    ;;
  *)
    echo "Unknown MODEL='$MODEL' (use klein, flux1, moss, moss-edit or qwen)" >&2; exit 1 ;;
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
if [ "$MODEL" = "flux1" ]; then
  dl "$CLIP_REPO" "$CLIP_FILE" "CLIP-L text encoder (standard)"
  dl "$T5_REPO" "$T5_FILE" "T5-XXL text encoder (standard)"
elif [ "$MODEL" = "moss" ] || [ "$MODEL" = "moss-edit" ]; then
  dl "$LLM_REPO" "$LLM_FILE" "Qwen3.5-9B text encoder"
  dl "$TOKENIZER_REPO" "$TOKENIZER_FILE" "MOSS tokenizer"
  # The LoRA file is at the repository root on Hugging Face, but the runner
  # loads adapters from "$MODELS/lora". Keep the local layout expected by
  # --lora-model-dir without adding a nonexistent remote "lora/" path.
  if [ -s "$MODELS/lora/$LORA_FILE" ]; then
    ok "MOSS NSFW LoRA (Alternative-1750) already downloaded"
  else
    mkdir -p "$MODELS/lora"
    "$VENV/bin/hf" download "$LORA_REPO" "$LORA_FILE" --local-dir "$MODELS/lora" \
      || die "Download failed for $LORA_REPO/$LORA_FILE. Check that repo's Files tab for the exact filename."
  fi
  if [ "$MODEL" = "moss-edit" ]; then
    dl "$VISION_REPO" "$VISION_FILE" "Qwen3.5 vision projector"
    if [ -s "$MODELS/lora/$EDIT_LORA_FILE" ]; then
      ok "MOSS Edit HQ armV5 LoRA already downloaded"
    else
      mkdir -p "$MODELS/lora"
      "$VENV/bin/hf" download "$EDIT_LORA_REPO" "$EDIT_LORA_FILE" --local-dir "$MODELS/lora" \
        || die "Download failed for $EDIT_LORA_REPO/$EDIT_LORA_FILE. Check that repo's Files tab for the exact filename."
    fi
  fi
else
  dl "$LLM_REPO" "$LLM_FILE" "text encoder (uncensored)"
fi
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
    if [ -n "$image" ]; then
      if [ "$MODEL" = "flux1" ]; then
        EXTRA+=(--init-img "$image" --strength "${IMAGE_STRENGTH:-0.8}")
      elif [ "$MODEL" = "moss-edit" ]; then
        EXTRA+=(-r "$image")
      elif [ "$MODEL" = "moss" ]; then
        :
      else
        EXTRA+=(-r "$image")
      fi
    fi
  done <<< "$IMAGES"
fi

# Bash 3.2 with nounset needs guarded expansion for optional empty arrays.
"$SD_BIN" \
  --diffusion-model "$MODELS/$DIFF_FILE" \
  "${ENCODER_ARGS[@]}" \
  --vae "$MODELS/$VAE_FILE" \
  ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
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
