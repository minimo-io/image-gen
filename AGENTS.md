# Project guide

## Project and goal

This repository contains image-generation scripts and a lightweight Python web studio. The goal is to grow it into a practical, extensible studio for local AI image creation: bringing models, generation and editing workflows, and useful creative tools together in one interface.

The studio currently supports FLUX-3 Klein and Qwen through the Bash runners in `scripts/`, and mflux FLUX.1 Schnell plus FLUX.2/FLUX.3 generation and editing. It includes reference-image editing, live progress and logs, prompt history, shareable gallery links, favorites, tags, collections, search and filters, variant grouping/comparison, cached thumbnails, safe bulk cleanup, and model-storage management.

## Running the studio

Start it from this directory with:

```sh
python3 studio.py
```

The server binds to `0.0.0.0:7860` by default. Use `http://127.0.0.1:7860` on the host or `http://<Tailscale-IP>:7860` from another Tailnet device. Set `HOST=127.0.0.1` to restrict access to the host; set `PORT` to change the port.

At startup, the terminal QR uses an explicit `HOST` if configured; with the wildcard default it prefers the Tailscale IPv4 address, then falls back to the machine's LAN IPv4 address. `qrencode` is optional but required to render the QR (`brew install qrencode`); without it the studio prints the selected URL.

## Model storage

Model files are stored outside this repository under `~/local-img/models/`:

- `klein/` and `qwen-uc/` contain the GGUF/safetensors files used by `scripts/sd.sh` and `scripts/qwen.sh`.
- `hf/hub/` is the Hugging Face Hub cache used by mflux.
- `mflux-cache/` is mflux's auxiliary cache.

The studio sets `HF_HOME` and `HF_HUB_CACHE` only for mflux jobs, so other applications keep using their normal Hugging Face cache. The **Models & disk** panel shows model/cache sizes and lets you remove caches; a removed model is downloaded again the next time it is used.

Generated images, their JSON metadata, cached gallery thumbnails, and temporary edit inputs go in `outputs/`. They are ignored by Git; only `outputs/.gitkeep` is tracked to retain the folder. Favorite, tag, and collection metadata is saved in each image's JSON sidecar and is shared by clients connected to the same studio.

## Seed behavior

An explicit seed is passed through for repeatable runs. A blank seed requests randomness: the sd.cpp runners pass `--seed -1` because sd.cpp otherwise defaults to the fixed seed `42`; mflux leaves `--seed` unspecified and uses its time-based random default. Studio-launched sd.cpp jobs clear any inherited `SEED` environment value when the field is blank.

## Agent commit policy

- Every commit created by an agent must have a subject beginning with `AGENT: `.
- Every agent-created commit must update the root `VERSION` file using Semantic Versioning. Increment the patch component for routine fixes and small changes; increment the minor component for substantial backward-compatible features or refactors.

## Environment variables

- `HOST`: server bind address; defaults to `0.0.0.0`. Set to `127.0.0.1` to restrict access to the host.
- `PORT`: server port; defaults to `7860`.
- `NSFW_PASSWORD`: optional password prompted before revealing gallery images marked NSFW. If unset, the gallery still starts blurred but its unlock control does not ask for a password.
- `MFLUX_ARGS`: shared model arguments appended to mflux generation commands. Defaults to `--model ar9av/FLUX.2-klein-4B-mflux-4bit --base-model flux2-klein-4b`.
