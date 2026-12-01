# Project guide

## Project and goal

This repository is the open-source foundation for a practical, extensible AI image-generation studio. It is designed to run locally so individuals and organizations can retain control of their tools, models, and infrastructure, and is also intended to be offered as a hosted service through a future AI lab. The service will provide a web interface and, over time, API and MCP access for developers and AI agents. Both deployment options share the same goal: bringing models, image generation and editing, and useful creative workflows together in one studio.

For interface changes, follow the design and interaction principles in `DESIGN.md`.

The studio currently supports FLUX-3 Klein, experimental FLUX.1-dev Abliterated, and Qwen through the Bash runners in `scripts/`, plus mflux FLUX.2/FLUX.3 generation and editing. It includes reference-image editing, live progress and logs, prompt history, shareable gallery links, favorites, tags, collections, search and filters, variant grouping/comparison, cached thumbnails, safe bulk cleanup, and model-storage management.

## Running the studio

Start it from this directory with:

```sh
python3 studio.py
```

The server binds to `0.0.0.0:7860` by default. Use `http://127.0.0.1:7860` on the host or `http://<Tailscale-IP>:7860` from another Tailnet device. Set `HOST=127.0.0.1` to restrict access to the host; set `PORT` to change the port.

At startup, the terminal QR uses an explicit `HOST` if configured; with the wildcard default it prefers the Tailscale IPv4 address, then falls back to the machine's LAN IPv4 address. `qrencode` is optional but required to render the QR (`brew install qrencode`); without it the studio prints the selected URL.

## Model storage

Model files and model caches are stored in the Git-ignored `models/` directory at the repository root:

- `klein/`, `flux1/`, and `qwen-uc/` contain the GGUF/safetensors files used by `scripts/sd.sh` and `scripts/qwen.sh`.
- `hf/hub/` is the Hugging Face Hub cache used by mflux.
- `mflux-cache/` is mflux's auxiliary cache.

Set `MODEL_HOME` to use a different shared model directory. `LOCAL_IMG_HOME` controls the sd.cpp checkout and Python environment; if explicitly set, it also preserves the legacy model location at `$LOCAL_IMG_HOME/models` unless `MODEL_HOME` is set. The studio sets `HF_HOME` and `HF_HUB_CACHE` only for mflux jobs, so other applications keep using their normal Hugging Face cache. The **Models & disk** panel shows model/cache sizes and lets you remove caches; a removed model is downloaded again the next time it is used.

Generated images, preserved uploaded edit references, cached gallery thumbnails, and temporary edit inputs go in `outputs/`. They are ignored by Git; only `outputs/.gitkeep` is tracked to retain the folder. Backend metadata is stored in the Git-ignored `data/studio.sqlite3` SQLite database. A local owner is seeded automatically; authentication and multiple interactive users are not enabled yet. Existing JSON sidecars are imported and retained, with migration copies in `data/legacy-backup/`.

Prompt ideas are stored in SQLite on the studio host and shared by all clients connected to that studio. The original Git-ignored root `prompt-vault.json` is retained as a migration archive. The browser-local recent-prompt history remains separate.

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
