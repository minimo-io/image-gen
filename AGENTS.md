# Project guide

## What this project is

This project contains local image-generation scripts and a lightweight Python web studio for running them. The studio can launch FLUX-3, Qwen, and mflux FLUX.2 generation and editing jobs; it provides live logs and progress, an image gallery, prompt history, keyboard-accessible image viewing, and run statistics. Generated images are saved in `outputs/`.

## Running the studio

Start it from this directory with:

```sh
python3 studio.py
```

The studio opens at `http://127.0.0.1:7860` on the host machine. It binds to all network interfaces by default so other devices on the network (including a Tailscale network) can reach it at the host's network address.

## Model storage

Model files are stored outside this repository under `~/local-img/models/`:

- `klein/` and `qwen-uc/` contain the GGUF/safetensors files used by `sd.py` and `qwen.py`.
- `hf/hub/` is the Hugging Face Hub cache used by mflux.
- `mflux-cache/` is mflux's auxiliary cache.

The studio sets `HF_HOME` and `HF_HUB_CACHE` only for mflux jobs, so other applications keep using their normal Hugging Face cache. The **Models & disk** panel shows model/cache sizes and lets you remove caches; a removed model is downloaded again the next time it is used.

Generated images, their JSON metadata, and temporary edit inputs go in `outputs/`. They are ignored by Git; only `outputs/.gitkeep` is tracked to retain the folder.

## Environment variables

- `HOST`: server bind address; defaults to `0.0.0.0`. Set to `127.0.0.1` to restrict access to the host.
- `PORT`: server port; defaults to `7860`.
- `MFLUX_ARGS`: shared model arguments appended to mflux generation commands. Defaults to `--model ar9av/FLUX.2-klein-4B-mflux-4bit --base-model flux2-klein-4b`.
