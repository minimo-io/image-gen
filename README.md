# Local Image Studio

A home for local AI image creation: a lightweight web studio for turning ideas into images, exploring edits, and bringing creative workflows together.

The goal is to make powerful, locally run image-generation tools feel approachable in one flexible studio—and keep expanding what creators can do with them.

## Run

```sh
python3 studio.py
```

By default, the studio listens on `0.0.0.0:7860`. Open `http://127.0.0.1:7860` on the host or `http://<Tailscale-IP>:7860` from another Tailnet device.

Set `HOST=127.0.0.1` to restrict access to the host, or set `PORT` to use a different port. For example:

```sh
HOST=127.0.0.1 PORT=7861 python3 studio.py
```

## Model runners

The studio launches its local sd.cpp and Qwen Bash runners from `scripts/sd.sh` and `scripts/qwen.sh`. mflux models use their installed `mflux-*` command-line tools from `PATH`; if a required runner or command is missing, that model is disabled in the model selector.

Missing model weights do not disable a model. They are stored outside this repository under `~/local-img/models/` and downloaded by the corresponding runner when needed.

Mark sensitive images **NSFW** from the image viewer. The gallery defaults to blurred previews and also offers hide and NSFW-only modes. **Unlock NSFW…** reveals marked images; **Lock NSFW** returns to the blurred view. If `NSFW_PASSWORD` is configured, unlocking prompts for it. If it is unset, unlocking does not ask for a password.

Blur, hide, and NSFW-only preferences persist in that browser; the reveal state never persists across page reloads. Blurred previews are strongly downsampled and blurred server-side, with a versioned cache so updated blur settings take effect for existing images.

```sh
NSFW_PASSWORD='choose-a-strong-password' python3 studio.py
```

Unlocking is per browser session. While locked, the server redacts NSFW prompts and protects original-image URLs. It serves blurred thumbnails when `ffmpeg` is available; otherwise locked NSFW thumbnails show a placeholder.

At startup, the terminal QR uses the configured host when `HOST` is specific; with the default `0.0.0.0`, it prefers the Tailnet IPv4 address and falls back to the machine's LAN address. Install `qrencode` (`brew install qrencode`) to render the QR; without it, the studio prints the selected URL.

## Gallery

The gallery supports server-saved favorites, tags, and collections, plus search, model/date/tag/collection filters, sorting, and optional grouping/comparison of variants with the same prompt and model. These details live in each image's JSON sidecar, so they are shared by devices connected to the same studio.

On mobile, gallery filters and bulk tools are collapsed under **Gallery filters & tools**; on larger screens they start expanded.

Gallery cards request lazy-loaded 320-pixel JPEG thumbnails. On macOS, the studio creates and caches these with `sips` under `outputs/.thumbnails/`; if thumbnail generation is unavailable, it serves the original image instead. Bulk deletion protects favorites unless **Include favorites** is explicitly selected.
