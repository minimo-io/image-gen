# Local Image Studio

An open-source AI image-generation studio designed to run on your own machine and give individuals and organizations control over their creative tools, models, and infrastructure. The same studio is also intended to be offered as a hosted service through a future AI lab: with a web interface for creators and, over time, an API and MCP access for developers and AI agents. Whether self-hosted or used as a service, the goal is to bring image generation, editing, and creative workflows together in one practical, extensible studio.

## Run

```sh
python3 studio.py
```

By default, the studio listens on `0.0.0.0:7860`. Open `http://127.0.0.1:7860` on the host or `http://<Tailscale-IP>:7860` from another Tailnet device.

Set `HOST=127.0.0.1` to restrict access to the host, or set `PORT` to use a different port. For example:

```sh
HOST=127.0.0.1 PORT=7861 python3 studio.py
```

Choose **System**, **Light**, or **Dark** in Configuration → Appearance. The choice is saved in each browser; System follows that device's operating-system appearance.

## Prompt vault

Use the fixed mini-apps button in the bottom-right corner to open Generate image, Assets, Prompt ideas, or Lock screen. Prompt ideas and Assets are saved in SQLite on the studio host, so browsers connected to this same studio—including desktop and Tailnet clients—share them. The browser-local recent-prompt history remains separate.

## Model runners

The studio launches its local sd.cpp and Qwen Bash runners from `scripts/sd.sh` and `scripts/qwen.sh`. mflux models use their installed `mflux-*` command-line tools from `PATH`; if a required runner or command is missing, that model is disabled in the model selector.

Missing model weights do not disable a model. They are stored under the Git-ignored `models/` directory in this repository and downloaded by the corresponding runner when needed. This includes the sd.cpp models, mflux Hugging Face cache, and mflux auxiliary cache. Set `MODEL_HOME` to use a different shared model directory. `LOCAL_IMG_HOME` continues to control the sd.cpp checkout and Python environment; when explicitly set, it also preserves the legacy model location at `$LOCAL_IMG_HOME/models` unless `MODEL_HOME` is set.

Selected edit references are saved in that browser's IndexedDB and restored after a page reload. Uploaded images are also saved as reusable Assets on the studio host; the browser-local draft retains their Asset IDs and image bytes. Use the same browser and studio address to resume the draft.

Assets are distinct from generated images in the gallery. Uploads are saved immediately under `outputs/.sources/` and indexed in SQLite, even before a generation is started. Choose references from Assets or from the generated-image gallery; each successful result keeps ordered source links that distinguish an Asset from a gallery image. Deleting a result does not delete its source Assets. Deleting an Asset removes its bytes but retains a tombstone for provenance, so existing generated results stay intact and show the source as unavailable.

Mark sensitive images **NSFW** from the image viewer. The gallery defaults to blurred previews and also offers hide and NSFW-only modes. **Unlock NSFW…** reveals marked images; **Lock NSFW** returns to the blurred view. If `NSFW_PASSWORD` is configured, unlocking prompts for it. If it is unset, unlocking does not ask for a password.

Blur, hide, and NSFW-only preferences persist in that browser; the reveal state never persists across page reloads. Blurred previews are strongly downsampled and blurred server-side, with a versioned cache so updated blur settings take effect for existing images.

The **Notifications** tab in Configuration can send generation-complete, failed, and cancelled alerts through Telegram, SMTP email, or both. Configure each channel and use its test button before enabling it. Credentials are stored in the studio's local SQLite database and are not returned to the browser; notification settings and generation history are associated with the local user record, ready for future sign-in support.

```sh
NSFW_PASSWORD='choose-a-strong-password' python3 studio.py
```

Unlocking is per browser session. While locked, the server redacts NSFW prompts and protects original-image URLs. It serves blurred thumbnails when `ffmpeg` is available; otherwise locked NSFW thumbnails show a placeholder.

At startup, the terminal QR uses the configured host when `HOST` is specific; with the default `0.0.0.0`, it prefers the Tailnet IPv4 address and falls back to the machine's LAN address. Install `qrencode` (`brew install qrencode`) to render the QR; without it, the studio prints the selected URL.

## Gallery

The gallery supports server-saved favorites, tags, and collections, plus search, model/date/tag/collection filters, sorting, and optional grouping/comparison of variants with the same prompt and model. Backend metadata is stored in the Git-ignored `data/studio.sqlite3` database, with a local owner created automatically so the schema is ready for future user accounts. No login or multi-user interface is enabled yet.

On first startup, image sidecars and the prompt vault are imported into SQLite without moving or deleting the originals. A byte-for-byte migration copy is kept in `data/legacy-backup/`. Set `STUDIO_DATA_DIR` to store the database and migration copies elsewhere.

The image viewer shows the references used for a result with **Asset** or **Gallery** labels, plus edits made from the current gallery image when those relationships were recorded. Click a related gallery thumbnail to open it; Asset originals can be opened from their thumbnails. Historical references whose original bytes are unavailable remain labeled unavailable. Press **F** for image-only fullscreen; **F** or **Esc** exits fullscreen.

The viewer's download icon records an authorized download request in SQLite. Counts are shared across studio clients and start at zero for existing images; viewing an image does not increment the count. A request may be counted even if the browser subsequently cancels saving the file.

On mobile, gallery filters and bulk tools are collapsed under **Gallery filters & tools**; on larger screens they start expanded.

Gallery cards request lazy-loaded 320-pixel JPEG thumbnails. On macOS, the studio creates and caches these with `sips` under `outputs/.thumbnails/`; if thumbnail generation is unavailable, it serves the original image instead. Bulk deletion protects favorites unless **Include favorites** is explicitly selected.
