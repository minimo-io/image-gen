# Local Image Studio

An open-source AI image-generation studio designed to run on your own machine and give individuals and organizations control over their creative tools, models, and infrastructure. The same studio is also intended to be offered as a hosted service through a future AI lab: with a web interface for creators and, over time, an API and MCP access for developers and AI agents. Whether self-hosted or used as a service, the goal is to bring image generation, editing, and creative workflows together in one practical, extensible studio.

## Run

```sh
python3 -m pip install -r requirements.txt
python3 studio.py
```

By default, the studio listens on `0.0.0.0:7860`. Open `http://127.0.0.1:7860` on the host or `http://<Tailscale-IP>:7860` from another Tailnet device.

Set `HOST=127.0.0.1` to restrict access to the host, or set `PORT` to use a different port. For example:

```sh
HOST=127.0.0.1 PORT=7861 python3 studio.py
```

## Self-host from GitHub

The studio runs on the computer where you start it. Its web page is served by
that computer, and generated images, the gallery database, and model files stay
in that checkout unless you configure another storage location. No account or
cloud service is required. Model runners and model weights are separate local
setup steps; a fresh clone can open the studio UI before models are installed,
but models whose runner is missing will be unavailable. Some runners download
missing weights when first used; others need manual setup—follow the
instructions for the specific runner and model you want.

```sh
git clone https://github.com/minimo-io/image-gen.git
cd image-gen
python3 --version
python3 -m pip install -r requirements.txt
HOST=127.0.0.1 python3 studio.py
```

Open `http://127.0.0.1:7860` on the same computer. Python 3.10 or newer is
recommended. The base requirements install Pillow, used by Studio's built-in
WebP converter. The converter itself is included with the Studio. Each
image-generation runner has its own separate setup requirements and model
weights.

**Network access matters:** the default `HOST=0.0.0.0` listens on every network
interface. The studio API currently has no login, so anyone who can reach it
can use its controls and access its local studio data. Keep it on loopback for
one-computer use (`HOST=127.0.0.1`). For another device, use a trusted private
network such as your Tailnet, restrict access with your firewall, and do not
forward the port or expose it directly to the public internet. The built-in
server uses HTTP; use a trusted network/VPN or a reverse proxy configured for
both TLS and authentication on networks you do not control. Clients
that connect to one studio share that studio's gallery, queue, Assets, and
settings.

Generated images and temporary edit files live under `outputs/`; the SQLite
database is under `data/`; model files and caches live under `models/`. These
runtime directories are Git-ignored. Back them up separately if you want to
preserve your work.

Choose **System**, **Light**, or **Dark** in Configuration → Appearance. The choice is saved in each browser; System follows that device's operating-system appearance.

## Prompt vault

Use the fixed Mini apps button in the bottom-right corner to open Generate
image, Assets, Convert to WebP, Prompt ideas, or Lock screen. Prompt ideas and
Assets are saved in SQLite on the studio host, so browsers connected to this
same studio—including desktop and Tailnet clients—share them. The browser-local
recent-prompt history remains separate.

### WebP conversion

WebP conversion is included in the Studio's standard dependencies. The **Convert
to WebP** Mini app converts PNG/JPEG uploads, saved Assets, or
generated images selected from the gallery. Unsupported formats are visible in
the pickers but disabled. It tries lossless and lossy encodings in automatic
mode and keeps the smaller result. It skips a conversion when WebP would be
larger unless you choose **Keep WebP even if larger**. Originals are never
modified. One result downloads as a `.webp`; a batch downloads as a `.zip` with
a conversion report.

The standard Studio setup installs its converter and Pillow into the **same
Python environment** that runs `studio.py`:

```sh
python3 -m pip install -r requirements.txt
```

This installs Pillow, which supplies the WebP encoder; the shared conversion
library is included in the Studio source. Installation needs internet access to
download Pillow, but not Git. Conversion itself runs locally on the studio
computer and does not send images to an external conversion service. When you select a file from
another device, its bytes are sent over your connection to the studio computer.
Uploads are held in memory for the request, and converted files are returned as
downloads—they are not written to `outputs/`, added to the gallery, or retained
by the studio.
Selected NSFW gallery images still require that browser session to be unlocked.

If the required package is missing or Pillow has no WebP support, install the
standard requirements above. The web converter accepts up to 20 images and
20 MB of combined source files per
request, with a 40-megapixel limit per image, an 80-megapixel batch limit, and
a 64 MB download limit. The standalone `png2webp -dir ...` command is available
from the separate [png2webp project](https://github.com/borumbombum/png2webp).

## Model runners

The studio launches its local sd.cpp and Qwen Bash runners from `scripts/sd.sh` and `scripts/qwen.sh`. mflux models use their installed `mflux-*` command-line tools from `PATH`; if a required runner or command is missing, that model is disabled in the model selector.

Missing model weights do not disable a model. They are stored under the Git-ignored `models/` directory in this repository and downloaded by the corresponding runner when needed. This includes the sd.cpp models, mflux Hugging Face cache, and mflux auxiliary cache. Set `MODEL_HOME` to use a different shared model directory. `LOCAL_IMG_HOME` continues to control the sd.cpp checkout and Python environment; when explicitly set, it also preserves the legacy model location at `$LOCAL_IMG_HOME/models` unless `MODEL_HOME` is set.

Selected edit references are saved in that browser's IndexedDB and restored after a page reload. Uploaded images are also saved as reusable Assets on the studio host; the browser-local draft retains their Asset IDs and image bytes. Use the same browser and studio address to resume the draft.

Assets are distinct from generated images in the gallery. Uploads are saved immediately under `outputs/.sources/` and indexed in SQLite, even before a generation is started. Choose references from Assets or from the generated-image gallery; each successful result keeps ordered source links that distinguish an Asset from a gallery image. Deleting a result does not delete its source Assets. Deleting an Asset removes its bytes but retains a tombstone for provenance, so existing generated results stay intact and show the source as unavailable.

Mark sensitive images **NSFW** from the image viewer. The gallery defaults to blurred previews and also offers hide and NSFW-only modes. **Unlock NSFW…** reveals marked images; **Lock NSFW** returns to the blurred view. If `NSFW_PASSWORD` is configured, unlocking prompts for it. If it is unset, unlocking does not ask for a password.

Blur, hide, and NSFW-only preferences persist in that browser; the reveal state never persists across page reloads. Blurred previews are strongly downsampled and blurred server-side, with a versioned cache so updated blur settings take effect for existing images.

The **Models & disk** tab in Configuration lets you choose which models are shown in the generation form; the eye-off button in the model picker hides a model from there too. Visibility choices are saved on the studio, apply to every connected client, and hidden models stay available in storage management and the model catalog. All models are shown by default, including newly added ones.

Generations run one at a time from a persistent queue: submitting a generation while another is running adds it to the queue (saved in SQLite, so it survives studio restarts) instead of being rejected, the form clears for the next prompt, and queued items run automatically in order. The queue list in the generation modal shows waiting items with move-earlier/later and cancel controls; cancelling a waiting generation removes it from the list and cancelling the active generation moves on to the next item, and every completion, failure, and cancellation notifies as before. A generation that fails on its own (for example out of memory) stays in the list with its parameters and reference images intact so it can be retried as-is, retried with lower memory load (smaller size, offload on when supported), loaded back into the form for editing from Failed generations, or dismissed; successful and user-cancelled generations leave the list. Up to 20 generations may wait in the queue.

The **Notifications** tab in Configuration can send generation-complete, failed, and cancelled alerts through Telegram, SMTP email, or both. Configure each channel and use its test button before enabling it. A completed-generation Telegram alert includes the generated image as a photo with the generation summary as its caption (images over Telegram's 10 MB photo limit, or a failed photo upload, fall back to the plain text message); test messages and failure/cancellation alerts remain text-only. Credentials are stored in the studio's local SQLite database and are not returned to the browser; notification settings and generation history are associated with the local user record, ready for future sign-in support.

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

Gallery filters and bulk tools are collapsed by default under **Gallery filters & tools** on all screen sizes; click the header to expand them.

Gallery cards request lazy-loaded 320-pixel JPEG thumbnails. On macOS, the studio creates and caches these with `sips` under `outputs/.thumbnails/`; if thumbnail generation is unavailable, it serves the original image instead. Bulk deletion protects favorites unless **Include favorites** is explicitly selected.
