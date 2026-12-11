# image plugin

Local image generation, editing and upscaling with mflux on Apple Silicon Macs.

- **Tools:** `generate_image`, `edit_image` (with optional masked regions and an upscaled edit), `upscale_image`. Every call asks for approval.
- **Command:** `/images` shows the models; `/images pull [gen|edit|upscale]` downloads and warms them up in the background, `/images cancel` stops it.
- **Settings:** `AGENT_IMAGE_MODEL`, `AGENT_IMAGE_EDIT_MODEL`, `AGENT_IMAGE_UPSCALE_MODEL`, `AGENT_IMAGE_TIMEOUT` (environment or the workspace `.env`).
- **Install:** `uv sync --directory apps/cli --extra image` (about 1 GB; macOS arm64 only).

Distribution `agent-plugin-image`, package `image`, entry point `image.main:plugin`.

```
src/image/
├─ main.py             ImagePlugin: builds the tools and /images
├─ tools/images.py     generate_image, edit_image, upscale_image
├─ tools/mask.py       regions for masked edits
├─ commands/images.py  /images
├─ commands/pull.py    model status and the background pull
├─ clients/mflux.py    runs mflux, parses its progress
├─ helpers/composite.py  the masked-edit compositing script (run, never imported)
├─ config/settings.py  AGENT_IMAGE_* settings
└─ testing.py          fake mflux, hf and compositing scripts
```

`make image-test`, `make image-check-ci`.
