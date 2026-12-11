# media plugin

Speech and short vertical videos on Apple Silicon Macs.

- **Tools:** `speak` (text to a WAV with Kokoro) and `assemble_video` (images, narration, captions and music into a 1080×1920 MP4 with ffmpeg). Every call asks for approval.
- **Settings:** `AGENT_SPEECH_MODEL`, `AGENT_SPEECH_TIMEOUT`, `AGENT_VIDEO_TIMEOUT`.
- **Install:** `uv sync --directory apps/cli --extra media` (about 1.2 GB; macOS arm64 only).

Distribution `agent-plugin-media`, package `media`, entry point `media.main:plugin`.

```
src/media/
├─ main.py            MediaPlugin
├─ tools/media.py     speak, assemble_video
├─ tools/core.py      the pure parts: audio and MP4 checks, timeline, ffmpeg argv
├─ helpers/speech.py  the Kokoro script (run, never imported)
├─ helpers/media.py   the frame and caption script (run, never imported)
└─ testing.py         fake speech, media and ffmpeg scripts
```

`make media-test`, `make media-check-ci`.
